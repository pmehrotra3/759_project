# ---------------------------------------------------------------------------
# train.py
#
# WarpZero self-play training: an actor-critic network trained with 3-step TD
# targets, with NO tree search.
#
#   Run from the project root, for example:
#       python tdzero/train.py --games 2048 --updates 300
#
# One "update" does this:
#   1. PLAY   : all games move forward --rollout steps. On each step the actor
#               (the policy head) picks one action per game in ONE batched
#               forward pass. Both players of every game are the same network.
#   2. TARGET : for every position played, build the 3-step TD target
#               (see targets.py): the real result if the game ended within 3
#               steps, otherwise the critic's own estimate 3 steps later, with
#               the sign flipped once per step.
#   3. LEARN  : the critic (value head) is pulled towards the targets, and the
#               actor is pushed towards actions that turned out better than the
#               critic expected. An entropy bonus keeps the actor exploring.
# Games never stop: when one ends, its slot restarts straight away.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import csv        # writing the log file
import os         # file paths
import sys        # to find the other folders
import time       # timing

import torch                      # tensors and automatic gradients
import torch.nn.functional as F   # loss functions

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the project folder
sys.path.insert(0, os.path.join(ROOT, "interface"))                     # so "from env import ..." works
sys.path.insert(0, os.path.join(ROOT, "eval"))                          # so "from match import ..." works

from env import OthelloEnv                              # the game environment (CUDA kernels behind it)
from net import OthelloNet, sample_actions, policy_entropy, count_parameters   # the shared network
from match import NetAgent, RandomAgent, play_match     # for measuring strength against a random player
from targets import n_step_targets                      # the 3-step TD targets


def parse_args():
    """Read the command-line options."""
    p = argparse.ArgumentParser(description="WarpZero: actor-critic self-play with n-step TD targets")   # the option reader
    p.add_argument("--games", type=int, default=2048, help="games played side by side")                  # batch of games
    p.add_argument("--rollout", type=int, default=8, help="steps played between two weight updates")     # T
    p.add_argument("--n-step", type=int, default=3, help="how many steps ahead the TD target looks")     # n
    p.add_argument("--updates", type=int, default=300, help="number of weight updates to run")           # length of the run
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")                               # step size of the optimiser
    p.add_argument("--entropy", type=float, default=0.01, help="weight of the entropy bonus")            # exploration pressure
    p.add_argument("--value-coef", type=float, default=0.5, help="weight of the critic's loss")          # balance between the two heads
    p.add_argument("--grad-clip", type=float, default=1.0, help="largest allowed gradient size")         # keeps updates stable
    p.add_argument("--channels", type=int, default=64, help="width of the network")                      # network size
    p.add_argument("--blocks", type=int, default=4, help="number of residual blocks")                    # network size
    p.add_argument("--eval-every", type=int, default=50, help="updates between strength checks (0 = never)")   # how often to play random
    p.add_argument("--eval-games", type=int, default=1024, help="games per strength check")              # size of each check
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")   # where to run
    p.add_argument("--seed", type=int, default=759, help="random seed")                                  # for repeatable runs
    p.add_argument("--out", default="results/tdzero", help="folder for the log and the checkpoints")     # where results go
    p.add_argument("--resume", default="", help="checkpoint file to continue from")                      # to continue a run in a new job
    p.add_argument("--time-limit", type=float, default=0, help="stop cleanly after this many minutes (0 = no limit)")   # for 45-minute jobs
    return p.parse_args()                                                                                # the options as an object


def save_checkpoint(path, net, optimizer, state, args):
    """Write everything needed to continue the run later."""
    torch.save({"model": net.state_dict(),            # the network weights
                "optimizer": optimizer.state_dict(),  # the optimiser's internal state
                "state": state,                       # counters: updates done, games played, time used
                "channels": net.channels,             # network width, so it can be rebuilt
                "blocks": net.blocks,                 # network depth, so it can be rebuilt
                "args": vars(args)}, path)            # the options the run was started with


def main():
    args = parse_args()                                              # read the options
    torch.manual_seed(args.seed)                                     # same random numbers every run
    device = torch.device(args.device)                               # where to run
    os.makedirs(args.out, exist_ok=True)                             # make sure the output folder exists

    net = OthelloNet(args.channels, args.blocks).to(device)          # the actor-critic network
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)       # the rule that changes the weights
    state = {"update": 0, "games": 0, "steps": 0, "seconds": 0.0}    # counters that survive a restart
    if args.resume:                                                  # continue an earlier run
        ckpt = torch.load(args.resume, map_location=device)          # read the checkpoint
        net.load_state_dict(ckpt["model"])                           # restore the weights
        optimizer.load_state_dict(ckpt["optimizer"])                 # restore the optimiser
        state = ckpt["state"]                                        # restore the counters
        print(f"resumed from {args.resume} at update {state['update']}")   # say where we are

    env = OthelloEnv(args.games, device)                             # the games
    env.reset()                                                      # every game at the start position
    n, T = args.games, args.rollout                                  # short names
    print(f"device {device} | {n} games x {T} steps per update | network {count_parameters(net):,} weights")   # the setup

    log_path = os.path.join(args.out, "log.csv")                     # one line per update goes here
    new_log = not os.path.exists(log_path) or not args.resume        # start a fresh log unless we are continuing
    log_file = open(log_path, "w" if new_log else "a", newline="")   # open the log
    log = csv.writer(log_file)                                       # writes rows of comma-separated values
    if new_log:                                                      # a fresh log needs its header line
        log.writerow(["update", "seconds", "games", "steps", "games_per_s", "steps_per_s",   # progress and speed
                      "policy_loss", "value_loss", "entropy", "score_vs_random"])            # learning and strength

    run_start = time.perf_counter()                                  # when this job started
    first_update = state["update"]                                   # where this job started counting
    while state["update"] < args.updates:                            # one pass of this loop = one weight update
        t0 = time.perf_counter()                                     # start timing this update
        net.train()                                                  # training mode (normalisation layers use batch statistics)

        # ---- 1. PLAY: T steps, one batched forward pass per step, keeping what we need to learn ----
        log_probs_taken, entropies, values = [], [], []              # per step: log-prob of the action, entropy, value (all WITH gradients)
        rewards, dones = [], []                                      # per step: results and which games ended
        for _ in range(T):                                           # play T steps
            obs = env.obs.clone()                                    # copy: env.step overwrites env.obs in place, and learning needs it later
            mask = env.mask.clone()                                  # copy the legal-action mask for the same reason
            logits, value = net(obs)                                 # ONE forward pass: scores for every action, and the value
            actions, log_probs = sample_actions(logits, mask)        # the actor picks a legal action for every game
            entropies.append(policy_entropy(log_probs, mask))        # entropy of the policy: how undecided the actor is
            log_probs_taken.append(log_probs.gather(1, actions.unsqueeze(1)).squeeze(1))   # log-probability of the action it took
            values.append(value)                                     # the critic's estimate, seen by the player to move
            env.step(actions)                                        # the CUDA kernel moves every game forward
            rewards.append(env.reward.clone())                       # copy: the next step overwrites this array in place
            dones.append(env.done)                                   # which games ended on this step (a new tensor already)
        with torch.no_grad():                                        # the estimate of the last position is only used as a target
            _, last_value = net(env.obs)                             # V of the position after the last step

        # ---- 2. TARGET: 3-step TD targets, seen by the player to move at each step ----
        values = torch.stack(values)                                 # [T, N]
        rewards = torch.stack(rewards)                               # [T, N]
        dones = torch.stack(dones)                                   # [T, N]
        targets = n_step_targets(values.detach(), rewards, dones, last_value, n=args.n_step)   # fixed numbers, no gradients

        # ---- 3. LEARN: one gradient step for the actor and the critic together ----
        advantage = targets - values.detach()                        # how much better things went than the critic expected
        policy_loss = -(torch.stack(log_probs_taken) * advantage).mean()   # make better-than-expected actions more likely
        value_loss = F.mse_loss(values, targets)                     # pull the critic towards the targets
        entropy = torch.stack(entropies).mean()                      # average indecision of the actor
        loss = policy_loss + args.value_coef * value_loss - args.entropy * entropy   # the bonus rewards staying undecided
        optimizer.zero_grad(set_to_none=True)                        # forget the gradients of the last update
        loss.backward()                                              # work out the new gradients
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)   # limit their size
        optimizer.step()                                             # change the weights

        # ---- bookkeeping ----
        finished = int(dones.sum())                                  # games that ended during this update (this waits for the GPU)
        dt = time.perf_counter() - t0                                # time this update took
        state["update"] += 1                                         # one more update done
        state["games"] += finished                                   # total games finished so far
        state["steps"] += n * T                                      # total moves played so far
        state["seconds"] += dt                                       # total training time so far (strength checks not included)
        u = state["update"]                                          # short name

        score = ""                                                   # empty unless we check the strength on this update
        is_last = u == args.updates                                  # the final update always gets a strength check
        if args.eval_every and (u % args.eval_every == 0 or is_last):   # time for a strength check
            r = play_match(NetAgent(net, greedy=True), RandomAgent(), args.eval_games, device)   # the network against a random player
            score = r["score"]                                       # wins + half the draws, as a fraction
            print(f"  update {u}: vs random  {r['wins']} wins, {r['draws']} draws, {r['losses']} losses  (score {score:.3f})")   # show it
            save_checkpoint(os.path.join(args.out, f"checkpoint_{u:06d}.pt"), net, optimizer, state, args)   # keep this version
        log.writerow([u, f"{state['seconds']:.2f}", state["games"], state["steps"], f"{finished / dt:.1f}",   # progress and games/s
                      f"{n * T / dt:.1f}", f"{policy_loss.item():.5f}", f"{value_loss.item():.5f}",           # moves/s and losses
                      f"{entropy.item():.4f}", score])               # entropy and strength
        log_file.flush()                                             # make sure the line is on disk
        if u % 10 == 0 or is_last:                                   # print a progress line every 10 updates
            print(f"update {u:5d} | {n * T / dt:9.0f} moves/s | {finished / dt:7.0f} games/s | "   # speed
                  f"policy {policy_loss.item():+.4f} | value {value_loss.item():.4f} | entropy {entropy.item():.3f}")   # learning

        used_min = (time.perf_counter() - run_start) / 60            # minutes this job has been running
        if args.time_limit and used_min > args.time_limit and not is_last:   # the job is about to run out of time
            print(f"time limit reached after {u - first_update} updates in this job; stopping cleanly")   # say so
            break                                                    # leave the loop; the checkpoint below lets us continue

    save_checkpoint(os.path.join(args.out, "latest.pt"), net, optimizer, state, args)   # always leave a checkpoint to continue from
    log_file.close()                                                 # finish the log
    print(f"done: {state['update']} updates, {state['games']} games, {state['steps']} moves, "   # totals
          f"{state['seconds']:.1f} s of training")                   # time


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # start training
