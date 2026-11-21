# ---------------------------------------------------------------------------
# train.py
#
# WarpZero self-play training: an actor-critic network trained with 3-step TD
# targets, with NO tree search.
#
#   Run from the project root, for example:
#       python tdzero/train.py --games 4096 --updates 600
#       python tdzero/train.py --amp --graph --overlap --gpus 2     (all speed-ups on)
#
# There are two copies of the network on each GPU:
#   the ACTOR   plays the games (no gradients), and
#   the LEARNER is the one being trained.
# One "update" does this on every GPU:
#   1. SWAP   : the rollout the actor just played becomes the learner's data,
#               and the actor receives the learner's newest weights.
#   2. PLAY   : the actor plays the NEXT rollout: --rollout steps of all the
#               games, one batched forward pass per step.
#   3. LEARN  : the learner looks at the rollout from step 1 again (this time
#               with gradients), builds the 3-step TD targets (targets.py), and
#               takes one gradient step: the critic is pulled towards the
#               targets, the actor is pushed towards actions that turned out
#               better than the critic expected, and an entropy bonus keeps it
#               exploring.
# So the data the learner sees was always played with weights that are one
# update old. That is what makes it possible to PLAY and LEARN at the same time.
#
# The speed-up switches (each one can be turned on by itself, to measure it):
#   --amp      do the network maths in 16-bit floats where that is safe
#   --graph    record the whole PLAY phase once as a CUDA graph and replay it
#              with one call, instead of launching every small GPU job from Python
#   --overlap  run PLAY on its own CUDA stream, so the GPU can work on PLAY and
#              LEARN at the same time instead of one after the other
#              (only the first GPU is recorded: on Euler, PyTorch's graph capture fails on
#              a second GPU, and the measured gain from the graph is about 1%, so the
#              other GPUs simply launch their play phase the normal way)
#   --gpus G   use G GPUs: each plays its own games and computes its own
#              gradients, the gradients are averaged, and every GPU gets the
#              same new weights
#
# NOTE on moving data between GPUs: on Euler, copying a tensor directly from one
# GPU to another (tensor.to("cuda:1")) was measured to be slow AND to return
# wrong numbers, while the same copy routed through the CPU is correct and takes
# about 0.2 ms for the whole network. So gradients and weights always travel
# GPU -> CPU -> GPU here, as one long vector.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import contextlib # a "do nothing" context manager for when a switch is off
import csv        # writing the log file
import os         # file paths
import sys        # to find the other folders
import time       # timing

import torch                      # tensors and automatic gradients
import torch.nn.functional as F   # loss functions
from torch.nn.utils import parameters_to_vector, vector_to_parameters   # weights <-> one long vector

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the project folder
sys.path.insert(0, os.path.join(ROOT, "interface"))                     # so "from env import ..." works
sys.path.insert(0, os.path.join(ROOT, "eval"))                          # so "from match import ..." works

from env import OthelloEnv                              # the game environment (CUDA kernels behind it)
from net import OthelloNet, sample_actions, masked_log_probs, policy_entropy, count_parameters   # the shared network
from match import NetAgent, RandomAgent, play_match     # for measuring strength against a random player
from targets import lambda_targets                      # the TD(lambda) targets


def parse_args():
    """Read the command-line options."""
    p = argparse.ArgumentParser(description="WarpZero: actor-critic self-play with n-step TD targets")   # the option reader
    p.add_argument("--games", type=int, default=4096, help="games played side by side on each GPU")       # batch of games
    p.add_argument("--rollout", type=int, default=8, help="steps played between two weight updates")     # T
    p.add_argument("--n-step", type=int, default=3, help="how many steps ahead the TD target looks")     # n
    p.add_argument("--lam", type=float, default=1.0, help="TD(lambda): weight on looking further ahead (1 = only the n-step target)")   # lambda
    p.add_argument("--target", choices=["lambda", "mean"], default="lambda", help="lambda: TD(lambda) average; mean: plain average of the 1..n-step targets")   # how to combine them
    p.add_argument("--updates", type=int, default=600, help="number of weight updates to run")           # length of the run
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")                               # step size of the optimiser
    p.add_argument("--entropy", type=float, default=0.01, help="weight of the entropy bonus")            # exploration pressure
    p.add_argument("--value-coef", type=float, default=0.5, help="weight of the critic's loss")          # balance between the two heads
    p.add_argument("--grad-clip", type=float, default=1.0, help="largest allowed gradient size")         # keeps updates stable
    p.add_argument("--minibatches", type=int, default=1, help="optimizer steps per pass over a rollout (1 = one big step, the original way)")   # more, smaller steps
    p.add_argument("--epochs", type=int, default=1, help="passes over each rollout")                       # reuse each rollout this many times
    p.add_argument("--clip", type=float, default=0.2, help="PPO cap on how far a step may move a move's probability")   # keeps many steps safe
    p.add_argument("--channels", type=int, default=64, help="width of the network")                      # network size
    p.add_argument("--blocks", type=int, default=4, help="number of residual blocks")                    # network size
    p.add_argument("--board-size", type=int, default=8, help="squares along one side of the board (6, 8, 10 or 12)")   # longer games on bigger boards
    p.add_argument("--amp", action="store_true", help="speed-up: 16-bit floats in the network")          # switch 1
    p.add_argument("--graph", action="store_true", help="speed-up: replay the play phase as a CUDA graph")   # switch 2
    p.add_argument("--overlap", action="store_true", help="speed-up: play on its own CUDA stream while learning")   # switch 3
    p.add_argument("--gpus", type=int, default=1, help="speed-up: number of GPUs to use")                # switch 4
    p.add_argument("--eval-every", type=int, default=100, help="updates between strength checks (0 = never)")   # how often to play random
    p.add_argument("--eval-games", type=int, default=1024, help="games per strength check")              # size of each check
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")   # where to run
    p.add_argument("--seed", type=int, default=759, help="random seed")                                  # for repeatable runs
    p.add_argument("--out", default="results/tdzero", help="folder for the log and the checkpoints")     # where results go
    p.add_argument("--resume", default="", help="checkpoint file to continue from")                      # to continue a run in a new job
    p.add_argument("--time-limit", type=float, default=0, help="stop cleanly after this many minutes (0 = no limit)")   # for 45-minute jobs
    return p.parse_args()                                                                                # the options as an object


class Rollout:
    """Everything remembered about T steps of N games (plus the position after the last step)."""

    def __init__(self, steps, games, device, size=8):
        self.obs = torch.zeros(steps + 1, games, 3, size, size, device=device)              # the positions; entry T is the one after the last step
        self.mask = torch.zeros(steps, games, size * size + 1, dtype=torch.uint8, device=device)   # which actions were legal
        self.actions = torch.zeros(steps, games, dtype=torch.int64, device=device)          # which action the actor took
        self.rewards = torch.zeros(steps, games, device=device)                             # the result, where a game ended
        self.dones = torch.zeros(steps, games, dtype=torch.bool, device=device)             # where a game ended
        self.logp = torch.zeros(steps, games, device=device)                                # log-probability the actor gave the move it played

    def copy_from(self, other):
        """Copy another rollout into this one (the memory stays where it is, only the numbers move)."""
        self.obs.copy_(other.obs)            # positions
        self.mask.copy_(other.mask)          # legal actions
        self.actions.copy_(other.actions)    # actions taken
        self.rewards.copy_(other.rewards)    # results
        self.dones.copy_(other.dones)        # game ends
        self.logp.copy_(other.logp)          # how likely the actor thought each move was


class Worker:
    """Everything that lives on ONE device: the games, the actor, a learner, and the rollout data."""

    def __init__(self, device, learner, args):
        self.device = device                                              # the GPU (or CPU) this worker owns
        self.cuda = device.type == "cuda"                                 # True on a GPU
        self.args = args                                                  # the options
        self.learner = learner                                            # the network being trained (a replica on GPUs after the first)
        with self.on_device():                                            # make this worker's GPU the current one
            self.actor = OthelloNet(args.channels, args.blocks, args.board_size).to(device)   # the network that plays
            self.actor.load_state_dict(learner.state_dict())              # start with the learner's weights
            self.actor.requires_grad_(False)                              # the actor never needs gradients
            self.env = OthelloEnv(args.games, device, board_size=args.board_size)   # the games
            self.env.reset()                                              # every game at the start position
            self.played = Rollout(args.rollout, args.games, device, args.board_size)   # the rollout the actor is writing
            self.data = Rollout(args.rollout, args.games, device, args.board_size)     # the rollout the learner is reading
            self.stream = torch.cuda.Stream(device) if (args.overlap and self.cuda) else None   # the actor's own stream, if overlapping
            self.graph = None                                             # the recorded play phase, if --graph
            if args.graph and self.cuda and device.index == 0:            # record the play phase once (first GPU only, see the note below)
                for _ in range(2):                                        # play it normally twice first, so that one-time
                    self._play_steps()                                    # set-up work does not end up in the recording
                torch.cuda.synchronize(device)                            # wait for the warm-up
                self.graph = torch.cuda.CUDAGraph()                       # an empty recording
                with torch.cuda.graph(self.graph):                        # everything launched in here is recorded, not run...
                    self._play_steps()                                    # ...including our own game kernel (it uses PyTorch's current stream)

    def on_device(self):
        """Make this worker's GPU the current one for a block of code (does nothing on the CPU)."""
        return torch.cuda.device(self.device) if self.cuda else contextlib.nullcontext()   # PyTorch's "switch GPU" helper

    def autocast(self):
        """16-bit floats for the network when --amp is on (does nothing otherwise)."""
        return torch.autocast("cuda", dtype=torch.float16) if (self.args.amp and self.cuda) else contextlib.nullcontext()   # mixed precision

    @torch.no_grad()                                                      # playing needs no gradients
    def _play_steps(self):
        """PLAY: move every game forward T steps, remembering what happened."""
        env, buf = self.env, self.played                                  # short names
        for t in range(self.args.rollout):                                # one batched step at a time
            buf.obs[t].copy_(env.obs)                                     # remember the positions (env.obs is overwritten by the step)
            buf.mask[t].copy_(env.mask)                                   # remember which actions were legal
            with self.autocast():                                         # optionally in 16-bit floats
                logits, _ = self.actor(buf.obs[t])                        # ONE forward pass for all the games
            actions, log_probs = sample_actions(logits.float(), buf.mask[t])   # the actor picks a legal action for every game
            buf.actions[t].copy_(actions)                                 # remember the actions
            buf.logp[t].copy_(log_probs.gather(1, actions.unsqueeze(1)).squeeze(1))   # and how likely the actor thought each one was
            env.step(actions)                                             # the CUDA kernel moves every game forward
            buf.rewards[t].copy_(env.reward)                              # remember the results of games that just ended
            buf.dones[t].copy_(env.done)                                  # remember which games ended
        buf.obs[self.args.rollout].copy_(env.obs)                         # the position after the last step (needed for the targets)

    def start_play(self):
        """Queue the PLAY phase on the GPU. Returns straight away; the GPU does the work in the background."""
        with self.on_device():                                            # this worker's GPU
            run = self.graph.replay if self.graph is not None else self._play_steps   # one replay call, or the normal Python loop
            if self.stream is None:                                       # not overlapping
                run()                                                     # queue it on the normal stream, in front of LEARN
                return                                                    # done
            self.stream.wait_stream(torch.cuda.current_stream(self.device))   # first let SWAP (on the normal stream) finish
            with torch.cuda.stream(self.stream):                          # everything in here goes to the actor's own stream...
                run()                                                     # ...so the GPU is free to interleave it with LEARN

    def swap(self):
        """SWAP: hand the finished rollout to the learner and the newest weights to the actor."""
        with self.on_device():                                            # this worker's GPU
            self.data.copy_from(self.played)                              # the learner gets its own copy of the rollout
            self.actor.load_state_dict(self.learner.state_dict())         # the actor gets the newest weights (copied in place)

    def learn(self, scaler):
        """LEARN: compute the loss on this worker's rollout and its gradients. Returns the three loss parts."""
        args, buf = self.args, self.data                                  # short names
        T, N = args.rollout, args.games                                   # steps and games
        with self.on_device():                                            # this worker's GPU
            with self.autocast():                                         # optionally in 16-bit floats
                logits, value = self.learner(buf.obs.view((T + 1) * N, 3, args.board_size, args.board_size))   # one forward pass over every position of the rollout
            logits = logits.float()[:T * N]                               # action scores for the T steps (not needed for the last position)
            value = value.float().view(T + 1, N)                          # the critic's estimates, seen by the player to move
            values, last_value = value[:T], value[T].detach()             # the T steps, and the position after the last step
            targets = lambda_targets(values.detach(), buf.rewards, buf.dones, last_value,   # TD(lambda): average of the 1..n-step targets
                                     n=args.n_step, lam=args.lam, mode=args.target)   # (fixed numbers, no gradients)
            mask = buf.mask.view(T * N, -1)                               # legal actions, one row per position
            log_probs = masked_log_probs(logits, mask)                    # the learner's policy on those positions
            taken = log_probs.gather(1, buf.actions.view(T * N, 1)).view(T, N)   # log-probability of the action that was played
            advantage = targets - values.detach()                         # how much better things went than the critic expected
            policy_loss = -(taken * advantage).mean()                     # make better-than-expected actions more likely
            value_loss = F.mse_loss(values, targets)                      # pull the critic towards the targets
            entropy = policy_entropy(log_probs, mask).mean()              # how undecided the policy is
            loss = policy_loss + args.value_coef * value_loss - args.entropy * entropy   # the bonus rewards staying undecided
            scaler.scale(loss).backward()                                 # gradients (the scaler keeps 16-bit gradients from vanishing)
        return policy_loss.detach(), value_loss.detach(), entropy.detach(), buf.dones.sum()   # numbers for the log, still on the GPU

    def learn_minibatches(self, optimizer, scaler):
        """LEARN with many small steps: --epochs passes over the rollout, each split into --minibatches steps.

        Steps after the first learn from moves played by slightly older weights, so the policy part
        uses the PPO correction: ratio = (probability of the move now) / (probability when it was played),
        and the push is capped once the ratio leaves 1 +/- --clip.
        Returns (policy loss, value loss, entropy, finished games, optimizer steps taken).
        """
        args, buf = self.args, self.data                                  # short names
        T, N = args.rollout, args.games                                   # steps and games
        with self.on_device():                                            # this worker's GPU
            with torch.no_grad():                                         # the targets are fixed before learning starts
                with self.autocast():                                     # optionally in 16-bit floats
                    _, value = self.learner(buf.obs.view((T + 1) * N, 3, args.board_size, args.board_size))   # the critic on every position of the rollout
                value = value.float().view(T + 1, N)                      # one estimate per step and game
                targets = lambda_targets(value[:T], buf.rewards, buf.dones, value[T],   # TD(lambda) targets
                                         n=args.n_step, lam=args.lam, mode=args.target)   # (same as in learn())
                advantage = (targets - value[:T]).reshape(T * N)          # how much better things went than the critic expected
            obs = buf.obs[:T].reshape(T * N, 3, args.board_size, args.board_size)   # every position played, one row each
            mask = buf.mask.reshape(T * N, -1)                            # their legal actions
            acts = buf.actions.reshape(T * N, 1)                          # the moves that were played
            old_logp = buf.logp.reshape(T * N)                            # how likely the actor thought those moves were
            targets = targets.reshape(T * N)                              # the critic's targets, one per position
            size = (T * N) // args.minibatches                            # positions per optimizer step
            steps = 0                                                     # optimizer steps taken
            for _ in range(args.epochs):                                  # passes over the rollout
                order = torch.randperm(T * N, device=self.device)         # a new random order each pass
                for k in range(args.minibatches):                         # one optimizer step per minibatch
                    idx = order[k * size:(k + 1) * size]                  # the positions in this minibatch
                    with self.autocast():                                 # optionally in 16-bit floats
                        logits, v = self.learner(obs[idx])                # forward pass on the minibatch
                    log_probs = masked_log_probs(logits.float(), mask[idx])   # the learner's policy, illegal moves removed
                    new_logp = log_probs.gather(1, acts[idx]).squeeze(1)  # log-probability of the played move now
                    ratio = torch.exp(new_logp - old_logp[idx])           # now vs when it was played
                    adv = advantage[idx]                                  # this minibatch's advantages
                    clipped = torch.clamp(ratio, 1 - args.clip, 1 + args.clip)   # the ratio, kept near 1
                    policy_loss = -torch.min(ratio * adv, clipped * adv).mean()  # PPO: never push further than the capped ratio allows
                    value_loss = F.mse_loss(v.float(), targets[idx])      # pull the critic towards the targets
                    entropy = policy_entropy(log_probs, mask[idx]).mean() # how undecided the policy is
                    loss = policy_loss + args.value_coef * value_loss - args.entropy * entropy   # the same three parts as before
                    optimizer.zero_grad(set_to_none=True)                 # forget the last step's gradients
                    scaler.scale(loss).backward()                         # new gradients
                    scaler.unscale_(optimizer)                            # undo the 16-bit scaling before measuring them
                    torch.nn.utils.clip_grad_norm_(self.learner.parameters(), args.grad_clip)   # limit their size
                    scaler.step(optimizer)                                # change the weights
                    scaler.update()                                       # let the scaler adjust itself
                    steps += 1                                            # one more optimizer step
        return policy_loss.detach(), value_loss.detach(), entropy.detach(), buf.dones.sum(), steps   # numbers for the log

    def wait(self):
        """Block until this worker's GPU has finished everything that was queued."""
        if self.cuda:                                                     # nothing to wait for on the CPU
            torch.cuda.synchronize(self.device)                           # waits for all streams of this GPU


def save_checkpoint(path, net, optimizer, state, args):
    """Write everything needed to continue the run later."""
    torch.save({"model": net.state_dict(),            # the network weights
                "optimizer": optimizer.state_dict(),  # the optimiser's internal state
                "state": state,                       # counters: updates done, games played, time used
                "channels": net.channels,             # network width, so it can be rebuilt
                "blocks": net.blocks,                 # network depth, so it can be rebuilt
                "board_size": net.board_size,         # board size, so it can be rebuilt
                "args": vars(args)}, path)            # the options the run was started with


def main():
    args = parse_args()                                              # read the options
    torch.manual_seed(args.seed)                                     # same random numbers every run
    use_cuda = args.device.startswith("cuda")                        # are we on GPUs?
    gpus = args.gpus if use_cuda else 1                              # the CPU counts as one device
    if use_cuda and gpus > torch.cuda.device_count():                # asked for more GPUs than the job has
        raise SystemExit(f"--gpus {gpus} but only {torch.cuda.device_count()} GPU(s) are visible")   # stop with a clear message
    devices = [torch.device("cuda", i) for i in range(gpus)] if use_cuda else [torch.device("cpu")]   # one device per worker
    os.makedirs(args.out, exist_ok=True)                             # make sure the output folder exists

    net = OthelloNet(args.channels, args.blocks, args.board_size).to(devices[0])   # THE network being trained (lives on the first device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)       # the rule that changes the weights
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and use_cuda)   # needed for 16-bit training; does nothing otherwise
    state = {"update": 0, "games": 0, "steps": 0, "seconds": 0.0}    # counters that survive a restart
    if args.resume:                                                  # continue an earlier run
        ckpt = torch.load(args.resume, map_location=devices[0])      # read the checkpoint
        net.load_state_dict(ckpt["model"])                           # restore the weights
        optimizer.load_state_dict(ckpt["optimizer"])                 # restore the optimiser
        state = ckpt["state"]                                        # restore the counters
        print(f"resumed from {args.resume} at update {state['update']}")   # say where we are

    workers = []                                                     # one worker per device
    for i, dev in enumerate(devices):                                # build them
        replica = net if i == 0 else OthelloNet(args.channels, args.blocks, args.board_size).to(dev)   # the first worker trains THE network directly
        if i > 0:                                                    # the others train a copy of it
            replica.load_state_dict(net.state_dict())                # same weights to start with
        workers.append(Worker(dev, replica, args))                   # games, actor, buffers, stream, graph
    N, T = args.games, args.rollout                                  # short names
    moves_per_update = gpus * N * T                                  # moves played (and learned from) per update
    many_steps = args.minibatches > 1 or args.epochs > 1             # learn with many small steps instead of one big one
    if many_steps and gpus > 1:                                      # that path is written for one GPU
        raise SystemExit("--minibatches/--epochs above 1 need --gpus 1")   # stop with a clear message
    if many_steps and (N * T) % args.minibatches:                    # every minibatch must be the same size
        raise SystemExit(f"--minibatches must divide games x rollout = {N * T}")   # stop with a clear message
    switches = [name for name, on in (("amp", args.amp), ("graph", args.graph), ("overlap", args.overlap)) if on and use_cuda]   # which speed-ups are on
    print(f"{gpus} x {args.device} | {N} games x {T} steps per GPU per update | network {count_parameters(net):,} weights | "
          f"speed-ups: {', '.join(switches) if switches else 'none'}")   # the setup

    log_path = os.path.join(args.out, "log.csv")                     # one line per update goes here
    new_log = not (args.resume and os.path.exists(log_path))         # start a fresh log unless we are continuing
    log_file = open(log_path, "w" if new_log else "a", newline="")   # open the log
    log = csv.writer(log_file)                                       # writes rows of comma-separated values
    if new_log:                                                      # a fresh log needs its header line
        log.writerow(["update", "seconds", "games", "steps", "games_per_s", "steps_per_s",   # progress and speed
                      "policy_loss", "value_loss", "entropy", "score_vs_random"])            # learning and strength

    for w in workers:                                                # before the first update...
        w.start_play()                                               # ...every actor plays one rollout, so there is data to learn from
    for w in workers:                                                # wait until those rollouts
        w.wait()                                                     # are complete

    run_start = time.perf_counter()                                  # when this job started
    first_update = state["update"]                                   # where this job started counting
    rates = []                                                       # moves/s of every update in this job
    while state["update"] < args.updates:                            # one pass of this loop = one weight update
        t0 = time.perf_counter()                                     # start timing this update
        net.train()                                                  # training mode (normalisation layers use batch statistics)

        for w in workers:                                            # 1. SWAP on every device
            w.swap()                                                 # rollout -> learner, newest weights -> actor
        for w in workers:                                            # 2. PLAY on every device
            w.start_play()                                           # queued; the GPUs work on it while Python carries on
        if many_steps:                                               # 3. LEARN with many small steps (one GPU)
            s = workers[0].learn_minibatches(optimizer, scaler)      # all the optimizer steps happen in here
            stats = [s[:4]]                                          # losses, entropy and finished games, like learn()
            state["optimizer_steps"] = state.get("optimizer_steps", 0) + s[4]   # count the steps
        else:                                                        # 3. LEARN with one step per update (the original way)
            for w in workers:                                        # forget the gradients of the last update
                w.learner.zero_grad(set_to_none=True)                # on every replica
            stats = [w.learn(scaler) for w in workers]               # LEARN on every device (also queued, device by device)
            state["optimizer_steps"] = state.get("optimizer_steps", 0) + 1   # one step per update

        if gpus > 1:                                                 # bring the other GPUs' gradients to the first one
            total = parameters_to_vector([p.grad for p in net.parameters()])   # the first GPU's gradients as ONE long vector
            for w in workers[1:]:                                    # every other GPU
                flat = parameters_to_vector([p.grad for p in w.learner.parameters()])   # its gradients as one long vector
                total = total + flat.cpu().to(devices[0])            # ONE copy, routed through the CPU (see the note at the top), then add
            vector_to_parameters(total / gpus, [p.grad for p in net.parameters()])   # write the average back into the gradients
        if not many_steps:                                           # (the many-steps path has already changed the weights)
            scaler.unscale_(optimizer)                               # undo the 16-bit scaling before measuring the gradient size
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)   # limit the gradient size
            scaler.step(optimizer)                                   # change the weights
            scaler.update()                                          # let the scaler adjust itself
        if gpus > 1:                                                 # give every other GPU the new weights
            weights = parameters_to_vector(net.parameters()).detach().cpu()   # all the weights as ONE long vector, brought to the CPU
            for w in workers[1:]:                                    # every other GPU
                vector_to_parameters(weights.to(w.device), w.learner.parameters())   # ONE copy CPU -> GPU, then written into its replica

        for w in workers:                                            # the end of the update:
            w.wait()                                                 # wait until every GPU has finished PLAY and LEARN

        # ---- bookkeeping ----
        policy_loss = sum(float(s[0]) for s in stats) / gpus         # average over the GPUs
        value_loss = sum(float(s[1]) for s in stats) / gpus          # average over the GPUs
        entropy = sum(float(s[2]) for s in stats) / gpus             # average over the GPUs
        finished = sum(int(s[3]) for s in stats)                     # games that ended in the rollouts just learned from
        dt = time.perf_counter() - t0                                # time this update took
        rates.append(moves_per_update / dt)                          # remember the speed
        state["update"] += 1                                         # one more update done
        state["games"] += finished                                   # total games finished so far
        state["steps"] += moves_per_update                           # total moves played so far
        state["seconds"] += dt                                       # total training time so far (strength checks not included)
        u = state["update"]                                          # short name

        score = ""                                                   # empty unless we check the strength on this update
        is_last = u == args.updates                                  # the final update always gets a strength check
        if args.eval_every and (u % args.eval_every == 0 or is_last):   # time for a strength check
            r = play_match(NetAgent(net, greedy=True), RandomAgent(), args.eval_games, devices[0], board_size=args.board_size)   # the network against a random player
            score = r["score"]                                       # wins + half the draws, as a fraction
            print(f"  update {u}: vs random  {r['wins']} wins, {r['draws']} draws, {r['losses']} losses  (score {score:.3f})")   # show it
            save_checkpoint(os.path.join(args.out, f"checkpoint_{u:06d}.pt"), net, optimizer, state, args)   # keep this version
        log.writerow([u, f"{state['seconds']:.2f}", state["games"], state["steps"], f"{finished / dt:.1f}",   # progress and games/s
                      f"{moves_per_update / dt:.1f}", f"{policy_loss:.5f}", f"{value_loss:.5f}",              # moves/s and losses
                      f"{entropy:.4f}", score])                      # entropy and strength
        log_file.flush()                                             # make sure the line is on disk
        if u % 10 == 0 or is_last:                                   # print a progress line every 10 updates
            print(f"update {u:5d} | {moves_per_update / dt:9.0f} moves/s | {finished / dt:7.0f} games/s | "   # speed
                  f"policy {policy_loss:+.4f} | value {value_loss:.4f} | entropy {entropy:.3f} | "             # learning
                  f"optimizer steps {state['optimizer_steps']}")             # how many weight changes so far

        used_min = (time.perf_counter() - run_start) / 60            # minutes this job has been running
        if args.time_limit and used_min > args.time_limit and not is_last:   # the job is about to run out of time
            print(f"time limit reached after {u - first_update} updates in this job; stopping cleanly")   # say so
            break                                                    # leave the loop; the checkpoint below lets us continue

    save_checkpoint(os.path.join(args.out, "latest.pt"), net, optimizer, state, args)   # always leave a checkpoint to continue from
    log_file.close()                                                 # finish the log
    steady = rates[5:] if len(rates) > 10 else rates                 # leave out the first updates, which include one-time set-up
    print(f"done: {state['update']} updates, {state['games']} games, {state['steps']} moves, "   # totals
          f"{state['seconds']:.1f} s of training")                   # time
    if steady:                                                       # there was at least one update in this job
        print(f"average speed: {sum(steady) / len(steady):.0f} moves/s")   # the number the benchmark compares


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # start training
