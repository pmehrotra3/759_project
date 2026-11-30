# ---------------------------------------------------------------------------
# train_async.py
#
# WarpZero with ASYNCHRONOUS self-play and learning (in the style of IMPALA).
#
#   Run from the project root, for example (one learner GPU, three actor GPUs):
#       python tdzero/train_async.py --board-size 12 --learner-gpu 0 --actor-gpus 1,2,3 --time-limit 30
#   or everything on one GPU (actor and learner share it):
#       python tdzero/train_async.py --board-size 12 --learner-gpu 0 --actor-gpus 0
#
# In tdzero/train.py playing and learning take turns: play a rollout, learn
# from it, play the next one. Here they never wait for each other:
#
#   ACTORS  (one process per entry of --actor-gpus) play self-play without
#           stopping. Every finished rollout (T steps of N games) goes into a
#           queue. Between rollouts an actor picks up the newest weights.
#   LEARNER (this process, on --learner-gpu) takes optimizer steps without
#           stopping. It keeps the --replay most recent rollouts, and every
#           step trains on a random minibatch from one of them. New rollouts
#           are added whenever they arrive. Every --publish-every steps it
#           writes its weights to shared CPU memory for the actors.
#
# Actors play with weights that are a few steps old. Every move keeps the
# probability the actor gave it, so the PPO ratio (probability now /
# probability when played, capped at 1 +/- --clip) corrects for that lag.
# The TD(lambda) value targets are built from the values the actors recorded
# while playing (IMPALA-style); the advantage uses the learner's own current value.
#
# Weights travel GPU -> CPU -> GPU (direct GPU-to-GPU copies on Euler return
# wrong data). Checkpoints have the same format as tdzero/train.py, so every
# evaluation script works on them.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import collections   # deque: a list that drops its oldest entries
import csv        # the log file
import os         # file paths
import queue      # the Empty exception of a queue
import sys        # to find the other folders
import time       # timing

import torch                      # tensors and automatic gradients
import torch.multiprocessing as mp   # separate processes for the actors
import torch.nn.functional as F   # loss functions
from torch.nn.utils import parameters_to_vector   # weights -> one long vector

HERE = os.path.dirname(os.path.abspath(__file__))                     # the tdzero/ folder
sys.path.insert(0, HERE)                                              # so "from train import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "interface"))             # so "from env import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "eval"))                  # so "from match import ..." works

from train import make_net, copy_vector_into, save_checkpoint         # network builder, in-place weight copy, checkpoint format
from targets import lambda_targets                                    # TD(lambda) targets
from net import sample_actions, masked_log_probs, policy_entropy, count_parameters   # policy helpers
from match import NetAgent, RandomAgent, play_match                   # strength checks against a random player


def parse_args():
    """Read the command-line options (the recipe options mean the same as in train.py)."""
    p = argparse.ArgumentParser(description="WarpZero with asynchronous actors and learner")   # the option reader
    p.add_argument("--actor-gpus", default="0", help="GPU numbers for actor processes, e.g. 1,2,3 (repeat a number for two actors on one GPU)")   # who plays
    p.add_argument("--learner-gpu", type=int, default=0, help="GPU number of the learner")              # who learns
    p.add_argument("--replay", type=int, default=4, help="most recent rollouts kept for learning")       # how much data is reused
    p.add_argument("--max-lag", type=int, default=0, help="drop rollouts played more than this many weight versions ago (0 = no limit)")   # staleness limit
    p.add_argument("--max-reuse", type=float, default=0, help="remove a rollout after each position was used this many times (0 = no limit)")   # reuse budget
    p.add_argument("--minibatch", type=int, default=2048, help="positions per optimizer step")           # step size in data
    p.add_argument("--publish-every", type=int, default=16, help="optimizer steps between sending weights to the actors")   # weight freshness
    p.add_argument("--queue", type=int, default=4, help="finished rollouts that may wait in the queue")  # actors pause when it is full
    p.add_argument("--take", type=int, default=2, help="most rollouts the learner takes in at one time")   # keeps learning going
    p.add_argument("--take-every", type=int, default=4, help="optimizer steps between looking for new rollouts")   # keeps learning going
    p.add_argument("--games", type=int, default=4096, help="games per actor")                            # batch of games
    p.add_argument("--rollout", type=int, default=8, help="steps per rollout")                           # T
    p.add_argument("--n-step", type=int, default=8, help="how many steps ahead the TD target looks")     # n
    p.add_argument("--lam", type=float, default=0.9, help="TD(lambda)")                                  # lambda
    p.add_argument("--lr", type=float, default=3e-4, help="learning rate")                               # step size
    p.add_argument("--lr-decay", action="store_true", help="lower the learning rate linearly to 10%% by the end of the run")   # stability
    p.add_argument("--entropy", type=float, default=0.01, help="weight of the entropy bonus")            # exploration
    p.add_argument("--value-coef", type=float, default=0.5, help="weight of the critic's loss")          # balance
    p.add_argument("--clip", type=float, default=0.2, help="PPO cap on the probability ratio")           # lag correction
    p.add_argument("--grad-clip", type=float, default=1.0, help="largest allowed gradient size")         # stability
    p.add_argument("--past-frac", type=float, default=0.2, help="share of each actor's games played against a frozen past copy")   # stability
    p.add_argument("--snapshot-every", type=int, default=50, help="published weight versions between saving a past copy")   # how often
    p.add_argument("--snapshots", type=int, default=8, help="past copies each actor keeps")              # pool size
    p.add_argument("--channels", type=int, default=64, help="width of the network")                      # network size
    p.add_argument("--blocks", type=int, default=4, help="number of residual blocks")                    # network size
    p.add_argument("--board-size", type=int, default=8, help="squares along one side of the board")      # game
    p.add_argument("--amp", action="store_true", help="16-bit floats in the network")                    # speed
    p.add_argument("--time-limit", type=float, default=30, help="minutes of training")                   # run length
    p.add_argument("--eval-every", type=float, default=60, help="seconds between strength checks and checkpoints")   # by time
    p.add_argument("--eval-games", type=int, default=1024, help="games per strength check")              # size of each check
    p.add_argument("--seed", type=int, default=759, help="random seed")                                  # repeatable runs
    p.add_argument("--out", default="results/tdzero_async", help="folder for the log and the checkpoints")   # where results go
    args = p.parse_args()                                                                                # read them
    # options train.make_net reads, fixed for this trainer (the plain network: those extras did not help)
    args.global_pool, args.value_bins, args.aux = False, 0, 0.0                                          # plain value and policy heads
    return args                                                                                          # the options


def actor_main(rank, gpu, args, shared_weights, version, rollouts, stop):
    """One actor process: play self-play forever, sending every finished rollout to the learner."""
    from env import OthelloEnv                                            # imported here: each process loads its own library
    torch.manual_seed(args.seed + 1000 * (rank + 1))                      # different random moves in every actor
    device = torch.device("cuda", gpu) if torch.cuda.is_available() else torch.device("cpu")   # this actor's device
    if device.type == "cuda":                                             # on a GPU
        torch.cuda.set_device(device)                                     # make it the current one
    S, N, T = args.board_size, args.games, args.rollout                   # board side, games, steps per rollout
    net = make_net(args, device)                                          # the network that plays
    net.requires_grad_(False)                                             # it never learns here
    snap = make_net(args, device) if args.past_frac > 0 else None         # a frozen past copy, as an opponent
    if snap is not None:                                                  # it exists
        snap.requires_grad_(False)                                        # it never learns either
    past = int(args.past_frac * N)                                        # games 0 .. past-1 are against the past copy
    snap_colour = (torch.arange(max(past, 1), device=device) % 2).to(torch.int32)   # it plays black in even games, white in odd
    pool = []                                                             # saved past copies (flat weight vectors, on this device)
    have = -1                                                             # the weight version this actor has
    env = OthelloEnv(N, device, board_size=S)                             # the games
    env.reset()                                                           # all at the start position
    amp = torch.autocast("cuda", dtype=torch.float16) if (args.amp and device.type == "cuda") else torch.autocast("cpu", enabled=False)   # 16-bit maths or nothing
    while not stop.is_set():                                              # until the learner says stop
        v = version.value                                                 # the newest published version
        if v != have:                                                     # newer weights exist
            w = shared_weights.to(device)                                 # CPU -> this GPU
            copy_vector_into(w, net)                                      # load them
            if snap is not None and (have < 0 or v // args.snapshot_every != have // args.snapshot_every):   # time for a new past copy
                pool = (pool + [w.clone()])[-args.snapshots:]             # keep it, dropping the oldest
            have = v                                                      # remember the version
        if snap is not None and pool:                                     # pick this rollout's past opponent
            copy_vector_into(pool[torch.randint(len(pool), (1,)).item()], snap)   # one at random
        obs = torch.empty(T + 1, N, 3, S, S, dtype=torch.uint8, device=device)   # positions (0/1 planes fit in bytes)
        mask = torch.empty(T, N, S * S + 1, dtype=torch.bool, device=device)     # legal moves
        acts = torch.empty(T, N, dtype=torch.int64, device=device)        # moves played
        logp = torch.empty(T, N, device=device)                           # how likely the actor thought each move was
        val = torch.empty(T + 1, N, device=device)                        # the actor's value of every position (for the targets)
        rew = torch.empty(T, N, device=device)                            # results where a game ended
        done = torch.empty(T, N, dtype=torch.bool, device=device)         # where a game ended
        own = torch.ones(T, N, dtype=torch.bool, device=device)           # False where the past copy moved
        with torch.no_grad():                                             # playing needs no gradients
            for t in range(T):                                            # one batched step at a time
                obs[t] = env.obs.to(torch.uint8)                          # remember the position
                mask[t] = env.mask.bool()                                 # and the legal moves
                with amp:                                                 # optionally in 16-bit floats
                    logits, v = net(env.obs)                              # ONE forward pass for all games: move scores and values
                val[t] = v.float()                                        # keep the values: the learner builds its targets from them
                logits = logits.float()                                   # full precision for sampling
                if snap is not None:                                      # some games are against the past copy
                    with amp:                                             # optionally in 16-bit floats
                        snap_logits, _ = snap(env.obs[:past])             # its view of those games
                    turn = env.side[:past] == snap_colour                 # where it is the past copy's move
                    logits = torch.cat([torch.where(turn[:, None], snap_logits.float(), logits[:past]), logits[past:]])   # its moves there
                    own[t, :past] = ~turn                                 # those moves are not trained on
                a, lp = sample_actions(logits, env.mask)                  # one legal move per game
                acts[t] = a                                               # remember it
                logp[t] = lp.gather(1, a.unsqueeze(1)).squeeze(1)         # and its probability
                env.step(a)                                               # play every move (CUDA kernel)
                rew[t] = env.reward                                       # results of games that just ended
                done[t] = env.done                                        # which games ended
            obs[T] = env.obs.to(torch.uint8)                              # the position after the last step
            with amp:                                                     # optionally in 16-bit floats
                val[T] = net(env.obs)[1].float()                          # and its value
        item = {"obs": obs.cpu(), "mask": mask.cpu(), "acts": acts.cpu(), "logp": logp.cpu(),   # everything goes through the CPU
                "rew": rew.cpu(), "done": done.cpu(), "own": own.cpu(), "val": val.cpu(),   # (values included)
                "version": have}                                          # with the weight version that played it
        while not stop.is_set():                                          # hand it over (waits while the queue is full)
            try:                                                          # try for a second at a time,
                rollouts.put(item, timeout=1.0)                           # so a stop request is noticed
                break                                                     # handed over
            except queue.Full:                                            # the learner is busy
                continue                                                  # try again


class Buffer:
    """The learner's copy of recent rollouts, on its GPU, with their training targets.

    Two limits keep the data fresh and well used (both off when set to 0):
      --max-lag L   : a rollout played with weights more than L versions behind the learner is dropped
      --max-reuse R : a rollout is removed once the learner has used R times as many positions as it holds;
                      it is read in a shuffled order, so every position is used R times (like R epochs)
    At most --replay rollouts are kept; when a new one arrives and the buffer is full, the oldest goes.
    """

    def __init__(self, size, max_lag, max_reuse):
        self.items = []                                                   # the rollouts, oldest first
        self.size = size                                                  # most rollouts kept
        self.max_lag = max_lag                                            # staleness limit in versions (0 = none)
        self.max_reuse = max_reuse                                        # uses per position before removal (0 = no limit)
        self.dropped_stale = 0                                            # rollouts dropped for being too old
        self.used_up = 0                                                  # rollouts removed after being fully used
        self.positions_used = 0                                           # positions trained on (for the reuse figure)

    def too_old(self, version, now):
        """Was this rollout played with weights more than --max-lag versions ago?"""
        return self.max_lag > 0 and now - version > self.max_lag          # only when the limit is on

    def prune(self, now):
        """Drop every stored rollout that has become too old."""
        keep = [it for it in self.items if not self.too_old(it["version"], now)]   # the fresh ones
        self.dropped_stale += len(self.items) - len(keep)                 # count the rest
        self.items = keep                                                 # keep only the fresh ones

    def add(self, item, device, now):
        """Move a rollout to the learner's GPU (or drop it straight away if it is already too old)."""
        if self.too_old(item["version"], now):                            # it waited too long in the queue
            self.dropped_stale += 1                                       # count it
            return None                                                   # and do not keep it
        g = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in item.items()}   # every tensor onto the learner GPU
        g["obs"] = g["obs"].float()                                       # 0/1 bytes back to floats for the network
        T, N = g["acts"].shape                                            # its size
        g["order"] = torch.randperm(T * N, device=device)                 # a shuffled reading order
        g["cursor"] = 0                                                   # how far along that order the learner is
        g["budget"] = self.max_reuse * T * N if self.max_reuse > 0 else float("inf")   # positions it may still give
        if len(self.items) >= self.size:                                  # the buffer is full
            self.items.pop(0)                                             # the oldest rollout goes
        self.items.append(g)                                              # keep the new one
        return g                                                          # the stored copy

    @torch.no_grad()                                                      # targets need no gradients
    def targets(self, g, args):
        """TD(lambda) value targets for one rollout, from the values the actor recorded while playing.
        (Recomputing them with the learner's network meant one forward pass over every position of
        every rollout, which was slower than all the training steps together.)"""
        tgt = lambda_targets(g["val"][:-1], g["rew"], g["done"], g["val"][-1], n=args.n_step, lam=args.lam)   # from the actor's values
        g["tgt"] = tgt.reshape(-1)                                        # one target per position

    def minibatch(self, size):
        """The next minibatch: the next slice of a random stored rollout's shuffled order."""
        k = torch.randint(len(self.items), (1,)).item()                   # which rollout
        it = self.items[k]                                                # that rollout
        T, N = it["acts"].shape                                           # its size
        if it["cursor"] + size > T * N:                                   # this pass over it is finished
            it["order"] = torch.randperm(T * N, device=it["acts"].device) # a fresh shuffled order
            it["cursor"] = 0                                              # start again
        idx = it["order"][it["cursor"]:it["cursor"] + size]               # the next positions
        it["cursor"] += size                                              # move along
        it["budget"] -= size                                              # use up part of its budget
        self.positions_used += size                                       # count them
        if it["budget"] <= 0:                                             # fully used
            self.items.pop(k)                                             # remove it
            self.used_up += 1                                             # count it
        S2 = it["mask"].shape[-1]                                         # actions per position
        obs = it["obs"][:T].reshape(T * N, *it["obs"].shape[2:])[idx]     # their input planes
        return (obs, it["mask"].reshape(T * N, S2)[idx], it["acts"].reshape(T * N, 1)[idx],   # positions, legal moves, moves played,
                it["logp"].reshape(T * N)[idx], it["tgt"][idx], it["own"].reshape(T * N)[idx].float(), it["version"])   # and targets


def main():
    args = parse_args()                                                   # read the options
    torch.manual_seed(args.seed)                                          # same random numbers every run
    os.makedirs(args.out, exist_ok=True)                                  # the output folder
    cuda = torch.cuda.is_available()                                      # is there a GPU?
    device = torch.device("cuda", args.learner_gpu) if cuda else torch.device("cpu")   # the learner's device
    if cuda:                                                              # on a GPU
        torch.cuda.set_device(device)                                     # make it the current one
    net = make_net(args, device)                                          # THE network being trained
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)                  # the optimiser
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and cuda)      # 16-bit safety
    amp = torch.autocast("cuda", dtype=torch.float16) if (args.amp and cuda) else torch.autocast("cpu", enabled=False)   # 16-bit maths or nothing

    ctx = mp.get_context("spawn")                                         # fresh processes (needed with CUDA)
    shared = parameters_to_vector(net.parameters()).detach().cpu().share_memory_()   # the published weights, in shared CPU memory
    version = ctx.Value("i", 0)                                           # how many times they were published
    rollouts = ctx.Queue(maxsize=args.queue)                              # finished rollouts from the actors
    stop = ctx.Event()                                                    # tells the actors to finish
    gpus = [int(g) for g in args.actor_gpus.split(",")]                   # where each actor runs
    actors = [ctx.Process(target=actor_main, args=(r, g, args, shared, version, rollouts, stop), daemon=True)   # one process each
              for r, g in enumerate(gpus)]                                # (an actor per listed GPU)
    for a in actors:                                                      # start them
        a.start()                                                         # they begin playing at once
    print(f"learner on {device} | actors on GPUs {gpus} | {args.games} games x {args.rollout} steps per rollout | "
          f"network {count_parameters(net):,} weights | minibatch {args.minibatch}, replay {args.replay} rollouts", flush=True)   # the setup

    buf = Buffer(args.replay, args.max_lag, args.max_reuse)               # the learner's recent rollouts, with the two limits
    log_file = open(os.path.join(args.out, "log.csv"), "w", newline="")  # one row per log interval
    log = csv.writer(log_file)                                            # comma-separated values
    log.writerow(["update", "seconds", "games", "steps", "games_per_s", "steps_per_s",   # same columns as train.py
                  "policy_loss", "value_loss", "entropy", "score_vs_random"])            # so the plot scripts work
    log_file.flush()                                                      # the header goes onto disk straight away
    state = {"update": 0, "games": 0, "steps": 0, "seconds": 0.0, "optimizer_steps": 0}   # counters (checkpoint format of train.py)
    start = time.perf_counter()                                           # when learning starts
    next_eval = args.eval_every                                           # when to check strength next
    last_log, last_steps, last_moves, last_games = start, 0, 0, 0         # for per-interval speeds
    eval_time = 0.0                                                       # time spent on strength checks (not training)
    lag_sum, lag_n = 0, 0                                                 # how old the trained-on data was, in versions
    pl = vl = ent = torch.zeros(())                                       # last losses
    while True:                                                           # until the time is up
        now = time.perf_counter()                                         # the clock
        trained = now - start - eval_time                                 # seconds of training so far
        if trained > args.time_limit * 60:                                # time is up
            break                                                         # stop learning
        # ---- take in new rollouts: at most --take at a time, every --take-every steps ----
        # (taking in everything that is waiting would never finish when the actors are fast:
        #  the queue refills while the learner unpacks it, and learning would never start)
        taken = 0                                                         # rollouts taken in this time
        buf.prune(version.value)                                          # drop rollouts that have become too old
        while (not buf.items or len(buf.items) < args.replay or state["optimizer_steps"] % args.take_every == 0) and taken < args.take:   # time to look
            try:                                                          # without waiting...
                item = rollouts.get(timeout=60.0) if not buf.items else rollouts.get_nowait()   # ...unless there is nothing to learn from
            except queue.Empty:                                           # nothing waiting right now
                break                                                     # carry on learning
            taken += 1                                                    # one more taken in
            T, N = item["acts"].shape                                     # its size
            state["steps"] += T * N                                       # moves received (kept or not)
            state["games"] += int(item["done"].sum())                     # games finished
            g = buf.add(item, device, version.value)                      # onto the learner's GPU (unless already too old)
            if g is not None:                                             # it was kept
                buf.targets(g, args)                                      # its targets, from the actor's values (no extra forward pass)
        if not buf.items:                                                 # nothing fresh to learn from yet
            continue                                                      # wait for the actors (the next look blocks)
        if args.lr_decay:                                                 # lower the learning rate over the run
            for group in opt.param_groups:                                # (one group)
                group["lr"] = args.lr * max(0.1, 1.0 - trained / (args.time_limit * 60))   # linearly to 10%
        # ---- one optimizer step on a random minibatch from the buffer ----
        obs, mask, acts, old_logp, tgt, own, played_with = buf.minibatch(args.minibatch)   # the data
        with amp:                                                         # optionally in 16-bit floats
            logits, v = net(obs)                                          # forward pass
        adv = tgt - v.float().detach()                                    # advantage: target minus the learner's own current value
        log_probs = masked_log_probs(logits.float(), mask)                # policy over legal moves
        ratio = torch.exp(log_probs.gather(1, acts).squeeze(1) - old_logp)   # now vs when it was played
        ppo = -torch.min(ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv)   # PPO, capped
        pl = (ppo * own).sum() / own.sum().clamp_min(1.0)                 # only the learning network's own moves
        vl = F.mse_loss(v.float(), tgt)                                   # pull the critic towards its targets
        ent = policy_entropy(log_probs, mask).mean()                      # how undecided the policy is
        loss = pl + args.value_coef * vl - args.entropy * ent             # the same loss as train.py
        opt.zero_grad(set_to_none=True)                                   # forget old gradients
        scaler.scale(loss).backward()                                     # new ones
        scaler.unscale_(opt)                                              # undo 16-bit scaling before measuring them
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)  # limit their size
        scaler.step(opt)                                                  # change the weights
        scaler.update()                                                   # adjust the scaler
        pl, vl, ent = pl.detach(), vl.detach(), ent.detach()             # keep only the numbers for the log
        state["optimizer_steps"] += 1                                     # one more step
        state["update"] = state["optimizer_steps"]                        # (checkpoints count updates as optimizer steps here)
        lag_sum += version.value - played_with                            # how many versions old this data was
        lag_n += 1                                                        # count it
        if state["optimizer_steps"] % args.publish_every == 0:            # time to send the actors new weights
            shared.copy_(parameters_to_vector(net.parameters()).detach().cpu())   # GPU -> shared CPU memory
            version.value += 1                                            # tell the actors
        # ---- a log line every 10 seconds ----
        now = time.perf_counter()                                         # the clock
        if now - last_log > 10:                                           # time for a line
            dt = now - last_log                                           # seconds since the last one
            steps_s = (state["optimizer_steps"] - last_steps) / dt        # optimizer steps per second
            moves_s = (state["steps"] - last_moves) / dt                  # self-play moves per second (all actors)
            games_s = (state["games"] - last_games) / dt                  # finished games per second
            trained = now - start - eval_time                             # training seconds so far
            state["seconds"] = trained                                    # keep it in the counters
            reuse = buf.positions_used / max(state["steps"], 1)           # how many times each received position was used, on average
            print(f"{trained:7.0f} s | {steps_s:6.1f} steps/s | {moves_s:8.0f} moves/s | lag {lag_sum / max(lag_n, 1):5.1f} versions | "
                  f"reuse {reuse:4.2f} | dropped stale {buf.dropped_stale} | used up {buf.used_up} | "
                  f"policy {float(pl):+.4f} | value {float(vl):.4f} | entropy {float(ent):.3f}", flush=True)   # the line
            log.writerow([state["update"], f"{trained:.2f}", state["games"], state["steps"], f"{games_s:.1f}", f"{moves_s:.1f}",
                          f"{float(pl):.5f}", f"{float(vl):.5f}", f"{float(ent):.4f}", ""])   # and the log row
            log_file.flush()                                              # onto disk
            last_log, last_steps, last_moves, last_games = now, state["optimizer_steps"], state["steps"], state["games"]   # reset
            lag_sum, lag_n = 0, 0                                         # reset
        if trained >= next_eval:                                          # time for a strength check and a checkpoint
            t0 = time.perf_counter()                                      # time it (it is not training time)
            state["seconds"] = trained                                    # training seconds so far
            r = play_match(NetAgent(net, greedy=True), RandomAgent(), args.eval_games, device, board_size=args.board_size)   # vs random
            net.train()                                                   # back to training mode
            print(f"  {trained:7.1f} s: vs random {r['wins']} wins, {r['draws']} draws, {r['losses']} losses (score {r['score']:.3f})", flush=True)
            save_checkpoint(os.path.join(args.out, f"checkpoint_{state['optimizer_steps']:07d}.pt"), net, opt, dict(state), args)   # keep it
            eval_time += time.perf_counter() - t0                         # exclude it from training time
            next_eval += args.eval_every                                  # the next one
    stop.set()                                                            # tell the actors to finish
    for a in actors:                                                      # wait for them
        a.join(timeout=10)                                                # (they check every second)
    state["seconds"] = time.perf_counter() - start - eval_time            # final training time
    save_checkpoint(os.path.join(args.out, "latest.pt"), net, opt, dict(state), args)   # always leave a final checkpoint
    log_file.close()                                                      # finish the log
    print(f"done: {state['optimizer_steps']} optimizer steps, {state['games']} games, {state['steps']} moves, {state['seconds']:.0f} s of training")
    print(f"average speed: {state['steps'] / max(state['seconds'], 1e-9):.0f} moves/s")   # self-play volume
    print(f"optimizer steps: {state['optimizer_steps']} in {state['seconds']:.0f} s of training = "
          f"{state['optimizer_steps'] / max(state['seconds'], 1e-9):.1f} steps/s")   # update volume


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # start
