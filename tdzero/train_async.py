# train_async.py
#
# WarpZero with asynchronous self-play and learning, IMPALA-style.
#
#   python tdzero/train_async.py --board-size 12 --learner-gpu 0 --actor-gpus 1,2,3 --time-limit 30
#   python tdzero/train_async.py --board-size 12 --learner-gpu 0 --actor-gpus 0   (one shared GPU)
#
# In train.py play and learn take turns. Here they never wait for each other:
# actor processes (one per entry of --actor-gpus) play non-stop and push every
# finished rollout into a queue; the learner (this process) takes optimizer
# steps non-stop on minibatches from the --replay most recent rollouts and
# publishes its weights every --publish-every steps. Actors therefore play with
# weights a few steps old; the stored per-move log-probabilities let the PPO
# ratio correct for that. Value targets come from the values the actors
# recorded while playing; the advantage uses the learner's current value.
# --max-lag and --max-reuse bound how stale and how reused the data gets
# (the README recipe uses 4 versions and 2 uses).
#
# Weights travel GPU -> shared CPU memory -> GPU: direct GPU-to-GPU copies
# returned wrong data on Euler. Checkpoints share train.py's format.
import argparse
import collections
import csv
import os
import queue
import sys
import time

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "interface"))
sys.path.insert(0, os.path.join(HERE, "..", "eval"))

from train import make_net, copy_vector_into, save_checkpoint
from targets import lambda_targets
from net import sample_actions, masked_log_probs, policy_entropy, count_parameters
from match import NetAgent, RandomAgent, play_match


def parse_args():
    """Command-line options; the recipe options mean the same as in train.py."""
    p = argparse.ArgumentParser(description="WarpZero with asynchronous actors and learner")
    p.add_argument("--actor-gpus", default="0",
                   help="GPU numbers for actor processes, e.g. 1,2,3 "
                        "(repeat a number for two actors on one GPU)")
    p.add_argument("--learner-gpu", type=int, default=0, help="GPU number of the learner")
    p.add_argument("--replay", type=int, default=4, help="most recent rollouts kept for learning")
    p.add_argument("--max-lag", type=int, default=0,
                   help="drop rollouts played more than this many weight versions ago (0 = no limit)")
    p.add_argument("--max-reuse", type=float, default=0,
                   help="remove a rollout after each position was used this many times (0 = no limit)")
    p.add_argument("--minibatch", type=int, default=2048, help="positions per optimizer step")
    p.add_argument("--publish-every", type=int, default=16,
                   help="optimizer steps between sending weights to the actors")
    p.add_argument("--queue", type=int, default=4, help="finished rollouts that may wait in the queue")
    p.add_argument("--take", type=int, default=2, help="most rollouts the learner takes in at one time")
    p.add_argument("--take-every", type=int, default=4,
                   help="optimizer steps between looking for new rollouts")
    p.add_argument("--games", type=int, default=4096, help="games per actor")
    p.add_argument("--rollout", type=int, default=8, help="steps per rollout")
    p.add_argument("--n-step", type=int, default=8, help="how many steps ahead the TD target looks")
    p.add_argument("--lam", type=float, default=0.9, help="TD(lambda)")
    p.add_argument("--lr", type=float, default=3e-4, help="learning rate")
    p.add_argument("--lr-decay", action="store_true",
                   help="lower the learning rate linearly to 10%% "
                        "by the end of the run")
    p.add_argument("--entropy", type=float, default=0.01, help="weight of the entropy bonus")
    p.add_argument("--value-coef", type=float, default=0.5, help="weight of the critic's loss")
    p.add_argument("--clip", type=float, default=0.2, help="PPO cap on the probability ratio")
    p.add_argument("--grad-clip", type=float, default=1.0, help="largest allowed gradient size")
    p.add_argument("--past-frac", type=float, default=0.2,
                   help="share of each actor's games played against a frozen past copy")
    p.add_argument("--snapshot-every", type=int, default=50,
                   help="published weight versions between saving a past copy")
    p.add_argument("--snapshots", type=int, default=8, help="past copies each actor keeps")
    p.add_argument("--channels", type=int, default=64, help="width of the network")
    p.add_argument("--blocks", type=int, default=4, help="number of residual blocks")
    p.add_argument("--board-size", type=int, default=8, help="squares along one side of the board")
    p.add_argument("--amp", action="store_true", help="16-bit floats in the network")
    p.add_argument("--time-limit", type=float, default=30, help="minutes of training")
    p.add_argument("--eval-every", type=float, default=60,
                   help="seconds between strength checks and checkpoints")
    p.add_argument("--eval-games", type=int, default=1024, help="games per strength check")
    p.add_argument("--seed", type=int, default=759, help="random seed")
    p.add_argument("--out", default="runs/tdzero_async", help="folder for the log and the checkpoints")
    args = p.parse_args()

    # Options train.make_net reads but this trainer does not expose: the plain
    # network, since those extras did not help.
    args.global_pool, args.value_bins, args.aux = False, 0, 0.0
    return args


def actor_main(rank, gpu, args, shared_weights, version, rollouts, stop):
    """One actor process: play self-play until told to stop, queueing every finished rollout."""
    # Imported here so each spawned process loads the environment library itself.
    from env import OthelloEnv
    torch.manual_seed(args.seed + 1000 * (rank + 1))
    if torch.cuda.is_available():
        device = torch.device("cuda", gpu)
    else:
        device = torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    S, N, T = args.board_size, args.games, args.rollout

    net = make_net(args, device)
    net.requires_grad_(False)
    # Games 0 .. past-1 are against a frozen past copy (black in even games, white in odd).
    if args.past_frac > 0:
        snap = make_net(args, device)
    else:
        snap = None
    if snap is not None:
        snap.requires_grad_(False)
    past = int(args.past_frac * N)
    snap_colour = (torch.arange(max(past, 1), device=device) % 2).to(torch.int32)
    pool = []
    have = -1
    env = OthelloEnv(N, device, board_size=S)
    env.reset()
    if args.amp and device.type == "cuda":
        amp = torch.autocast("cuda", dtype=torch.float16)
    else:
        amp = torch.autocast("cpu", enabled=False)

    while not stop.is_set():
        # Pick up newer weights between rollouts. A past copy is saved from the first
        # weights and whenever the version crosses a --snapshot-every boundary.
        v = version.value
        if v != have:
            w = shared_weights.to(device)
            copy_vector_into(w, net)
            if snap is not None and (have < 0
                                     or v // args.snapshot_every != have // args.snapshot_every):
                pool = (pool + [w.clone()])[-args.snapshots:]
            have = v
        if snap is not None and pool:
            copy_vector_into(pool[torch.randint(len(pool), (1,)).item()], snap)

        # Fresh buffers for each rollout. The 0/1 observation planes travel as bytes.
        obs = torch.empty(T + 1, N, 3, S, S, dtype=torch.uint8, device=device)
        mask = torch.empty(T, N, S * S + 1, dtype=torch.bool, device=device)
        acts = torch.empty(T, N, dtype=torch.int64, device=device)
        logp = torch.empty(T, N, device=device)
        val = torch.empty(T + 1, N, device=device)
        rew = torch.empty(T, N, device=device)
        done = torch.empty(T, N, dtype=torch.bool, device=device)
        own = torch.ones(T, N, dtype=torch.bool, device=device)

        with torch.no_grad():
            for t in range(T):
                obs[t] = env.obs.to(torch.uint8)
                mask[t] = env.mask.bool()
                with amp:
                    logits, v = net(env.obs)
                # The learner builds its targets from these values.
                val[t] = v.float()
                logits = logits.float()
                if snap is not None:
                    with amp:
                        snap_logits, _ = snap(env.obs[:past])
                    turn = env.side[:past] == snap_colour
                    mixed = torch.where(turn[:, None], snap_logits.float(), logits[:past])
                    logits = torch.cat([mixed, logits[past:]])
                    own[t, :past] = ~turn
                a, lp = sample_actions(logits, env.mask)
                acts[t] = a
                logp[t] = lp.gather(1, a.unsqueeze(1)).squeeze(1)
                env.step(a)
                rew[t] = env.reward
                done[t] = env.done
            obs[T] = env.obs.to(torch.uint8)
            with amp:
                val[T] = net(env.obs)[1].float()

        # Everything goes through the CPU, tagged with the weight version that played it.
        item = {"obs": obs.cpu(), "mask": mask.cpu(), "acts": acts.cpu(), "logp": logp.cpu(),
                "rew": rew.cpu(), "done": done.cpu(), "own": own.cpu(), "val": val.cpu(),
                "version": have}
        # Short put() timeouts so a stop request is noticed while the queue is full.
        while not stop.is_set():
            try:
                rollouts.put(item, timeout=1.0)
                break
            except queue.Full:
                continue


class Buffer:
    """The learner's copy of recent rollouts, on its GPU, with their targets.

    At most --replay rollouts are kept, oldest dropped first. Two optional limits keep the data fresh:
    --max-lag drops a rollout played more than that many weight versions behind the learner, and
    --max-reuse removes a rollout once each of its positions has been used that many times (it is read
    in a shuffled order, so this behaves like that many epochs).
    """

    def __init__(self, size, max_lag, max_reuse):
        self.items = []
        self.size = size
        self.max_lag = max_lag
        self.max_reuse = max_reuse
        self.dropped_stale = 0
        self.used_up = 0
        self.positions_used = 0

    def too_old(self, version, now):
        """Played more than --max-lag versions ago (always False when the limit is off)."""
        return self.max_lag > 0 and now - version > self.max_lag

    def prune(self, now):
        """Drop every stored rollout that has become too old."""
        keep = [it for it in self.items if not self.too_old(it["version"], now)]
        self.dropped_stale += len(self.items) - len(keep)
        self.items = keep

    def add(self, item, device, now):
        """Move a rollout to the learner's GPU, or drop it if already too old. Returns the stored copy or None."""
        if self.too_old(item["version"], now):
            self.dropped_stale += 1
            return None

        g = {}
        for k, v in item.items():
            if torch.is_tensor(v):
                g[k] = v.to(device)
            else:
                g[k] = v
        g["obs"] = g["obs"].float()
        T, N = g["acts"].shape
        # A shuffled reading order with a cursor into it; budget is how many positions
        # this rollout may still supply.
        g["order"] = torch.randperm(T * N, device=device)
        g["cursor"] = 0
        if self.max_reuse > 0:
            g["budget"] = self.max_reuse * T * N
        else:
            g["budget"] = float("inf")

        if len(self.items) >= self.size:
            self.items.pop(0)
        self.items.append(g)
        return g

    @torch.no_grad()
    def targets(self, g, args):
        """TD(lambda) value targets for one rollout, from the values the actor recorded while playing.

        Recomputing them with the learner's network cost a forward pass over every position of every
        rollout, which was slower than all the training steps together."""
        tgt = lambda_targets(g["val"][:-1], g["rew"], g["done"], g["val"][-1],
                             n=args.n_step, lam=args.lam)
        g["tgt"] = tgt.reshape(-1)

    def minibatch(self, size):
        """The next slice of a random stored rollout's shuffled order."""
        k = torch.randint(len(self.items), (1,)).item()
        it = self.items[k]
        T, N = it["acts"].shape
        if it["cursor"] + size > T * N:
            it["order"] = torch.randperm(T * N, device=it["acts"].device)
            it["cursor"] = 0
        idx = it["order"][it["cursor"]:it["cursor"] + size]
        it["cursor"] += size

        it["budget"] -= size
        self.positions_used += size
        if it["budget"] <= 0:
            self.items.pop(k)
            self.used_up += 1

        # obs, legal moves, moves played, old log-probs, targets, own-move flags, weight version
        S2 = it["mask"].shape[-1]
        obs = it["obs"][:T].reshape(T * N, *it["obs"].shape[2:])[idx]
        return (obs, it["mask"].reshape(T * N, S2)[idx], it["acts"].reshape(T * N, 1)[idx],
                it["logp"].reshape(T * N)[idx], it["tgt"][idx],
                it["own"].reshape(T * N)[idx].float(), it["version"])


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    cuda = torch.cuda.is_available()
    if cuda:
        device = torch.device("cuda", args.learner_gpu)
    else:
        device = torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)

    net = make_net(args, device)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and cuda)
    if args.amp and cuda:
        amp = torch.autocast("cuda", dtype=torch.float16)
    else:
        amp = torch.autocast("cpu", enabled=False)

    # Actors are spawned processes (required with CUDA). They read the published
    # weights from shared CPU memory and watch `version` for changes.
    ctx = mp.get_context("spawn")
    shared = parameters_to_vector(net.parameters()).detach().cpu().share_memory_()
    version = ctx.Value("i", 0)
    rollouts = ctx.Queue(maxsize=args.queue)
    stop = ctx.Event()
    gpus = [int(g) for g in args.actor_gpus.split(",")]
    actors = [ctx.Process(target=actor_main, args=(r, g, args, shared, version, rollouts, stop),
                          daemon=True)
              for r, g in enumerate(gpus)]
    for a in actors:
        a.start()
    print(f"learner on {device} | actors on GPUs {gpus} | "
          f"{args.games} games x {args.rollout} steps per rollout | "
          f"network {count_parameters(net):,} weights | "
          f"minibatch {args.minibatch}, replay {args.replay} rollouts", flush=True)

    buf = Buffer(args.replay, args.max_lag, args.max_reuse)
    # Same log columns as train.py, so the plot scripts work on both.
    log_file = open(os.path.join(args.out, "log.csv"), "w", newline="")
    log = csv.writer(log_file)
    log.writerow(["update", "seconds", "games", "steps", "games_per_s", "steps_per_s",
                  "policy_loss", "value_loss", "entropy", "score_vs_random"])
    log_file.flush()

    # "update" means optimizer step here; the checkpoint format is train.py's.
    state = {"update": 0, "games": 0, "steps": 0, "seconds": 0.0, "optimizer_steps": 0}
    start = time.perf_counter()
    next_eval = args.eval_every
    last_log, last_steps, last_moves, last_games = start, 0, 0, 0
    eval_time = 0.0
    lag_sum, lag_n = 0, 0
    pl = vl = ent = torch.zeros(())

    while True:
        now = time.perf_counter()
        trained = now - start - eval_time
        if trained > args.time_limit * 60:
            break

        # Take in at most --take rollouts, and once the buffer is full only every
        # --take-every steps. Draining the queue completely never finishes when the
        # actors are fast: it refills while the learner unpacks it. Block only when
        # there is nothing at all to learn from.
        taken = 0
        buf.prune(version.value)
        while ((not buf.items or len(buf.items) < args.replay
                or state["optimizer_steps"] % args.take_every == 0) and taken < args.take):
            try:
                if not buf.items:
                    item = rollouts.get(timeout=60.0)
                else:
                    item = rollouts.get_nowait()
            except queue.Empty:
                break
            taken += 1
            T, N = item["acts"].shape
            state["steps"] += T * N
            state["games"] += int(item["done"].sum())
            g = buf.add(item, device, version.value)
            if g is not None:
                buf.targets(g, args)
        if not buf.items:
            continue

        if args.lr_decay:
            for group in opt.param_groups:
                group["lr"] = args.lr * max(0.1, 1.0 - trained / (args.time_limit * 60))

        # One optimizer step. Same loss as train.py: PPO-clipped policy loss on the
        # learner's own moves, MSE value loss, entropy bonus.
        obs, mask, acts, old_logp, tgt, own, played_with = buf.minibatch(args.minibatch)
        with amp:
            logits, v = net(obs)
        adv = tgt - v.float().detach()
        log_probs = masked_log_probs(logits.float(), mask)
        ratio = torch.exp(log_probs.gather(1, acts).squeeze(1) - old_logp)
        ppo = -torch.min(ratio * adv, torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv)
        pl = (ppo * own).sum() / own.sum().clamp_min(1.0)
        vl = F.mse_loss(v.float(), tgt)
        ent = policy_entropy(log_probs, mask).mean()
        loss = pl + args.value_coef * vl - args.entropy * ent

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        pl, vl, ent = pl.detach(), vl.detach(), ent.detach()
        state["optimizer_steps"] += 1
        state["update"] = state["optimizer_steps"]
        lag_sum += version.value - played_with
        lag_n += 1
        # Publish: GPU -> shared CPU memory, then bump the version the actors watch.
        if state["optimizer_steps"] % args.publish_every == 0:
            shared.copy_(parameters_to_vector(net.parameters()).detach().cpu())
            version.value += 1

        # A progress line and a log row every 10 seconds.
        now = time.perf_counter()
        if now - last_log > 10:
            dt = now - last_log
            steps_s = (state["optimizer_steps"] - last_steps) / dt
            moves_s = (state["steps"] - last_moves) / dt
            games_s = (state["games"] - last_games) / dt
            trained = now - start - eval_time
            state["seconds"] = trained
            reuse = buf.positions_used / max(state["steps"], 1)
            print(f"{trained:7.0f} s | {steps_s:6.1f} steps/s | {moves_s:8.0f} moves/s | "
                  f"lag {lag_sum / max(lag_n, 1):5.1f} versions | "
                  f"reuse {reuse:4.2f} | dropped stale {buf.dropped_stale} | used up {buf.used_up} | "
                  f"policy {float(pl):+.4f} | value {float(vl):.4f} | entropy {float(ent):.3f}",
                  flush=True)
            log.writerow([state["update"], f"{trained:.2f}", state["games"], state["steps"],
                          f"{games_s:.1f}", f"{moves_s:.1f}",
                          f"{float(pl):.5f}", f"{float(vl):.5f}", f"{float(ent):.4f}", ""])
            log_file.flush()
            last_log, last_steps, last_moves, last_games = (
                now, state["optimizer_steps"], state["steps"], state["games"])
            lag_sum, lag_n = 0, 0

        # Strength check and checkpoint; the time spent is excluded from training time.
        if trained >= next_eval:
            t0 = time.perf_counter()
            state["seconds"] = trained
            r = play_match(NetAgent(net, greedy=True), RandomAgent(), args.eval_games, device,
                           board_size=args.board_size)
            net.train()
            print(f"  {trained:7.1f} s: vs random {r['wins']} wins, {r['draws']} draws, "
                  f"{r['losses']} losses (score {r['score']:.3f})", flush=True)
            save_checkpoint(os.path.join(args.out, f"checkpoint_{state['optimizer_steps']:07d}.pt"),
                            net, opt, dict(state), args)
            eval_time += time.perf_counter() - t0
            next_eval += args.eval_every

    stop.set()
    for a in actors:
        a.join(timeout=10)
    state["seconds"] = time.perf_counter() - start - eval_time
    save_checkpoint(os.path.join(args.out, "latest.pt"), net, opt, dict(state), args)
    log_file.close()
    print(f"done: {state['optimizer_steps']} optimizer steps, {state['games']} games, "
          f"{state['steps']} moves, {state['seconds']:.0f} s of training")
    print(f"average speed: {state['steps'] / max(state['seconds'], 1e-9):.0f} moves/s")
    print(f"optimizer steps: {state['optimizer_steps']} in {state['seconds']:.0f} s of training = "
          f"{state['optimizer_steps'] / max(state['seconds'], 1e-9):.1f} steps/s")


if __name__ == "__main__":
    main()
