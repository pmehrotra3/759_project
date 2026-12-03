# ---------------------------------------------------------------------------
# train.py
#
# The AlphaZero baseline: self-play WITH tree search, learning from the search.
#
#   Run from the project root, for example:
#       python alphazero/train.py --games 512 --sims 32 --time-limit 30
#
# One "move step" does this for all games at once:
#   1. SEARCH : run --sims simulations of the search (az.py) from every game's
#               current position. The visit counts at the root are the search's
#               opinion of each move ("pi").
#   2. PLAY   : pick a move from pi (sampled early in the game to get variety,
#               then the most-visited move) and play it.
#   3. LEARN  : when a game ends, every position of it is labelled with the
#               final result z (+1 / 0 / -1, seen by the player to move there)
#               and goes into a replay buffer. Then the network takes
#               --train-steps gradient steps on random batches from the buffer:
#               policy towards pi (cross-entropy) and value towards z (squared error).
#
# It uses the SAME network as WarpZero (interface/net.py) and writes the SAME
# log and checkpoint format (log.csv, checkpoint_*.pt with update / seconds /
# steps / flops), so eval/rate_checkpoints.py and eval/report.py work on both.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import csv        # writing the log file
import os         # file paths
import sys        # to find the other folders
import time       # timing

import torch                      # tensors and automatic gradients
import torch.nn.functional as F   # loss functions

HERE = os.path.dirname(os.path.abspath(__file__))                     # the alphazero/ folder
sys.path.insert(0, HERE)                                              # so "from az import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "interface"))             # so "from net import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "eval"))                  # so "from match import ..." works

from az import BatchedSearch                         # the batched search (trees on the CPU, network on the GPU)
from az_gpu import GpuBatchedSearch                  # the same search with the trees on the GPU too (--gpu-search)
from env import OthelloEnv                           # the game environment
from net import OthelloNet, count_parameters         # the shared network
from match import NetAgent, RandomAgent, play_match  # for measuring strength against a random player
from flops import forward_flops                      # FLOPs of one forward pass, for compute counting
from profiler import Profiler                        # per-phase timing, with --profile


def parse_args():
    """Read the command-line options."""
    p = argparse.ArgumentParser(description="AlphaZero baseline: self-play with tree search")   # the option reader

    # batch of games
    p.add_argument("--games", type=int, default=512, help="games played (and searched) side by side")
    # search size
    p.add_argument("--sims", type=int, default=32, help="search simulations per move")
    # variety early in the game
    p.add_argument("--temp-moves", type=int, default=12,
                   help="moves per game that are sampled from pi (then: best move)")
    # memory of past games
    p.add_argument("--buffer", type=int, default=200000, help="replay buffer size in positions")
    # warm-up
    p.add_argument("--min-buffer", type=int, default=20000,
                   help="positions needed before learning starts")
    # batch size
    p.add_argument("--batch", type=int, default=1024, help="positions per gradient step")
    # learning per move
    p.add_argument("--train-steps", type=int, default=1, help="gradient steps per move step")
    # optimiser step size
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    # same trick as WarpZero
    p.add_argument("--lr-decay", action="store_true",
                   help="lower the learning rate linearly to 10%% by the end of the run (as WarpZero v2 does)")
    # as in AlphaZero
    p.add_argument("--weight-decay", type=float, default=1e-4, help="L2 penalty on the weights")
    # same default as WarpZero
    p.add_argument("--channels", type=int, default=64, help="width of the network")
    # same default as WarpZero
    p.add_argument("--blocks", type=int, default=4, help="number of residual blocks")
    # longer games on bigger boards
    p.add_argument("--board-size", type=int, default=8,
                   help="squares along one side of the board (6, 8, 10 or 12)")
    # length of the run
    p.add_argument("--max-moves", type=int, default=0,
                   help="stop after this many self-play move steps (0 = no limit)")
    # for 45-minute jobs
    p.add_argument("--time-limit", type=float, default=30,
                   help="stop cleanly after this many minutes (0 = no limit)")
    # by time, so it suits slow and fast runs
    p.add_argument("--eval-every", type=float, default=60,
                   help="seconds of training between strength checks and checkpoints")
    # size of each check
    p.add_argument("--eval-games", type=int, default=1024, help="games per strength check")
    # where the network runs
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="cuda or cpu")
    # repeatable runs
    p.add_argument("--seed", type=int, default=759, help="random seed")
    # Jeffrey's GPU search
    p.add_argument("--gpu-search", action="store_true",
                   help="keep the search trees and the games on the GPU (az_gpu.cu; 8x8 only)")
    # where results go
    p.add_argument("--out", default="runs/alphazero", help="folder for the log and the checkpoints")
    # continue in a new job
    p.add_argument("--resume", default="", help="checkpoint file to continue from")
    # where the time goes (interface/profiler.py)
    p.add_argument("--profile", action="store_true",
                   help="time every phase of every move step on the CPU and GPU, into profile.csv")
    # a full kernel-level trace of a few move steps
    p.add_argument("--profile-trace", type=int, default=0,
                   help="also record a PyTorch trace of this many move steps into trace.json (implies --profile)")

    return p.parse_args()                                             # the options as an object


class ReplayBuffer:
    """The most recent positions of finished games, with their training targets."""

    def __init__(self, size, board=8):
        self.size = size                                              # how many positions it holds at most
        A = board * board + 1                                         # actions per position: every square, plus pass
        self.obs = torch.zeros(size, 3, board, board)                 # the positions
        self.mask = torch.zeros(size, A, dtype=torch.bool)            # their legal actions
        self.pi = torch.zeros(size, A)                                # the search's visit distribution
        self.z = torch.zeros(size)                                    # the final result, seen by the player to move
        self.next = 0                                                 # where the next position goes
        self.count = 0                                                # how many positions are stored

    def add(self, obs, mask, pi, z):
        """Store a batch of positions (oldest ones are overwritten once the buffer is full)."""
        k = obs.shape[0]                                              # how many to store
        idx = (torch.arange(k) + self.next) % self.size               # where they go, wrapping round
        self.obs[idx], self.mask[idx], self.pi[idx], self.z[idx] = obs, mask, pi, z   # store them
        self.next = (self.next + k) % self.size                       # move the write position on
        self.count = min(self.count + k, self.size)                   # the buffer only grows until it is full

    def sample(self, k, device):
        """A random batch of k stored positions, on the given device."""
        idx = torch.randint(0, self.count, (k,))                      # random positions
        return (self.obs[idx].to(device), self.mask[idx].to(device),  # positions and legal actions
                self.pi[idx].to(device), self.z[idx].to(device))      # targets


def save_checkpoint(path, net, optimizer, state, args):
    """Write everything needed to continue the run later (same format as tdzero/train.py)."""
    torch.save({"model": net.state_dict(),            # the network weights
                "optimizer": optimizer.state_dict(),  # the optimiser's internal state
                "state": dict(state),                 # counters: updates, games, moves, seconds, flops
                "channels": net.channels,             # network width, so it can be rebuilt
                "blocks": net.blocks,                 # network depth, so it can be rebuilt
                "board_size": net.board_size,         # board size, so it can be rebuilt
                "agent": "alphazero",                 # which method trained it
                "args": vars(args)}, path)            # the options the run was started with


def main():
    args = parse_args()                                              # read the options
    torch.manual_seed(args.seed)                                     # same random numbers every run
    device = torch.device(args.device)                               # where the network runs
    os.makedirs(args.out, exist_ok=True)                             # make sure the output folder exists

    net = OthelloNet(args.channels, args.blocks, args.board_size).to(device)   # the shared network for this board
    # the rule that changes the weights
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    state = {"update": 0, "games": 0, "steps": 0, "seconds": 0.0, "flops": 0.0}   # counters that survive a restart
    if args.resume:                                                  # continue an earlier run
        ckpt = torch.load(args.resume, map_location=device)          # read the checkpoint
        net.load_state_dict(ckpt["model"])                           # restore the weights
        optimizer.load_state_dict(ckpt["optimizer"])                 # restore the optimiser
        state = ckpt["state"]                                        # restore the counters
        print(f"resumed from {args.resume} at update {state['update']}")   # say where we are

    G = args.games                                                   # short name
    if args.gpu_search and args.board_size != 8:                     # the GPU search is the 8 x 8 bitboard one
        raise SystemExit("--gpu-search supports --board-size 8 only")   # stop with a message
    if args.gpu_search:                                              # the trees are on the GPU
        games_on = device                                            # so the games live there too
    else:                                                            # the trees are on the CPU
        games_on = torch.device("cpu")                               # so the games live next to them
    env = OthelloEnv(G, games_on, board_size=args.board_size)        # the game environment
    env.reset()                                                      # every game at the start position

    if args.gpu_search:                                              # trees on the GPU
        Search = GpuBatchedSearch                                    # Jeffrey's GPU search
        where = "az_gpu.cu (trees next to the network)"              # how to describe it
    else:                                                            # trees on the CPU
        Search = BatchedSearch                                       # the OpenMP search
        where = "az_lib.cpp (trees on the CPU)"                      # how to describe it
    search = Search(net, G, args.sims, device, board_size=args.board_size)   # one search tree per game
    buffer = ReplayBuffer(args.buffer, args.board_size)              # finished positions with their targets
    f_pos = forward_flops(args.channels, args.blocks, args.board_size)   # FLOPs of one forward pass on one position
    ply = torch.zeros(G, dtype=torch.long)                           # moves played so far in each game
    history = [[] for _ in range(G)]                                 # per game: (obs, mask, pi, side) per position
    # the setup
    print(f"{G} games x {args.sims} simulations per move on {device} | "
          f"network {count_parameters(net):,} weights | search: {where}")

    log_path = os.path.join(args.out, "log.csv")                     # one line per move step goes here
    new_log = not (args.resume and os.path.exists(log_path))         # start a fresh log unless we are continuing
    if new_log:                                                      # a fresh log
        mode = "w"                                                   # is written from the start
    else:                                                            # a continued one
        mode = "a"                                                   # is appended to
    log_file = open(log_path, mode, newline="")                      # open the log
    log = csv.writer(log_file)                                       # writes rows of comma-separated values
    if new_log:                                                      # a fresh log needs its header line
        log.writerow(["update", "seconds", "games", "steps", "games_per_s", "steps_per_s",   # WarpZero's columns
                      "policy_loss", "value_loss", "entropy", "score_vs_random"])            # learning and strength

    # per-phase timing (does nothing unless --profile or --profile-trace is given)
    prof = Profiler(args.out, device, enabled=args.profile, trace_steps=args.profile_trace)
    run_start = time.perf_counter()                                  # when this job started
    next_eval = state["seconds"] + args.eval_every                   # training time at which to check strength next
    move_step = 0                                                    # move steps in this job
    policy_loss = value_loss = torch.zeros(())                       # last losses (0 until learning starts)

    while True:                                                      # one pass = one move in every game
        t0 = time.perf_counter()                                     # start timing this move step
        prof.start_step()                                            # and the profiler's step

        # ---- 1. SEARCH from every game's current position ----
        with prof.phase("search"):                                   # timed as SEARCH
            evals_before = search.evaluations                            # to count this step's network work
            net_before = getattr(search, "net_seconds", 0.0)             # to split the search time (--profile)
            t_search = time.perf_counter()                               # when the search started
            visits = search.run(env.obs, add_noise=True)                 # visit counts [G, 65], with root noise
            pi = visits / visits.sum(dim=1, keepdim=True)                # the search's opinion, as probabilities
            if hasattr(search, "net_seconds"):                           # the CPU-tree search times its network calls
                net_s = search.net_seconds - net_before                  # this step's network time
                prof.add("search.net", net_s)                            # part of SEARCH: batched network evaluations
                prof.add("search.tree", time.perf_counter() - t_search - net_s)   # part of SEARCH: everything else

        # ---- 2. PLAY: sampled early in the game, most-visited move later ----
        with prof.phase("record"):                                   # timed as RECORD: pick moves, copy positions
            sampled = torch.multinomial(pi, 1).squeeze(1)                # a move drawn in proportion to the visits
            greedy = pi.argmax(dim=1)                                    # the most-visited move
            actions = torch.where((ply < args.temp_moves).to(pi.device), sampled, greedy)   # which one each game uses

            # remember the position as CPU copies: one copy per move from the GPU (or the same copy .clone() made on the CPU)
            obs_now = env.obs.to("cpu", copy=True)                       # the positions
            mask_now = env.mask.bool().to("cpu", copy=True)              # their legal actions
            side_now = env.side.to("cpu", copy=True)                     # who was to move
            pi = pi.cpu()                                                # the search targets, next to the positions
            for i in range(G):                                           # every game
                history[i].append((obs_now[i], mask_now[i], pi[i], int(side_now[i])))   # remember its position and target
        with prof.phase("step"):                                     # timed as STEP: the game kernel
            env.step(actions)                                            # play the moves
            ply += 1                                                     # one more move in every game

        # ---- label finished games and put them in the buffer ----
        with prof.phase("label"):                                    # timed as LABEL: finished games -> buffer
            finished = 0                                                 # games that ended on this step
            done_now, reward_now = env.done.cpu(), env.reward.cpu()      # which games ended and how (one read per move)
            for i in torch.nonzero(done_now).flatten().tolist():         # every game that just ended
                last_mover = int(side_now[i])                            # who made the final move
                result = float(reward_now[i])                            # final result, seen by that player
                obs_g = torch.stack([h[0] for h in history[i]])          # every position of the game
                mask_g = torch.stack([h[1] for h in history[i]])         # their legal actions
                pi_g = torch.stack([h[2] for h in history[i]])           # their search targets
                z_list = []                                              # the result seen by each position's mover
                for h in history[i]:                                     # every position of the game
                    if h[3] == last_mover:                               # the final mover was to move here
                        z_list.append(result)                            # so the result is theirs as it is
                    else:                                                # the other player was to move
                        z_list.append(-result)                           # so flip the sign
                z_g = torch.tensor(z_list)                               # as one tensor
                buffer.add(obs_g, mask_g, pi_g, z_g)                     # into the replay buffer
                history[i] = []                                          # the slot has restarted with a new game
                ply[i] = 0                                               # the new game is at move 0
                finished += 1                                            # count it
        flops = (search.evaluations - evals_before) * f_pos          # network FLOPs spent searching on this step

        if args.lr_decay and args.time_limit:                        # lower the learning rate as the run goes on
            done_frac = (time.perf_counter() - run_start) / 60 / args.time_limit   # share of the run done
            for group in optimizer.param_groups:                     # (one group)
                group["lr"] = args.lr * max(0.1, 1.0 - done_frac)    # linearly down to 10%

        # ---- 3. LEARN from random positions of finished games ----
        with prof.phase("learn", when=buffer.count >= args.min_buffer):   # timed as LEARN, once it starts
            if buffer.count >= args.min_buffer:                          # enough data to start
                net.train()                                              # training mode
                for _ in range(args.train_steps):                        # gradient steps per move step
                    obs_b, mask_b, pi_b, z_b = buffer.sample(args.batch, device)   # a random batch
                    logits, value = net(obs_b)                           # forward pass
                    log_p = F.log_softmax(logits.masked_fill(~mask_b, float("-inf")), dim=1)   # legal-only log-probs
                    policy_loss = -(pi_b * log_p.masked_fill(~mask_b, 0.0)).sum(dim=1).mean()   # cross-entropy towards pi
                    value_loss = F.mse_loss(value, z_b)                  # squared error towards the real result
                    optimizer.zero_grad(set_to_none=True)                # forget the old gradients
                    (policy_loss + value_loss).backward()                # new gradients
                    optimizer.step()                                     # change the weights
                    policy_loss, value_loss = policy_loss.detach(), value_loss.detach()   # keep only the numbers
                    state["update"] += 1                                 # one more weight update
                    flops += 3 * args.batch * f_pos                      # forward + backward (counted as 2 forwards)

        # ---- bookkeeping ----
        if device.type == "cuda":                                    # make the timing honest
            with prof.phase("wait", gpu=False):                      # timed as WAIT: Python idle until the GPU is done
                torch.cuda.synchronize()                             # wait for the GPU
        dt = time.perf_counter() - t0                                # time this move step took
        move_step += 1                                               # one more move step in this job
        state["games"] += finished                                   # total games finished
        state["steps"] += G                                          # total self-play moves
        state["seconds"] += dt                                       # total training time (strength checks excluded)
        state["flops"] += flops                                      # total compute

        score = ""                                                   # empty unless we check the strength now
        used_min = (time.perf_counter() - run_start) / 60            # minutes this job has been running
        # time to stop? (out of moves, or out of minutes)
        stop = ((args.max_moves and move_step >= args.max_moves)
                or (args.time_limit and used_min > args.time_limit))
        if state["seconds"] >= next_eval or stop:                    # time for a strength check and a checkpoint
            with prof.phase("eval"):                                     # timed as EVAL (not training time)
                # network alone (no search) vs random
                r = play_match(NetAgent(net, greedy=True), RandomAgent(), args.eval_games, device,
                               board_size=args.board_size)
                score = r["score"]                                       # wins + half the draws, as a fraction
                print(f"  {state['seconds']:7.1f} s: vs random {r['wins']} wins, {r['draws']} draws, "
                      f"{r['losses']} losses (score {score:.3f}) | buffer {buffer.count}", flush=True)   # show it
                # keep this version of the network
                save_checkpoint(os.path.join(args.out, f"checkpoint_{state['update']:06d}.pt"),
                                net, optimizer, state, args)
                next_eval = state["seconds"] + args.eval_every           # when to check again

        log.writerow([state["update"], f"{state['seconds']:.2f}", state["games"], state["steps"],   # progress
                      f"{finished / dt:.1f}", f"{G / dt:.1f}",                        # games/s and moves/s
                      f"{float(policy_loss):.5f}", f"{float(value_loss):.5f}", "", score])   # losses, strength
        log_file.flush()                                             # make sure the line is on disk
        prof.end_step()                                              # this move step's times -> profile.csv
        if move_step % 20 == 0:                                      # a progress line now and then
            print(f"move step {move_step:5d} | {G / dt:7.0f} moves/s | updates {state['update']:6d} | "
                  f"policy {float(policy_loss):.4f} | value {float(value_loss):.4f}", flush=True)   # speed, learning
        if stop:                                                     # out of time or moves
            break                                                    # leave the loop

    save_checkpoint(os.path.join(args.out, "latest.pt"), net, optimizer, state, args)   # always leave a checkpoint
    log_file.close()                                                 # finish the log
    prof.close()                                                     # finish profile.csv and print where the time went
    print(f"done: {state['update']} updates, {state['games']} games, {state['steps']} moves, "
          f"{state['seconds']:.1f} s, {state['flops']:.3e} FLOPs")   # totals
    print(f"average speed: {state['steps'] / max(state['seconds'], 1e-9):.0f} moves/s")   # comparable with WarpZero


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # start training
