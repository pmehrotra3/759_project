# ---------------------------------------------------------------------------
# rate_checkpoints.py
#
# Gives every saved checkpoint of one or more training runs an Elo rating, and
# writes a table of Elo against training time and against compute (FLOPs).
#
#   Run from the project root:
#       python eval/rate_checkpoints.py results/tdzero_12345
#       python eval/rate_checkpoints.py results/tdzero_12345 results/alphazero_67890   (one shared pool)
#
# How: a random player and every chosen checkpoint play each other (a "round
# robin"), and elo.py finds the ratings that explain all the results. The
# random player is fixed at Elo 0, so a rating reads as "this many points
# above random".
#
# Why put several runs in ONE pool: two good agents both beat a random player
# almost every time, so their ratings against random alone bunch up near the
# top and cannot tell the two apart. Playing the checkpoints of both runs
# against each other puts them on one common scale.
#
# Every checkpoint plays with its network only (no search), so the ratings
# measure what the network itself has learned.
# Each run folder gets its own elo.csv, one row per checkpoint.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import csv        # writing the table
import glob       # finding the checkpoint files
import os         # file paths
import sys        # to find the other folders

import torch      # tensors

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the project folder
sys.path.insert(0, os.path.join(ROOT, "interface"))                     # so "from net import ..." works

from net import OthelloNet                              # the shared network
from match import NetAgent, RandomAgent, play_match     # agents and the match runner
from elo import fit_elo                                 # results -> ratings
from flops import tdzero_flops_per_move                 # compute per self-play move (WarpZero runs that did not record it)


def pick_checkpoints(run, limit):
    """The checkpoint files of one run, at most 'limit' of them, evenly spread and always including the last."""
    files = sorted(glob.glob(os.path.join(run, "checkpoint_*.pt")))   # oldest first (the names hold the update number)
    if not files:                                                    # nothing to rate
        raise SystemExit(f"no checkpoint_*.pt files in {run}")       # stop with a clear message
    if len(files) > limit:                                           # too many: take an even spread
        step = (len(files) - 1) / (limit - 1)                        # distance between the ones we keep
        files = [files[round(i * step)] for i in range(limit)]       # the chosen checkpoints
    return files                                                     # the files to rate


def main():
    p = argparse.ArgumentParser(description="Rate the checkpoints of one or more training runs in one Elo pool")   # the option reader
    p.add_argument("runs", nargs="+", help="folders of training runs (each contains checkpoint_*.pt)")   # which runs
    p.add_argument("--games", type=int, default=400, help="games per pair of players")  # more games = less luck
    p.add_argument("--random-plies", type=int, default=6, help="random opening moves per game")   # makes the games differ
    p.add_argument("--max-checkpoints", type=int, default=12, help="use at most this many checkpoints per run, evenly spread")   # keeps it quick
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")   # where to play
    args = p.parse_args()                                            # read the options
    torch.manual_seed(759)                                           # same random openings every run

    players = [("random", None, RandomAgent(), None)]                # player 0 is the random player (the Elo anchor)
    for run in args.runs:                                            # every run
        for f in pick_checkpoints(run, args.max_checkpoints):        # its chosen checkpoints
            ckpt = torch.load(f, map_location=args.device)           # read the file
            net = OthelloNet(ckpt["channels"], ckpt["blocks"], ckpt.get("board_size", 8)).to(args.device)   # rebuild the network
            net.load_state_dict(ckpt["model"])                       # with the saved weights
            net.eval()                                               # playing mode
            players.append((os.path.basename(f), run, NetAgent(net, greedy=True), ckpt))   # name, run, agent, saved counters
    sizes = {ckpt.get("board_size", 8) for _, _, _, ckpt in players[1:]}   # the board sizes of all checkpoints (old ones are 8 x 8)
    if len(sizes) != 1:                                              # players must all play the same game
        raise SystemExit(f"checkpoints come from different board sizes: {sorted(sizes)}")   # stop with a clear message
    board_size = sizes.pop()                                         # the one board size
    print(f"{len(players)} players, {len(players) * (len(players) - 1) // 2} pairings, {args.games} games each, {board_size} x {board_size} board")   # the size of the job

    results = []                                                     # (a, b, a's points, games) for every pair
    for a in range(len(players)):                                    # every pair of players...
        for b in range(a + 1, len(players)):                         # ...once
            r = play_match(players[a][2], players[b][2], args.games, args.device, random_plies=args.random_plies, board_size=board_size)   # play
            results.append((a, b, r["score"] * r["games"], r["games"]))   # remember a's total points
    ratings = fit_elo(len(players), results, anchor=0)               # ratings with random fixed at 0

    for run in args.runs:                                            # one table per run
        out_path = os.path.join(run, "elo.csv")                      # where the table goes
        with open(out_path, "w", newline="") as fh:                  # open it
            out = csv.writer(fh)                                     # writes rows of comma-separated values
            out.writerow(["checkpoint", "update", "seconds", "moves", "flops", "elo"])   # the header
            out.writerow(["random", 0, 0, 0, 0, 0.0])                # the anchor, at the origin
            for (name, owner, _, ckpt), rating in zip(players[1:], ratings[1:]):   # every checkpoint...
                if owner != run:                                     # ...that belongs to this run
                    continue                                         # (skip the other runs' checkpoints)
                st = ckpt["state"]                                   # the counters saved with the checkpoint
                flops = st.get("flops") or st["steps"] * tdzero_flops_per_move(ckpt["channels"], ckpt["blocks"], ckpt.get("board_size", 8))   # recorded compute, or the WarpZero formula
                out.writerow([name, st["update"], f"{st['seconds']:.1f}", st["steps"], f"{flops:.4e}", f"{rating:.1f}"])   # the row
                print(f"{os.path.basename(run.rstrip('/'))}/{name}: {st['seconds']:7.1f} s, {flops:.2e} FLOPs, Elo {rating:+.0f}")   # show it
        print(f"wrote {out_path}")                                   # say where the table is


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # rate the checkpoints
