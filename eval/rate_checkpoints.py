# ---------------------------------------------------------------------------
# rate_checkpoints.py
#
# Gives every saved checkpoint of a training run an Elo rating, and writes a
# table of Elo against training time and against compute (FLOPs).
#
#   Run from the project root:
#       python eval/rate_checkpoints.py results/tdzero_12345
#
# How: a random player and every checkpoint play each other (a "round robin"),
# and elo.py finds the ratings that explain all the results. The random player
# is fixed at Elo 0, so a rating reads as "this many points above random".
# The output file elo.csv has one row per checkpoint.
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
from flops import tdzero_flops_per_move                 # compute spent per self-play move


def main():
    p = argparse.ArgumentParser(description="Rate the checkpoints of a training run")   # the option reader
    p.add_argument("run", help="folder of a training run (contains checkpoint_*.pt)")   # which run
    p.add_argument("--games", type=int, default=400, help="games per pair of players")  # more games = less luck
    p.add_argument("--random-plies", type=int, default=6, help="random opening moves per game")   # makes the games differ
    p.add_argument("--max-checkpoints", type=int, default=12, help="use at most this many checkpoints, evenly spread")   # keeps it quick
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")   # where to play
    args = p.parse_args()                                            # read the options
    torch.manual_seed(759)                                           # same random openings every run

    files = sorted(glob.glob(os.path.join(args.run, "checkpoint_*.pt")))   # the checkpoints, oldest first
    if not files:                                                    # nothing to rate
        raise SystemExit(f"no checkpoint_*.pt files in {args.run}")  # stop with a clear message
    if len(files) > args.max_checkpoints:                            # too many: take an even spread, always keeping the last one
        step = (len(files) - 1) / (args.max_checkpoints - 1)         # distance between the ones we keep
        files = [files[round(i * step)] for i in range(args.max_checkpoints)]   # the chosen checkpoints

    players = [("random", RandomAgent(), None)]                      # player 0 is the random player (the Elo anchor)
    for f in files:                                                  # every checkpoint becomes a player
        ckpt = torch.load(f, map_location=args.device)               # read the file
        net = OthelloNet(ckpt["channels"], ckpt["blocks"]).to(args.device)   # rebuild the network
        net.load_state_dict(ckpt["model"])                           # with the saved weights
        net.eval()                                                   # playing mode
        players.append((os.path.basename(f), NetAgent(net, greedy=True), ckpt))   # name, agent, and the saved counters

    results = []                                                     # (a, b, a's points, games) for every pair
    for a in range(len(players)):                                    # every pair of players...
        for b in range(a + 1, len(players)):                         # ...once
            r = play_match(players[a][1], players[b][1], args.games, args.device, random_plies=args.random_plies)   # play
            results.append((a, b, r["score"] * r["games"], r["games"]))   # remember a's total points
            print(f"{players[a][0]:>24} vs {players[b][0]:<24} score {r['score']:.3f}")   # show the result
    ratings = fit_elo(len(players), results, anchor=0)               # ratings with random fixed at 0

    out_path = os.path.join(args.run, "elo.csv")                     # where the table goes
    with open(out_path, "w", newline="") as fh:                      # open it
        out = csv.writer(fh)                                         # writes rows of comma-separated values
        out.writerow(["checkpoint", "update", "seconds", "moves", "flops", "elo"])   # the header
        out.writerow(["random", 0, 0, 0, 0, 0.0])                    # the anchor, at the origin
        for (name, _, ckpt), rating in zip(players[1:], ratings[1:]):    # one row per checkpoint
            st = ckpt["state"]                                       # the counters saved with the checkpoint
            width, depth = ckpt["channels"], ckpt["blocks"]          # the network size
            flops = st["steps"] * tdzero_flops_per_move(width, depth)    # compute spent on training so far
            out.writerow([name, st["update"], f"{st['seconds']:.1f}", st["steps"], f"{flops:.4e}", f"{rating:.1f}"])   # the row
            print(f"{name}: update {st['update']:5d}, {st['seconds']:7.1f} s, {flops:.2e} FLOPs, Elo {rating:+.0f}")   # show it
    print(f"wrote {out_path}")                                       # say where the table is


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # rate the checkpoints
