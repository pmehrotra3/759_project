# ---------------------------------------------------------------------------
# rate_checkpoints.py
#
# Gives every saved checkpoint of one or more training runs an Elo rating, and
# writes a table of Elo against training time and against compute (FLOPs).
#
#   Run from the project root:
#       python eval/rate_checkpoints.py runs/train_12345
#       python eval/rate_checkpoints.py runs/train_12345 runs/az_train_67890   (one shared pool)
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

from net import OthelloNet, net_from_checkpoint         # the shared network
from match import NetAgent, RandomAgent, play_match     # agents and the match runner
from elo import fit_elo                                 # results -> ratings
# Compute per self-play move, for WarpZero runs that did not record it themselves
from flops import tdzero_flops_per_move


def pick_checkpoints(run, limit):
    """The checkpoint files of one run, at most 'limit' of them, evenly spread and always including the last."""
    # Every checkpoint of the run, oldest first (the names hold the update number)
    files = sorted(glob.glob(os.path.join(run, "checkpoint_*.pt")))

    if not files:                                                    # nothing to rate
        raise SystemExit(f"no checkpoint_*.pt files in {run}")       # stop with a clear message

    if len(files) > limit:                                           # too many: take an even spread
        step = (len(files) - 1) / (limit - 1)                        # distance between the ones we keep
        files = [files[round(i * step)] for i in range(limit)]       # the chosen checkpoints

    return files                                                     # the files to rate


def main():
    # The option reader
    p = argparse.ArgumentParser(
        description="Rate the checkpoints of one or more training runs in one Elo pool")
    # Which runs to rate
    p.add_argument("runs", nargs="+", help="folders of training runs (each contains checkpoint_*.pt)")
    # More games = less luck
    p.add_argument("--games", type=int, default=400, help="games per pair of players")
    # Random opening moves make the games differ
    p.add_argument("--random-plies", type=int, default=6, help="random opening moves per game")
    # Fewer checkpoints keeps the round robin quick
    p.add_argument("--max-checkpoints", type=int, default=12,
                   help="use at most this many checkpoints per run, evenly spread")
    # Where to play
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")
    args = p.parse_args()                                            # read the options
    torch.manual_seed(759)                                           # same random openings every run

    # Player 0 is the random player, the Elo anchor
    players = [("random", None, RandomAgent(), None)]

    for run in args.runs:                                            # every run
        for f in pick_checkpoints(run, args.max_checkpoints):        # its chosen checkpoints
            ckpt = torch.load(f, map_location=args.device)           # read the file
            net = net_from_checkpoint(ckpt, args.device)             # rebuild the network
            net.eval()                                               # playing mode
            # Remember its name, its run, its agent and the counters saved with it
            players.append((os.path.basename(f), run, NetAgent(net, greedy=True), ckpt))

    # The board sizes of all checkpoints (old checkpoints without the field are 8 x 8)
    sizes = {ckpt.get("board_size", 8) for _, _, _, ckpt in players[1:]}

    if len(sizes) != 1:                                              # players must all play the same game
        # Stop with a clear message
        raise SystemExit(f"checkpoints come from different board sizes: {sorted(sizes)}")

    board_size = sizes.pop()                                         # the one board size
    pairings = len(players) * (len(players) - 1) // 2                # every pair of players, once
    # The size of the job
    print(f"{len(players)} players, {pairings} pairings, {args.games} games each, "
          f"{board_size} x {board_size} board")

    # (a, b, a's points, games) for every pair
    results = []

    for a in range(len(players)):                                    # every pair of players...
        for b in range(a + 1, len(players)):                         # ...once
            # Play the match between the two agents
            r = play_match(players[a][2], players[b][2], args.games, args.device,
                           random_plies=args.random_plies, board_size=board_size)
            results.append((a, b, r["score"] * r["games"], r["games"]))   # remember a's total points

    ratings = fit_elo(len(players), results, anchor=0)               # ratings with random fixed at 0

    for run in args.runs:                                            # one table per run
        out_path = os.path.join(run, "elo.csv")                      # where the table goes

        with open(out_path, "w", newline="") as fh:                  # open it
            out = csv.writer(fh)                                     # writes rows of comma-separated values
            # The header row
            out.writerow(["checkpoint", "update", "seconds", "moves", "flops", "elo"])
            out.writerow(["random", 0, 0, 0, 0, 0.0])                # the anchor, at the origin

            # Every checkpoint with its rating (the random player is left out)
            for (name, owner, _, ckpt), rating in zip(players[1:], ratings[1:]):
                if owner != run:                                     # it belongs to another run
                    continue                                         # skip it

                st = ckpt["state"]                                   # the counters saved with the checkpoint

                if st.get("flops"):                                  # the run recorded its compute
                    flops = st["flops"]                              # use the recorded number
                else:                                                # a WarpZero run that did not
                    # Moves played times the compute per move of the WarpZero formula
                    flops = st["steps"] * tdzero_flops_per_move(ckpt["channels"], ckpt["blocks"],
                                                                ckpt.get("board_size", 8))

                # The row for this checkpoint
                out.writerow([name, st["update"], f"{st['seconds']:.1f}", st["steps"],
                              f"{flops:.4e}", f"{rating:.1f}"])
                # Show it
                print(f"{os.path.basename(run.rstrip('/'))}/{name}: {st['seconds']:7.1f} s, "
                      f"{flops:.2e} FLOPs, Elo {rating:+.0f}")

        print(f"wrote {out_path}")                                   # say where the table is


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # rate the checkpoints
