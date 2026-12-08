# Elo-rate the checkpoints of one or more training runs in one pool.
#
# A random player (fixed at Elo 0) and every chosen checkpoint play a round
# robin, networks only, and elo.py fits the ratings. Several runs share one
# pool because two good agents both beat random nearly always; only games
# between them put them on a common scale. Each run folder gets its own elo.csv.
import argparse
import csv
import glob
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "interface"))

from net import OthelloNet, net_from_checkpoint
from match import NetAgent, RandomAgent, play_match
from elo import fit_elo
from flops import tdzero_flops_per_move


def pick_checkpoints(run, limit):
    """Up to 'limit' checkpoints of a run, evenly spread, oldest first."""
    files = sorted(glob.glob(os.path.join(run, "checkpoint_*.pt")))

    if not files:
        raise SystemExit(f"no checkpoint_*.pt files in {run}")

    if len(files) > limit:
        # Evenly spread, always including the last.
        step = (len(files) - 1) / (limit - 1)
        files = [files[round(i * step)] for i in range(limit)]

    return files


def main():
    p = argparse.ArgumentParser(
        description="Rate the checkpoints of one or more training runs in one Elo pool")
    p.add_argument("runs", nargs="+", help="folders of training runs (each contains checkpoint_*.pt)")
    p.add_argument("--games", type=int, default=400, help="games per pair of players")
    p.add_argument("--random-plies", type=int, default=6, help="random opening moves per game")
    p.add_argument("--max-checkpoints", type=int, default=12,
                   help="use at most this many checkpoints per run, evenly spread")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")
    args = p.parse_args()
    torch.manual_seed(759)

    # Player 0 is the random anchor. Entries are (name, run, agent, checkpoint).
    players = [("random", None, RandomAgent(), None)]

    for run in args.runs:
        for f in pick_checkpoints(run, args.max_checkpoints):
            ckpt = torch.load(f, map_location=args.device)
            net = net_from_checkpoint(ckpt, args.device)
            net.eval()
            players.append((os.path.basename(f), run, NetAgent(net, greedy=True), ckpt))

    # Checkpoints without the field predate board_size and are 8x8.
    sizes = {ckpt.get("board_size", 8) for _, _, _, ckpt in players[1:]}

    if len(sizes) != 1:
        raise SystemExit(f"checkpoints come from different board sizes: {sorted(sizes)}")

    board_size = sizes.pop()
    pairings = len(players) * (len(players) - 1) // 2
    print(f"{len(players)} players, {pairings} pairings, {args.games} games each, "
          f"{board_size} x {board_size} board")

    results = []

    # Round robin: every pair once, recording a's total points.
    for a in range(len(players)):
        for b in range(a + 1, len(players)):
            r = play_match(players[a][2], players[b][2], args.games, args.device,
                           random_plies=args.random_plies, board_size=board_size)
            results.append((a, b, r["score"] * r["games"], r["games"]))

    ratings = fit_elo(len(players), results, anchor=0)

    for run in args.runs:
        out_path = os.path.join(run, "elo.csv")

        with open(out_path, "w", newline="") as fh:
            out = csv.writer(fh)
            out.writerow(["checkpoint", "update", "seconds", "moves", "flops", "elo"])
            out.writerow(["random", 0, 0, 0, 0, 0.0])

            for (name, owner, _, ckpt), rating in zip(players[1:], ratings[1:]):
                if owner != run:
                    continue

                st = ckpt["state"]

                # Older WarpZero runs did not record FLOPs; reconstruct from moves played.
                if st.get("flops"):
                    flops = st["flops"]
                else:
                    flops = st["steps"] * tdzero_flops_per_move(ckpt["channels"], ckpt["blocks"],
                                                                ckpt.get("board_size", 8))

                out.writerow([name, st["update"], f"{st['seconds']:.1f}", st["steps"],
                              f"{flops:.4e}", f"{rating:.1f}"])
                print(f"{os.path.basename(run.rstrip('/'))}/{name}: {st['seconds']:7.1f} s, "
                      f"{flops:.2e} FLOPs, Elo {rating:+.0f}")

        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
