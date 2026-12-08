# Play two checkpoints against each other.
#
# Either side plays with its network alone (--sims 0), one-ply value lookahead
# (--sims -1) or AlphaZero search (--sims N). Colours alternate and the first
# moves are random so the games differ. --csv appends a row for report.py.
import argparse
import csv
import os
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "interface"))
sys.path.insert(0, os.path.join(ROOT, "alphazero"))

from net import OthelloNet, net_from_checkpoint
from match import NetAgent, OnePlyAgent, play_match
from elo import fit_elo


def load_agent(path, sims, device):
    """A player from a checkpoint: network only (sims = 0) or network + search."""
    ckpt = torch.load(path, map_location=device)
    net = net_from_checkpoint(ckpt, device)
    net.eval()

    # -1 = one-ply value lookahead, 0 = greedy policy, N = N-simulation search.
    if sims == -1:
        return OnePlyAgent(net), ckpt

    if sims == 0:
        return NetAgent(net, greedy=True), ckpt

    from az import AlphaZeroAgent
    return AlphaZeroAgent(net, sims, device), ckpt


def describe(path, ckpt, sims):
    """A short description of a player for the printout."""
    st = ckpt["state"]

    if sims == 0:
        how = "network only"
    elif sims == -1:
        how = "one-move value lookahead"
    else:
        how = f"network + {sims}-simulation search"

    return f"{path} ({ckpt.get('agent', 'tdzero')}, {st['seconds']:.0f} s of training, {how})"


def main():
    p = argparse.ArgumentParser(description="Play two checkpoints against each other")
    p.add_argument("a", help="checkpoint of player A")
    p.add_argument("b", help="checkpoint of player B")
    p.add_argument("--sims-a", type=int, default=0,
                   help="search simulations for A (0 = network only, -1 = one-move value lookahead)")
    p.add_argument("--sims-b", type=int, default=0, help="search simulations for B (0 = network only)")
    p.add_argument("--games", type=int, default=1000, help="number of games")
    p.add_argument("--random-plies", type=int, default=6, help="random opening moves per game")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")
    p.add_argument("--csv", default="",
                   help="append the result as a row to this CSV file (for eval/report.py)")
    p.add_argument("--label", default="",
                   help="name of this match in the CSV (default: built from the settings)")
    args = p.parse_args()
    torch.manual_seed(759)

    agent_a, ckpt_a = load_agent(args.a, args.sims_a, args.device)
    agent_b, ckpt_b = load_agent(args.b, args.sims_b, args.device)
    print("A:", describe(args.a, ckpt_a, args.sims_a))
    print("B:", describe(args.b, ckpt_b, args.sims_b))

    size_a = ckpt_a.get("board_size", 8)
    size_b = ckpt_b.get("board_size", 8)

    if size_a != size_b:
        raise SystemExit(f"the two checkpoints use different board sizes: {size_a} and {size_b}")

    r = play_match(agent_a, agent_b, args.games, args.device,
                   random_plies=args.random_plies, board_size=size_a)
    # A's Elo above B, from the match score alone.
    diff = fit_elo(2, [(0, 1, r["score"] * r["games"], r["games"])], anchor=1)[0]
    print(f"A vs B: {r['wins']} wins, {r['draws']} draws, {r['losses']} losses in {r['games']} games "
          f"(A scores {r['score']:.3f}, about {diff:+.0f} Elo)")

    if args.csv:
        label = args.label or f"A sims {args.sims_a} vs B sims {args.sims_b}"
        # Header only on a fresh file.
        new_file = not os.path.exists(args.csv)

        with open(args.csv, "a", newline="") as fh:
            out = csv.writer(fh)

            if new_file:
                out.writerow(["label", "a", "b", "sims_a", "sims_b", "games",
                              "wins", "draws", "losses", "score", "elo_diff"])

            out.writerow([label, args.a, args.b, args.sims_a, args.sims_b, r["games"],
                          r["wins"], r["draws"], r["losses"], f"{r['score']:.4f}", f"{diff:.1f}"])


if __name__ == "__main__":
    main()
