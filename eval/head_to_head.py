# ---------------------------------------------------------------------------
# head_to_head.py
#
# Plays two trained checkpoints against each other, directly.
#
#   Run from the project root:
#       python eval/head_to_head.py A.pt B.pt --games 1000
#       python eval/head_to_head.py A.pt B.pt --games 200 --sims-b 32   (B searches before every move)
#
# Each side can play with its network alone (--sims 0, the default) or with
# AlphaZero tree search guided by its network (--sims N simulations per move).
# Colours alternate between games and the first moves are random, so the
# games differ and neither side gets the advantage of a colour.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import csv        # recording the result in a table
import os         # file paths
import sys        # to find the other folders

import torch      # tensors

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the project folder
sys.path.insert(0, os.path.join(ROOT, "interface"))                     # so "from net import ..." works
sys.path.insert(0, os.path.join(ROOT, "alphazero"))                     # so "from az import ..." works

from net import OthelloNet, net_from_checkpoint        # the shared network
from match import NetAgent, OnePlyAgent, play_match    # network-only agent, lookahead agent, match runner
from elo import fit_elo                                # score -> Elo difference


def load_agent(path, sims, device):
    """A player from a checkpoint: network only (sims = 0) or network + search."""
    ckpt = torch.load(path, map_location=device)                     # read the file
    net = net_from_checkpoint(ckpt, device)                          # rebuild the network
    net.eval()                                                       # playing mode

    if sims == -1:                                                   # one-move value lookahead
        return OnePlyAgent(net), ckpt                                # plays the move whose result looks best

    if sims == 0:                                                    # network only
        return NetAgent(net, greedy=True), ckpt                      # always plays its most likely move

    from az import AlphaZeroAgent                                    # the search (needs alphazero/libaz.so)
    # Plays the most-visited move after a search
    return AlphaZeroAgent(net, sims, device), ckpt


def describe(path, ckpt, sims):
    """A short description of a player for the printout."""
    st = ckpt["state"]                                               # the counters saved with the checkpoint

    if sims == 0:                                                    # no search at play time
        how = "network only"                                         # the network picks the move
    elif sims == -1:                                                 # the special value for lookahead
        how = "one-move value lookahead"                             # every child position is valued
    else:                                                            # search at play time
        how = f"network + {sims}-simulation search"                  # say how many simulations

    # One line: file, agent kind, training time and how it plays
    return f"{path} ({ckpt.get('agent', 'tdzero')}, {st['seconds']:.0f} s of training, {how})"


def main():
    p = argparse.ArgumentParser(description="Play two checkpoints against each other")   # the option reader
    p.add_argument("a", help="checkpoint of player A")                                    # first player
    p.add_argument("b", help="checkpoint of player B")                                    # second player
    # A's strength setting
    p.add_argument("--sims-a", type=int, default=0,
                   help="search simulations for A (0 = network only, -1 = one-move value lookahead)")
    # B's strength setting
    p.add_argument("--sims-b", type=int, default=0, help="search simulations for B (0 = network only)")
    p.add_argument("--games", type=int, default=1000, help="number of games")             # how many games
    # Random opening moves make the games differ
    p.add_argument("--random-plies", type=int, default=6, help="random opening moves per game")
    # Where to play
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")
    # Optional record of the match
    p.add_argument("--csv", default="",
                   help="append the result as a row to this CSV file (for eval/report.py)")
    # The name of its row
    p.add_argument("--label", default="",
                   help="name of this match in the CSV (default: built from the settings)")
    args = p.parse_args()                                            # read the options
    torch.manual_seed(759)                                           # same openings every run

    agent_a, ckpt_a = load_agent(args.a, args.sims_a, args.device)   # player A
    agent_b, ckpt_b = load_agent(args.b, args.sims_b, args.device)   # player B
    print("A:", describe(args.a, ckpt_a, args.sims_a))               # who A is
    print("B:", describe(args.b, ckpt_b, args.sims_b))               # who B is

    size_a = ckpt_a.get("board_size", 8)                             # the board size A was trained on
    size_b = ckpt_b.get("board_size", 8)                             # the board size B was trained on

    if size_a != size_b:                                             # they must play the same game
        # Stop with a clear message
        raise SystemExit(f"the two checkpoints use different board sizes: {size_a} and {size_b}")

    # Play the match
    r = play_match(agent_a, agent_b, args.games, args.device,
                   random_plies=args.random_plies, board_size=size_a)
    # A's Elo above B, from A's score in the match
    diff = fit_elo(2, [(0, 1, r["score"] * r["games"], r["games"])], anchor=1)[0]
    # The result
    print(f"A vs B: {r['wins']} wins, {r['draws']} draws, {r['losses']} losses in {r['games']} games "
          f"(A scores {r['score']:.3f}, about {diff:+.0f} Elo)")

    if args.csv:                                                     # asked to record the match
        label = args.label or f"A sims {args.sims_a} vs B sims {args.sims_b}"   # the row's name
        new_file = not os.path.exists(args.csv)                      # does the table need a header?

        with open(args.csv, "a", newline="") as fh:                  # add to the table
            out = csv.writer(fh)                                     # writes rows of comma-separated values

            if new_file:                                             # first row ever
                # The header row
                out.writerow(["label", "a", "b", "sims_a", "sims_b", "games",
                              "wins", "draws", "losses", "score", "elo_diff"])

            # This match as one row
            out.writerow([label, args.a, args.b, args.sims_a, args.sims_b, r["games"],
                          r["wins"], r["draws"], r["losses"], f"{r['score']:.4f}", f"{diff:.1f}"])


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # play the match
