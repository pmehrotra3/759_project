# ---------------------------------------------------------------------------
# edax_ladder.py
#
# Measures strength against a STRONG opponent instead of a random player:
# the Edax engine, on a ladder of increasing difficulty.
#
#   Run from the project root (Edax built by eval/run_edax.sh), for example:
#       python eval/edax_ladder.py results/tdzero_12345 results/alphazero_67890 --out results/ladder.csv
#
# The ladder: play --games games against Edax at level 0 (Edax's own
# evaluation, no lookahead), then level 1 (looks 1 move ahead), 2, 3, ...
# As long as the network scores at least 50% at a level, it climbs to the next
# one. It stops at the first level it cannot beat.
#
#   ladder score = levels beaten + score at the first level it could not beat
#   e.g. beats level 0, scores 30% at level 1  ->  1.3
#
# Done for checkpoints spread across a training run, this shows strength
# against a real engine growing as the agent trains.
#
# Speed: every game has its own Edax program, and all of them think at the
# same time (one CPU core each). The network plays all its games in one batch.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import csv        # writing the results table
import glob       # finding checkpoint files
import os         # file paths
import sys        # to find the other folders
import time       # timing

import torch      # tensors

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the project folder
sys.path.insert(0, os.path.join(ROOT, "interface"))                     # so "from env import ..." works
sys.path.insert(0, os.path.join(ROOT, "alphazero"))                     # so "from az import ..." works

from env import OthelloEnv                                   # our game environment (the referee)
from net import OthelloNet                                   # the shared network
from match import NetAgent, RandomAgent                      # network-only agent, and random opening moves
from edax import Edax, DEFAULT_EDAX, action_to_name, name_to_action   # talking to Edax
from flops import tdzero_flops_per_move                      # compute for runs that did not record it

PASS_ACTION = 64   # our action number for "pass"


def play_vs_edax(agent, edax_path, level, games, device, random_plies):
    """Play 'games' games against Edax at one level, all at the same time. Returns (wins, draws, losses, score)."""
    edaxes = [Edax(edax_path, level) for _ in range(games)]           # one Edax program per game
    try:                                                              # make sure every Edax is closed at the end
        for e in edaxes:                                              # every game...
            e.send("clear_board")                                     # ...starts from the standard position
        for e in edaxes:                                              # wait for all of them
            e.receive()                                               # to confirm
        env = OthelloEnv(games, device)                               # our boards, one per game
        env.reset()                                                   # every game at the start position
        ours = (torch.arange(games, device=env.device) % 2).to(torch.int32)   # our colour: black in even games, white in odd
        finished = torch.zeros(games, dtype=torch.bool, device=env.device)    # which games have ended
        result = torch.zeros(games, device=env.device)                # our result in each game: +1, 0, -1
        opening = RandomAgent()                                       # random opening moves (and moves in finished slots)
        for step in range(400):                                       # a game lasts at most ~120 actions; this is a safety limit
            mover = env.side.clone()                                  # who is to move in each game
            active = ~finished                                        # games still being played
            in_opening = active & (step < random_plies)               # still in the random opening
            net_turn = active & ~in_opening & (mover == ours)         # the network's turn
            edax_turn = active & ~in_opening & (mover != ours)        # Edax's turn
            actions = opening(env.obs, env.mask)                      # start from random legal moves everywhere
            if bool(net_turn.any()):                                  # the network has positions to play
                actions[net_turn] = agent(env.obs[net_turn], env.mask[net_turn])   # one batch for all of them
            told = (in_opening | net_turn).nonzero().flatten().tolist()   # games where Edax must be TOLD about a move
            asked = edax_turn.nonzero().flatten().tolist()            # games where Edax must CHOOSE a move
            for i in asked:                                           # ask every Edax that is to move...
                edaxes[i].send(f"genmove {'black' if int(mover[i]) == 0 else 'white'}")   # ...(they all think at once)
            for i in told:                                            # tell the other Edaxes what was played
                edaxes[i].send(f"play {'black' if int(mover[i]) == 0 else 'white'} {action_to_name(int(actions[i]))}")
            for i in told:                                            # collect their confirmations
                edaxes[i].receive()                                   # (an illegal move would raise an error here)
            for i in asked:                                           # collect Edax's moves
                a = name_to_action(edaxes[i].receive())               # translate the square name to our numbering
                if int(env.mask[i, a]) != 1:                          # our rules say that move is not legal
                    raise RuntimeError(f"Edax played {action_to_name(a)}, which our board calls illegal")   # translation bug
                actions[i] = a                                        # play Edax's move
            env.step(actions)                                         # every board moves forward
            ended = env.done & active                                 # games that ended now
            mine = torch.where(mover == ours, env.reward, -env.reward)   # the reward is seen by the mover; turn it to our side
            result[ended] = mine[ended]                               # store our result
            finished |= ended                                         # mark them finished (their slots restart; we ignore them)
            if bool(finished.all()):                                  # every game is over
                break                                                 # done
    finally:                                                          # whatever happened
        for e in edaxes:                                              # stop every Edax
            e.close()                                                 # program
    wins = int((result > 0).sum())                                    # games we won
    draws = int((result == 0).sum())                                  # drawn games
    losses = int((result < 0).sum())                                  # games we lost
    return wins, draws, losses, (wins + 0.5 * draws) / games         # the counts and the score


def climb(agent, args):
    """Climb the ladder. Returns (ladder score, list of (level, wins, draws, losses, score))."""
    rungs = []                                                        # what happened at each level
    for level in range(args.start_level, args.max_level + 1):        # from the easiest level up
        w, d, l, s = play_vs_edax(agent, args.edax, level, args.games, args.device, args.random_plies)   # play the match
        rungs.append((level, w, d, l, s))                             # remember it
        if s < 0.5:                                                   # could not beat this level
            return (level - args.start_level) + s, rungs              # levels beaten + score here
    return args.max_level - args.start_level + 1.0, rungs             # beat every level that was tried


def checkpoints_of(path, limit):
    """A checkpoint file as given, or up to 'limit' evenly spread checkpoints of a run folder (always including the last)."""
    if path.endswith(".pt"):                                          # a single file
        return [path]                                                 # just that one
    files = sorted(glob.glob(os.path.join(path, "checkpoint_*.pt")))  # every checkpoint of the run, oldest first
    if len(files) > limit:                                            # too many: take an even spread
        step = (len(files) - 1) / (limit - 1)                         # distance between the ones we keep
        files = [files[round(i * step)] for i in range(limit)]        # the chosen checkpoints
    return files                                                      # the files to test


def main():
    p = argparse.ArgumentParser(description="Strength against Edax, on a ladder of increasing levels")   # the option reader
    p.add_argument("paths", nargs="+", help="run folders (checkpoint_*.pt inside) or single .pt files")  # what to test
    p.add_argument("--max-checkpoints", type=int, default=8, help="checkpoints per run, evenly spread")  # how many points per run
    p.add_argument("--games", type=int, default=20, help="games per level (colours alternate)")          # match size
    p.add_argument("--start-level", type=int, default=0, help="first Edax level (0 = no lookahead)")    # bottom of the ladder
    p.add_argument("--max-level", type=int, default=8, help="highest Edax level to try")                # top of the ladder
    p.add_argument("--random-plies", type=int, default=4, help="random opening moves per game")          # makes the games differ
    p.add_argument("--sims", type=int, default=0, help="search simulations at play time (0 = network only)")   # optional search
    p.add_argument("--edax", default=DEFAULT_EDAX, help="path of the Edax program")                      # where Edax is
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")   # where the network runs
    p.add_argument("--out", default="results/edax_ladder.csv", help="CSV file for the results")          # where the table goes
    args = p.parse_args()                                             # read the options
    torch.manual_seed(759)                                            # same random openings every run

    with open(args.out, "w", newline="") as fh:                       # the results table
        out = csv.writer(fh)                                          # writes rows of comma-separated values
        out.writerow(["run", "checkpoint", "agent", "seconds", "flops", "ladder", "rungs"])   # the header
        for path in args.paths:                                       # every run (or file)
            for f in checkpoints_of(path, args.max_checkpoints):      # every chosen checkpoint
                ckpt = torch.load(f, map_location=args.device)        # read the file
                net = OthelloNet(ckpt["channels"], ckpt["blocks"], ckpt.get("board_size", 8)).to(args.device)   # rebuild the network
                net.load_state_dict(ckpt["model"])                    # with the saved weights
                net.eval()                                            # playing mode
                if args.sims:                                         # play with search
                    from az import AlphaZeroAgent                     # the search (needs alphazero/libaz.so)
                    agent = AlphaZeroAgent(net, args.sims, args.device)   # network + search
                else:                                                 # play with the network alone
                    agent = NetAgent(net, greedy=True)                # its most likely move
                t0 = time.time()                                      # time the climb
                ladder, rungs = climb(agent, args)                    # climb the ladder
                st = ckpt["state"]                                    # the counters saved with the checkpoint
                flops = st.get("flops") or st["steps"] * tdzero_flops_per_move(ckpt["channels"], ckpt["blocks"])   # compute so far
                detail = " ".join(f"L{lv}:{w}-{d}-{l}" for lv, w, d, l, _ in rungs)   # wins-draws-losses per level
                run = os.path.basename(os.path.dirname(f).rstrip("/"))   # the run's folder name
                out.writerow([run, os.path.basename(f), ckpt.get("agent", "tdzero"), f"{st['seconds']:.1f}",
                              f"{flops:.4e}", f"{ladder:.3f}", detail])   # one row per checkpoint
                fh.flush()                                            # keep partial results if the job stops early
                print(f"{run}/{os.path.basename(f)}: {st['seconds']:7.1f} s of training -> ladder {ladder:.2f}   "
                      f"[{detail}]  ({time.time() - t0:.0f} s)", flush=True)   # show it
    print(f"wrote {args.out}")                                        # say where the table is


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # climb
