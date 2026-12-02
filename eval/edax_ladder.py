# ---------------------------------------------------------------------------
# edax_ladder.py
#
# Measures strength against a STRONG opponent instead of a random player:
# the Edax engine, on a ladder of increasing difficulty.
#
#   Run from the project root (Edax built by eval/run_edax.sh), for example:
#       python eval/edax_ladder.py runs/train_12345 runs/az_train_67890 --out runs/ladder_1/ladder.csv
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
from net import OthelloNet, net_from_checkpoint              # the shared network
from match import NetAgent, RandomAgent                      # network-only agent, and random opening moves
from edax import Edax, DEFAULT_EDAX, action_to_name, name_to_action   # talking to Edax
from flops import tdzero_flops_per_move                      # compute for runs that did not record it

PASS_ACTION = 64   # our action number for "pass"


def play_vs_edax(agent, edax_path, level, games, device, random_plies):
    """Play 'games' games against Edax at one level, all at the same time. Returns (wins, draws, losses, score)."""
    # One Edax program per game, so they can all think at the same time
    edaxes = [Edax(edax_path, level) for _ in range(games)]

    # Every Edax must be closed at the end, whatever happens
    try:
        for e in edaxes:                                              # every game...
            e.send("clear_board")                                     # ...starts from the standard position

        for e in edaxes:                                              # wait for all of them
            e.receive()                                               # to confirm

        env = OthelloEnv(games, device)                               # our boards, one per game
        env.reset()                                                   # every game at the start position
        # Our colour in each game: black (0) in even games, white (1) in odd games
        ours = (torch.arange(games, device=env.device) % 2).to(torch.int32)
        # Which games have ended
        finished = torch.zeros(games, dtype=torch.bool, device=env.device)
        result = torch.zeros(games, device=env.device)                # our result in each game: +1, 0, -1
        # Random legal moves, for the opening and for the finished slots
        opening = RandomAgent()

        # A game lasts at most ~120 actions; 400 is a safety limit
        for step in range(400):
            mover = env.side.clone()                                  # who is to move in each game
            active = ~finished                                        # games still being played
            in_opening = active & (step < random_plies)               # still in the random opening
            net_turn = active & ~in_opening & (mover == ours)         # the network's turn
            edax_turn = active & ~in_opening & (mover != ours)        # Edax's turn
            # Start from a random legal move in every game
            actions = opening(env.obs, env.mask)

            if bool(net_turn.any()):                                  # the network has positions to play
                # One batch for all of them
                actions[net_turn] = agent(env.obs[net_turn], env.mask[net_turn])

            # Games where Edax must be TOLD about a move (opening moves and ours)
            told = (in_opening | net_turn).nonzero().flatten().tolist()
            asked = edax_turn.nonzero().flatten().tolist()            # games where Edax must CHOOSE a move

            for i in asked:                                           # ask every Edax that is to move...
                if int(mover[i]) == 0:                                # black to move in this game
                    colour = "black"                                  # GTP's word for it
                else:                                                 # white to move
                    colour = "white"                                  # GTP's word for it

                edaxes[i].send(f"genmove {colour}")                   # ...(they all think at once)

            for i in told:                                            # tell the other Edaxes what was played
                if int(mover[i]) == 0:                                # black moved in this game
                    colour = "black"                                  # GTP's word for it
                else:                                                 # white moved
                    colour = "white"                                  # GTP's word for it

                # The move, in Edax's square names
                edaxes[i].send(f"play {colour} {action_to_name(int(actions[i]))}")

            for i in told:                                            # collect their confirmations
                edaxes[i].receive()                                   # (an illegal move fails here)

            for i in asked:                                           # collect Edax's moves
                # Translate the square name to our action numbering
                a = name_to_action(edaxes[i].receive())

                if int(env.mask[i, a]) != 1:                          # our rules say that move is not legal
                    # The square translation must be wrong: stop with a clear message
                    raise RuntimeError(f"Edax played {action_to_name(a)}, which our board calls illegal")

                actions[i] = a                                        # play Edax's move

            env.step(actions)                                         # every board moves forward

            ended = env.done & active                                 # games that ended now
            # The reward is seen by the mover; turn it to our side
            mine = torch.where(mover == ours, env.reward, -env.reward)
            result[ended] = mine[ended]                               # store our result
            # Mark them finished (their slots restart; we ignore the replays)
            finished |= ended

            if bool(finished.all()):                                  # every game is over
                break                                                 # done
    finally:                                                          # whatever happened
        for e in edaxes:                                              # stop every Edax
            e.close()                                                 # program

    wins = int((result > 0).sum())                                    # games we won
    draws = int((result == 0).sum())                                  # drawn games
    losses = int((result < 0).sum())                                  # games we lost
    score = (wins + 0.5 * draws) / games                              # wins + half the draws, as a fraction

    return wins, draws, losses, score                                 # the counts and the score


def climb(agent, args):
    """Climb the ladder. Returns (ladder score, list of (level, wins, draws, losses, score))."""
    rungs = []                                                        # what happened at each level

    for level in range(args.start_level, args.max_level + 1):        # from the easiest level up
        # Play the match at this level
        w, d, l, s = play_vs_edax(agent, args.edax, level, args.games, args.device, args.random_plies)
        rungs.append((level, w, d, l, s))                             # remember it

        if s < 0.5:                                                   # could not beat this level
            return (level - args.start_level) + s, rungs              # levels beaten + score here

    return args.max_level - args.start_level + 1.0, rungs             # beat every level that was tried


def checkpoints_of(path, limit):
    """A checkpoint file as given, or up to 'limit' evenly spread checkpoints of a run folder (always including the last)."""
    if path.endswith(".pt"):                                          # a single file
        return [path]                                                 # just that one

    # Every checkpoint of the run, oldest first
    files = sorted(glob.glob(os.path.join(path, "checkpoint_*.pt")))

    if len(files) > limit:                                            # too many: take an even spread
        step = (len(files) - 1) / (limit - 1)                         # distance between the ones we keep
        files = [files[round(i * step)] for i in range(limit)]        # the chosen checkpoints

    return files                                                      # the files to test


def main():
    # The option reader
    p = argparse.ArgumentParser(description="Strength against Edax, on a ladder of increasing levels")
    # What to test
    p.add_argument("paths", nargs="+", help="run folders (checkpoint_*.pt inside) or single .pt files")
    # How many points per run
    p.add_argument("--max-checkpoints", type=int, default=8, help="checkpoints per run, evenly spread")
    # Match size
    p.add_argument("--games", type=int, default=20, help="games per level (colours alternate)")
    # Bottom of the ladder
    p.add_argument("--start-level", type=int, default=0, help="first Edax level (0 = no lookahead)")
    p.add_argument("--max-level", type=int, default=8, help="highest Edax level to try")   # top of the ladder
    # Random opening moves make the games differ
    p.add_argument("--random-plies", type=int, default=4, help="random opening moves per game")
    # Optional search at play time
    p.add_argument("--sims", type=int, default=0, help="search simulations at play time (0 = network only)")
    p.add_argument("--edax", default=DEFAULT_EDAX, help="path of the Edax program")     # where Edax is
    # Where the network runs
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")
    # Where the table goes
    p.add_argument("--out", default="runs/edax_ladder.csv", help="CSV file for the results")
    args = p.parse_args()                                             # read the options
    torch.manual_seed(759)                                            # same random openings every run

    with open(args.out, "w", newline="") as fh:                       # the results table
        out = csv.writer(fh)                                          # writes rows of comma-separated values
        # The header row
        out.writerow(["run", "checkpoint", "agent", "seconds", "flops", "ladder", "rungs"])

        for path in args.paths:                                       # every run (or file)
            for f in checkpoints_of(path, args.max_checkpoints):      # every chosen checkpoint
                ckpt = torch.load(f, map_location=args.device)        # read the file
                net = net_from_checkpoint(ckpt, args.device)          # rebuild the network
                net.eval()                                            # playing mode

                if args.sims:                                         # play with search
                    from az import AlphaZeroAgent                     # the search (needs alphazero/libaz.so)
                    agent = AlphaZeroAgent(net, args.sims, args.device)   # network + search
                else:                                                 # play with the network alone
                    agent = NetAgent(net, greedy=True)                # its most likely move

                t0 = time.time()                                      # time the climb
                ladder, rungs = climb(agent, args)                    # climb the ladder
                st = ckpt["state"]                                    # the counters saved with the checkpoint

                if st.get("flops"):                                   # the run recorded its compute
                    flops = st["flops"]                               # use the recorded number
                else:                                                 # a WarpZero run that did not
                    # Moves played times the compute per move of the WarpZero formula
                    flops = st["steps"] * tdzero_flops_per_move(ckpt["channels"], ckpt["blocks"])

                # Wins-draws-losses per level, as one short text
                detail = " ".join(f"L{lv}:{w}-{d}-{l}" for lv, w, d, l, _ in rungs)
                run = os.path.basename(os.path.dirname(f).rstrip("/"))   # the run's folder name
                # One row per checkpoint
                out.writerow([run, os.path.basename(f), ckpt.get("agent", "tdzero"), f"{st['seconds']:.1f}",
                              f"{flops:.4e}", f"{ladder:.3f}", detail])
                # Write it out now, so partial results are kept if the job stops early
                fh.flush()
                # Show it
                print(f"{run}/{os.path.basename(f)}: {st['seconds']:7.1f} s of training -> "
                      f"ladder {ladder:.2f}   [{detail}]  ({time.time() - t0:.0f} s)", flush=True)

    print(f"wrote {args.out}")                                        # say where the table is


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # climb
