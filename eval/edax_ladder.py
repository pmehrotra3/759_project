# Strength against Edax on a ladder of increasing levels.
#
# Play --games games at level 0 (no lookahead), then 1, 2, ... while the
# network scores at least 50%. Ladder score = levels beaten + score at the
# first level it could not beat (beats level 0, 30% at level 1 -> 1.3).
# Each game has its own Edax process; they all think at once, one core each,
# and the network answers all its positions in one batch.
import argparse
import csv
import glob
import os
import sys
import time

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "interface"))
sys.path.insert(0, os.path.join(ROOT, "alphazero"))

from env import OthelloEnv
from net import OthelloNet, net_from_checkpoint
from match import NetAgent, RandomAgent
from edax import Edax, DEFAULT_EDAX, action_to_name, name_to_action
from flops import tdzero_flops_per_move

PASS_ACTION = 64


def play_vs_edax(agent, edax_path, level, games, device, random_plies):
    """All games against one Edax level, in parallel. Returns (wins, draws, losses, score)."""
    # One Edax process per game so they search in parallel.
    edaxes = [Edax(edax_path, level) for _ in range(games)]

    try:
        for e in edaxes:
            e.send("clear_board")

        for e in edaxes:
            e.receive()

        env = OthelloEnv(games, device)
        env.reset()
        # Our colour per game: black in even games, white in odd ones.
        ours = (torch.arange(games, device=env.device) % 2).to(torch.int32)
        finished = torch.zeros(games, dtype=torch.bool, device=env.device)
        result = torch.zeros(games, device=env.device)
        opening = RandomAgent()

        # A game is at most ~120 plies; 400 is a safety limit.
        for step in range(400):
            mover = env.side.clone()
            active = ~finished
            in_opening = active & (step < random_plies)
            net_turn = active & ~in_opening & (mover == ours)
            edax_turn = active & ~in_opening & (mover != ours)
            actions = opening(env.obs, env.mask)

            if bool(net_turn.any()):
                actions[net_turn] = agent(env.obs[net_turn], env.mask[net_turn])

            # Edax is told the opening and network moves and asked for its own.
            # Send everything first, then collect, so the engines think concurrently.
            told = (in_opening | net_turn).nonzero().flatten().tolist()
            asked = edax_turn.nonzero().flatten().tolist()

            for i in asked:
                if int(mover[i]) == 0:
                    colour = "black"
                else:
                    colour = "white"

                edaxes[i].send(f"genmove {colour}")

            for i in told:
                if int(mover[i]) == 0:
                    colour = "black"
                else:
                    colour = "white"

                edaxes[i].send(f"play {colour} {action_to_name(int(actions[i]))}")

            for i in told:
                edaxes[i].receive()

            for i in asked:
                a = name_to_action(edaxes[i].receive())

                # Illegal by our rules means the square translation is broken.
                if int(env.mask[i, a]) != 1:
                    raise RuntimeError(f"Edax played {action_to_name(a)}, which our board calls illegal")

                actions[i] = a

            env.step(actions)

            ended = env.done & active
            # Reward is from the mover's view. A finished slot restarts inside env;
            # only the first finish of each game counts.
            mine = torch.where(mover == ours, env.reward, -env.reward)
            result[ended] = mine[ended]
            finished |= ended

            if bool(finished.all()):
                break
    finally:
        for e in edaxes:
            e.close()

    wins = int((result > 0).sum())
    draws = int((result == 0).sum())
    losses = int((result < 0).sum())
    score = (wins + 0.5 * draws) / games

    return wins, draws, losses, score


def climb(agent, args):
    """Climb the ladder. Returns (ladder score, list of (level, wins, draws, losses, score))."""
    rungs = []

    for level in range(args.start_level, args.max_level + 1):
        w, d, l, s = play_vs_edax(agent, args.edax, level, args.games, args.device, args.random_plies)
        rungs.append((level, w, d, l, s))

        # Stop at the first level that is not beaten.
        if s < 0.5:
            return (level - args.start_level) + s, rungs

    return args.max_level - args.start_level + 1.0, rungs


def checkpoints_of(path, limit):
    """A single .pt as given, or up to 'limit' evenly spread checkpoints of a run folder."""
    if path.endswith(".pt"):
        return [path]

    files = sorted(glob.glob(os.path.join(path, "checkpoint_*.pt")))

    if len(files) > limit:
        # Evenly spread, always including the last.
        step = (len(files) - 1) / (limit - 1)
        files = [files[round(i * step)] for i in range(limit)]

    return files


def main():
    p = argparse.ArgumentParser(description="Strength against Edax, on a ladder of increasing levels")
    p.add_argument("paths", nargs="+", help="run folders (checkpoint_*.pt inside) or single .pt files")
    p.add_argument("--max-checkpoints", type=int, default=8, help="checkpoints per run, evenly spread")
    p.add_argument("--games", type=int, default=20, help="games per level (colours alternate)")
    p.add_argument("--start-level", type=int, default=0, help="first Edax level (0 = no lookahead)")
    p.add_argument("--max-level", type=int, default=8, help="highest Edax level to try")
    p.add_argument("--random-plies", type=int, default=4, help="random opening moves per game")
    p.add_argument("--sims", type=int, default=0, help="search simulations at play time (0 = network only)")
    p.add_argument("--edax", default=DEFAULT_EDAX, help="path of the Edax program")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")
    p.add_argument("--out", default="runs/edax_ladder.csv", help="CSV file for the results")
    args = p.parse_args()
    torch.manual_seed(759)

    with open(args.out, "w", newline="") as fh:
        out = csv.writer(fh)
        out.writerow(["run", "checkpoint", "agent", "seconds", "flops", "ladder", "rungs"])

        for path in args.paths:
            for f in checkpoints_of(path, args.max_checkpoints):
                ckpt = torch.load(f, map_location=args.device)
                net = net_from_checkpoint(ckpt, args.device)
                net.eval()

                if args.sims:
                    from az import AlphaZeroAgent
                    agent = AlphaZeroAgent(net, args.sims, args.device)
                else:
                    agent = NetAgent(net, greedy=True)

                t0 = time.time()
                ladder, rungs = climb(agent, args)
                st = ckpt["state"]

                # Older WarpZero runs did not record FLOPs; reconstruct from moves played.
                if st.get("flops"):
                    flops = st["flops"]
                else:
                    flops = st["steps"] * tdzero_flops_per_move(ckpt["channels"], ckpt["blocks"])

                detail = " ".join(f"L{lv}:{w}-{d}-{l}" for lv, w, d, l, _ in rungs)
                run = os.path.basename(os.path.dirname(f).rstrip("/"))
                out.writerow([run, os.path.basename(f), ckpt.get("agent", "tdzero"), f"{st['seconds']:.1f}",
                              f"{flops:.4e}", f"{ladder:.3f}", detail])
                # Flush per row so a killed job keeps its partial table.
                fh.flush()
                print(f"{run}/{os.path.basename(f)}: {st['seconds']:7.1f} s of training -> "
                      f"ladder {ladder:.2f}   [{detail}]  ({time.time() - t0:.0f} s)", flush=True)

    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
