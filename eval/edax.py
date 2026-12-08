# Play a trained network against Edax over GTP.
#
# Edax runs as a child process: "play <colour> <square>" reports a move to
# it, "genmove <colour>" asks for one. Our own env stays the referee. Edax's
# a1 is top-left with black starting on e4/d5; our board is the left-right
# mirror, so column letters are mirrored: "abcdefgh"[7 - col], row + 1.
import argparse
import os
import subprocess
import sys

import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "interface"))

from env import OthelloEnv
from net import OthelloNet, net_from_checkpoint
from match import NetAgent, RandomAgent

PASS_ACTION = 64
# Where run_edax.sh builds Edax.
DEFAULT_EDAX = os.path.expanduser("~/tools/edax-reversi/bin/lEdax-x86-64-v3")


def action_to_name(action):
    """Our action (0..63, 64 = pass) -> Edax square name such as 'd3'."""
    if action == PASS_ACTION:
        return "pass"

    row, col = divmod(action, 8)
    # Mirror the column, count rows from 1.
    return "abcdefgh"[7 - col] + str(row + 1)


def name_to_action(name):
    """Edax square name ('d3', 'PS', 'pass') -> our action number."""
    name = name.strip().lower()

    if name in ("pass", "ps", "pa"):
        return PASS_ACTION

    col = 7 - "abcdefgh".index(name[0])
    row = int(name[1]) - 1
    return row * 8 + col


class Edax:
    """One Edax child process, driven over GTP."""

    def __init__(self, path, level):
        # GTP mode, fixed search depth, no opening book, one thread. Edax looks for
        # data/eval.dat relative to its own directory, hence the cwd.
        self.proc = subprocess.Popen(
            [path, "-gtp", "-l", str(level), "-book-usage", "off", "-n", "1"],
            cwd=os.path.dirname(path),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, bufsize=1)
        self.command("boardsize 8")

    def command(self, text):
        """Send a command and wait for the answer."""
        self.send(text)
        return self.receive(text)

    def send(self, text):
        """Send without waiting, so several Edax processes can think at once."""
        self.last = text
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()

    def receive(self, text=None):
        """Read the answer to the last command, without the leading '='."""
        text = text or self.last
        lines = []

        # A GTP answer is terminated by an empty line.
        while True:
            line = self.proc.stdout.readline()

            if line == "":
                raise RuntimeError(f"Edax stopped while answering '{text}'")

            if line.strip() == "" and lines:
                break

            if line.strip():
                lines.append(line.rstrip("\n"))

        answer = "\n".join(lines)

        # GTP prefixes errors with '?' and success with '='.
        if answer.startswith("?"):
            raise RuntimeError(f"Edax refused '{text}': {answer}")

        return answer[1:].strip()

    def close(self):
        """Tell Edax to quit."""
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def show_board(env):
    """Print the board as Edax draws it (mirrored). X = black, O = white."""
    black, white = int(env.black[0]), int(env.white[0])
    print("  a b c d e f g h")

    for row in range(8):
        cells = []

        for shown_col in range(8):
            sq = row * 8 + (7 - shown_col)

            if (black >> sq) & 1:
                cells.append("X")
            elif (white >> sq) & 1:
                cells.append("O")
            else:
                cells.append("-")

        print(f"{row + 1} " + " ".join(cells))

    print()


def play_game(agent, edax, env, our_colour, random_plies, show):
    """One game. Returns +1 / 0 / -1 for our win / draw / loss."""
    env.reset()
    edax.command("clear_board")
    opening = RandomAgent()
    ply = 0

    while True:
        mover = int(env.side[0])

        if mover == 0:
            colour = "black"
        else:
            colour = "white"

        # Random opening, then the network or Edax depending on whose turn it is.
        # Edax is told about every move it did not choose itself.
        if ply < random_plies:
            action = int(opening(env.obs, env.mask)[0])
            edax.command(f"play {colour} {action_to_name(action)}")
            who = "opening"
        elif mover == our_colour:
            action = int(agent(env.obs, env.mask)[0])
            edax.command(f"play {colour} {action_to_name(action)}")
            who = "network"
        else:
            action = name_to_action(edax.command(f"genmove {colour}"))

            # If Edax's move is illegal by our rules the square translation is
            # broken; better to stop than to play on silently.
            if int(env.mask[0, action]) != 1:
                raise RuntimeError(f"Edax played {action_to_name(action)}, which our board calls illegal")

            who = "Edax"

        env.step(torch.tensor([action], device=env.device))
        ply += 1

        if show:
            print(f"{ply:2d}. {colour} ({who}) plays {action_to_name(action)}")

            if not bool(env.done[0]):
                show_board(env)

        # env.reward is from the last mover's point of view.
        if bool(env.done[0]):
            reward = float(env.reward[0])

            if mover == our_colour:
                ours = reward
            else:
                ours = -reward

            return ours


def main():
    p = argparse.ArgumentParser(description="Play a trained network against Edax")
    p.add_argument("checkpoint", help="a checkpoint file written by tdzero/train.py")
    p.add_argument("--edax", default=DEFAULT_EDAX, help="path of the Edax program")
    p.add_argument("--level", type=int, default=1, help="Edax search depth (higher = stronger)")
    p.add_argument("--games", type=int, default=20, help="number of games (colours alternate)")
    p.add_argument("--random-plies", type=int, default=4, help="random opening moves per game")
    p.add_argument("--show", action="store_true", help="print every move and board (for a live game)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")
    p.add_argument("--seed", type=int, default=759, help="random seed for the openings")
    args = p.parse_args()
    torch.manual_seed(args.seed)

    ckpt = torch.load(args.checkpoint, map_location=args.device)
    net = net_from_checkpoint(ckpt, args.device)
    net.eval()
    agent = NetAgent(net, greedy=True)
    env = OthelloEnv(1, args.device)
    edax = Edax(args.edax, args.level)

    wins = draws = losses = 0

    try:
        # Colours alternate: black in even games, white in odd ones.
        for g in range(args.games):
            our_colour = g % 2
            result = play_game(agent, edax, env, our_colour, args.random_plies, args.show)
            wins += result > 0
            draws += result == 0
            losses += result < 0

            if result > 0:
                word = "won"
            elif result == 0:
                word = "drew"
            else:
                word = "lost"

            if our_colour == 0:
                colour_word = "black"
            else:
                colour_word = "white"

            print(f"game {g + 1:3d}: network was {colour_word} and {word}", flush=True)
    finally:
        edax.close()

    # Score = wins plus half the draws, as a fraction of games.
    score = (wins + 0.5 * draws) / max(args.games, 1)
    print(f"network vs Edax level {args.level}: {wins} wins, {draws} draws, {losses} losses "
          f"in {args.games} games (score {score:.3f})")


if __name__ == "__main__":
    main()
