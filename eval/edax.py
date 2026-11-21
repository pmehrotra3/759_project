# ---------------------------------------------------------------------------
# edax.py
#
# Plays a trained network against Edax, a strong Othello program.
#
#   Run from the project root (Edax must be built first, see run_edax.sh):
#       python eval/edax.py results/tdzero_12345/latest.pt --level 1 --games 20
#       python eval/edax.py results/tdzero_12345/latest.pt --level 4 --games 1 --show
#
# How it works: Edax is started as a separate program and we talk to it in
# "GTP", a simple text protocol: we send "play black d3" to tell it a move and
# "genmove white" to ask for its move. Our own environment keeps track of the
# board; if Edax ever answers with a move our rules call illegal, the program
# stops, so a mistake in translating squares cannot go unnoticed.
#
# Square names: Edax calls the top-left square a1 and starts with black on e4
# and d5. Our board (interface/rules.cuh) starts with black on squares 27 and
# 36, which is the mirror image. Mirroring left-right makes the two agree:
#     Edax column letter = "abcdefgh"[7 - our column],  Edax row number = our row + 1
# ---------------------------------------------------------------------------
import argparse     # command-line options
import os           # file paths
import subprocess   # starting Edax as a separate program
import sys          # to find the interface folder

import torch        # tensors

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the project folder
sys.path.insert(0, os.path.join(ROOT, "interface"))                     # so "from env import ..." works

from env import OthelloEnv                  # our game environment (keeps the board)
from net import OthelloNet                  # the shared network
from match import NetAgent, RandomAgent     # the agent that plays from the network, and a random one

PASS_ACTION = 64                            # our action number for "pass"
DEFAULT_EDAX = os.path.expanduser("~/tools/edax-reversi/bin/lEdax-x86-64-v3")   # where run_edax.sh builds Edax


def action_to_name(action):
    """Our action number (0..63, or 64 for pass) -> the name Edax uses, like 'd3'."""
    if action == PASS_ACTION:                               # a pass
        return "pass"                                       # GTP's word for it
    row, col = divmod(action, 8)                            # our row and column (0 = top, 0 = left)
    return "abcdefgh"[7 - col] + str(row + 1)               # mirrored column letter, row counted from 1


def name_to_action(name):
    """The name Edax uses ('d3', 'D3', 'pass', 'PS') -> our action number."""
    name = name.strip().lower()                             # ignore capitals and spaces
    if name in ("pass", "ps", "pa"):                        # the ways Edax writes a pass
        return PASS_ACTION                                  # our pass action
    col = 7 - "abcdefgh".index(name[0])                     # undo the mirroring of the column
    row = int(name[1]) - 1                                  # rows are counted from 1 in the name
    return row * 8 + col                                    # our square number


class Edax:
    """A running Edax program that we talk to in GTP."""

    def __init__(self, path, level):
        self.proc = subprocess.Popen(                                   # start Edax
            [path, "-gtp", "-l", str(level), "-book-usage", "off", "-n", "1"],   # GTP mode, search depth, no opening book, one thread
            cwd=os.path.dirname(path),                                  # Edax looks for data/eval.dat next to itself
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,              # we write its input and read its output
            stderr=subprocess.DEVNULL, text=True, bufsize=1)            # ignore its log; text mode, one line at a time
        self.command("boardsize 8")                                     # an 8 x 8 board

    def command(self, text):
        """Send one GTP command and return Edax's answer (without the leading '=')."""
        self.send(text)                                                 # send it
        return self.receive(text)                                       # and wait for the answer

    def send(self, text):
        """Send one GTP command without waiting (so several Edax programs can think at the same time)."""
        self.last = text                                                # remember it, for error messages
        self.proc.stdin.write(text + "\n")                              # send the command
        self.proc.stdin.flush()                                         # make sure it leaves our side now

    def receive(self, text=None):
        """Wait for the answer to the last command sent; return it without the leading '='."""
        text = text or self.last                                        # the command this answer belongs to
        lines = []                                                      # the lines of the answer
        while True:                                                     # an answer ends with an empty line
            line = self.proc.stdout.readline()                          # read the next line
            if line == "":                                              # Edax closed its output: it has stopped
                raise RuntimeError(f"Edax stopped while answering '{text}'")   # stop with a clear message
            if line.strip() == "" and lines:                            # the empty line after the answer
                break                                                   # the answer is complete
            if line.strip():                                            # a line with something on it
                lines.append(line.rstrip("\n"))                         # keep it
        answer = "\n".join(lines)                                       # the whole answer
        if answer.startswith("?"):                                      # GTP marks errors with a question mark
            raise RuntimeError(f"Edax refused '{text}': {answer}")      # stop with what it said
        return answer[1:].strip()                                       # drop the '=' and the spaces around the answer

    def close(self):
        """Tell Edax to quit."""
        try:                                                            # it may already have stopped
            self.proc.stdin.write("quit\n")                             # the GTP command to stop
            self.proc.stdin.flush()                                     # send it now
            self.proc.wait(timeout=5)                                   # give it a moment to leave
        except Exception:                                               # anything went wrong
            self.proc.kill()                                            # then stop it the hard way


def show_board(env):
    """Print our board the way Edax draws it (mirrored), X = black, O = white."""
    black, white = int(env.black[0]), int(env.white[0])                 # the two bitboards of the one game
    print("  a b c d e f g h")                                          # column letters
    for row in range(8):                                                # top row first
        cells = []                                                      # the squares of this row
        for shown_col in range(8):                                      # left to right as Edax shows them
            sq = row * 8 + (7 - shown_col)                              # our square behind that position
            cells.append("X" if (black >> sq) & 1 else "O" if (white >> sq) & 1 else "-")   # who is there
        print(f"{row + 1} " + " ".join(cells))                          # the row with its number
    print()                                                             # a blank line after the board


def play_game(agent, edax, env, our_colour, random_plies, show):
    """Play one game. Returns our result: +1 win, 0 draw, -1 loss."""
    env.reset()                                                         # our board at the start position
    edax.command("clear_board")                                         # Edax's board at the start position
    opening = RandomAgent()                                             # plays the random opening moves
    ply = 0                                                             # how many actions have been played
    while True:                                                         # until the game ends
        mover = int(env.side[0])                                        # 0 = black to move, 1 = white to move
        colour = "black" if mover == 0 else "white"                     # the same thing in GTP's words
        if ply < random_plies:                                          # still in the random opening
            action = int(opening(env.obs, env.mask)[0])                 # a random legal move
            edax.command(f"play {colour} {action_to_name(action)}")     # tell Edax about it
            who = "opening"                                             # for the printout
        elif mover == our_colour:                                       # our turn
            action = int(agent(env.obs, env.mask)[0])                   # the network picks
            edax.command(f"play {colour} {action_to_name(action)}")     # tell Edax about it
            who = "network"                                             # for the printout
        else:                                                           # Edax's turn
            action = name_to_action(edax.command(f"genmove {colour}"))  # ask Edax for its move
            if int(env.mask[0, action]) != 1:                           # our rules say that move is not legal
                raise RuntimeError(f"Edax played {action_to_name(action)}, which our board calls illegal")   # the translation is wrong
            who = "Edax"                                                # for the printout
        env.step(torch.tensor([action], device=env.device))             # play the move on our board
        ply += 1                                                        # one more action played
        if show:                                                        # live game for the presentation
            print(f"{ply:2d}. {colour} ({who}) plays {action_to_name(action)}")   # who played what
            if not bool(env.done[0]):                                   # the board was not restarted
                show_board(env)                                         # so draw it
        if bool(env.done[0]):                                           # the game is over (our board has already restarted)
            reward = float(env.reward[0])                               # result seen by the player who just moved
            ours = reward if mover == our_colour else -reward           # the same result seen by us
            return ours                                                 # our result


def main():
    p = argparse.ArgumentParser(description="Play a trained network against Edax")       # the option reader
    p.add_argument("checkpoint", help="a checkpoint file written by tdzero/train.py")     # the network to test
    p.add_argument("--edax", default=DEFAULT_EDAX, help="path of the Edax program")       # where Edax is
    p.add_argument("--level", type=int, default=1, help="Edax search depth (higher = stronger)")   # how hard Edax tries
    p.add_argument("--games", type=int, default=20, help="number of games (colours alternate)")    # how many games
    p.add_argument("--random-plies", type=int, default=4, help="random opening moves per game")    # makes the games differ
    p.add_argument("--show", action="store_true", help="print every move and board (for a live game)")   # presentation mode
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")   # where the network runs
    p.add_argument("--seed", type=int, default=759, help="random seed for the openings")  # repeatable openings
    args = p.parse_args()                                                # read the options
    torch.manual_seed(args.seed)                                         # same openings every run

    ckpt = torch.load(args.checkpoint, map_location=args.device)         # read the checkpoint
    net = OthelloNet(ckpt["channels"], ckpt["blocks"], ckpt.get("board_size", 8)).to(args.device)   # rebuild the network
    net.load_state_dict(ckpt["model"])                                   # with the saved weights
    net.eval()                                                           # playing mode
    agent = NetAgent(net, greedy=True)                                   # always plays its most likely move
    env = OthelloEnv(1, args.device)                                     # one game, to keep track of the board
    edax = Edax(args.edax, args.level)                                   # start Edax

    wins = draws = losses = 0                                            # our results
    try:                                                                 # make sure Edax is closed even if something fails
        for g in range(args.games):                                      # one game at a time
            our_colour = g % 2                                           # black in even games, white in odd games
            result = play_game(agent, edax, env, our_colour, args.random_plies, args.show)   # play it
            wins += result > 0                                           # count a win
            draws += result == 0                                         # count a draw
            losses += result < 0                                         # count a loss
            word = "won" if result > 0 else "drew" if result == 0 else "lost"   # the result in words
            print(f"game {g + 1:3d}: network was {'black' if our_colour == 0 else 'white'} and {word}", flush=True)   # one line per game
    finally:                                                             # whatever happened
        edax.close()                                                     # stop Edax
    score = (wins + 0.5 * draws) / max(args.games, 1)                    # wins + half the draws, as a fraction
    print(f"network vs Edax level {args.level}: {wins} wins, {draws} draws, {losses} losses "
          f"in {args.games} games (score {score:.3f})")                  # the summary line


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # play the match
