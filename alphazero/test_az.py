# ---------------------------------------------------------------------------
# test_az.py
#
# Checks the batched AlphaZero search (az.py + az_lib.cpp).
#   Run from the project root:  python alphazero/test_az.py
#
# The key check: near the end of a game the search can see every way the
# game can finish, so it must choose the same move as an exact solver. If a
# sign were wrong anywhere (the value flips every step, also on a pass), the
# search would pick LOSING moves and this check would fail.
# ---------------------------------------------------------------------------
import os      # file paths
import sys     # to stop with an error code, and to find the other folders
import time    # timing

import torch   # tensors

HERE = os.path.dirname(os.path.abspath(__file__))                     # the alphazero/ folder
sys.path.insert(0, HERE)                                              # so "from az import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "interface"))             # so "from net import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "eval"))                  # so "from match import ..." works

from az import BatchedSearch, AlphaZeroAgent   # the code being tested
from env import OthelloEnv                     # to produce real end-of-game positions
from net import OthelloNet                     # the shared network (untrained here)
from match import RandomAgent, play_match      # for the speed check

FULL = (1 << 64) - 1   # all 64 bits set


def check(ok, what):
    """Print one check and stop the program at the first failure."""
    if ok:                          # the check passed
        print(f"  ok    {what}")    # say so and carry on
        return                      # nothing else to do
    print(f"  FAIL  {what}")        # the check failed: say which one
    sys.exit(1)                     # stop with an error code


# ---- a tiny, slow, exact Othello solver (only used on positions with a few empty squares) ----
SHIFTS = [(1, 0xfefefefefefefefe), (-1, 0x7f7f7f7f7f7f7f7f), (8, FULL), (-8, FULL),   # right, left, down, up
          (9, 0xfefefefefefefefe), (7, 0x7f7f7f7f7f7f7f7f),                            # down-right, down-left
          (-7, 0xfefefefefefefefe), (-9, 0x7f7f7f7f7f7f7f7f)]                          # up-right, up-left


def shift(b, d, edge):
    """Move every bit one step in a direction, dropping bits that would wrap round an edge."""
    if d > 0:                                                   # a positive direction
        moved = b << d                                          # moves the bits up
    else:                                                       # a negative one
        moved = b >> -d                                         # moves them down
    return moved & edge & FULL                                  # same masks as othello.cuh


def flips(me, opp, sq):
    """Discs that flip when 'me' plays on square sq."""
    out = 0                                                     # nothing flips yet
    for d, edge in SHIFTS:                                      # all 8 directions
        line, x = 0, shift(1 << sq, d, edge)                    # walk away from the new disc
        while x & opp:                                          # over the opponent's discs
            line |= x                                           # they would flip...
            x = shift(x, d, edge)                               # ...keep walking
        if x & me:                                              # ...if the line ends on our disc
            out |= line                                         # then they really flip
    return out                                                  # all flipped discs


def moves(me, opp):
    """Legal squares for 'me'."""
    empty = ~(me | opp) & FULL                                  # empty squares
    return [sq for sq in range(64) if (empty >> sq) & 1 and flips(me, opp, sq)]   # empty AND flips something


def solve(me, opp):
    """Exact result for the player to move: +1 win, 0 draw, -1 loss (perfect play by both)."""
    mine = moves(me, opp)                                       # my legal squares
    if not mine:                                                # I cannot move
        if not moves(opp, me):                                  # nor can the other player: game over
            diff = bin(me).count("1") - bin(opp).count("1")     # disc difference from my side
            return (diff > 0) - (diff < 0)                      # +1, 0 or -1
        return -solve(opp, me)                                  # I pass; their best result is my worst

    best = -2                                                   # worse than any real result
    for sq in mine:                                             # try every move
        f = flips(me, opp, sq)                                  # what it flips
        best = max(best, -solve(opp & ~f, me | f | (1 << sq)))  # the other player then moves; flip the sign
    return best                                                 # my best result


def board_from_row(obs_row):
    """Bitboards (mine, theirs) from one row of network input."""
    planes = obs_row.view(3, 64)                                # 3 planes of 64 squares
    me = sum(1 << sq for sq in range(64) if planes[0, sq] > 0.5)   # plane 0: my discs
    opp = sum(1 << sq for sq in range(64) if planes[1, sq] > 0.5)  # plane 1: their discs
    return me, opp                                              # the two bitboards


def endgame_positions(count, max_empty, seed):
    """Real positions from random games with at most max_empty empty squares and at least 2 legal moves."""
    gen = torch.Generator().manual_seed(seed)                   # repeatable random games
    env = OthelloEnv(256, "cpu")                                # 256 random games side by side
    env.reset()                                                 # start them
    found = []                                                  # the positions collected

    for _ in range(4000):                                       # plenty of steps
        filled = env.obs[:, 0].sum(dim=(1, 2)) + env.obs[:, 1].sum(dim=(1, 2))   # discs on each board
        good = (64 - filled <= max_empty) & (env.mask[:, :64].sum(dim=1) >= 2)   # near the end, with a real choice
        for i in torch.nonzero(good).flatten().tolist():        # every such game
            found.append(env.obs[i].clone())                    # keep its position
        if len(found) >= count:                                 # enough
            return torch.stack(found[:count])                   # as one tensor
        env.step(torch.multinomial(env.mask.float(), 1, generator=gen).squeeze(1))   # random legal moves

    return torch.stack(found)                                   # as many as were found


def main():
    torch.manual_seed(759)                                      # same network weights and noise every run
    device = "cuda" if torch.cuda.is_available() else "cpu"     # use the GPU if there is one
    net = OthelloNet().to(device)                               # an UNTRAINED network: its values are noise

    print("Check 1: near the end of the game, the search plays as well as an exact solver")   # heading
    positions = endgame_positions(64, 5, 759)                   # 64 positions with at most 5 empty squares
    search = BatchedSearch(net, len(positions), 400, device)    # 400 simulations: enough to see every ending
    visits = search.run(positions)                              # search all of them at once
    worse = 0                                                   # positions where the search chose a worse move
    for i in range(len(positions)):                             # check each one
        me, opp = board_from_row(positions[i])                  # the position as bitboards
        best = solve(me, opp)                                   # the best result available
        a = int(visits[i].argmax())                             # the search's choice
        f = flips(me, opp, a)                                   # what its move flips
        got = -solve(opp & ~f, me | f | (1 << a))               # the result after that move, with perfect play
        worse += got < best                                     # did it throw away a better result?
    print(f"        {len(positions)} positions, {worse} where the search chose a worse move")   # the count
    # the key property
    check(worse == 0,
          "the search never chooses a worse move than the solver (signs and passes are right)")

    print("Check 2: the visit counts add up")                   # heading
    check(bool((visits.sum(dim=1) == 400).all()), "every root has exactly 400 visits")   # one per simulation

    print("Check 3: as an agent, against a random player")      # heading
    t0 = time.time()                                            # start timing
    r = play_match(AlphaZeroAgent(net, 32, device), RandomAgent(), 128, device)   # untrained net, 32 simulations
    print(f"        untrained net + 32 simulations: {r['wins']} wins, {r['draws']} draws, {r['losses']} losses "
          f"in {time.time() - t0:.1f} s")                       # the result and the time
    check(r["games"] == 128, "every game was played to the end")   # the agent always returned a legal move

    print("\nALL CHECKS PASSED")                                # reached only if nothing failed


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # run the checks
