# ---------------------------------------------------------------------------
# test_az_n.py
#
# Checks the S x S search (mcts_n.cuh) through az.py.
#   Run from the project root:  python alphazero/test_az_n.py
#
#   1. On 8 x 8 it must give exactly the same visit counts as Jeffrey's search
#      (mcts.cuh), position for position, with the same network.
#   2. On 10 x 10 and 12 x 12 every simulation must be counted at the root,
#      only legal moves may be visited, and as an agent it must finish games.
# ---------------------------------------------------------------------------
import os      # file paths
import sys     # to stop with an error code, and to find the other folders

import torch   # tensors

HERE = os.path.dirname(os.path.abspath(__file__))                     # the alphazero/ folder
sys.path.insert(0, HERE)                                              # so "from az import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "interface"))             # so "from net import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "eval"))                  # so "from match import ..." works

from az import BatchedSearch, AlphaZeroAgent   # the code being tested
from env import OthelloEnv                     # positions to search from
from net import OthelloNet                     # the shared network (untrained here)
from match import RandomAgent, play_match      # for the agent check


def check(ok, what):
    """Print one check and stop the program at the first failure."""
    if ok:                          # the check passed
        print(f"  ok    {what}")    # say so and carry on
        return                      # nothing else to do
    print(f"  FAIL  {what}")        # the check failed: say which one
    sys.exit(1)                     # stop with an error code


def positions(n, size, plies, seed):
    """n positions reached by random moves from the start (a different number of moves per game)."""
    gen = torch.Generator().manual_seed(seed)                         # repeatable random moves
    env = OthelloEnv(n, "cpu", board_size=size)                       # n games
    env.reset()                                                       # at the start
    snapshots = []                                                    # positions collected along the way
    for t in range(plies):                                            # play random moves
        env.step(torch.multinomial(env.mask.float(), 1, generator=gen).squeeze(1))   # one move in every game
        snapshots.append(env.obs.clone())                             # remember every position
    pick = torch.randint(0, plies, (n,), generator=gen)               # a different depth for each game
    return torch.stack([snapshots[pick[i]][i] for i in range(n)])     # one position per game


def main():
    torch.manual_seed(759)                                            # same network weights every run
    device = "cuda" if torch.cuda.is_available() else "cpu"           # use the GPU if there is one
    print(f"device: {device}")                                        # say which

    print("Check 1: on 8 x 8 the S x S search matches Jeffrey's search exactly")   # heading
    net = OthelloNet().to(device).eval()                              # an untrained 8 x 8 network
    obs = positions(256, 8, 50, 1)                                    # 256 positions from all stages of the game
    a = BatchedSearch(net, 256, 100, device).run(obs)                 # Jeffrey's trees (mcts.cuh)
    b = BatchedSearch(net, 256, 100, device, generic=True).run(obs)   # the S x S trees (mcts_n.cuh)
    check(torch.equal(a, b), "identical visit counts for 256 positions x 100 simulations")   # must match

    print("Check 2: bigger boards")                                   # heading
    for S in (10, 12):                                                # the long-game sizes
        netS = OthelloNet(board_size=S).to(device).eval()             # an untrained network for this size
        obs = positions(128, S, S * S - 10, 2)                        # positions from all stages of the game
        mask = torch.stack([o[2].flatten() for o in obs]) > 0.5       # legal squares (plane 2 of each position)
        mask = torch.cat([mask, ~mask.any(dim=1, keepdim=True)], dim=1)   # plus pass where no square is legal
        v = BatchedSearch(netS, 128, 64, device, board_size=S).run(obs)   # search every position
        check(bool((v.sum(dim=1) == 64).all()), f"{S} x {S}: every root has exactly 64 visits")   # one per simulation
        check(bool(((v > 0) <= mask).all()), f"{S} x {S}: only legal moves are ever visited")    # never illegal
        r = play_match(AlphaZeroAgent(netS, 16, device), RandomAgent(), 16, device, board_size=S)   # as an agent
        # the result
        print(f"        {S} x {S}: untrained net + 16 simulations vs random: "
              f"{r['wins']}-{r['draws']}-{r['losses']}")
        check(r["games"] == 16, f"{S} x {S}: every game was played to the end")   # it always returned a legal move

    print("\nALL CHECKS PASSED")                                      # reached only if nothing failed


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # run the checks
