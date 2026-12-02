# ---------------------------------------------------------------------------
# test_az_gpu.py
#
# Checks the GPU AlphaZero search (az_gpu.py + az_gpu.cu).
#   Run from the project root:  python alphazero/test_az_gpu.py
#
# Needs:  make -C interface libothello_env.so   (or libothello_env_cpu.so)
#         make -C alphazero libaz.so libaz_gpu.so   (or libaz_gpu_cpu.so)
#
# On a machine with a GPU it tests the CUDA kernels. Without one it tests the
# same per-game code through the library's plain CPU loop, which checks the
# logic and the Python side but not the kernels themselves.
#
# The main check: from the same positions, with the same network and no noise,
# the GPU search must give EXACTLY the same visit counts as the CPU search in
# az.py (which test_az.py already checks against an exact solver). Both run
# the same mcts.cuh code on the same numbers, so any difference is a bug.
# ---------------------------------------------------------------------------
import os      # file paths
import sys     # to stop with an error code, and to find the other folders

import torch   # tensors

HERE = os.path.dirname(os.path.abspath(__file__))                     # the alphazero/ folder
sys.path.insert(0, HERE)                                              # so "from az import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "interface"))             # so "from net import ..." works
sys.path.insert(0, os.path.join(HERE, "..", "eval"))                  # so "from match import ..." works

from az import BatchedSearch, AlphaZeroAgent             # the CPU search: the reference
from az_gpu import GpuBatchedSearch, GpuAlphaZeroAgent   # the code being tested
from env import OthelloEnv                               # to produce real positions
from net import OthelloNet                               # the shared network (untrained here)
from test_az import endgame_positions, board_from_row, solve, flips   # the exact endgame solver

PASS = 64   # the pass action


def check(ok, what):
    """Print one check and stop the program at the first failure."""
    if ok:                          # the check passed
        print(f"  ok    {what}")    # say so and carry on
        return                      # nothing else to do
    print(f"  FAIL  {what}")        # the check failed: say which one
    sys.exit(1)                     # stop with an error code


def mixed_positions(count, seed):
    """Real positions from every stage of random games: openings, middle games,
    endgames and positions where the player to move must pass."""
    gen = torch.Generator().manual_seed(seed)                   # repeatable random games
    env = OthelloEnv(64, "cpu")                                 # 64 random games side by side (restarting at the end)
    env.reset()                                                 # start them
    seen, passes = [], []                                       # every position, and the must-pass ones

    for _ in range(200):                                        # about three games' worth of moves in each slot
        seen.append(env.obs.clone())                            # keep all 64 current positions
        must_pass = env.mask[:, PASS].bool()                    # no legal square: the player must pass
        passes.extend(env.obs[must_pass].clone())               # keep those separately, so the test surely has some
        env.step(torch.multinomial(env.mask.float(), 1, generator=gen).squeeze(1))   # random legal moves

    allpos = torch.cat(seen)                                    # [200 * 64, 3, 8, 8]
    pick = torch.randperm(len(allpos), generator=gen)[:count - min(len(passes), 20)]   # a random sample...
    out = [allpos[pick]]                                        # ...of every stage
    if passes:                                                  # plus up to 20 must-pass positions
        out.append(torch.stack(passes[:20]))                    # added at the end
    return torch.cat(out)                                       # exactly 'count' positions (if passes were found)


def legal_actions(obs):
    """[n, 65] True where an action is legal, read from plane 2 (pass is legal when no square is)."""
    squares = obs[:, 2].reshape(-1, 64) > 0.5                   # plane 2: the mover's legal squares
    return torch.cat([squares, ~squares.any(dim=1, keepdim=True)], dim=1)   # plus pass


def finished_position():
    """A position where the game is over: the board is full."""
    obs = torch.zeros(1, 3, 8, 8)                               # one position
    obs[0, 0].view(64)[:40] = 1                                 # the mover owns 40 squares
    obs[0, 1].view(64)[40:] = 1                                 # the other player owns the other 24
    return obs                                                  # (plane 2, the legal moves, stays empty)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"     # test the kernels when there is a GPU
    torch.backends.cudnn.deterministic = True                   # the network gives the same answer for the same input
    torch.backends.cudnn.benchmark = False                      # every time (needed for an EXACT comparison)
    torch.manual_seed(759)                                      # same network weights every run
    # an UNTRAINED network: its priors and values are noise, which makes the trees bushy and the test harder
    net = OthelloNet().to(device).eval()
    if device == "cuda":                                        # a GPU: the kernels are tested
        note = ""                                               # nothing to add
    else:                                                       # no GPU: the plain CPU loop is tested
        note = " (no GPU here: this tests the shared logic, not the CUDA kernels)"   # say so
    print(f"Testing on {device}" + note)                        # heading

    # ------------------------------------------------------------------
    print("Check 1: same answer as the CPU search")             # heading
    # 300 games: NOT a multiple of 128, so the last block has spare threads
    positions = torch.cat([mixed_positions(299, 1), finished_position()])
    # how many of the positions (apart from the finished one at the end) are must-pass
    n_pass = int(sum(positions[i, 2].sum() == 0 and i < len(positions) - 1
                     for i in range(len(positions))))
    print(f"        {len(positions)} positions, {n_pass} of them must-pass, 1 finished game")   # the mix
    check(n_pass > 0, "the test positions include must-pass positions")   # the hard case is covered
    for sims in (1, 8, 32, 100):                                # from tiny trees to deep ones
        cpu = BatchedSearch(net, len(positions), sims, device).run(positions)      # the reference answer
        gpu = GpuBatchedSearch(net, len(positions), sims, device).run(positions)   # the answer being tested
        differ = int((cpu != gpu.cpu()).any(dim=1).sum())       # games whose visit counts differ at all
        # not a single game may differ
        check(differ == 0, f"{sims:3d} simulations: identical visit counts in all {len(positions)} games")

    # ------------------------------------------------------------------
    print("Check 2: special positions")                         # heading
    search = GpuBatchedSearch(net, len(positions), 32, device)  # one set of trees
    visits = search.run(positions).cpu()                        # 32 simulations from every position
    is_pass = positions[:-1, 2].sum(dim=(1, 2)) == 0            # must-pass rows (the last row is the finished game)
    # every simulation of a must-pass position goes through the pass action
    check(bool((visits[:-1][is_pass, PASS] == 32).all()), "a must-pass position puts all 32 visits on pass")
    check(bool((visits[-1] == 0).all()), "a finished game gets no visits (nothing to search)")   # nothing
    # the answer is not copied to the CPU
    check(search.visits.device.type == torch.device(device).type, "the answer stays on the search's device")

    # ------------------------------------------------------------------
    print("Check 3: the same trees reused for a new search")    # heading
    other = mixed_positions(len(positions), 2)                  # different positions, same number of games
    again = search.run(other).cpu()                             # second search with the SAME trees
    fresh = BatchedSearch(net, len(other), 32, device).run(other)   # a brand-new CPU search
    # the old trees must leave no trace
    check(bool((again == fresh).all()),
          "a second search starts from clean trees (same answer as a fresh CPU search)")

    # ------------------------------------------------------------------
    print("Check 4: with root noise (self-play)")               # heading
    nonterm = other                                             # mixed_positions never returns finished games
    noisy = GpuBatchedSearch(net, len(nonterm), 32, device).run(nonterm, add_noise=True).cpu()   # with noise
    legal = legal_actions(nonterm)                              # where visits may go
    check(bool((noisy.sum(dim=1) == 32).all()), "every root has exactly 32 visits")   # one per simulation
    check(bool((noisy[~legal] == 0).all()), "no visits on illegal actions")   # the noise stays on legal actions
    plain = GpuBatchedSearch(net, len(nonterm), 32, device).run(nonterm).cpu()   # the same search without noise
    check(bool((noisy != plain).any()), "the noise changes some searches (it is really applied)")   # a difference

    # ------------------------------------------------------------------
    print("Check 5: near the end of the game, it plays as well as an exact solver")   # heading
    ends = endgame_positions(64, 5, 759)                        # 64 positions with at most 5 empty squares
    v = GpuBatchedSearch(net, len(ends), 400, device).run(ends).cpu()   # 400 simulations: enough to see every ending
    worse = 0                                                   # positions where the search chose a worse move
    for i in range(len(ends)):                                  # check each one
        me, opp = board_from_row(ends[i])                       # the position as bitboards
        best = solve(me, opp)                                   # the best result available
        a = int(v[i].argmax())                                  # the search's choice
        f = flips(me, opp, a)                                   # what its move flips
        worse += -solve(opp & ~f, me | f | (1 << a)) < best     # did it throw away a better result?
    print(f"        {len(ends)} positions, {worse} where the search chose a worse move")   # the count
    check(worse == 0, "never a worse move than the solver (signs and passes are right on this device)")   # key

    # ------------------------------------------------------------------
    print("Check 6: as an agent")                               # heading
    obs = mixed_positions(100, 3)                               # 100 positions
    mask = legal_actions(obs).to(torch.uint8)                   # the legal actions, as the environment gives them
    a_cpu = AlphaZeroAgent(net, 32, device)(obs, mask)          # the existing agent
    a_gpu = GpuAlphaZeroAgent(net, 32, device)(obs, mask)       # the new one
    # the two agents must agree move for move
    check(bool((a_cpu.cpu() == a_gpu.cpu()).all()),
          "GpuAlphaZeroAgent plays exactly the same moves as AlphaZeroAgent")

    # ------------------------------------------------------------------
    print("Check 7: refuses what it cannot do")                 # heading
    try:                                                        # this must fail
        GpuBatchedSearch(net, 4, 10_000, device)                # far more simulations than a tree has room for
        check(False, "too many simulations is refused")         # reached only if it was accepted
    except ValueError:                                          # it was refused
        check(True, "too many simulations is refused")          # as it should be
    try:                                                        # this must fail too
        GpuBatchedSearch(net, 4, 32, device, board_size=12)     # mcts.cuh is 8 x 8 only
        check(False, "a board size other than 8 is refused")    # reached only if it was accepted
    except ValueError:                                          # it was refused
        check(True, "a board size other than 8 is refused")     # as it should be

    print("\nALL CHECKS PASSED")                                # reached only if nothing failed


if __name__ == "__main__":   # only when run as a program
    main()                   # run the checks
