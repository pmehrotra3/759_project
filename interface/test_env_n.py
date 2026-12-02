# ---------------------------------------------------------------------------
# test_env_n.py
#
# Checks the S x S engine (othello_n.cuh) through the Python bridge.
#   Run from the project root:  python interface/test_env_n.py
#
#   1. On 8 x 8 it must give exactly the same games as the bitboard engine.
#   2. On every size, the GPU must give exactly the same arrays as the CPU.
#   3. Random games must have the expected lengths, and never an illegal move.
# On a machine without a GPU, part 2 is skipped.
# ---------------------------------------------------------------------------
import sys     # to stop with an error code when a check fails
import time    # timing

import torch   # tensors

from env import OthelloEnv   # the environment being tested


def check(ok, what):
    """Print one check and stop the program at the first failure."""
    if ok:                          # the check passed
        print(f"  ok    {what}")    # say so and carry on
        return                      # nothing else to do
    print(f"  FAIL  {what}")        # the check failed: say which one
    sys.exit(1)                     # stop with an error code


NAMES = ("side", "obs", "mask", "reward", "status")   # the arrays both engines share


def run_pair(a, b, steps, seed):
    """Step two environments with the same random legal actions; return how many arrays ever differed."""
    gen = torch.Generator().manual_seed(seed)                        # same random actions every run
    a.reset()                                                        # start both
    b.reset()                                                        # from the start position
    # Arrays that differed, summed over all steps
    differ = 0

    for _ in range(steps):                                           # play
        # Random legal actions, chosen from a's mask
        act = torch.multinomial(a.mask.cpu().float(), 1, generator=gen).squeeze(1)
        a.step(act.to(a.device))                                     # the same actions...
        b.step(act.to(b.device))                                     # ...for both
        for k in NAMES:                                              # compare every array
            differ += not torch.equal(getattr(a, k).cpu(), getattr(b, k).cpu())   # exactly equal or not

    return differ                                                    # 0 = identical all the way


def main():
    gpu = torch.cuda.is_available()                                  # is there a GPU?

    # Heading
    print("Check 1: on 8 x 8 the S x S engine plays exactly the same games as the bitboard engine")
    d = run_pair(OthelloEnv(1024, "cpu"), OthelloEnv(1024, "cpu", generic=True), 300, 1)   # on the CPU
    # Must match
    check(d == 0, "CPU: identical side, obs, mask, reward and status for 1024 games x 300 steps")
    if gpu:                                                          # and on the GPU
        # Both on the GPU
        d = run_pair(OthelloEnv(1024, "cuda"), OthelloEnv(1024, "cuda", generic=True), 300, 2)
        check(d == 0, "GPU: identical for 1024 games x 300 steps")   # must match

    print("Check 2: GPU and CPU give identical arrays on every board size")   # heading
    for S in (6, 8, 10, 12):                                         # every supported size
        if not gpu:                                                  # no GPU on this machine
            print(f"        {S} x {S}: skipped (no GPU)")            # be clear that it did not run
            continue                                                 # next size
        # CPU vs GPU
        d = run_pair(OthelloEnv(1024, "cpu", board_size=S), OthelloEnv(1024, "cuda", board_size=S), 400, 3)
        check(d == 0, f"{S} x {S}: identical for 1024 games x 400 steps")   # must match

    print("Check 3: random games on each board size")                # heading
    for S in (6, 8, 10, 12):                                         # every supported size
        if gpu:                                                      # there is a GPU
            dev = "cuda"                                             # play there
        else:                                                        # no GPU
            dev = "cpu"                                              # play on the CPU
        env = OthelloEnv(2048, dev, board_size=S, generic=True)      # the S x S engine
        env.reset()                                                  # start
        gen = torch.Generator().manual_seed(4)                       # repeatable random moves
        plies = torch.zeros(2048)                                    # actions so far in each game
        # Finished game lengths, illegal moves seen
        lengths, illegal = [], 0
        t0 = time.time()                                             # time the loop

        for _ in range(4 * S * S):                                   # enough steps for several games per slot
            # Random legal actions
            act = torch.multinomial(env.mask.cpu().float(), 1, generator=gen).squeeze(1)
            env.step(act.to(env.device))                             # play them
            plies += 1                                               # one more action in every game
            done = env.done.cpu()                                    # which games just ended
            lengths += plies[done].tolist()                          # record their lengths
            plies[done] = 0                                          # those slots restarted
            illegal += int(env.illegal.sum())                        # any illegal moves?

        avg = sum(lengths) / len(lengths)                            # average game length
        # Show it
        print(f"        {S:2d} x {S:<2d}: {len(lengths)} games, average {avg:.1f} actions, "
              f"{time.time() - t0:.1f} s")
        # Sensible: no illegal moves, and games about S*S - 4 actions long
        check(illegal == 0 and S * S - 4 <= avg + 2 <= S * S + 10,
              f"{S} x {S}: no illegal moves, games about {S * S - 4} actions long")

    print("\nALL CHECKS PASSED")                                     # reached only if nothing failed


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # run the checks
