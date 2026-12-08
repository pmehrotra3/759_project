# test_env_n.py
#
# Checks the S x S engine (othello_n.cuh) through the Python bridge: on 8 x 8 it
# must match the bitboard engine exactly, GPU must match CPU on every size, and
# random games must have sane lengths with no illegal moves.
#   Run from the project root:  python interface/test_env_n.py
import sys
import time

import torch

from env import OthelloEnv


def check(ok, what):
    """Print one check and stop at the first failure."""
    if ok:
        print(f"  ok    {what}")
        return
    print(f"  FAIL  {what}")
    sys.exit(1)


# The arrays both engines share (the board arrays differ).
NAMES = ("side", "obs", "mask", "reward", "status")


def run_pair(a, b, steps, seed):
    """Step two environments with the same random legal actions; return how many arrays ever differed."""
    gen = torch.Generator().manual_seed(seed)
    a.reset()
    b.reset()
    differ = 0

    for _ in range(steps):
        act = torch.multinomial(a.mask.cpu().float(), 1, generator=gen).squeeze(1)
        a.step(act.to(a.device))
        b.step(act.to(b.device))
        for k in NAMES:
            differ += not torch.equal(getattr(a, k).cpu(), getattr(b, k).cpu())

    return differ


def main():
    gpu = torch.cuda.is_available()

    print("Check 1: on 8 x 8 the S x S engine plays exactly the same games as the bitboard engine")
    d = run_pair(OthelloEnv(1024, "cpu"), OthelloEnv(1024, "cpu", generic=True), 300, 1)
    check(d == 0, "CPU: identical side, obs, mask, reward and status for 1024 games x 300 steps")
    if gpu:
        d = run_pair(OthelloEnv(1024, "cuda"), OthelloEnv(1024, "cuda", generic=True), 300, 2)
        check(d == 0, "GPU: identical for 1024 games x 300 steps")

    print("Check 2: GPU and CPU give identical arrays on every board size")
    for S in (6, 8, 10, 12):
        if not gpu:
            print(f"        {S} x {S}: skipped (no GPU)")
            continue
        d = run_pair(OthelloEnv(1024, "cpu", board_size=S), OthelloEnv(1024, "cuda", board_size=S), 400, 3)
        check(d == 0, f"{S} x {S}: identical for 1024 games x 400 steps")

    print("Check 3: random games on each board size")
    for S in (6, 8, 10, 12):
        if gpu:
            dev = "cuda"
        else:
            dev = "cpu"
        env = OthelloEnv(2048, dev, board_size=S, generic=True)
        env.reset()
        gen = torch.Generator().manual_seed(4)
        plies = torch.zeros(2048)
        lengths, illegal = [], 0
        t0 = time.time()

        # Finished slots restart inside the kernel, so a slot's ply counter resets when done is set.
        for _ in range(4 * S * S):
            act = torch.multinomial(env.mask.cpu().float(), 1, generator=gen).squeeze(1)
            env.step(act.to(env.device))
            plies += 1
            done = env.done.cpu()
            lengths += plies[done].tolist()
            plies[done] = 0
            illegal += int(env.illegal.sum())

        avg = sum(lengths) / len(lengths)
        print(f"        {S:2d} x {S:<2d}: {len(lengths)} games, average {avg:.1f} actions, "
              f"{time.time() - t0:.1f} s")
        # A game fills about S*S - 4 squares; passes add a few actions on top.
        check(illegal == 0 and S * S - 4 <= avg + 2 <= S * S + 10,
              f"{S} x {S}: no illegal moves, games about {S * S - 4} actions long")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
