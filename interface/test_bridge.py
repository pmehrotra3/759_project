# ---------------------------------------------------------------------------
# test_bridge.py
#
# Checks the bridge between PyTorch and the CUDA game environment (env.py +
# env_lib.cu).
#   Run from the project root:  python interface/test_bridge.py
# On a machine without a GPU only the CPU checks run.
# ---------------------------------------------------------------------------
import sys     # to stop with an error code when a check fails
import time    # to time the full loop

import torch   # tensors

from env import OthelloEnv                          # the bridge being tested
from net import OthelloNet, sample_actions          # the shared network and its sampler


def check(ok, what):
    """Print one check and stop the program at the first failure."""
    if ok:                          # the check passed
        print(f"  ok    {what}")    # say so and carry on
        return                      # nothing else to do
    print(f"  FAIL  {what}")        # the check failed: say which one
    sys.exit(1)                     # stop with an error code


def random_legal_actions(mask, generator):
    """Pick one legal action per game, uniformly at random, from a 0/1 mask."""
    # Every legal action is equally likely
    return torch.multinomial(mask.float(), 1, generator=generator).squeeze(1)


def cpu_checks():
    """The bridge with the games in normal CPU memory."""
    print("Check 1: the bridge on the CPU")                            # heading
    gen = torch.Generator().manual_seed(759)                           # same random numbers every run
    env = OthelloEnv(2048, "cpu")                                      # 2,048 games on the CPU
    env.reset()                                                        # every game at the start position
    opening = torch.zeros(65, dtype=torch.uint8)                       # the mask we expect at the start
    opening[[20, 29, 34, 43]] = 1                                      # the four opening moves
    # reset wrote into the tensor
    check(bool((env.mask == opening).all()), "after reset every mask shows the 4 opening moves")
    # obs too
    check(bool((env.obs.sum(dim=(2, 3)) == torch.tensor([2.0, 2.0, 4.0])).all()),
          "obs planes hold 2 discs, 2 discs, 4 legal moves")

    finished, illegal = 0, 0                                           # things we count along the way
    for _ in range(200):                                               # play 200 steps
        env.step(random_legal_actions(env.mask, gen))                  # one random legal action per game
        finished += int(env.done.sum())                                # games that ended on this step
        illegal += int(env.illegal.sum())                              # actions that had to be replaced
    print(f"        games finished: {finished}, illegal actions: {illegal}")   # what was covered
    check(finished > 0 and illegal == 0, "games finish and legal actions are accepted")   # sensible behaviour
    # Needed for sampling
    check(bool((env.mask.sum(dim=1) > 0).all()), "every game always has at least one legal action")


def gpu_checks():
    """The bridge with the games in GPU memory owned by PyTorch."""
    dev = torch.device("cuda")                                         # the GPU
    print(f"GPU: {torch.cuda.get_device_name(0)}")                     # say which one

    print("Check 2: GPU kernels write into PyTorch tensors, and match the CPU")   # heading
    gen = torch.Generator().manual_seed(759)                           # same random numbers every run
    n, steps = 4096, 300                                               # size of the comparison
    cpu_env = OthelloEnv(n, "cpu")                                     # the reference games on the CPU
    gpu_env = OthelloEnv(n, dev)                                       # the same games on the GPU
    address_before = gpu_env.obs.data_ptr()                            # where the obs tensor's memory is
    cpu_env.reset()                                                    # restart on the CPU
    gpu_env.reset()                                                    # restart on the GPU
    names = ("black", "white", "side", "obs", "mask", "reward", "status")   # the seven arrays to compare
    bad = None                                                         # first (step, array) that differed
    finished = 0                                                       # finished games along the way
    for t in range(steps + 1):                                         # t = 0 compares the reset itself
        if t > 0:                                                      # from step 1 on: pick actions and step
            # Choose on the CPU so both sides get the same actions
            actions = random_legal_actions(cpu_env.mask, gen)
            cpu_env.step(actions)                                      # CPU step
            gpu_env.step(actions.to(dev))                              # GPU step with the same actions
            finished += int(cpu_env.done.sum())                        # count finished games
        for name in names:                                             # compare every array
            # GPU copy back, compare exactly
            if not torch.equal(getattr(gpu_env, name).cpu(), getattr(cpu_env, name)):
                bad = bad or (t, name)                                 # remember the first difference
        if bad:                                                        # something differed
            break                                                      # no point going on
    print(f"        {n} games x {steps} steps, {finished} games finished")   # what was covered
    # Added to the message when something differed
    detail = ""
    if bad:                                                            # there was a difference
        detail = f" (first difference: {bad})"                         # say where
    # The main result
    check(bad is None, "all 7 tensors are identical on GPU and CPU after every step" + detail)
    # Zero copy
    check(gpu_env.obs.data_ptr() == address_before and gpu_env.obs.is_cuda,
          "obs is still the same GPU memory: updated in place, never copied")

    print("Check 3: the full loop on the GPU: network -> sample -> step")   # heading
    # Same network weights and samples every run
    torch.manual_seed(759)
    n, steps = 16384, 100                                              # size of the run
    env = OthelloEnv(n, dev)                                           # the games
    net = OthelloNet().to(dev).eval()                                  # the shared network, in inference mode
    env.reset()                                                        # every game at the start position
    # Running count of illegal actions, kept on the GPU
    illegal = torch.zeros((), dtype=torch.int64, device=dev)
    # Running count of finished games, kept on the GPU
    finished = torch.zeros((), dtype=torch.int64, device=dev)
    # Time spent in the network and in the game
    net_ms, step_ms = 0.0, 0.0
    with torch.no_grad():                                              # playing only, no learning here
        logits, _ = net(env.obs)                                       # warm-up pass (not timed)
        torch.cuda.synchronize()                                       # wait for the GPU
        t_start = time.perf_counter()                                  # start the overall timer
        for _ in range(steps):                                         # the loop that self-play will use
            t0 = time.perf_counter()                                   # start timing the network part
            # The network reads the positions straight from GPU memory
            logits, _ = net(env.obs)
            actions, _ = sample_actions(logits, env.mask)              # pick one legal action per game
            # Wait, only so that the two parts can be timed separately
            torch.cuda.synchronize()
            t1 = time.perf_counter()                                   # network part done
            # Our kernel moves every game, writing obs and mask in place
            env.step(actions)
            torch.cuda.synchronize()                                   # wait, only for the timing
            t2 = time.perf_counter()                                   # game part done
            net_ms += (t1 - t0) * 1e3                                  # add up the network time
            step_ms += (t2 - t1) * 1e3                                 # add up the game time
            # Count replaced actions (stays on the GPU)
            illegal += env.illegal.sum()
            # Count finished games (stays on the GPU)
            finished += env.done.sum()
        total_s = time.perf_counter() - t_start                        # overall time
    # Throughput of the whole loop
    print(f"        {n} games x {steps} steps: {n * steps / total_s:.3e} game-steps/s")
    # Where the time goes
    print(f"        per step: network + sampling {net_ms / steps:.2f} ms, "
          f"game kernel {step_ms / steps:.3f} ms")
    print(f"        games finished: {int(finished)}, illegal actions: {int(illegal)}")   # what happened
    # The ordering is right
    check(int(illegal) == 0, "the network never played an illegal action (mask and actions were in sync)")
    check(int(finished) > 0, "games ran to the end")                   # 100 steps is more than one game

    print("Check 4: the same loop with no waiting in between (how training will run)")   # heading
    env.reset()                                                        # start again
    illegal.zero_()                                                    # reset the counter
    with torch.no_grad():                                              # playing only
        torch.cuda.synchronize()                                       # start from an idle GPU
        t_start = time.perf_counter()                                  # start the timer
        # Same loop, but nothing waits for the GPU
        for _ in range(steps):
            logits, _ = net(env.obs)                                   # queue the forward pass
            actions, _ = sample_actions(logits, env.mask)              # queue the sampling
            # Queue our kernel right behind it on the same stream
            env.step(actions)
            illegal += env.illegal.sum()                               # queue the count
        torch.cuda.synchronize()                                       # wait once, at the very end
        total_s = time.perf_counter() - t_start                        # overall time
    # Throughput without the waits
    print(f"        {n} games x {steps} steps: {n * steps / total_s:.3e} game-steps/s")
    # Stream ordering holds
    check(int(illegal) == 0, "still no illegal actions: our kernel runs in order with PyTorch's work")


def main():
    cpu_checks()                                                       # always run the CPU checks
    if torch.cuda.is_available():                                      # there is a GPU (Euler)
        gpu_checks()                                                   # run the GPU checks too
    else:                                                              # no GPU (laptop)
        print("Checks 2-4: skipped (no GPU on this machine)")          # be clear that they did not run
    print("\nALL CHECKS PASSED")                                       # reached only if nothing failed


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # run the checks
