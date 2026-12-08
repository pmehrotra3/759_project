# test_bridge.py
#
# Checks the bridge between PyTorch and the CUDA environment (env.py + env_lib.cu).
#   Run from the project root:  python interface/test_bridge.py
# Without a GPU only the CPU check runs.
import sys
import time

import torch

from env import OthelloEnv
from net import OthelloNet, sample_actions


def check(ok, what):
    """Print one check and stop at the first failure."""
    if ok:
        print(f"  ok    {what}")
        return
    print(f"  FAIL  {what}")
    sys.exit(1)


def random_legal_actions(mask, generator):
    """One uniformly random legal action per game."""
    return torch.multinomial(mask.float(), 1, generator=generator).squeeze(1)


def cpu_checks():
    """The bridge with the games in CPU memory."""
    print("Check 1: the bridge on the CPU")
    gen = torch.Generator().manual_seed(759)
    env = OthelloEnv(2048, "cpu")
    env.reset()
    opening = torch.zeros(65, dtype=torch.uint8)
    opening[[20, 29, 34, 43]] = 1
    check(bool((env.mask == opening).all()), "after reset every mask shows the 4 opening moves")
    check(bool((env.obs.sum(dim=(2, 3)) == torch.tensor([2.0, 2.0, 4.0])).all()),
          "obs planes hold 2 discs, 2 discs, 4 legal moves")

    finished, illegal = 0, 0
    for _ in range(200):
        env.step(random_legal_actions(env.mask, gen))
        finished += int(env.done.sum())
        illegal += int(env.illegal.sum())
    print(f"        games finished: {finished}, illegal actions: {illegal}")
    check(finished > 0 and illegal == 0, "games finish and legal actions are accepted")
    check(bool((env.mask.sum(dim=1) > 0).all()), "every game always has at least one legal action")


def gpu_checks():
    """The bridge with the games in GPU memory owned by PyTorch."""
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Same actions on both sides; every array must match exactly after every step.
    print("Check 2: GPU kernels write into PyTorch tensors, and match the CPU")
    gen = torch.Generator().manual_seed(759)
    n, steps = 4096, 300
    cpu_env = OthelloEnv(n, "cpu")
    gpu_env = OthelloEnv(n, dev)
    address_before = gpu_env.obs.data_ptr()
    cpu_env.reset()
    gpu_env.reset()
    names = ("black", "white", "side", "obs", "mask", "reward", "status")
    bad = None
    finished = 0
    for t in range(steps + 1):
        if t > 0:
            actions = random_legal_actions(cpu_env.mask, gen)
            cpu_env.step(actions)
            gpu_env.step(actions.to(dev))
            finished += int(cpu_env.done.sum())
        for name in names:
            if not torch.equal(getattr(gpu_env, name).cpu(), getattr(cpu_env, name)):
                bad = bad or (t, name)
        if bad:
            break
    print(f"        {n} games x {steps} steps, {finished} games finished")
    detail = ""
    if bad:
        detail = f" (first difference: {bad})"
    check(bad is None, "all 7 tensors are identical on GPU and CPU after every step" + detail)
    check(gpu_env.obs.data_ptr() == address_before and gpu_env.obs.is_cuda,
          "obs is still the same GPU memory: updated in place, never copied")

    # The synchronize() calls are only there to time the two halves separately.
    print("Check 3: the full loop on the GPU: network -> sample -> step")
    torch.manual_seed(759)
    n, steps = 16384, 100
    env = OthelloEnv(n, dev)
    net = OthelloNet().to(dev).eval()
    env.reset()
    illegal = torch.zeros((), dtype=torch.int64, device=dev)
    finished = torch.zeros((), dtype=torch.int64, device=dev)
    net_ms, step_ms = 0.0, 0.0
    with torch.no_grad():
        logits, _ = net(env.obs)
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(steps):
            t0 = time.perf_counter()
            logits, _ = net(env.obs)
            actions, _ = sample_actions(logits, env.mask)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            env.step(actions)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            net_ms += (t1 - t0) * 1e3
            step_ms += (t2 - t1) * 1e3
            illegal += env.illegal.sum()
            finished += env.done.sum()
        total_s = time.perf_counter() - t_start
    print(f"        {n} games x {steps} steps: {n * steps / total_s:.3e} game-steps/s")
    print(f"        per step: network + sampling {net_ms / steps:.2f} ms, "
          f"game kernel {step_ms / steps:.3f} ms")
    print(f"        games finished: {int(finished)}, illegal actions: {int(illegal)}")
    check(int(illegal) == 0, "the network never played an illegal action (mask and actions were in sync)")
    check(int(finished) > 0, "games ran to the end")

    # Same loop with no waits: the kernel must stay ordered behind the sampler on PyTorch's stream.
    print("Check 4: the same loop with no waiting in between (how training will run)")
    env.reset()
    illegal.zero_()
    with torch.no_grad():
        torch.cuda.synchronize()
        t_start = time.perf_counter()
        for _ in range(steps):
            logits, _ = net(env.obs)
            actions, _ = sample_actions(logits, env.mask)
            env.step(actions)
            illegal += env.illegal.sum()
        torch.cuda.synchronize()
        total_s = time.perf_counter() - t_start
    print(f"        {n} games x {steps} steps: {n * steps / total_s:.3e} game-steps/s")
    check(int(illegal) == 0, "still no illegal actions: our kernel runs in order with PyTorch's work")


def main():
    cpu_checks()
    if torch.cuda.is_available():
        gpu_checks()
    else:
        print("Checks 2-4: skipped (no GPU on this machine)")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
