# test_net.py
#
# Checks the shared network in net.py: shapes, masking, sampling, gradients,
# and CPU/GPU agreement. Uses the GPU when there is one.
#   Run from the project root:  python interface/test_net.py
import sys
import time

import torch

from net import OthelloNet, masked_log_probs, sample_actions, count_parameters
from net import OBS_PLANES, NUM_ACTIONS, PASS_ACTION


def check(ok, what):
    """Print one check and stop at the first failure."""
    if ok:
        print(f"  ok    {what}")
        return
    print(f"  FAIL  {what}")
    sys.exit(1)


def random_masks(n, generator):
    """n random legal-action masks shaped like the ones env.cuh writes: pass is legal only when no square is."""
    squares = torch.rand(n, 64, generator=generator) < 0.15
    none = ~squares.any(dim=1)
    mask = torch.zeros(n, NUM_ACTIONS, dtype=torch.uint8)
    mask[:, :64] = squares.to(torch.uint8)
    mask[:, PASS_ACTION] = none.to(torch.uint8)
    return mask


def main():
    torch.manual_seed(759)
    gen = torch.Generator().manual_seed(759)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = ""
    if device.type == "cuda":
        name = f" ({torch.cuda.get_device_name(0)})"
    print(f"device: {device}" + name)

    print("Check 1: shapes and ranges")
    net = OthelloNet().to(device)
    n = 256
    obs = (torch.rand(n, OBS_PLANES, 8, 8, generator=gen) < 0.3).float().to(device)
    mask = random_masks(n, gen).to(device)
    logits, value = net(obs)
    check(logits.shape == (n, NUM_ACTIONS), "logits have shape [N, 65]")
    check(value.shape == (n,), "value has shape [N]")
    check(bool((value >= -1).all() and (value <= 1).all()), "every value is between -1 and +1")
    print(f"        parameters: {count_parameters(net):,}")

    print("Check 2: masking")
    log_probs = masked_log_probs(logits, mask)
    probs = log_probs.exp()
    illegal = mask == 0
    check(bool((probs[illegal] == 0).all()), "every illegal action has probability exactly 0")
    check(bool(torch.allclose(probs.sum(dim=1), torch.ones(n, device=device), atol=1e-5)),
          "each row sums to 1")
    check(bool((probs[~illegal] > 0).all()), "every legal action has probability above 0")
    only_pass = torch.zeros(4, NUM_ACTIONS, dtype=torch.uint8, device=device)
    only_pass[:, PASS_ACTION] = 1
    pass_probs = masked_log_probs(logits[:4], only_pass).exp()
    check(bool((pass_probs[:, PASS_ACTION] == 1).all()), "when only pass is legal, pass has probability 1")

    print("Check 3: sampling")
    big_logits = logits.repeat(40, 1)
    big_mask = mask.repeat(40, 1)
    actions, _ = sample_actions(big_logits, big_mask)
    picked_legal = big_mask.gather(1, actions.unsqueeze(1)).squeeze(1)
    check(bool((picked_legal == 1).all()), "10,240 sampled actions are all legal")

    # A made-up loss through both heads; the point is that -inf masking leaves every gradient finite.
    print("Check 4: gradients")
    loss = -(log_probs.gather(1, actions[:n].unsqueeze(1)).mean()) + (value ** 2).mean()
    loss.backward()
    grads = [p.grad for p in net.parameters()]
    check(all(g is not None for g in grads), "every weight receives a gradient")
    check(all(bool(torch.isfinite(g).all()) for g in grads),
          "no gradient is infinite or NaN (masking with -inf is safe)")

    print("Check 5: same answer on CPU and GPU")
    if device.type == "cuda":
        net.eval()
        with torch.no_grad():
            g_logits, g_value = net(obs)
            cpu_net = OthelloNet()
            cpu_net.load_state_dict(net.state_dict())
            cpu_net.eval()
            c_logits, c_value = cpu_net(obs.cpu())
        check(bool(torch.allclose(g_logits.cpu(), c_logits, atol=1e-3)), "logits agree to 3 decimal places")
        check(bool(torch.allclose(g_value.cpu(), c_value, atol=1e-3)), "values agree to 3 decimal places")

        print("Speed of one forward pass on the GPU (no gradients):")
        for batch in (4096, 16384, 65536):
            x = (torch.rand(batch, OBS_PLANES, 8, 8, device=device) < 0.3).float()
            with torch.no_grad():
                net(x)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(10):
                    net(x)
                torch.cuda.synchronize()
                ms = (time.perf_counter() - t0) / 10 * 1e3
            print(f"        batch {batch:6d}: {ms:8.2f} ms  ->  {batch / ms * 1e3:.3e} positions/s")
    else:
        print("        skipped (no GPU on this machine)")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
