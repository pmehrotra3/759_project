# ---------------------------------------------------------------------------
# test_net.py
#
# Checks the shared network in net.py.
#   Run from the project root:  python interface/test_net.py
# It uses the GPU when there is one (on Euler) and the CPU otherwise.
# ---------------------------------------------------------------------------
import sys     # to stop with an error code when a check fails
import time    # to time the forward pass

import torch   # tensors

from net import OthelloNet, masked_log_probs, sample_actions, count_parameters   # the code being tested
from net import OBS_PLANES, NUM_ACTIONS, PASS_ACTION                             # the shared sizes


def check(ok, what):
    """Print one check and stop the program at the first failure."""
    if ok:                          # the check passed
        print(f"  ok    {what}")    # say so and carry on
        return                      # nothing else to do
    print(f"  FAIL  {what}")        # the check failed: say which one
    sys.exit(1)                     # stop with an error code


def random_masks(n, generator):
    """Make n random legal-action masks shaped like the ones env.cuh writes."""
    squares = torch.rand(n, 64, generator=generator) < 0.15          # each square is legal with probability 15%
    none = ~squares.any(dim=1)                                       # rows that ended up with no legal square
    mask = torch.zeros(n, NUM_ACTIONS, dtype=torch.uint8)            # start with everything illegal
    mask[:, :64] = squares.to(torch.uint8)                           # copy in the legal squares
    mask[:, PASS_ACTION] = none.to(torch.uint8)                      # no legal square means pass is the only action
    return mask                                                      # bytes of 0/1, like the environment's mask


def main():
    torch.manual_seed(759)                                           # same random numbers every run
    gen = torch.Generator().manual_seed(759)                         # generator for the test data
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")   # use the GPU if there is one
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))   # say which

    print("Check 1: shapes and ranges")                              # heading
    net = OthelloNet().to(device)                                    # the network with its default size
    n = 256                                                          # batch size for the checks
    obs = (torch.rand(n, OBS_PLANES, 8, 8, generator=gen) < 0.3).float().to(device)   # random 0/1 input planes
    mask = random_masks(n, gen).to(device)                           # random legal-action masks
    logits, value = net(obs)                                         # one forward pass
    check(logits.shape == (n, NUM_ACTIONS), "logits have shape [N, 65]")   # one score per action
    check(value.shape == (n,), "value has shape [N]")                # one value per position
    check(bool((value >= -1).all() and (value <= 1).all()), "every value is between -1 and +1")   # tanh range
    print(f"        parameters: {count_parameters(net):,}")          # how big the network is

    print("Check 2: masking")                                        # heading
    log_probs = masked_log_probs(logits, mask)                       # log-probabilities with illegal actions removed
    probs = log_probs.exp()                                          # turn them into probabilities
    illegal = mask == 0                                              # where actions are not allowed
    check(bool((probs[illegal] == 0).all()), "every illegal action has probability exactly 0")   # the key property
    check(bool(torch.allclose(probs.sum(dim=1), torch.ones(n, device=device), atol=1e-5)), "each row sums to 1")   # a real distribution
    check(bool((probs[~illegal] > 0).all()), "every legal action has probability above 0")   # nothing legal is ruled out
    only_pass = torch.zeros(4, NUM_ACTIONS, dtype=torch.uint8, device=device)   # four rows where nothing is legal...
    only_pass[:, PASS_ACTION] = 1                                    # ...except pass
    pass_probs = masked_log_probs(logits[:4], only_pass).exp()       # mask the first four rows that way
    check(bool((pass_probs[:, PASS_ACTION] == 1).all()), "when only pass is legal, pass has probability 1")   # forced pass

    print("Check 3: sampling")                                       # heading
    big_logits = logits.repeat(40, 1)                                # 10,240 rows of scores
    big_mask = mask.repeat(40, 1)                                    # and their masks
    actions, _ = sample_actions(big_logits, big_mask)                # draw one action per row
    picked_legal = big_mask.gather(1, actions.unsqueeze(1)).squeeze(1)   # look up the mask at each picked action
    check(bool((picked_legal == 1).all()), "10,240 sampled actions are all legal")   # never an illegal pick

    print("Check 4: gradients")                                      # heading
    loss = -(log_probs.gather(1, actions[:n].unsqueeze(1)).mean()) + (value ** 2).mean()   # a made-up loss using both heads
    loss.backward()                                                  # work out the gradients
    grads = [p.grad for p in net.parameters()]                       # the gradient of every weight tensor
    check(all(g is not None for g in grads), "every weight receives a gradient")   # both heads are connected
    check(all(bool(torch.isfinite(g).all()) for g in grads), "no gradient is infinite or NaN (masking with -inf is safe)")   # stable

    print("Check 5: same answer on CPU and GPU")                     # heading
    if device.type == "cuda":                                        # only possible when there is a GPU
        net.eval()                                                   # use the stored normalisation statistics
        with torch.no_grad():                                        # no gradients needed here
            g_logits, g_value = net(obs)                             # forward pass on the GPU
            cpu_net = OthelloNet()                                   # a second copy of the network on the CPU
            cpu_net.load_state_dict(net.state_dict())                # give it the same weights
            cpu_net.eval()                                           # same mode
            c_logits, c_value = cpu_net(obs.cpu())                   # forward pass on the CPU
        check(bool(torch.allclose(g_logits.cpu(), c_logits, atol=1e-3)), "logits agree to 3 decimal places")   # small float differences are normal
        check(bool(torch.allclose(g_value.cpu(), c_value, atol=1e-3)), "values agree to 3 decimal places")     # same for the value

        print("Speed of one forward pass on the GPU (no gradients):")   # heading for the timings
        for batch in (4096, 16384, 65536):                           # a few batch sizes
            x = (torch.rand(batch, OBS_PLANES, 8, 8, device=device) < 0.3).float()   # random input on the GPU
            with torch.no_grad():                                    # inference only
                net(x)                                               # warm-up pass (not timed)
                torch.cuda.synchronize()                             # wait for the GPU to finish
                t0 = time.perf_counter()                             # start timing
                for _ in range(10):                                  # ten passes
                    net(x)                                           # forward
                torch.cuda.synchronize()                             # wait for the GPU to finish
                ms = (time.perf_counter() - t0) / 10 * 1e3           # milliseconds per pass
            print(f"        batch {batch:6d}: {ms:8.2f} ms  ->  {batch / ms * 1e3:.3e} positions/s")   # one line per batch size
    else:                                                            # no GPU on this machine
        print("        skipped (no GPU on this machine)")            # be clear that it did not run

    print("\nALL CHECKS PASSED")                                     # reached only if nothing failed


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # run the checks
