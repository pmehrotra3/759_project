# ---------------------------------------------------------------------------
# test_targets.py
#
# Checks the n-step and TD(lambda) targets in targets.py, and the fact about the game they
# rely on (the player to move switches on every step, also on a pass).
#   Run from the project root:  python tdzero/test_targets.py
# Uses the GPU for the game check when there is one, the CPU otherwise.
# ---------------------------------------------------------------------------
import os                                           # file paths
# To stop with an error code, and to find the interface folder
import sys

import torch                                        # tensors

# So "from env import ..." works
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "interface"))

from env import OthelloEnv                          # the game environment
from targets import n_step_targets, lambda_targets  # the code being tested


def check(ok, what):
    """Print one check and stop the program at the first failure."""
    if ok:                                                        # the check passed
        print(f"  ok    {what}")                                  # say so and carry on
        return                                                    # nothing else to do
    print(f"  FAIL  {what}")                                      # the check failed: say which one
    sys.exit(1)                                                   # stop with an error code


def slow_targets(values, rewards, dones, last_value, n):
    """The same targets written out the slow, obvious way, straight from the definition."""
    steps, games = values.shape                         # T steps, N games
    out = torch.zeros(steps, games)                     # one target per step and game
    for g in range(games):                              # one game slot at a time
        for t in range(steps):                          # one step at a time
            sign = 1.0                                  # +1 while we look at the mover's own turn
            target = None                               # not known yet
            for k in range(n):                          # look ahead step by step
                if t + k >= steps:                      # ran off the end of the rollout
                    break                               # stop looking
                if dones[t + k, g]:                     # the game ended on step t+k
                    # Real result, turned to step t's point of view
                    target = sign * float(rewards[t + k, g])
                    break                               # nothing after the end of the game matters
                # One step further on, the other player is to move
                sign = -sign

            if target is None:                          # the game did not end within the look-ahead
                reach = min(t + n, steps)               # the furthest position we can look at
                if reach == steps:                      # that is the position after the last step
                    estimate = float(last_value[g])     # the critic's estimate there
                else:                                   # a position inside the rollout
                    estimate = float(values[reach, g])  # the critic's estimate of that step
                target = ((-1.0) ** (reach - t)) * estimate   # turned to step t's point of view
            out[t, g] = target                          # store it

    return out                                          # all the targets


def main():
    torch.manual_seed(759)                                    # same random numbers every run

    print("Check 1: hand-made cases (one game, 6 steps, n = 3)")   # heading
    values = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]])   # V(s_0) .. V(s_5)
    last = torch.tensor([0.7])                                # V(s_6)
    none = torch.zeros(6, 1, dtype=torch.bool)                # no game ends
    zero = torch.zeros(6, 1)                                  # so there are no rewards
    t = n_step_targets(values, zero, none, last, n=3)[:, 0]   # targets when nothing ends
    # Full look-ahead
    check(torch.allclose(t[:3], torch.tensor([-0.4, -0.5, -0.6])),
          "no game end: target[t] = -V(s_{t+3})  (3 sign flips)")
    # Shortened look-ahead
    check(torch.allclose(t[3:], torch.tensor([-0.7, 0.7, -0.7])),
          "near the end: -V(s_6), +V(s_6), -V(s_6) for 3, 2, 1 steps ahead")

    dones = none.clone()                                      # now let the game end...
    rewards = zero.clone()                                    # ...with a result
    dones[3, 0] = True                                        # the game ends ON step 3
    # And the player who moved at step 3 won
    rewards[3, 0] = 1.0
    t = n_step_targets(values, rewards, dones, last, n=3)[:, 0]   # targets with that ending
    # k = 0
    check(float(t[3]) == 1.0, "the step that ended the game: target = +result (that mover won)")
    # k = 1
    check(float(t[2]) == -1.0, "one step earlier: target = -result (the other player's move)")
    # k = 2
    check(float(t[1]) == 1.0, "two steps earlier: target = +result (same player as the winner)")
    # Bootstrap
    check(abs(float(t[0]) - (-0.4)) < 1e-6,
          "three steps earlier: the end is out of reach, target = -V(s_3)")
    # No leak across games
    check(abs(float(t[4]) - 0.7) < 1e-6 and abs(float(t[5]) - (-0.7)) < 1e-6,
          "steps after the end belong to the NEW game and never see the old result")

    print("Check 2: random data against the slow, obvious version")   # heading
    for n in (1, 2, 3, 5):                                    # several look-ahead lengths
        steps, games = 12, 64                                 # size of the random rollout
        values = torch.rand(steps, games) * 2 - 1             # random estimates in -1..+1
        last = torch.rand(games) * 2 - 1                      # random final estimates
        dones = torch.rand(steps, games) < 0.15               # games end on about 15% of the steps
        # -1, 0 or +1 where a game ended, 0 elsewhere
        rewards = torch.where(dones, torch.randint(-1, 2, (steps, games)).float(),
                              torch.zeros(steps, games))
        fast = n_step_targets(values, rewards, dones, last, n=n)   # the real function
        slow = slow_targets(values, rewards, dones, last, n)  # the reference
        # Must agree everywhere
        check(torch.allclose(fast, slow, atol=1e-6),
              f"n = {n}: identical to the reference on {steps * games} targets")

    print("Check 2b: TD(lambda) = weighted average of the 1-, 2- and 3-step targets")   # heading
    steps, games = 12, 64                                     # size of the random rollout
    values = torch.rand(steps, games) * 2 - 1                 # random estimates in -1..+1
    last = torch.rand(games) * 2 - 1                          # random final estimates
    dones = torch.rand(steps, games) < 0.15                   # games end on about 15% of the steps
    # Results where a game ended, 0 elsewhere
    rewards = torch.where(dones, torch.randint(-1, 2, (steps, games)).float(),
                          torch.zeros(steps, games))
    # The 1-, 2- and 3-step targets, the slow way
    g = [slow_targets(values, rewards, dones, last, k) for k in (1, 2, 3)]
    for lam in (0.0, 0.5, 0.8, 1.0):                          # several settings
        # The TD(lambda) formula written out
        expect = (1 - lam) * g[0] + (1 - lam) * lam * g[1] + lam * lam * g[2]
        got = lambda_targets(values, rewards, dones, last, n=3, lam=lam)   # the real function
        # Must agree
        check(torch.allclose(got, expect, atol=1e-6),
              f"lambda = {lam}: matches (1-l)G1 + (1-l)l G2 + l^2 G3")
    got = lambda_targets(values, rewards, dones, last, n=3, mode="mean")   # the plain average
    # Must agree
    check(torch.allclose(got, (g[0] + g[1] + g[2]) / 3, atol=1e-6),
          "mode mean: matches (G1 + G2 + G3) / 3")
    # Consistent with before: lambda = 1 is the old 3-step target
    check(torch.allclose(lambda_targets(values, rewards, dones, last, n=3, lam=1.0),
                         n_step_targets(values, rewards, dones, last, n=3), atol=1e-6),
          "lambda = 1 is the old 3-step target")

    # A tiny hand case: one game, 4 steps, nothing ends
    one = torch.tensor([[0.1], [0.2], [0.3], [0.4]])
    # Its target at step 0
    t = lambda_targets(one, torch.zeros(4, 1), torch.zeros(4, 1, dtype=torch.bool),
                       torch.tensor([0.5]), n=3, lam=0.5)[0, 0]
    # The signs flip at every step
    check(abs(float(t) - (0.5 * -0.2 + 0.25 * 0.3 + 0.25 * -0.4)) < 1e-6,
          "hand case: 0.5*(-V1) + 0.25*(+V2) + 0.25*(-V3)")

    # Heading
    print("Check 3: in the real game, the player to move switches on every step, also on a pass")
    device = "cuda" if torch.cuda.is_available() else "cpu"   # use the GPU if there is one
    gen = torch.Generator().manual_seed(759)                  # generator for the random moves
    env = OthelloEnv(2048, device)                            # 2,048 games
    env.reset()                                               # start positions
    steps_checked, passes, finished, same_side = 0, 0, 0, 0   # things we count
    # Becomes False if a reward looks wrong
    reward_ok = True
    # 150 steps: every game ends at least once
    for _ in range(150):
        side_before = env.side.clone()                        # who is to move before the step
        # Legal actions (on the CPU, for the random picks)
        mask = env.mask.cpu()
        # One random legal action per game
        actions = torch.multinomial(mask.float(), 1, generator=gen).squeeze(1).to(device)
        env.step(actions)                                     # play them
        going = ~env.done                                     # games that did not end on this step
        # Games still going where the mover did NOT switch
        same_side += int((env.side[going] == side_before[going]).sum())
        steps_checked += int(going.sum())                     # how many such steps we looked at
        passes += int((actions == 64).sum())                  # how many of the actions were passes
        finished += int(env.done.sum())                       # how many games ended
        # No reward in the middle of a game
        reward_ok = reward_ok and bool((env.reward[going] == 0).all())
        # Results are -1, 0 or +1
        reward_ok = reward_ok and bool(env.reward[env.done].abs().le(1).all())
    # What was covered
    print(f"        device {device}: {steps_checked} steps checked, {passes} of them passes, "
          f"{finished} games finished")
    # The hard cases happened
    check(passes > 0 and finished > 0, "the run included passes and finished games")
    # This is what makes (-1)^k right
    check(same_side == 0, "the player to move switched on every single step, including every pass")
    # No intermediate rewards
    check(reward_ok, "rewards are 0 during a game and -1, 0 or +1 when it ends")

    print("\nALL CHECKS PASSED")                              # reached only if nothing failed


if __name__ == "__main__":                          # only when run as a program, not when imported
    main()                                          # run the checks
