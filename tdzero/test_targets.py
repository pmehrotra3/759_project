# ---------------------------------------------------------------------------
# test_targets.py
#
# Checks the n-step and TD(lambda) targets in targets.py, and the fact about the game they
# rely on (the player to move switches on every step, also on a pass).
#   Run from the project root:  python tdzero/test_targets.py
# Uses the GPU for the game check when there is one, the CPU otherwise.
# ---------------------------------------------------------------------------
import os      # file paths
import sys     # to stop with an error code, and to find the interface folder

import torch   # tensors

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "interface"))   # so "from env import ..." works

from env import OthelloEnv              # the game environment
from targets import n_step_targets, lambda_targets   # the code being tested


def check(ok, what):
    """Print one check and stop the program at the first failure."""
    if ok:                          # the check passed
        print(f"  ok    {what}")    # say so and carry on
        return                      # nothing else to do
    print(f"  FAIL  {what}")        # the check failed: say which one
    sys.exit(1)                     # stop with an error code


def slow_targets(values, rewards, dones, last_value, n):
    """The same targets written out the slow, obvious way, straight from the definition."""
    steps, games = values.shape                                    # T steps, N games
    out = torch.zeros(steps, games)                                # one target per step and game
    for g in range(games):                                         # one game slot at a time
        for t in range(steps):                                     # one step at a time
            sign = 1.0                                             # +1 while we look at the mover's own turn
            target = None                                          # not known yet
            for k in range(n):                                     # look ahead step by step
                if t + k >= steps:                                 # ran off the end of the rollout
                    break                                          # stop looking
                if dones[t + k, g]:                                # the game ended on step t+k
                    target = sign * float(rewards[t + k, g])       # real result, turned to step t's point of view
                    break                                          # nothing after the end of the game matters
                sign = -sign                                       # one step further on, the other player is to move
            if target is None:                                     # the game did not end within the look-ahead
                reach = min(t + n, steps)                          # the furthest position we can look at
                estimate = float(last_value[g]) if reach == steps else float(values[reach, g])   # the critic's estimate there
                target = ((-1.0) ** (reach - t)) * estimate        # turned to step t's point of view
            out[t, g] = target                                     # store it
    return out                                                     # all the targets


def main():
    torch.manual_seed(759)                                         # same random numbers every run

    print("Check 1: hand-made cases (one game, 6 steps, n = 3)")   # heading
    values = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]])   # V(s_0) .. V(s_5)
    last = torch.tensor([0.7])                                     # V(s_6)
    none = torch.zeros(6, 1, dtype=torch.bool)                     # no game ends
    zero = torch.zeros(6, 1)                                       # so there are no rewards
    t = n_step_targets(values, zero, none, last, n=3)[:, 0]        # targets when nothing ends
    check(torch.allclose(t[:3], torch.tensor([-0.4, -0.5, -0.6])), "no game end: target[t] = -V(s_{t+3})  (3 sign flips)")   # full look-ahead
    check(torch.allclose(t[3:], torch.tensor([-0.7, 0.7, -0.7])), "near the end: -V(s_6), +V(s_6), -V(s_6) for 3, 2, 1 steps ahead")   # shortened look-ahead
    dones = none.clone()                                           # now let the game end...
    rewards = zero.clone()                                         # ...with a result
    dones[3, 0] = True                                             # the game ends ON step 3
    rewards[3, 0] = 1.0                                            # and the player who moved at step 3 won
    t = n_step_targets(values, rewards, dones, last, n=3)[:, 0]    # targets with that ending
    check(float(t[3]) == 1.0, "the step that ended the game: target = +result (that mover won)")        # k = 0
    check(float(t[2]) == -1.0, "one step earlier: target = -result (the other player's move)")          # k = 1
    check(float(t[1]) == 1.0, "two steps earlier: target = +result (same player as the winner)")        # k = 2
    check(abs(float(t[0]) - (-0.4)) < 1e-6, "three steps earlier: the end is out of reach, target = -V(s_3)")   # bootstrap
    check(abs(float(t[4]) - 0.7) < 1e-6 and abs(float(t[5]) - (-0.7)) < 1e-6, "steps after the end belong to the NEW game and never see the old result")   # no leak across games

    print("Check 2: random data against the slow, obvious version")   # heading
    for n in (1, 2, 3, 5):                                         # several look-ahead lengths
        steps, games = 12, 64                                      # size of the random rollout
        values = torch.rand(steps, games) * 2 - 1                  # random estimates in -1..+1
        last = torch.rand(games) * 2 - 1                           # random final estimates
        dones = torch.rand(steps, games) < 0.15                    # games end on about 15% of the steps
        rewards = torch.where(dones, torch.randint(-1, 2, (steps, games)).float(), torch.zeros(steps, games))   # -1, 0 or +1 where a game ended
        fast = n_step_targets(values, rewards, dones, last, n=n)   # the real function
        slow = slow_targets(values, rewards, dones, last, n)       # the reference
        check(torch.allclose(fast, slow, atol=1e-6), f"n = {n}: identical to the reference on {steps * games} targets")   # must agree everywhere

    print("Check 2b: TD(lambda) = weighted average of the 1-, 2- and 3-step targets")   # heading
    steps, games = 12, 64                                          # size of the random rollout
    values = torch.rand(steps, games) * 2 - 1                      # random estimates in -1..+1
    last = torch.rand(games) * 2 - 1                               # random final estimates
    dones = torch.rand(steps, games) < 0.15                        # games end on about 15% of the steps
    rewards = torch.where(dones, torch.randint(-1, 2, (steps, games)).float(), torch.zeros(steps, games))   # results where a game ended
    g = [slow_targets(values, rewards, dones, last, k) for k in (1, 2, 3)]   # the 1-, 2- and 3-step targets, the slow way
    for lam in (0.0, 0.5, 0.8, 1.0):                               # several settings
        expect = (1 - lam) * g[0] + (1 - lam) * lam * g[1] + lam * lam * g[2]   # the TD(lambda) formula written out
        got = lambda_targets(values, rewards, dones, last, n=3, lam=lam)        # the real function
        check(torch.allclose(got, expect, atol=1e-6), f"lambda = {lam}: matches (1-l)G1 + (1-l)l G2 + l^2 G3")   # must agree
    got = lambda_targets(values, rewards, dones, last, n=3, mode="mean")        # the plain average
    check(torch.allclose(got, (g[0] + g[1] + g[2]) / 3, atol=1e-6), "mode mean: matches (G1 + G2 + G3) / 3")   # must agree
    check(torch.allclose(lambda_targets(values, rewards, dones, last, n=3, lam=1.0),
                         n_step_targets(values, rewards, dones, last, n=3), atol=1e-6), "lambda = 1 is the old 3-step target")   # consistent with before
    one = torch.tensor([[0.1], [0.2], [0.3], [0.4]])               # a tiny hand case: one game, 4 steps, nothing ends
    t = lambda_targets(one, torch.zeros(4, 1), torch.zeros(4, 1, dtype=torch.bool), torch.tensor([0.5]), n=3, lam=0.5)[0, 0]   # target at step 0
    check(abs(float(t) - (0.5 * -0.2 + 0.25 * 0.3 + 0.25 * -0.4)) < 1e-6, "hand case: 0.5*(-V1) + 0.25*(+V2) + 0.25*(-V3)")   # signs flip per step

    print("Check 3: in the real game, the player to move switches on every step, also on a pass")   # heading
    device = "cuda" if torch.cuda.is_available() else "cpu"       # use the GPU if there is one
    gen = torch.Generator().manual_seed(759)                       # generator for the random moves
    env = OthelloEnv(2048, device)                                 # 2,048 games
    env.reset()                                                    # start positions
    steps_checked, passes, finished, same_side = 0, 0, 0, 0        # things we count
    reward_ok = True                                               # becomes False if a reward looks wrong
    for _ in range(150):                                           # 150 steps: every game ends at least once
        side_before = env.side.clone()                             # who is to move before the step
        mask = env.mask.cpu()                                      # legal actions (on the CPU, for the random picks)
        actions = torch.multinomial(mask.float(), 1, generator=gen).squeeze(1).to(device)   # one random legal action per game
        env.step(actions)                                          # play them
        going = ~env.done                                          # games that did not end on this step
        same_side += int((env.side[going] == side_before[going]).sum())   # games still going where the mover did NOT switch
        steps_checked += int(going.sum())                          # how many such steps we looked at
        passes += int((actions == 64).sum())                       # how many of the actions were passes
        finished += int(env.done.sum())                            # how many games ended
        reward_ok = reward_ok and bool((env.reward[going] == 0).all())   # no reward in the middle of a game
        reward_ok = reward_ok and bool(env.reward[env.done].abs().le(1).all())   # results are -1, 0 or +1
    print(f"        device {device}: {steps_checked} steps checked, {passes} of them passes, {finished} games finished")   # what was covered
    check(passes > 0 and finished > 0, "the run included passes and finished games")   # the hard cases happened
    check(same_side == 0, "the player to move switched on every single step, including every pass")   # this is what makes (-1)^k right
    check(reward_ok, "rewards are 0 during a game and -1, 0 or +1 when it ends")   # no intermediate rewards

    print("\nALL CHECKS PASSED")                                   # reached only if nothing failed


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # run the checks
