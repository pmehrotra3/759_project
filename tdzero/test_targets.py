# test_targets.py
#
# Checks the n-step and TD(lambda) targets in targets.py against a slow reference,
# and the game property they rely on: the player to move switches on every step,
# passes included. Run from the project root:  python tdzero/test_targets.py
# The game check uses the GPU if there is one.
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "interface"))

from env import OthelloEnv
from targets import n_step_targets, lambda_targets


def check(ok, what):
    """Print one check; exit non-zero at the first failure."""
    if ok:
        print(f"  ok    {what}")
        return
    print(f"  FAIL  {what}")
    sys.exit(1)


def slow_targets(values, rewards, dones, last_value, n):
    """The same targets written out the obvious way, straight from the definition."""
    steps, games = values.shape
    out = torch.zeros(steps, games)
    for g in range(games):
        for t in range(steps):
            sign = 1.0
            target = None
            # Walk forward up to n steps; the sign flips once per step because the
            # other player is then to move.
            for k in range(n):
                if t + k >= steps:
                    break
                if dones[t + k, g]:
                    target = sign * float(rewards[t + k, g])
                    break
                sign = -sign

            # No game end within reach: bootstrap from the furthest position seen.
            if target is None:
                reach = min(t + n, steps)
                if reach == steps:
                    estimate = float(last_value[g])
                else:
                    estimate = float(values[reach, g])
                target = ((-1.0) ** (reach - t)) * estimate
            out[t, g] = target

    return out


def main():
    torch.manual_seed(759)

    print("Check 1: hand-made cases (one game, 6 steps, n = 3)")
    values = torch.tensor([[0.1], [0.2], [0.3], [0.4], [0.5], [0.6]])
    last = torch.tensor([0.7])
    none = torch.zeros(6, 1, dtype=torch.bool)
    zero = torch.zeros(6, 1)
    t = n_step_targets(values, zero, none, last, n=3)[:, 0]
    check(torch.allclose(t[:3], torch.tensor([-0.4, -0.5, -0.6])),
          "no game end: target[t] = -V(s_{t+3})  (3 sign flips)")
    check(torch.allclose(t[3:], torch.tensor([-0.7, 0.7, -0.7])),
          "near the end: -V(s_6), +V(s_6), -V(s_6) for 3, 2, 1 steps ahead")

    # Now the game ends on step 3 and the player who moved there won.
    dones = none.clone()
    rewards = zero.clone()
    dones[3, 0] = True
    rewards[3, 0] = 1.0
    t = n_step_targets(values, rewards, dones, last, n=3)[:, 0]
    check(float(t[3]) == 1.0, "the step that ended the game: target = +result (that mover won)")
    check(float(t[2]) == -1.0, "one step earlier: target = -result (the other player's move)")
    check(float(t[1]) == 1.0, "two steps earlier: target = +result (same player as the winner)")
    check(abs(float(t[0]) - (-0.4)) < 1e-6,
          "three steps earlier: the end is out of reach, target = -V(s_3)")
    check(abs(float(t[4]) - 0.7) < 1e-6 and abs(float(t[5]) - (-0.7)) < 1e-6,
          "steps after the end belong to the NEW game and never see the old result")

    print("Check 2: random data against the slow, obvious version")
    for n in (1, 2, 3, 5):
        steps, games = 12, 64
        values = torch.rand(steps, games) * 2 - 1
        last = torch.rand(games) * 2 - 1
        dones = torch.rand(steps, games) < 0.15
        rewards = torch.where(dones, torch.randint(-1, 2, (steps, games)).float(),
                              torch.zeros(steps, games))
        fast = n_step_targets(values, rewards, dones, last, n=n)
        slow = slow_targets(values, rewards, dones, last, n)
        check(torch.allclose(fast, slow, atol=1e-6),
              f"n = {n}: identical to the reference on {steps * games} targets")

    print("Check 2b: TD(lambda) = weighted average of the 1-, 2- and 3-step targets")
    steps, games = 12, 64
    values = torch.rand(steps, games) * 2 - 1
    last = torch.rand(games) * 2 - 1
    dones = torch.rand(steps, games) < 0.15
    rewards = torch.where(dones, torch.randint(-1, 2, (steps, games)).float(),
                          torch.zeros(steps, games))
    g = [slow_targets(values, rewards, dones, last, k) for k in (1, 2, 3)]
    for lam in (0.0, 0.5, 0.8, 1.0):
        expect = (1 - lam) * g[0] + (1 - lam) * lam * g[1] + lam * lam * g[2]
        got = lambda_targets(values, rewards, dones, last, n=3, lam=lam)
        check(torch.allclose(got, expect, atol=1e-6),
              f"lambda = {lam}: matches (1-l)G1 + (1-l)l G2 + l^2 G3")
    got = lambda_targets(values, rewards, dones, last, n=3, mode="mean")
    check(torch.allclose(got, (g[0] + g[1] + g[2]) / 3, atol=1e-6),
          "mode mean: matches (G1 + G2 + G3) / 3")
    check(torch.allclose(lambda_targets(values, rewards, dones, last, n=3, lam=1.0),
                         n_step_targets(values, rewards, dones, last, n=3), atol=1e-6),
          "lambda = 1 is the old 3-step target")

    # One game, 4 steps, nothing ends: the signs alternate inside the average.
    one = torch.tensor([[0.1], [0.2], [0.3], [0.4]])
    t = lambda_targets(one, torch.zeros(4, 1), torch.zeros(4, 1, dtype=torch.bool),
                       torch.tensor([0.5]), n=3, lam=0.5)[0, 0]
    check(abs(float(t) - (0.5 * -0.2 + 0.25 * 0.3 + 0.25 * -0.4)) < 1e-6,
          "hand case: 0.5*(-V1) + 0.25*(+V2) + 0.25*(-V3)")

    print("Check 3: in the real game, the player to move switches on every step, also on a pass")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gen = torch.Generator().manual_seed(759)
    env = OthelloEnv(2048, device)
    env.reset()
    steps_checked, passes, finished, same_side = 0, 0, 0, 0
    reward_ok = True
    # 150 random steps: long enough for every game to end at least once.
    for _ in range(150):
        side_before = env.side.clone()
        mask = env.mask.cpu()
        actions = torch.multinomial(mask.float(), 1, generator=gen).squeeze(1).to(device)
        env.step(actions)
        going = ~env.done
        # Steps in still-running games where the side to move did not change.
        same_side += int((env.side[going] == side_before[going]).sum())
        steps_checked += int(going.sum())
        passes += int((actions == 64).sum())   # 64 = pass on 8x8
        finished += int(env.done.sum())
        # No reward mid-game; results are -1, 0 or +1.
        reward_ok = reward_ok and bool((env.reward[going] == 0).all())
        reward_ok = reward_ok and bool(env.reward[env.done].abs().le(1).all())
    print(f"        device {device}: {steps_checked} steps checked, {passes} of them passes, "
          f"{finished} games finished")
    check(passes > 0 and finished > 0, "the run included passes and finished games")
    check(same_side == 0, "the player to move switched on every single step, including every pass")
    check(reward_ok, "rewards are 0 during a game and -1, 0 or +1 when it ends")

    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
