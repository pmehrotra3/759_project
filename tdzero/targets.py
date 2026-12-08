# targets.py
#
# n-step and TD(lambda) value targets for the critic. n = 3 on 8x8; n = 8 with
# lambda = 0.9 on the longer 10x10 and 12x12 games.
#
# Sign convention, where most bugs here have come from: a value is always from
# the point of view of the player to move, and the player to move switches on
# every step, passes included. So the k-step target for step t is (-1)^k times
# the value k steps later, or (-1)^k times the final result if the game ended
# at step t+k. There are no rewards mid-game. Past the end of the rollout the
# last estimate is used.
import torch


def all_step_targets(values, rewards, dones, last_value, n=3):
    """The 1-step .. n-step targets for every step, as a list of n [T, N] tensors.

    Once a game ends within k steps, every target from k on is the real result.
    """
    with torch.no_grad():
        steps = values.shape[0]
        # g starts as the 0-step target, the critic's own estimate, with the
        # position after the last step appended as row T.
        g = torch.cat([values, last_value.unsqueeze(0)], dim=0)
        out = []

        # Each pass looks one step further ahead: the real result where the game
        # ended, otherwise minus the target one step on (the other player moves).
        for _ in range(n):
            ahead = torch.where(dones, rewards, -g[1:])
            g = torch.cat([ahead, last_value.unsqueeze(0)], dim=0)
            out.append(g[:steps])

        return out


def lambda_targets(values, rewards, dones, last_value, n=3, lam=0.8, mode="lambda"):
    """TD(lambda) target: a weighted average of the 1-step .. n-step targets.

    mode "lambda": weight (1-lam) lam^(k-1) on the k-step target and lam^(n-1) on the
    n-step target, so the weights sum to 1; lam = 0 is the 1-step target, lam = 1 the
    n-step target. mode "mean": plain average of the n targets.
    """
    targets = all_step_targets(values, rewards, dones, last_value, n)
    if mode == "mean":
        weights = [1.0 / n] * n
    else:
        weights = [(1 - lam) * lam ** (k - 1) for k in range(1, n)] + [lam ** (n - 1)]

    return sum(w * g for w, g in zip(weights, targets))


def n_step_targets(values, rewards, dones, last_value, n=3):
    """The n-step TD target for every step of a rollout.

    Inputs cover T steps of N games:
      values     [T, N]  V(s_t), seen by the mover at step t
      rewards    [T, N]  result if the game ended on step t, seen by that mover
      dones      [T, N]  True if the game ended on step t (the next position is a new game)
      last_value [N]     V(s_T), the position after the last step
    Returns [T, N] targets, no gradients.
    """
    with torch.no_grad():
        steps = values.shape[0]
        g = torch.cat([values, last_value.unsqueeze(0)], dim=0)

        # Same recurrence as all_step_targets, keeping only the last pass.
        for _ in range(n):
            ahead = torch.where(dones, rewards, -g[1:])
            g = torch.cat([ahead, last_value.unsqueeze(0)], dim=0)

        return g[:steps]
