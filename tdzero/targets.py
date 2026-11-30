# ---------------------------------------------------------------------------
# targets.py
#
# The n-step and TD(lambda) targets the critic learns from
# (n = 3 on 8 x 8; n = 8 with lambda = 0.9 on the longer 10 x 10 and 12 x 12 games).
#
# THE ONE RULE ABOUT VALUES (most bugs come from this)
#   A value is always seen by the player TO MOVE in that position:
#   +1 = that player wins, -1 = that player loses.
#   The player to move switches on EVERY step, also on a pass. So a value
#   changes sign every time we look one step further ahead:
#       what is good for the player to move at step t+1 is bad for the
#       player to move at step t.
#
# The target for the position at step t therefore is:
#   - if the game ends within the next n steps, at step t+k:
#         (-1)^k * reward[t+k]       (the real result, seen from step t's mover)
#   - otherwise:
#         (-1)^n * V(position at step t+n)     (the critic's own estimate, n steps on)
# There are no rewards in the middle of a game, only the result at the end.
#
# Near the end of a rollout there are fewer than n steps left; then we look as
# far ahead as we can and use the critic's estimate of the last position.
# ---------------------------------------------------------------------------
import torch   # tensors


def all_step_targets(values, rewards, dones, last_value, n=3):
    """The 1-step, 2-step, ..., n-step targets for every step (same inputs as n_step_targets).

    Returns a list of n tensors [T, N]: element k-1 is the k-step target.
    If a game ends within k steps, every target from k on is the real result.
    """
    with torch.no_grad():                                           # targets are fixed numbers, not something to differentiate
        steps = values.shape[0]                                     # T, the number of steps in the rollout
        g = torch.cat([values, last_value.unsqueeze(0)], dim=0)     # the "0-step target": the critic's own estimate
        out = []                                                    # the k-step targets, k = 1..n
        for _ in range(n):                                          # each pass looks ONE step further ahead
            ahead = torch.where(dones, rewards, -g[1:])             # ended here: the real result; else: MINUS the target one step on
            g = torch.cat([ahead, last_value.unsqueeze(0)], dim=0)  # past the end of the rollout there is only the last estimate
            out.append(g[:steps])                                   # keep this k-step target
        return out                                                  # [G1, G2, ..., Gn]


def lambda_targets(values, rewards, dones, last_value, n=3, lam=0.8, mode="lambda"):
    """TD(lambda) target: a weighted average of the 1-step .. n-step targets.

    mode "lambda": weights (1-lam), (1-lam)*lam, ..., and lam^(n-1) for the n-step target
                   (the usual TD(lambda) return, cut off after n steps; the weights add up to 1).
                   lam = 0 gives the 1-step target, lam = 1 gives the n-step target.
    mode "mean"  : the plain average of the n targets (each weighted 1/n).
    """
    targets = all_step_targets(values, rewards, dones, last_value, n)   # G1 .. Gn
    if mode == "mean":                                              # plain average
        weights = [1.0 / n] * n                                     # equal weight on each
    else:                                                           # TD(lambda)
        weights = [(1 - lam) * lam ** (k - 1) for k in range(1, n)] + [lam ** (n - 1)]   # the n-step target takes the rest
    return sum(w * g for w, g in zip(weights, targets))             # the weighted average


def n_step_targets(values, rewards, dones, last_value, n=3):
    """Compute the n-step TD target for every step of a rollout.

    All inputs cover T steps of N games played side by side:
      values     [T, N]  V(s_t): the critic's estimate at step t, seen by the mover at step t
      rewards    [T, N]  result of the game if it ended ON step t, seen by the mover at step t
      dones      [T, N]  True if the game ended on step t (the next position is a new game)
      last_value [N]     V(s_T): the estimate of the position after the last step
    Returns targets [T, N], seen by the mover at each step. No gradients flow through it.
    """
    with torch.no_grad():                                           # targets are fixed numbers, not something to differentiate
        steps = values.shape[0]                                     # T, the number of steps in the rollout
        # g[t] = "the 0-step target": just the critic's own estimate at step t (and at T, the last position)
        g = torch.cat([values, last_value.unsqueeze(0)], dim=0)     # shape [T + 1, N]
        for _ in range(n):                                          # each pass looks ONE step further ahead
            ahead = torch.where(dones, rewards, -g[1:])             # ended here: the real result; else: MINUS the target one step on
            g = torch.cat([ahead, last_value.unsqueeze(0)], dim=0)  # past the end of the rollout there is only the last estimate
        return g[:steps]                                            # drop the extra row: one target per step
