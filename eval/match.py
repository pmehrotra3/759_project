# Play two agents against each other, many games in one batch.
#
# An agent is any callable `actions = agent(obs, mask)`: obs is [M, 3, S, S]
# from the mover's view, mask is [M, S*S+1] with 1 on legal actions, and the
# result is [M] legal action indices (S*S = pass). An agent only ever sees the
# positions where it is to move, so TD, AlphaZero and random agents all fit.
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "interface"))

from env import OthelloEnv
from net import masked_log_probs
from env import one_ply_q


class RandomAgent:
    """Plays a legal action chosen uniformly at random."""

    def __call__(self, obs, mask):
        return torch.multinomial(mask.float(), 1).squeeze(1)


class NetAgent:
    """Plays from a network's policy with no search: one forward pass per move."""

    def __init__(self, net, greedy=True):
        self.net = net
        # greedy: argmax of the policy; otherwise sample from it.
        self.greedy = greedy

    @torch.no_grad()
    def __call__(self, obs, mask):
        was_training = self.net.training
        self.net.eval()
        logits, _ = self.net(obs)
        self.net.train(was_training)

        # Illegal actions get probability 0.
        log_probs = masked_log_probs(logits, mask)

        if self.greedy:
            return log_probs.argmax(dim=1)

        return torch.multinomial(log_probs.exp(), 1).squeeze(1)


class OnePlyAgent:
    """One-ply lookahead: values every legal move with the value head and picks the best.
    A small search, so it is reported separately from search-free play."""

    def __init__(self, net):
        self.net = net

    @torch.no_grad()
    def __call__(self, obs, mask):
        was_training = self.net.training
        self.net.eval()
        q = one_ply_q(self.net, obs, mask)
        self.net.train(was_training)

        return q.argmax(dim=1)


@torch.no_grad()
def play_match(agent_a, agent_b, num_games, device, max_steps=600, random_plies=0, board_size=8):
    """Play num_games games between A and B; results are from A's point of view.

    Colours alternate between games. The first random_plies moves are random:
    two deterministic agents would otherwise replay the same game every time.
    Returns {wins, draws, losses, games, score}, score = (wins + draws / 2) / games.
    """
    env = OthelloEnv(num_games, device, board_size=board_size)
    env.reset()

    # A is black in even games, white in odd ones.
    a_colour = (torch.arange(num_games, device=env.device) % 2).to(torch.int32)
    result = torch.zeros(num_games, device=env.device)
    finished = torch.zeros(num_games, dtype=torch.bool, device=env.device)
    opening = RandomAgent()

    # A 12x12 game is at most ~300 plies; max_steps is a safety limit.
    for step in range(max_steps):
        mover = env.side.clone()
        a_turn = mover == a_colour
        actions = torch.zeros(num_games, dtype=torch.int64, device=env.device)

        # Random opening plies first; afterwards each agent sees only its own positions.
        if step < random_plies:
            actions = opening(env.obs, env.mask)
        else:
            if a_turn.any():
                actions[a_turn] = agent_a(env.obs[a_turn], env.mask[a_turn])

            if (~a_turn).any():
                actions[~a_turn] = agent_b(env.obs[~a_turn], env.mask[~a_turn])

        env.step(actions)

        ended = env.done & ~finished
        # Reward is from the mover's view. A finished slot restarts inside env;
        # only the first finish of each game counts.
        a_reward = torch.where(a_turn, env.reward, -env.reward)
        result[ended] = a_reward[ended]
        finished |= ended

        if bool(finished.all()):
            break

    wins = int((result[finished] > 0).sum())
    draws = int((result[finished] == 0).sum())
    losses = int((result[finished] < 0).sum())
    games = max(int(finished.sum()), 1)
    score = (wins + 0.5 * draws) / games

    return {"wins": wins, "draws": draws, "losses": losses, "games": games, "score": score}
