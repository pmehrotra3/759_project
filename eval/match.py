# ---------------------------------------------------------------------------
# match.py
#
# Plays two agents against each other, many games at once.
#
# THE AGENT INTERFACE (this is all an agent has to be)
#   An agent is anything that can be called like this:
#       actions = agent(obs, mask)
#   obs  : [M, 3, S, S]  positions, seen by the player to move (S = board size, 8 by default)
#   mask : [M, S*S+1]    1 where an action is legal
#   returns [M] action numbers (0 .. S*S-1 = square, S*S = pass), all legal
#   The agent is only ever shown the positions in which it is its turn.
# Any agent that follows this (TD, AlphaZero with search, random, ...) can be
# matched against any other.
# ---------------------------------------------------------------------------
import os      # file paths
import sys     # to find the interface folder

import torch   # tensors

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "interface"))   # so "from env import ..." works

from env import OthelloEnv              # the game environment
from net import masked_log_probs        # turns network scores into legal-only probabilities
from env import one_ply_q               # value of every legal move, by playing it out one step


class RandomAgent:
    """Plays a legal action chosen uniformly at random."""

    def __call__(self, obs, mask):
        return torch.multinomial(mask.float(), 1).squeeze(1)       # every legal action is equally likely


class NetAgent:
    """Plays from a network's policy with no search: one forward pass per move."""

    def __init__(self, net, greedy=True):
        self.net = net                                             # the policy/value network
        self.greedy = greedy                                       # True: always the most likely action; False: sample

    @torch.no_grad()                                               # playing only, no learning
    def __call__(self, obs, mask):
        was_training = self.net.training                           # remember the mode the network was in
        self.net.eval()                                            # use the stored normalisation statistics while playing
        logits, _ = self.net(obs)                                  # one forward pass
        self.net.train(was_training)                               # put the mode back
        log_probs = masked_log_probs(logits, mask)                 # illegal actions get probability 0
        if self.greedy:                                            # strongest play
            return log_probs.argmax(dim=1)                         # the most likely legal action
        return torch.multinomial(log_probs.exp(), 1).squeeze(1)    # or draw one at random from the policy


class OnePlyAgent:
    """Looks one move ahead: plays every legal move, asks the value network about each resulting
    position, and picks the best one. (A tiny search at play time, so it is reported separately
    from search-free play.)"""

    def __init__(self, net):
        self.net = net                                             # the policy/value network

    @torch.no_grad()                                               # playing only, no learning
    def __call__(self, obs, mask):
        was_training = self.net.training                           # remember the network's mode
        self.net.eval()                                            # use the stored normalisation statistics
        q = one_ply_q(self.net, obs, mask)                         # value of every legal move for the player to move
        self.net.train(was_training)                               # put the mode back
        return q.argmax(dim=1)                                     # the best one (illegal moves are minus infinity)


@torch.no_grad()                                                   # playing only, no learning
def play_match(agent_a, agent_b, num_games, device, max_steps=600, random_plies=0, board_size=8):
    """Play num_games games between two agents and count the results for agent A.

    A plays black in the even-numbered games and white in the odd-numbered ones,
    so neither side gets the advantage of a colour.
    random_plies: the first this-many moves of every game are random legal moves.
    Two agents that always play their best move would otherwise repeat the same
    game over and over; random openings make every game different, and are fair
    because both agents get them.
    Returns a dict with wins, draws, losses (from A's point of view) and score
    (wins + half the draws, divided by the number of games).
    """
    env = OthelloEnv(num_games, device, board_size=board_size)     # one slot per game, on the chosen board size
    env.reset()                                                    # every game at the start position
    a_colour = (torch.arange(num_games, device=env.device) % 2).to(torch.int32)   # A's colour per game: 0 = black, 1 = white
    result = torch.zeros(num_games, device=env.device)             # A's result in each game, filled in when it ends
    finished = torch.zeros(num_games, dtype=torch.bool, device=env.device)   # which games have ended
    opening = RandomAgent()                                        # plays the random opening moves
    for step in range(max_steps):                                  # a 12 x 12 game lasts at most ~300 steps; this is a safety limit
        mover = env.side.clone()                                   # who is to move in each game, before the step
        a_turn = mover == a_colour                                 # games where it is A's turn
        actions = torch.zeros(num_games, dtype=torch.int64, device=env.device)   # the action for every game (filled in below)
        if step < random_plies:                                    # still in the random opening
            actions = opening(env.obs, env.mask)                   # every game gets a random legal move
        else:                                                      # the agents play
            if a_turn.any():                                       # A has at least one position to play
                actions[a_turn] = agent_a(env.obs[a_turn], env.mask[a_turn])   # A sees only its own positions
            if (~a_turn).any():                                    # B has at least one position to play
                actions[~a_turn] = agent_b(env.obs[~a_turn], env.mask[~a_turn])   # B sees only its own positions
        env.step(actions)                                          # play all the actions
        ended = env.done & ~finished                               # games that ended now for the first time
        a_reward = torch.where(a_turn, env.reward, -env.reward)    # the reward is seen by the mover; flip it if B moved
        result[ended] = a_reward[ended]                            # store A's result
        finished |= ended                                          # mark them finished (a slot restarts, but we ignore the replay)
        if bool(finished.all()):                                   # every game has ended once
            break                                                  # done
    wins = int((result[finished] > 0).sum())                       # games A won
    draws = int((result[finished] == 0).sum())                     # drawn games
    losses = int((result[finished] < 0).sum())                     # games A lost
    games = max(int(finished.sum()), 1)                            # games counted (never 0, to keep the division safe)
    return {"wins": wins, "draws": draws, "losses": losses, "games": games,   # the counts
            "score": (wins + 0.5 * draws) / games}                 # 1.0 = won everything, 0.5 = even
