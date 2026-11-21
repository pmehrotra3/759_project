# ---------------------------------------------------------------------------
# net.py
#
# The neural network shared by BOTH agents (TD and AlphaZero), so that any
# difference in playing strength comes from the training method and not from
# the network.
#
# Input : obs, shape [N, 3, S, S] (S = board size, 8 by default), exactly what the environment writes:
#           plane 0 = my discs, plane 1 = their discs, plane 2 = my legal moves
#         ("my" = the player to move, so the network never needs to know colours)
# Output: logits, shape [N, S*S+1]  one score per action (every square + pass)
#         value,  shape [N]      who is winning, from -1 to +1, seen by the player to move
#
# The logits are raw scores. Use masked_log_probs() below to turn them into
# probabilities in which every illegal action has probability exactly 0.
# ---------------------------------------------------------------------------
import torch                      # tensors and automatic gradients
import torch.nn as nn             # network layers
import torch.nn.functional as F   # layer functions such as relu

OBS_PLANES = 3     # input planes per position (must match OBS_PLANES in env.cuh)
NUM_ACTIONS = 65   # 64 squares plus pass (must match NUM_ACTIONS in rules.cuh)
PASS_ACTION = 64   # the action number that means "pass"


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a shortcut around them."""

    def __init__(self, channels):
        super().__init__()                                                        # set up the PyTorch module machinery
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)      # first 3x3 convolution (keeps the 8x8 size)
        self.bn1 = nn.BatchNorm2d(channels)                                       # keeps the numbers in a healthy range
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)      # second 3x3 convolution
        self.bn2 = nn.BatchNorm2d(channels)                                       # normalise again

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))   # convolution -> normalise -> keep only positive values
        y = self.bn2(self.conv2(y))           # convolution -> normalise
        return F.relu(x + y)                  # add the input back in (the shortcut), then relu


class OthelloNet(nn.Module):
    """A small residual network with a policy head and a value head."""

    def __init__(self, channels=64, blocks=4, board_size=8):
        super().__init__()                                                        # set up the PyTorch module machinery
        self.board_size = board_size                                              # squares along one side (saved with checkpoints)
        squares = board_size * board_size                                         # squares on the board
        self.channels = channels                                                  # remember the width (saved with checkpoints)
        self.blocks = blocks                                                      # remember the depth (saved with checkpoints)
        # ---- body: turns the 3 input planes into 'channels' feature planes ----
        self.stem_conv = nn.Conv2d(OBS_PLANES, channels, 3, padding=1, bias=False)   # first convolution, 3 planes in
        self.stem_bn = nn.BatchNorm2d(channels)                                   # normalise its output
        self.tower = nn.Sequential(*[ResidualBlock(channels) for _ in range(blocks)])   # the stack of residual blocks
        # ---- policy head: which action looks good ----
        self.policy_conv = nn.Conv2d(channels, 2, 1, bias=False)                  # squeeze down to 2 planes
        self.policy_bn = nn.BatchNorm2d(2)                                        # normalise them
        self.policy_fc = nn.Linear(2 * squares, squares + 1)                      # 2 numbers per square -> one score per square, plus pass
        # ---- value head: who is winning ----
        self.value_conv = nn.Conv2d(channels, 1, 1, bias=False)                   # squeeze down to 1 plane
        self.value_bn = nn.BatchNorm2d(1)                                         # normalise it
        self.value_fc1 = nn.Linear(squares, 64)                                   # one number per square -> 64 hidden numbers
        self.value_fc2 = nn.Linear(64, 1)                                         # 64 hidden numbers -> one value

    def forward(self, obs):
        x = F.relu(self.stem_bn(self.stem_conv(obs)))         # first convolution
        x = self.tower(x)                                     # the residual blocks
        p = F.relu(self.policy_bn(self.policy_conv(x)))       # policy head: squeeze to 2 planes
        logits = self.policy_fc(p.flatten(1))                 # flatten to [N, 2*S*S], then one score per action
        v = F.relu(self.value_bn(self.value_conv(x)))         # value head: squeeze to 1 plane
        v = F.relu(self.value_fc1(v.flatten(1)))              # flatten to [N, S*S], then the hidden layer
        value = torch.tanh(self.value_fc2(v)).squeeze(1)      # one number per position, squashed into -1..+1
        return logits, value                                  # raw action scores and the value


def masked_log_probs(logits, mask):
    """Log-probabilities over actions in which illegal actions get probability 0.

    logits: [N, 65] raw scores from the network
    mask:   [N, 65] 1 (or True) where the action is legal, 0 (or False) where it is not
    Every row of mask must have at least one legal action (env.cuh guarantees this:
    when there is no legal square, pass is legal).
    """
    legal = mask.bool()                                       # accept 0/1 bytes or booleans
    masked = logits.masked_fill(~legal, float("-inf"))        # an illegal action gets a score of minus infinity
    return F.log_softmax(masked, dim=1)                       # softmax: exp(-inf) = 0, so its probability is exactly 0


def sample_actions(logits, mask):
    """Pick one action per position at random, following the masked probabilities.

    Returns (actions [N] as int64, log_probs [N, 65]).
    """
    log_probs = masked_log_probs(logits, mask)                # illegal actions have probability 0
    actions = torch.multinomial(log_probs.exp(), 1).squeeze(1)   # draw one action per row
    return actions, log_probs                                 # the picks, and the log-probabilities they came from


def policy_entropy(log_probs, mask):
    """Entropy of each row's policy: 0 when only one action is possible, larger when undecided.

    log_probs: [N, 65] from masked_log_probs (illegal actions are minus infinity)
    mask:      [N, 65] 1 where the action is legal
    """
    safe = log_probs.masked_fill(~mask.bool(), 0.0)           # replace the minus infinities by 0 so that 0 * log 0 counts as 0
    return -(safe.exp() * safe * mask.bool()).sum(dim=1)      # minus the sum of p * log p over the legal actions


def count_parameters(net):
    """How many trainable numbers the network has."""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)   # add up the size of every weight tensor
