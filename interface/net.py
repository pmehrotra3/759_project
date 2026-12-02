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
    """Two 3x3 convolutions with a shortcut around them.

    global_pool (KataGo): after the first convolution, the average and the maximum of every
    channel over the whole board are turned into a per-channel bias, so every square can
    "see" the whole board in one step instead of only its 3x3 neighbourhood.
    """

    def __init__(self, channels, global_pool=False):
        # Set up the PyTorch module machinery
        super().__init__()
        # First 3x3 convolution (keeps the board size)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        # Keeps the numbers in a healthy range
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False) # second 3x3 convolution
        self.bn2 = nn.BatchNorm2d(channels)                                  # normalise again
        # Board-wide pooling is switched on
        if global_pool:
            # Board-wide summary -> one bias per channel
            self.pool_fc = nn.Linear(2 * channels, channels)
        else:                                                                # plain residual block
            self.pool_fc = None                                              # no pooling layer

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))   # convolution -> normalise -> keep only positive values
        if self.pool_fc is not None:          # global pooling is switched on
            # Average and maximum of each channel over the board
            summary = torch.cat([y.mean(dim=(2, 3)), y.amax(dim=(2, 3))], dim=1)
            y = y + self.pool_fc(summary)[:, :, None, None]   # add the resulting bias to every square
        y = self.bn2(self.conv2(y))           # convolution -> normalise
        return F.relu(x + y)                  # add the input back in (the shortcut), then relu


class OthelloNet(nn.Module):
    """A small residual network with a policy head and a value head.

    Optional extras (all off by default, so the original network is unchanged):
      global_pool : KataGo-style board-wide pooling inside every residual block
      value_bins  : > 0 turns the value head into a classifier over that many bins on [-1, 1]
                    (HL-Gauss, Farebrother et al. 2024); forward() still returns the expected value
      aux_heads   : KataGo-style extra outputs, trained only as extra losses:
                    final owner of every square, and the final disc margin
    """

    def __init__(self, channels=64, blocks=4, board_size=8, global_pool=False, value_bins=0, aux_heads=False):
        # Set up the PyTorch module machinery
        super().__init__()
        # Everything needed to rebuild it (saved with checkpoints)
        self.config = dict(channels=channels, blocks=blocks, board_size=board_size,
                           global_pool=global_pool, value_bins=value_bins, aux_heads=aux_heads)
        self.board_size = board_size                                         # squares along one side
        squares = board_size * board_size                                    # squares on the board
        self.channels = channels                                             # the width
        self.blocks = blocks                                                 # the depth
        self.value_bins = value_bins                                         # 0 = ordinary tanh value

        # ---- body: turns the 3 input planes into 'channels' feature planes ----
        # First convolution, 3 planes in
        self.stem_conv = nn.Conv2d(OBS_PLANES, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)                              # normalise its output
        # The stack of residual blocks
        self.tower = nn.Sequential(*[ResidualBlock(channels, global_pool) for _ in range(blocks)])

        # ---- policy head: which action looks good ----
        self.policy_conv = nn.Conv2d(channels, 2, 1, bias=False)             # squeeze down to 2 planes
        self.policy_bn = nn.BatchNorm2d(2)                                   # normalise them
        # 2 numbers per square -> one score per square, plus pass
        self.policy_fc = nn.Linear(2 * squares, squares + 1)

        # ---- value head: who is winning ----
        self.value_conv = nn.Conv2d(channels, 1, 1, bias=False)              # squeeze down to 1 plane
        self.value_bn = nn.BatchNorm2d(1)                                    # normalise it
        # One number per square -> 64 hidden numbers
        self.value_fc1 = nn.Linear(squares, 64)
        if value_bins:                                                       # classification value head
            value_out = value_bins                                           # one score per bin
        else:                                                                # ordinary value head
            value_out = 1                                                    # one value
        # 64 hidden numbers -> the value output
        self.value_fc2 = nn.Linear(64, value_out)
        if value_bins:                                                       # classification value head
            # The value each bin stands for
            self.register_buffer("bin_centers", torch.linspace(-1.0, 1.0, value_bins))

        # ---- auxiliary heads (extra training signal only) ----
        self.aux = aux_heads                                                 # remember whether they exist
        if aux_heads:                                                        # KataGo-style extra outputs
            # One number per square: who will own it at the end
            self.own_conv = nn.Conv2d(channels, 1, 1)
            # The final disc margin, scaled to -1..+1
            self.margin_fc = nn.Linear(64, 1)
        # Value-bin scores of the last forward pass (for the loss)
        self.last_value_logits = None
        # Auxiliary outputs of the last forward pass (for the loss)
        self.last_aux = None

    def forward(self, obs):
        x = F.relu(self.stem_bn(self.stem_conv(obs)))         # first convolution
        x = self.tower(x)                                     # the residual blocks

        p = F.relu(self.policy_bn(self.policy_conv(x)))       # policy head: squeeze to 2 planes
        # Flatten to [N, 2*S*S], then one score per action
        logits = self.policy_fc(p.flatten(1))

        v = F.relu(self.value_bn(self.value_conv(x)))         # value head: squeeze to 1 plane
        v = F.relu(self.value_fc1(v.flatten(1)))              # flatten to [N, S*S], then the hidden layer
        out = self.value_fc2(v)                               # one number, or one score per value bin
        if self.value_bins:                                   # classification value head
            self.last_value_logits = out                      # keep the bin scores for the loss
            # Expected value over the bins
            value = (F.softmax(out.float(), dim=1) * self.bin_centers).sum(dim=1)
        else:                                                 # ordinary value head
            value = torch.tanh(out).squeeze(1)                # one number per position, squashed into -1..+1

        if self.aux:                                          # auxiliary heads
            # [N, S*S]: +1 = the mover will own it, -1 = the opponent will
            own = torch.tanh(self.own_conv(x)).flatten(1)
            # [N]: final disc margin / squares, seen by the mover
            margin = torch.tanh(self.margin_fc(v)).squeeze(1)
            self.last_aux = (own, margin)                     # keep them for the loss
        return logits, value                                  # raw action scores and the value


def net_from_checkpoint(ckpt, device):
    """Rebuild the network saved in a checkpoint (older checkpoints only stored width, depth and board size)."""
    # The options it was built with, if they were saved
    config = ckpt.get("net_config")
    if not config:                                            # an older checkpoint
        config = dict(channels=ckpt["channels"], blocks=ckpt["blocks"],
                      board_size=ckpt.get("board_size", 8))   # rebuild them from the separate fields
    net = OthelloNet(**config).to(device)                     # an empty network of the same shape
    net.load_state_dict(ckpt["model"])                        # with the saved weights
    return net                                                # ready to use


def hl_gauss_loss(bin_logits, target, sigma_ratio=0.75):
    """HL-Gauss value loss (Farebrother et al. 2024): cross-entropy against a Gaussian smeared over the bins.

    bin_logits: [N, B] value-bin scores; target: [N] values in [-1, 1].
    The Gaussian's width is sigma_ratio x the bin width.
    """
    bins = bin_logits.shape[1]                                # number of bins
    width = 2.0 / (bins - 1)                                  # distance between bin centers on [-1, 1]
    edges = torch.linspace(-1.0 - width / 2, 1.0 + width / 2, bins + 1, device=target.device)   # bin edges
    sigma = sigma_ratio * width                               # spread of the Gaussian

    # Probability mass left of each edge
    cdf = torch.special.ndtr((edges[None, :] - target[:, None].float()) / sigma)
    probs = cdf[:, 1:] - cdf[:, :-1]                          # mass inside each bin
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)   # make every row add up to 1
    return -(probs * F.log_softmax(bin_logits.float(), dim=1)).sum(dim=1).mean()   # cross-entropy


def masked_log_probs(logits, mask):
    """Log-probabilities over actions in which illegal actions get probability 0.

    logits: [N, 65] raw scores from the network
    mask:   [N, 65] 1 (or True) where the action is legal, 0 (or False) where it is not
    Every row of mask must have at least one legal action (env.cuh guarantees this:
    when there is no legal square, pass is legal).
    """
    legal = mask.bool()                                       # accept 0/1 bytes or booleans
    # An illegal action gets a score of minus infinity
    masked = logits.masked_fill(~legal, float("-inf"))
    # Softmax: exp(-inf) = 0, so its probability is exactly 0
    return F.log_softmax(masked, dim=1)


def sample_actions(logits, mask):
    """Pick one action per position at random, following the masked probabilities.

    Returns (actions [N] as int64, log_probs [N, 65]).
    """
    log_probs = masked_log_probs(logits, mask)                # illegal actions have probability 0
    actions = torch.multinomial(log_probs.exp(), 1).squeeze(1)   # draw one action per row
    # The picks, and the log-probabilities they came from
    return actions, log_probs


def policy_entropy(log_probs, mask):
    """Entropy of each row's policy: 0 when only one action is possible, larger when undecided.

    log_probs: [N, 65] from masked_log_probs (illegal actions are minus infinity)
    mask:      [N, 65] 1 where the action is legal
    """
    # Replace the minus infinities by 0 so that 0 * log 0 counts as 0
    safe = log_probs.masked_fill(~mask.bool(), 0.0)
    # Minus the sum of p * log p over the legal actions
    return -(safe.exp() * safe * mask.bool()).sum(dim=1)


def count_parameters(net):
    """How many trainable numbers the network has."""
    # Add up the size of every weight tensor
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
