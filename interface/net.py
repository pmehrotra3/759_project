# net.py
#
# The network shared by both agents (TD and AlphaZero), so any difference in
# strength comes from the training method, not the network.
# Input obs [N, 3, S, S]: my discs, their discs, my legal moves ("my" = player to
# move, so colours never matter). Output logits [N, S*S+1] (one per square plus
# pass) and value [N] in -1..+1 for the player to move.
import torch
import torch.nn as nn
import torch.nn.functional as F

# Must match OBS_PLANES in env.cuh and NUM_ACTIONS / PASS_ACTION in rules.cuh.
OBS_PLANES = 3
NUM_ACTIONS = 65
PASS_ACTION = 64


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions with a shortcut around them.

    global_pool (KataGo): the mean and max of every channel over the board become a
    per-channel bias, so each square sees the whole board instead of its 3x3 neighbourhood.
    """

    def __init__(self, channels, global_pool=False):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        if global_pool:
            self.pool_fc = nn.Linear(2 * channels, channels)
        else:
            self.pool_fc = None

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        if self.pool_fc is not None:
            summary = torch.cat([y.mean(dim=(2, 3)), y.amax(dim=(2, 3))], dim=1)
            y = y + self.pool_fc(summary)[:, :, None, None]
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class OthelloNet(nn.Module):
    """A small residual network with a policy head and a value head.

    Optional extras, all off by default:
      global_pool : KataGo-style board-wide pooling in every residual block
      value_bins  : > 0 makes the value head a classifier over that many bins on [-1, 1]
                    (HL-Gauss, Farebrother et al. 2024); forward() still returns the expectation
      aux_heads   : KataGo-style extra outputs used only as extra losses:
                    final owner of every square, and the final disc margin
    """

    def __init__(self, channels=64, blocks=4, board_size=8, global_pool=False, value_bins=0, aux_heads=False):
        super().__init__()
        # Saved with checkpoints so the network can be rebuilt.
        self.config = dict(channels=channels, blocks=blocks, board_size=board_size,
                           global_pool=global_pool, value_bins=value_bins, aux_heads=aux_heads)
        self.board_size = board_size
        squares = board_size * board_size
        self.channels = channels
        self.blocks = blocks
        self.value_bins = value_bins

        # Body
        self.stem_conv = nn.Conv2d(OBS_PLANES, channels, 3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(channels)
        self.tower = nn.Sequential(*[ResidualBlock(channels, global_pool) for _ in range(blocks)])

        # Policy head: 2 planes, then one score per square plus pass
        self.policy_conv = nn.Conv2d(channels, 2, 1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * squares, squares + 1)

        # Value head: 1 plane, 64 hidden, then one number or one score per bin
        self.value_conv = nn.Conv2d(channels, 1, 1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(squares, 64)
        if value_bins:
            value_out = value_bins
        else:
            value_out = 1
        self.value_fc2 = nn.Linear(64, value_out)
        if value_bins:
            self.register_buffer("bin_centers", torch.linspace(-1.0, 1.0, value_bins))

        # Auxiliary heads. Their outputs are stashed on self for the loss, like the bin logits.
        self.aux = aux_heads
        if aux_heads:
            self.own_conv = nn.Conv2d(channels, 1, 1)
            self.margin_fc = nn.Linear(64, 1)
        self.last_value_logits = None
        self.last_aux = None

    def forward(self, obs):
        x = F.relu(self.stem_bn(self.stem_conv(obs)))
        x = self.tower(x)

        p = F.relu(self.policy_bn(self.policy_conv(x)))
        logits = self.policy_fc(p.flatten(1))

        v = F.relu(self.value_bn(self.value_conv(x)))
        v = F.relu(self.value_fc1(v.flatten(1)))
        out = self.value_fc2(v)
        if self.value_bins:
            self.last_value_logits = out
            value = (F.softmax(out.float(), dim=1) * self.bin_centers).sum(dim=1)
        else:
            value = torch.tanh(out).squeeze(1)

        # own: +1 where the mover will own the square at the end; margin: final disc margin / squares.
        if self.aux:
            own = torch.tanh(self.own_conv(x)).flatten(1)
            margin = torch.tanh(self.margin_fc(v)).squeeze(1)
            self.last_aux = (own, margin)
        return logits, value


def net_from_checkpoint(ckpt, device):
    """Rebuild the network saved in a checkpoint. Older checkpoints only stored width, depth and board size."""
    config = ckpt.get("net_config")
    if not config:
        config = dict(channels=ckpt["channels"], blocks=ckpt["blocks"],
                      board_size=ckpt.get("board_size", 8))
    net = OthelloNet(**config).to(device)
    net.load_state_dict(ckpt["model"])
    return net


def hl_gauss_loss(bin_logits, target, sigma_ratio=0.75):
    """HL-Gauss value loss (Farebrother et al. 2024): cross-entropy against a Gaussian smeared over the bins.

    bin_logits: [N, B]; target: [N] in [-1, 1]. The Gaussian's width is sigma_ratio x the bin width.
    """
    bins = bin_logits.shape[1]
    width = 2.0 / (bins - 1)
    edges = torch.linspace(-1.0 - width / 2, 1.0 + width / 2, bins + 1, device=target.device)
    sigma = sigma_ratio * width

    # Mass of the Gaussian inside each bin, renormalised so the tails cut off at the outer edges do not matter.
    cdf = torch.special.ndtr((edges[None, :] - target[:, None].float()) / sigma)
    probs = cdf[:, 1:] - cdf[:, :-1]
    probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-8)
    return -(probs * F.log_softmax(bin_logits.float(), dim=1)).sum(dim=1).mean()


def masked_log_probs(logits, mask):
    """Log-probabilities over actions with illegal actions at exactly 0 probability.

    Every row of mask must have at least one legal action; env.cuh guarantees this
    because pass is legal whenever no square is.
    """
    legal = mask.bool()
    masked = logits.masked_fill(~legal, float("-inf"))
    return F.log_softmax(masked, dim=1)


def sample_actions(logits, mask):
    """Draw one action per row from the masked policy. Returns (actions [N] int64, log_probs [N, 65])."""
    log_probs = masked_log_probs(logits, mask)
    actions = torch.multinomial(log_probs.exp(), 1).squeeze(1)
    return actions, log_probs


def policy_entropy(log_probs, mask):
    """Entropy of each row's policy, given log_probs from masked_log_probs."""
    # -inf * 0 would be NaN, so zero the illegal entries first.
    safe = log_probs.masked_fill(~mask.bool(), 0.0)
    return -(safe.exp() * safe * mask.bool()).sum(dim=1)


def count_parameters(net):
    """Number of trainable parameters."""
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
