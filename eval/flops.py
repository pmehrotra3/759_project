# FLOP counts for the network, so agents can be compared per unit of compute.
#
# Convention: a multiply-add is 2 FLOPs; only convolutions and linear layers
# are counted; a backward pass counts as two forward passes.
def forward_flops(channels=64, blocks=4, board_size=8):
    """FLOPs for ONE forward pass of OthelloNet on ONE position (see interface/net.py)."""
    squares = board_size * board_size

    def conv(c_in, c_out, k):
        return 2 * c_in * c_out * k * k * squares

    def linear(n_in, n_out):
        return 2 * n_in * n_out

    # Stem, residual blocks (two 3x3 convs each), then the policy and value heads.
    total = conv(3, channels, 3)
    total += blocks * 2 * conv(channels, channels, 3)
    total += conv(channels, 2, 1) + linear(2 * squares, squares + 1)
    total += conv(channels, 1, 1) + linear(squares, 64) + linear(64, 1)

    return total


def tdzero_flops_per_move(channels=64, blocks=4, board_size=8):
    """Training FLOPs per self-play move (see tdzero/train.py): each position is seen
    by the actor (forward) and the learner (forward + backward). The bootstrap
    position after each rollout adds ~1/rollout more and is left out."""
    f = forward_flops(channels, blocks, board_size)
    # Actor forward + learner forward + backward (two forwards).
    return f + f + 2 * f


def search_flops_per_move(simulations, channels=64, blocks=4):
    """FLOPs a search agent spends to choose one move: one forward pass per simulation."""
    return simulations * forward_flops(channels, blocks)


if __name__ == "__main__":
    f = forward_flops()
    print(f"forward pass          : {f / 1e6:.2f} MFLOPs per position")
    print(f"WarpZero training     : {tdzero_flops_per_move() / 1e6:.2f} MFLOPs per self-play move")
    print(f"search, 100 simulations: {search_flops_per_move(100) / 1e6:.2f} MFLOPs per move")
