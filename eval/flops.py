# ---------------------------------------------------------------------------
# flops.py
#
# Counts the arithmetic the network does, so that agents can be compared by
# "strength per unit of compute" and not only by "strength per second".
#
# Convention (stated here so that both agents are counted the same way):
#   - one multiply followed by one add counts as 2 FLOPs
#   - only convolutions and fully connected layers are counted; normalisation,
#     relu and the game itself are tiny in comparison
#   - a backward pass is counted as 2 forward passes (the usual rule of thumb)
# ---------------------------------------------------------------------------


def forward_flops(channels=64, blocks=4, board_size=8):
    """FLOPs for ONE forward pass of OthelloNet on ONE position (see interface/net.py)."""
    squares = board_size * board_size                            # every convolution keeps the board size

    def conv(c_in, c_out, k):                                    # FLOPs of one k x k convolution
        # Multiply-adds per output number, times the number of outputs
        return 2 * c_in * c_out * k * k * squares

    def linear(n_in, n_out):                                     # FLOPs of one fully connected layer
        return 2 * n_in * n_out                                  # one multiply-add per weight

    total = conv(3, channels, 3)                                 # the first convolution (3 input planes)
    # Two 3x3 convolutions in every residual block
    total += blocks * 2 * conv(channels, channels, 3)
    # The policy head: a 1x1 convolution to 2 planes, then one fully connected layer
    total += conv(channels, 2, 1) + linear(2 * squares, squares + 1)
    # The value head: a 1x1 convolution to 1 plane, then two fully connected layers
    total += conv(channels, 1, 1) + linear(squares, 64) + linear(64, 1)

    return total                                                 # FLOPs per position


def tdzero_flops_per_move(channels=64, blocks=4, board_size=8):
    """FLOPs WarpZero's training spends per move of self-play (see tdzero/train.py).

    Every position is seen twice: once by the actor (forward only) and once by
    the learner (forward + backward). The extra "position after the rollout"
    adds 1/rollout more, which is left out as it depends on a setting.
    """
    f = forward_flops(channels, blocks, board_size)              # one forward pass
    # Actor forward + learner forward + learner backward (2 forwards)
    return f + f + 2 * f


def search_flops_per_move(simulations, channels=64, blocks=4):
    """FLOPs a search-based agent (AlphaZero) spends to CHOOSE one move: one forward pass per simulation."""
    return simulations * forward_flops(channels, blocks)         # the network is called once per simulation


if __name__ == "__main__":                                       # run this file to print the numbers
    f = forward_flops()                                          # the default network
    # One evaluation of one position
    print(f"forward pass          : {f / 1e6:.2f} MFLOPs per position")
    # Playing plus learning, per self-play move
    print(f"WarpZero training     : {tdzero_flops_per_move() / 1e6:.2f} MFLOPs per self-play move")
    # For comparison: what a 100-simulation search spends to choose one move
    print(f"search, 100 simulations: {search_flops_per_move(100) / 1e6:.2f} MFLOPs per move")
