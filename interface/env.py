# env.py
#
# Python side of the bridge between PyTorch and the CUDA game environment.
# PyTorch owns every array; the compiled library (env_lib.cu) gets the
# tensors' data_ptr() addresses plus PyTorch's current CUDA stream, so the
# kernels write straight into tensor memory and no position passes through
# the CPU. step() updates obs, mask, reward and status in place: clone first
# if the old contents are needed later. Also runs on the CPU with the CPU build.
import contextlib
import ctypes
import os

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GPU_LIB = os.path.join(HERE, "libothello_env.so")
CPU_LIB = os.path.join(HERE, "libothello_env_cpu.so")

# Status flags, same values as env.cuh.
STATUS_DONE = 1
STATUS_ILLEGAL = 2

# Plain Python ints must be wrapped in c_void_p or ctypes truncates them to 32 bits.
_PTR = ctypes.c_void_p
_INT = ctypes.c_int


def _load_library(want_gpu):
    """Open the compiled library and declare its function signatures to ctypes."""
    if want_gpu or not os.path.exists(CPU_LIB):
        path = GPU_LIB
    else:
        path = CPU_LIB
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Build it first: 'make libothello_env.so' on Euler, "
            f"or 'make libothello_env_cpu.so' on a machine without a GPU (run in interface/).")

    lib = ctypes.CDLL(path)
    lib.env_has_cuda.restype = _INT
    lib.env_obs_size.restype = _INT
    lib.env_mask_size.restype = _INT
    # Bitboard engine: n, 7 array addresses (+ actions for step), on_gpu, device, stream.
    lib.env_reset.restype = _INT
    lib.env_reset.argtypes = [_INT] + [_PTR] * 7 + [_INT, _INT, _PTR]
    lib.env_step.restype = _INT
    lib.env_step.argtypes = [_INT] + [_PTR] * 8 + [_INT, _INT, _PTR]
    # S x S engine (othello_n.cuh): size, n, 6 array addresses (+ actions), on_gpu, device, stream.
    lib.envn_reset.restype = _INT
    lib.envn_reset.argtypes = [_INT, _INT] + [_PTR] * 6 + [_INT, _INT, _PTR]
    lib.envn_step.restype = _INT
    lib.envn_step.argtypes = [_INT, _INT] + [_PTR] * 7 + [_INT, _INT, _PTR]
    lib.envn_children.restype = _INT
    lib.envn_children.argtypes = [_INT, _INT] + [_PTR] * 7 + [_INT, _INT, _PTR]
    return lib


class OthelloEnv:
    """Many Othello games played side by side, one action per game per step.

    board_size 8 uses the bitboard engine (env.cuh); any other even size uses the
    one-byte-per-square engine (othello_n.cuh). generic=True forces that engine on
    8 x 8 too, which is how the two engines are checked against each other.
    """

    def __init__(self, num_games, device, board_size=8, generic=False):
        self.n = int(num_games)
        self.size = int(board_size)
        self.generic = generic or self.size != 8
        self.num_actions = self.size * self.size + 1
        self.pass_action = self.size * self.size
        self.device = torch.device(device)
        self.on_gpu = self.device.type == "cuda"
        self.lib = _load_library(self.on_gpu)
        if self.on_gpu and not self.lib.env_has_cuda():
            raise RuntimeError("libothello_env.so was built without CUDA")

        # The library needs an explicit GPU index; a plain "cuda" device has none.
        if self.on_gpu:
            if self.device.index is not None:
                self.device_index = self.device.index
            else:
                self.device_index = torch.cuda.current_device()
            self.device = torch.device("cuda", self.device_index)
        else:
            self.device_index = 0

        n, dev = self.n, self.device
        # Game arrays, owned by PyTorch. Layouts match EnvArrays in env.cuh:
        # obs is [n, 3, S, S] (my discs, their discs, my legal moves), mask is [n, S*S+1].
        S, A = self.size, self.num_actions
        if self.generic:
            self.cells = torch.zeros(n, S * S, dtype=torch.uint8, device=dev)
            self.black = self.white = None
        else:
            self.black = torch.zeros(n, dtype=torch.int64, device=dev)
            self.white = torch.zeros(n, dtype=torch.int64, device=dev)
        self.side = torch.zeros(n, dtype=torch.int32, device=dev)
        self.obs = torch.zeros(n, 3, S, S, dtype=torch.float32, device=dev)
        self.mask = torch.zeros(n, A, dtype=torch.uint8, device=dev)
        self.reward = torch.zeros(n, dtype=torch.float32, device=dev)
        self.status = torch.zeros(n, dtype=torch.uint8, device=dev)
        if not self.generic:
            assert self.obs[0].numel() == self.lib.env_obs_size()
            assert self.mask[0].numel() == self.lib.env_mask_size()

        # Addresses are looked up once; the tensors never move. Order matches the C signature.
        if self.generic:
            first = (self.cells,)
        else:
            first = (self.black, self.white)
        arrays = first + (self.side, self.obs, self.mask, self.reward, self.status)
        self._arrays = [_PTR(t.data_ptr()) for t in arrays]

    def _stream(self):
        """PyTorch's current CUDA stream, so the kernel runs in order with PyTorch's own work."""
        if not self.on_gpu:
            return _PTR(0)
        return _PTR(torch.cuda.current_stream(self.device).cuda_stream)

    def reset(self):
        """Put every game at the start position and refresh obs and mask."""
        if self.generic:
            err = self.lib.envn_reset(self.size, self.n, *self._arrays,
                                      int(self.on_gpu), self.device_index, self._stream())
        else:
            err = self.lib.env_reset(self.n, *self._arrays,
                                     int(self.on_gpu), self.device_index, self._stream())
        if err != 0:
            raise RuntimeError(f"env_reset failed with error {err}")

    def step(self, actions):
        """Move every game forward by one action (0 .. S*S-1 = square, S*S = pass).

        actions: int tensor of shape [n] on the same device as the games.
        """
        if actions.dtype != torch.int32:
            actions = actions.to(torch.int32)
        actions = actions.contiguous()
        assert actions.shape == (self.n,) and actions.device == self.device

        if self.generic:
            err = self.lib.envn_step(self.size, self.n, *self._arrays, _PTR(actions.data_ptr()),
                                     int(self.on_gpu), self.device_index, self._stream())
        else:
            err = self.lib.env_step(self.n, *self._arrays, _PTR(actions.data_ptr()),
                                    int(self.on_gpu), self.device_index, self._stream())
        if err != 0:
            raise RuntimeError(f"env_step failed with error {err}")
        # 'actions' may be freed while the kernel is still queued. That is safe: PyTorch's
        # allocator only hands the block to work queued later on the same stream.

    @property
    def done(self):
        """True for every game that finished on the last step."""
        return (self.status & STATUS_DONE).bool()

    @property
    def illegal(self):
        """True for every game whose last action was illegal and had to be replaced."""
        return (self.status & STATUS_ILLEGAL).bool()


# One-move lookahead: the position after every legal move, built in one batch.
_LIBRARIES = {}


def children(obs, mask):
    """Every legal move of every position, played out.

    obs: [B, 3, S, S], mask: [B, S*S+1]. Returns (parent [k], action [k], child_obs,
    child_mask, term_value [k], is_term [k]); child k is parent[k] after action[k], seen
    by the player to move in the child. Finished children have is_term set and the real result.
    """
    on_gpu = obs.is_cuda
    if on_gpu not in _LIBRARIES:
        _LIBRARIES[on_gpu] = _load_library(on_gpu)
    lib = _LIBRARIES[on_gpu]
    S = obs.shape[-1]
    dev = obs.device

    obs = obs.float().contiguous()
    pairs = mask.bool().nonzero()
    parent = pairs[:, 0].to(torch.int32).contiguous()
    action = pairs[:, 1].to(torch.int32).contiguous()
    k = parent.numel()
    child_obs = torch.empty(k, 3, S, S, device=dev)
    child_mask = torch.empty(k, S * S + 1, dtype=torch.uint8, device=dev)
    term = torch.empty(k, device=dev)
    is_term = torch.empty(k, dtype=torch.uint8, device=dev)

    if on_gpu and dev.index is not None:
        index = dev.index
    elif on_gpu:
        index = torch.cuda.current_device()
    else:
        index = 0
    if on_gpu:
        stream = _PTR(torch.cuda.current_stream(dev).cuda_stream)
    else:
        stream = _PTR(0)

    err = lib.envn_children(S, k, _PTR(obs.data_ptr()), _PTR(parent.data_ptr()), _PTR(action.data_ptr()),
                            _PTR(child_obs.data_ptr()), _PTR(child_mask.data_ptr()), _PTR(term.data_ptr()),
                            _PTR(is_term.data_ptr()), int(on_gpu), index, stream)
    if err != 0:
        raise RuntimeError(f"envn_children failed with error {err}")
    return parent.long(), action.long(), child_obs, child_mask, term, is_term.bool()


@torch.no_grad()
def one_ply_q(net, obs, mask, autocast=None):
    """Value of every legal move for the player to move: q(s, a) = -V(child), or the real result.

    Returns q [B, S*S+1] with -inf for illegal moves.
    """
    parent, action, child_obs, _, term, is_term = children(obs, mask)
    if autocast is not None:
        ctx = autocast
    else:
        ctx = contextlib.nullcontext()
    with ctx:
        _, child_value = net(child_obs)

    # The child is seen by the opponent, so its value is negated for the mover.
    child_value = torch.where(is_term, term, child_value.float())
    q = torch.full(mask.shape, float("-inf"), device=obs.device)
    q[parent, action] = -child_value
    return q
