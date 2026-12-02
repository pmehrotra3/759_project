# ---------------------------------------------------------------------------
# env.py
#
# The Python side of the bridge between PyTorch and our CUDA game environment.
#
#     env = OthelloEnv(16384, torch.device("cuda"))   # 16,384 games on the GPU
#     env.reset()                                     # every game at the start position
#     logits, value = net(env.obs)                    # the network reads env.obs directly
#     actions, _ = sample_actions(logits, env.mask)   # pick one action per game
#     env.step(actions)                               # every game moves forward by one action
#
# How the zero-copy part works:
#   - PyTorch allocates every array (env.obs, env.mask, ...) as an ordinary tensor.
#   - tensor.data_ptr() gives the memory address of a tensor's numbers.
#   - We pass those addresses to our compiled library (interface/env_lib.cu).
#   - On the GPU, our kernel then writes straight into the tensors' GPU memory.
#   So the network and the game share the same GPU memory, and no position
#   ever travels through the CPU.
#
# IMPORTANT: step() overwrites env.obs, env.mask, env.reward and env.status IN PLACE.
# PyTorch cannot see our kernel writing to them. If you need the old contents after
# the next step (for example to compute gradients later), take a .clone() first.
#
# The same class also works on the CPU (device "cpu"), using the CPU build of
# the library, so the whole training loop can be tried on a laptop.
# ---------------------------------------------------------------------------
import contextlib   # a 'do nothing' context manager
import ctypes    # lets Python call functions in a compiled C library
import os        # file paths

import torch     # tensors

HERE = os.path.dirname(os.path.abspath(__file__))              # the folder this file is in (interface/)
GPU_LIB = os.path.join(HERE, "libothello_env.so")              # the build with the GPU path (made with nvcc)
CPU_LIB = os.path.join(HERE, "libothello_env_cpu.so")          # the CPU-only build (made with g++)

STATUS_DONE = 1      # status flag: the game finished on this step and was restarted (same as env.cuh)
# Status flag: the action was illegal and a legal one was played instead (same as env.cuh)
STATUS_ILLEGAL = 2

_PTR = ctypes.c_void_p   # the ctypes type for "a memory address"; plain Python ints must be wrapped in this
_INT = ctypes.c_int      # the ctypes type for a C int


def _load_library(want_gpu):
    """Open the compiled library and describe its functions to ctypes."""
    if want_gpu or not os.path.exists(CPU_LIB):                # GPU use, or there is no CPU build
        path = GPU_LIB                                         # the GPU build
    else:                                                      # CPU use with a CPU build available
        path = CPU_LIB                                         # prefer the CPU build
    if not os.path.exists(path):                               # the library has not been built yet
        raise FileNotFoundError(                               # stop with a helpful message
            f"{path} not found. Build it first: 'make libothello_env.so' on Euler, "   # on the cluster
            # Anywhere else
            f"or 'make libothello_env_cpu.so' on a machine without a GPU (run in interface/).")

    lib = ctypes.CDLL(path)                                    # load the library into this process
    lib.env_has_cuda.restype = _INT                            # env_has_cuda() returns an int
    lib.env_obs_size.restype = _INT                            # env_obs_size() returns an int
    lib.env_mask_size.restype = _INT                           # env_mask_size() returns an int
    lib.env_reset.restype = _INT                               # env_reset(...) returns an error code
    # N, 7 array addresses, on_gpu, device, stream
    lib.env_reset.argtypes = [_INT] + [_PTR] * 7 + [_INT, _INT, _PTR]
    lib.env_step.restype = _INT                                # env_step(...) returns an error code
    # N, 7 arrays + actions, on_gpu, device, stream
    lib.env_step.argtypes = [_INT] + [_PTR] * 8 + [_INT, _INT, _PTR]
    # The S x S version (othello_n.cuh) returns an error code
    lib.envn_reset.restype = _INT
    # size, n, 6 array addresses, on_gpu, device, stream
    lib.envn_reset.argtypes = [_INT, _INT] + [_PTR] * 6 + [_INT, _INT, _PTR]
    lib.envn_step.restype = _INT                               # returns an error code
    # size, n, 6 arrays + actions, on_gpu, device, stream
    lib.envn_step.argtypes = [_INT, _INT] + [_PTR] * 7 + [_INT, _INT, _PTR]
    lib.envn_children.restype = _INT                           # child positions for one-move lookahead
    # size, k, 7 arrays, on_gpu, device, stream
    lib.envn_children.argtypes = [_INT, _INT] + [_PTR] * 7 + [_INT, _INT, _PTR]
    return lib                                                 # ready to call


class OthelloEnv:
    """Many Othello games played side by side, one action per game per step.

    board_size 8 uses the bitboard engine (env.cuh); any other even size (6, 10, 12) uses the
    one-byte-per-square engine (othello_n.cuh). generic=True forces that engine on 8 x 8 too,
    which is how the two engines are checked against each other.
    """

    def __init__(self, num_games, device, board_size=8, generic=False):
        self.n = int(num_games)                                    # how many games
        self.size = int(board_size)                                # squares along one side of the board
        # Which engine: one byte per square, or bitboards
        self.generic = generic or self.size != 8
        self.num_actions = self.size * self.size + 1               # every square, plus pass
        self.pass_action = self.size * self.size                   # the number that means "pass"
        self.device = torch.device(device)                         # where the games live (cpu or cuda)
        self.on_gpu = self.device.type == "cuda"                   # True when the games are on a GPU
        self.lib = _load_library(self.on_gpu)                      # the compiled environment
        # Asked for a GPU but the library has no GPU path
        if self.on_gpu and not self.lib.env_has_cuda():
            raise RuntimeError("libothello_env.so was built without CUDA")   # stop with a clear message

        if self.on_gpu:                                            # for GPU use we need to know which GPU
            if self.device.index is not None:                      # the device came with a number
                self.device_index = self.device.index              # use it
            else:                                                  # plain "cuda"
                self.device_index = torch.cuda.current_device()    # the GPU PyTorch is using now
            # Remember the device with its number filled in
            self.device = torch.device("cuda", self.device_index)
        else:                                                      # CPU use
            self.device_index = 0                                  # the library ignores this for CPU memory

        n, dev = self.n, self.device                               # short names for the lines below
        # ---- the game arrays, owned by PyTorch (see EnvArrays in env.cuh for the meaning of each) ----
        S, A = self.size, self.num_actions                         # board side and number of actions
        if self.generic:                                           # one byte per square
            self.cells = torch.zeros(n, S * S, dtype=torch.uint8, device=dev)   # 0 empty, 1 black, 2 white
            self.black = self.white = None                         # (only the bitboard engine has these)
        else:                                                      # bitboards
            # Black's discs, one 64-bit number per game
            self.black = torch.zeros(n, dtype=torch.int64, device=dev)
            self.white = torch.zeros(n, dtype=torch.int64, device=dev)      # white's discs
        # Who is to move: 0 = black, 1 = white
        self.side = torch.zeros(n, dtype=torch.int32, device=dev)
        self.obs = torch.zeros(n, 3, S, S, dtype=torch.float32, device=dev) # network input planes
        self.mask = torch.zeros(n, A, dtype=torch.uint8, device=dev)        # 1 where an action is legal
        # Result of a game that just finished
        self.reward = torch.zeros(n, dtype=torch.float32, device=dev)
        self.status = torch.zeros(n, dtype=torch.uint8, device=dev)         # STATUS_ flags from the last step
        if not self.generic:                                       # the bitboard library has fixed sizes...
            assert self.obs[0].numel() == self.lib.env_obs_size()  # ...it must agree on the obs row size
            assert self.mask[0].numel() == self.lib.env_mask_size()   # and on the mask row size

        # ---- the addresses of those arrays, looked up once (the tensors never move) ----
        if self.generic:                                           # one byte per square
            first = (self.cells,)                                  # the board array of that engine
        else:                                                      # bitboards
            first = (self.black, self.white)                       # the two board arrays of that engine
        # Same order as the C function
        arrays = first + (self.side, self.obs, self.mask, self.reward, self.status)
        # Wrap each address so ctypes passes all 64 bits
        self._arrays = [_PTR(t.data_ptr()) for t in arrays]

    def _stream(self):
        """The CUDA stream PyTorch is currently using, so our kernel runs in order with PyTorch's work."""
        if not self.on_gpu:                                        # CPU memory: there are no streams
            return _PTR(0)                                         # pass a null address
        # The raw stream handle (0 = default stream)
        return _PTR(torch.cuda.current_stream(self.device).cuda_stream)

    def reset(self):
        """Put every game at the start position and refresh obs and mask."""
        if self.generic:                                           # one byte per square
            # Call the library: board size, the arrays, where the memory is and which stream
            err = self.lib.envn_reset(self.size, self.n, *self._arrays,
                                      int(self.on_gpu), self.device_index, self._stream())
        else:                                                      # bitboards
            # Call the library: the arrays, where the memory is and which stream
            err = self.lib.env_reset(self.n, *self._arrays,
                                     int(self.on_gpu), self.device_index, self._stream())
        if err != 0:                                               # the library reported a problem
            raise RuntimeError(f"env_reset failed with error {err}")   # stop with the error number

    def step(self, actions):
        """Move every game forward by one action (0 .. S*S-1 = square, S*S = pass).

        actions: tensor of shape [n] on the same device as the games.
        Afterwards obs, mask, reward and status describe the new positions.
        """
        if actions.dtype != torch.int32:                           # the kernel reads 32-bit ints
            # Convert (PyTorch's sampler returns 64-bit ints)
            actions = actions.to(torch.int32)
        # Make sure the numbers sit next to each other in memory
        actions = actions.contiguous()
        # One action per game, in the right place
        assert actions.shape == (self.n,) and actions.device == self.device

        if self.generic:                                           # one byte per square
            # Call the library: board size, the arrays plus the actions, where the memory is and which stream
            err = self.lib.envn_step(self.size, self.n, *self._arrays, _PTR(actions.data_ptr()),
                                     int(self.on_gpu), self.device_index, self._stream())
        else:                                                      # bitboards
            # Call the library: the 7 arrays plus the actions, where the memory is and which stream
            err = self.lib.env_step(self.n, *self._arrays, _PTR(actions.data_ptr()),
                                    int(self.on_gpu), self.device_index, self._stream())
        if err != 0:                                               # the library reported a problem
            raise RuntimeError(f"env_step failed with error {err}")    # stop with the error number
        # 'actions' stays alive until this function returns. On the GPU the kernel may still be
        # queued then, but PyTorch does not hand freed GPU memory back to the driver, and anything
        # that reuses it is queued on the same stream AFTER our kernel, so the read is safe.

    @property
    def done(self):
        """True for every game that finished on the last step."""
        return (self.status & STATUS_DONE).bool()                  # pick out the "done" flag

    @property
    def illegal(self):
        """True for every game whose last action was illegal and had to be replaced."""
        return (self.status & STATUS_ILLEGAL).bool()               # pick out the "illegal" flag


# ---------------------------------------------------------------------------
# One-move lookahead: the position after every legal move, evaluated in one batch
# ---------------------------------------------------------------------------
_LIBRARIES = {}   # the loaded library, one for CPU use and one for GPU use


def children(obs, mask):
    """Every legal move of every position, played out.

    obs : [B, 3, S, S] positions (network input), mask: [B, S*S+1] legal actions (bool or 0/1)
    Returns (parent [k], action [k], child_obs [k, 3, S, S], child_mask [k, S*S+1],
             term_value [k], is_term [k]) where child k is position parent[k] after action[k],
    seen by the player to move in the child. For a finished game is_term is True and
    term_value is the real result for that player.
    """
    on_gpu = obs.is_cuda                                       # where the positions are
    if on_gpu not in _LIBRARIES:                               # first use on this kind of device
        _LIBRARIES[on_gpu] = _load_library(on_gpu)             # load the matching library
    lib = _LIBRARIES[on_gpu]                                   # the compiled code
    S = obs.shape[-1]                                          # board side
    dev = obs.device                                           # where everything goes

    obs = obs.float().contiguous()                             # the kernel reads 32-bit floats in order
    pairs = mask.bool().nonzero()                              # (row, action) of every legal move
    parent = pairs[:, 0].to(torch.int32).contiguous()          # which position each child comes from
    action = pairs[:, 1].to(torch.int32).contiguous()          # which move was played
    k = parent.numel()                                         # number of children
    child_obs = torch.empty(k, 3, S, S, device=dev)            # their network input
    child_mask = torch.empty(k, S * S + 1, dtype=torch.uint8, device=dev)   # their legal actions
    term = torch.empty(k, device=dev)                          # real results of finished games
    is_term = torch.empty(k, dtype=torch.uint8, device=dev)    # which children are finished games

    if on_gpu and dev.index is not None:                       # the device came with a GPU number
        index = dev.index                                      # use it
    elif on_gpu:                                               # plain "cuda"
        index = torch.cuda.current_device()                    # the GPU PyTorch is using now
    else:                                                      # CPU memory
        index = 0                                              # the library ignores this
    if on_gpu:                                                 # GPU memory
        stream = _PTR(torch.cuda.current_stream(dev).cuda_stream)   # PyTorch's current stream
    else:                                                      # CPU memory: there are no streams
        stream = _PTR(0)                                       # a null address

    # Build them all at once: the parents, the (parent, action) pairs, the four outputs
    err = lib.envn_children(S, k, _PTR(obs.data_ptr()), _PTR(parent.data_ptr()), _PTR(action.data_ptr()),
                            _PTR(child_obs.data_ptr()), _PTR(child_mask.data_ptr()), _PTR(term.data_ptr()),
                            _PTR(is_term.data_ptr()), int(on_gpu), index, stream)
    if err != 0:                                               # the library reported a problem
        raise RuntimeError(f"envn_children failed with error {err}")   # stop with the error number
    # Everything about the children
    return parent.long(), action.long(), child_obs, child_mask, term, is_term.bool()


@torch.no_grad()                                               # lookahead needs no gradients
def one_ply_q(net, obs, mask, autocast=None):
    """Value of every legal move, seen by the player to move: q(s, a) = -V(child), or the real result.

    Returns q [B, S*S+1] with -inf for illegal moves.
    """
    parent, action, child_obs, _, term, is_term = children(obs, mask)   # every child position
    if autocast is not None:                                   # the caller wants 16-bit floats
        ctx = autocast                                         # use their autocast context
    else:                                                      # full precision
        ctx = contextlib.nullcontext()                         # a context that does nothing
    with ctx:                                                  # the network's opinion of every child
        _, child_value = net(child_obs)                        # one batched forward pass

    child_value = torch.where(is_term, term, child_value.float())   # finished games use the real result
    q = torch.full(mask.shape, float("-inf"), device=obs.device)   # start with every move illegal
    # What is good for the opponent is bad for the mover
    q[parent, action] = -child_value
    return q                                                   # one value per legal move
