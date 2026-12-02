# ---------------------------------------------------------------------------
# az_gpu.py
#
# The Python side of the GPU AlphaZero search: drives az_gpu.cu (the trees,
# on the GPU) and the shared network (also on the GPU) together.
#
#     search = GpuBatchedSearch(net, num_games=512, simulations=32, device="cuda")
#     visits = search.run(obs)          # obs: [512, 3, 8, 8] positions to search from
#     # visits[i, a] = how often the search tried action a in game i (a GPU tensor)
#
# It is a drop-in replacement for BatchedSearch in az.py: same constructor,
# same run(), same answer. The difference is where the trees live:
#
#   BatchedSearch (az.py + az_lib.cpp)       GpuBatchedSearch (this file + az_gpu.cu)
#   ----------------------------------       ----------------------------------------
#   trees in CPU memory, OpenMP threads      trees in GPU memory, one CUDA thread per game
#   every simulation: leaf positions         nothing is copied: the kernels write the
#     copied CPU -> GPU, network answers       network input straight into a GPU tensor
#     copied GPU -> CPU                        and read the answers straight from GPU tensors
#   33 CPU/GPU round trips per move          one small read per move (the overflow check)
#
# With no noise, both give exactly the same visit counts from the same
# positions (test_az_gpu.py checks this), so swapping one for the other only
# changes the speed.
#
# Only 8 x 8 boards: the search is Jeffrey's mcts.cuh, which uses bitboards.
#
# Device "cpu" also works: the library then runs the same per-game code in a
# plain loop. That is only for testing on machines without a GPU.
# ---------------------------------------------------------------------------
import ctypes    # lets Python call functions in a compiled C library
import os        # file paths
import sys       # to find the interface folder

import torch     # tensors

HERE = os.path.dirname(os.path.abspath(__file__))             # the alphazero/ folder
sys.path.insert(0, os.path.join(HERE, "..", "interface"))     # so "from net import ..." works

from net import masked_log_probs   # network scores -> legal-only probabilities

GPU_LIB = os.path.join(HERE, "libaz_gpu.so")       # built with nvcc: GPU path and CPU path (make libaz_gpu.so)
CPU_LIB = os.path.join(HERE, "libaz_gpu_cpu.so")   # built with g++: CPU path only (make libaz_gpu_cpu.so)
NUM_ACTIONS = 65                                   # 64 squares plus pass
_PTR = ctypes.c_void_p                             # the ctypes type for "a memory address"
_INT = ctypes.c_int                                # the ctypes type for a C int

# The five search steps all take: n, trees, paths, leaves, <their own arrays>, on_gpu, device, stream
_STEP_ARRAYS = {                                   # how many arrays of their own each step takes
    "azg_set_roots": 3,                            # root_obs, obs, mask
    "azg_expand_roots": 1,                         # priors
    "azg_select": 4,                               # obs, mask, terminal, overflow
    "azg_backup": 2,                               # priors, values
    "azg_visits": 1,                               # visits
}


def _load_library(want_gpu):
    """Open the compiled library and describe its functions to ctypes."""
    if want_gpu or not os.path.exists(CPU_LIB):                               # GPU use, or no CPU build
        path = GPU_LIB                                                        # the GPU build
    else:                                                                     # CPU use with a CPU build
        path = CPU_LIB                                                        # prefer the CPU build
    if not os.path.exists(path):                                              # not built yet
        raise FileNotFoundError(                                              # stop, and say how to build it
            f"{path} not found. Build it first: 'make -C alphazero libaz_gpu.so' on Euler, "   # with nvcc
            f"or 'make -C alphazero libaz_gpu_cpu.so' on a machine without a GPU.")            # or without
    lib = ctypes.CDLL(path)                                                   # load it into this process

    lib.azg_has_cuda.restype = _INT                                           # 1 if built with nvcc
    lib.azg_tree_bytes.restype = ctypes.c_longlong                            # bytes of one tree
    lib.azg_path_bytes.restype = ctypes.c_longlong                            # bytes of one path
    lib.azg_obs_size.restype = _INT                                           # numbers per obs row
    lib.azg_mask_size.restype = _INT                                          # numbers per mask row
    lib.azg_max_simulations.restype = _INT                                    # room in a tree

    for name, k in _STEP_ARRAYS.items():                                      # the five search steps
        fn = getattr(lib, name)                                               # look the function up
        fn.restype = _INT                                                     # each returns an error code
        # n, the 3 search arrays + its own k arrays, on_gpu, device, stream
        fn.argtypes = [_INT] + [_PTR] * (3 + k) + [_INT, _INT, _PTR]

    return lib                                                                # ready to call


def _addr(t):
    """Memory address of a tensor, wrapped for ctypes."""
    return _PTR(t.data_ptr())                                                 # where its numbers are


class GpuBatchedSearch:
    """AlphaZero search for many games at once: trees AND network on the GPU."""

    def __init__(self, net, num_games, simulations, device, dirichlet_alpha=0.3, noise_weight=0.25,
                 board_size=8):
        if board_size != 8:                                           # mcts.cuh is the 8 x 8 bitboard search
            # any other size must use the CPU search
            raise ValueError(
                "GpuBatchedSearch supports 8 x 8 boards only (use BatchedSearch for other sizes)")

        self.device = torch.device(device)                            # where the trees and the network live
        self.on_gpu = self.device.type == "cuda"                      # True: launch kernels; False: CPU loops (tests)
        if self.on_gpu and self.device.index is None:                 # "cuda" without a number
            self.device = torch.device("cuda", torch.cuda.current_device())   # fill the number in
        if self.on_gpu:                                               # GPU memory
            self.device_index = self.device.index                     # the library needs to know which GPU
        else:                                                         # CPU memory
            self.device_index = 0                                     # the library ignores this

        self.lib = _load_library(self.on_gpu)                         # the compiled search
        if self.on_gpu and not self.lib.azg_has_cuda():               # asked for the GPU, but the library has none
            raise RuntimeError("libaz_gpu.so was built without CUDA")   # say so
        limit = self.lib.azg_max_simulations()                        # room in a tree
        if simulations > limit:                                       # a tree has a fixed amount of room
            raise ValueError(f"at most {limit} simulations per search")   # say so
        assert self.lib.azg_obs_size() == 3 * 8 * 8                   # the library and net.py agree on the input size
        assert self.lib.azg_mask_size() == NUM_ACTIONS                # ...and on the number of actions

        self.net = net                                                # the shared policy/value network
        self.n = n = int(num_games)                                   # how many games are searched together
        self.sims = simulations                                       # simulations per move
        self.alpha = dirichlet_alpha                                  # how "spiky" the root exploration noise is
        self.noise_weight = noise_weight                              # how much of the root prior is noise
        self.evaluations = 0                                          # network evaluations done (for FLOP counting)
        dev = self.device                                             # short name

        # ---- the search's own memory: raw bytes, laid out by az_gpu.cu (Tree and Path structs) ----
        self.trees = torch.empty(n * self.lib.azg_tree_bytes(), dtype=torch.uint8, device=dev)   # one tree per game
        self.paths = torch.empty(n * self.lib.azg_path_bytes(), dtype=torch.uint8, device=dev)   # one path per game
        self.leaves = torch.full((n,), -1, dtype=torch.int32, device=dev)   # the leaf each SELECT reached

        # ---- what the search hands to the network, and the answer ----
        self.obs = torch.zeros(n, 3, 8, 8, dtype=torch.float32, device=dev)        # positions for the network
        self.mask = torch.zeros(n, NUM_ACTIONS, dtype=torch.uint8, device=dev)     # their legal actions
        self.terminal = torch.zeros(n, dtype=torch.uint8, device=dev)              # which leaves are finished games
        self.visits = torch.zeros(n, NUM_ACTIONS, dtype=torch.float32, device=dev) # the answer
        self.overflow = torch.zeros(1, dtype=torch.int32, device=dev)              # 1 if a tree ran out of room

        # the tensors never move, so look their addresses up once: the first three arrays of every call
        self._search = [_addr(self.trees), _addr(self.paths), _addr(self.leaves)]

    # ---- calling the library ----
    def _stream(self):
        """The CUDA stream PyTorch is currently using, so our kernels run in order with the network."""
        if not self.on_gpu:                                           # CPU memory: there are no streams
            return _PTR(0)                                            # a null stream
        return _PTR(torch.cuda.current_stream(self.device).cuda_stream)   # the raw stream handle

    def _call(self, name, *arrays):
        """Run one search step on every game. arrays: this step's own tensors, in the C order."""
        fn = getattr(self.lib, name)                                  # the C function
        err = fn(self.n, *self._search, *[_addr(t) for t in arrays],  # n, the search arrays, this step's arrays
                 int(self.on_gpu), self.device_index, self._stream()) # where the memory is and which stream
        if err != 0:                                                  # the launch failed
            raise RuntimeError(f"{name} failed with CUDA error {err}")   # say which step and which error

    # ---- the network ----
    @torch.no_grad()                                                  # searching needs no gradients
    def _evaluate(self):
        """Run the network on self.obs; return (priors [n, 65], values [n]), both still on the device."""
        was_training = self.net.training                              # remember the network's mode
        self.net.eval()                                               # use the stored normalisation statistics
        logits, value = self.net(self.obs)                            # ONE batched forward pass (obs is already here)
        self.net.train(was_training)                                  # put the mode back

        priors = masked_log_probs(logits.float(), self.mask).exp()    # legal-only probabilities
        self.evaluations += self.n                                    # count the positions evaluated
        return priors.contiguous(), value.float().reshape(-1).contiguous()   # rows the kernels can read directly

    # ---- the search ----
    def run(self, root_obs, add_noise=False):
        """Search from the given positions. Returns visit counts [n, 65] on the search's device."""
        # move the positions to the search's device (a no-op when they are already a GPU float tensor)
        root_obs = root_obs.detach().to(self.device, torch.float32).contiguous()
        assert root_obs.shape == (self.n, 3, 8, 8)                    # one position per game
        self.overflow.zero_()                                         # no tree has run out of room yet
        self._call("azg_set_roots", root_obs, self.obs, self.mask)    # new trees; root positions -> self.obs
        priors, _ = self._evaluate()                                  # the network looks at every root

        if add_noise:                                                 # self-play: make the search try other moves too
            legal = self.mask.bool()                                  # where the noise may go
            # Dirichlet noise, step 1: a Gamma sample for every action
            gamma = torch.distributions.Gamma(torch.full_like(priors, self.alpha), 1.0).sample()
            gamma = gamma * legal                                     # only on legal actions
            noise = gamma / gamma.sum(dim=1, keepdim=True).clamp_min(1e-12)   # Dirichlet noise, step 2: normalise
            # mix it into the priors, as one block of rows the kernel can read
            priors = ((1 - self.noise_weight) * priors + self.noise_weight * noise).contiguous()
        self._call("azg_expand_roots", priors)                        # the roots get their priors

        for _ in range(self.sims):                                    # the simulations
            self._call("azg_select", self.obs, self.mask, self.terminal, self.overflow)   # SELECT: leaves -> self.obs
            priors, values = self._evaluate()                         # EVALUATE every leaf in one batch
            self._call("azg_backup", priors, values)                  # EXPAND + BACKUP

        self._call("azg_visits", self.visits)                         # read the root visit counts
        if self.overflow.item():                                      # the one read back to the CPU per search
            raise RuntimeError("a search tree ran out of room")       # cannot happen with sims <= azg_max_simulations
        return self.visits.clone()                                    # a copy, so the next search cannot change it
        # Why it is safe to let 'priors' and 'values' go out of scope while a kernel may still be
        # queued: PyTorch does not hand freed GPU memory back to the driver, and anything that
        # reuses it is queued on the same stream AFTER our kernel (same argument as env.py).


class GpuAlphaZeroAgent:
    """Plays the most-visited move after a GPU search (agent interface of eval/match.py).

    Gives exactly the same moves as az.AlphaZeroAgent, only faster on a GPU.
    """

    def __init__(self, net, simulations, device):
        self.net = net                                                # the network that guides the search
        self.sims = simulations                                       # simulations per move
        self.device = torch.device(device)                            # where the search runs
        self._search = None                                           # ONE set of trees, reused

    def __call__(self, obs, mask):
        n = obs.shape[0]                                              # how many positions to play
        if self._search is None or self._search.n < n:                # no trees yet, or not enough of them
            # make enough trees for this many positions (board_size must be 8)
            self._search = GpuBatchedSearch(self.net, n, self.sims, self.device,
                                            board_size=obs.shape[-1])
        cap = self._search.n                                          # how many positions the trees search at once

        rows = obs.detach().to(self._search.device, torch.float32)    # the positions, where the trees are
        if n < cap:                                                   # fewer positions than trees
            # fill the spare trees with copies of the first position (their answers are ignored)
            rows = torch.cat([rows, rows[:1].expand(cap - n, -1, -1, -1)])
        visits = self._search.run(rows)[:n]                           # search, and keep only the real positions

        m = mask.to(visits.device)                                    # the legal actions, next to the visits
        visits = visits * m.float()                                   # only legal actions count
        visits[m.sum(dim=1) == 0, -1] = 1                             # (safety) no legal action: pass (last action)
        return visits.argmax(dim=1).to(obs.device)                    # the most-visited legal action
