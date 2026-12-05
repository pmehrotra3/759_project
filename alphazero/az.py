# ---------------------------------------------------------------------------
# az.py
#
# The Python side of the AlphaZero search: drives az_lib (the trees, on the
# CPU) and the shared network (on the GPU) together.
#
#     search = BatchedSearch(net, num_games=256, simulations=64, device="cuda")
#     visits = search.run(obs)          # obs: [256, 3, 8, 8] positions to search from
#     # visits[i, a] = how often the search tried action a in game i
#
# AlphaZeroAgent wraps this in the agent interface of eval/match.py
# (obs, mask -> actions), so a search player can play any other agent.
# ---------------------------------------------------------------------------
import ctypes    # lets Python call functions in a compiled C library
import os        # file paths
import sys       # to find the interface folder
import time      # the network's share of the search time

import torch     # tensors

HERE = os.path.dirname(os.path.abspath(__file__))             # the alphazero/ folder
sys.path.insert(0, os.path.join(HERE, "..", "interface"))     # so "from net import ..." works

from net import masked_log_probs   # network scores -> legal-only probabilities

LIB_PATH = os.path.join(HERE, "libaz.so")   # built by alphazero/Makefile
NUM_ACTIONS = 65                            # 64 squares plus pass
_PTR = ctypes.c_void_p                      # the ctypes type for "a memory address"


def _load_library():
    """Open libaz.so and describe its functions to ctypes."""
    if not os.path.exists(LIB_PATH):                                  # not built yet
        # stop, and say how to build it
        raise FileNotFoundError(f"{LIB_PATH} not found. Build it first: 'make -C alphazero libaz.so'")
    lib = ctypes.CDLL(LIB_PATH)                                       # load it into this process

    lib.az_create.restype = _PTR                                      # az_create returns a handle
    lib.az_create.argtypes = [ctypes.c_int]                           # it takes the number of games
    lib.az_destroy.argtypes = [_PTR]                                  # az_destroy takes the handle
    lib.az_max_simulations.restype = ctypes.c_int                     # returns an int
    lib.az_set_roots.argtypes = [_PTR] * 4                            # handle, root_obs, obs, mask
    lib.az_expand_roots.argtypes = [_PTR] * 2                         # handle, priors
    lib.az_select.argtypes = [_PTR] * 4                               # handle, obs, mask, terminal
    lib.az_select.restype = ctypes.c_int                              # 1 if a tree ran out of room
    lib.az_backup.argtypes = [_PTR] * 3                               # handle, priors, values
    lib.az_visits.argtypes = [_PTR] * 2                               # handle, visits

    lib.azn_create.restype = _PTR                                     # the S x S version: azn_create returns a handle
    lib.azn_create.argtypes = [ctypes.c_int, ctypes.c_int]            # it takes the board size and number of games
    lib.azn_destroy.argtypes = [_PTR]                                 # azn_destroy takes the handle
    lib.azn_max_simulations.restype = ctypes.c_int                    # returns an int
    lib.azn_set_roots.argtypes = [_PTR] * 4                           # handle, root_obs, obs, mask
    lib.azn_expand_roots.argtypes = [_PTR] * 2                        # handle, priors
    lib.azn_select.argtypes = [_PTR] * 4                              # handle, obs, mask, terminal
    lib.azn_select.restype = ctypes.c_int                             # 1 if a tree ran out of room
    lib.azn_backup.argtypes = [_PTR] * 3                              # handle, priors, values
    lib.azn_visits.argtypes = [_PTR] * 2                              # handle, visits

    return lib                                                        # ready to call


def _addr(t):
    """Memory address of a CPU tensor, wrapped for ctypes."""
    return _PTR(t.data_ptr())                                         # where its numbers are


class BatchedSearch:
    """AlphaZero search for many games at once: trees on the CPU, network on the GPU."""

    def __init__(self, net, num_games, simulations, device, dirichlet_alpha=0.3, noise_weight=0.25,
                 board_size=8, generic=False):
        self.lib = _load_library()                                    # the compiled trees
        self.size = board_size                                        # squares along one side of the board
        self.generic = generic or board_size != 8                     # True: the S x S search (mcts_n.cuh)
        self.A = board_size * board_size + 1                          # actions per position: every square, plus pass

        if self.generic:                                              # the S x S search
            p = "azn_"                                                # uses the azn_* library functions
        else:                                                         # Jeffrey's 8 x 8 search
            p = "az_"                                                 # uses the az_* ones
        self._set_roots = getattr(self.lib, p + "set_roots")          # the calls for this board size: new trees
        self._expand_roots = getattr(self.lib, p + "expand_roots")    # root priors
        self._select = getattr(self.lib, p + "select")                # SELECT
        self._backup = getattr(self.lib, p + "backup")                # EXPAND + BACKUP
        self._visits = getattr(self.lib, p + "visits")                # the answer
        self._destroy = getattr(self.lib, p + "destroy")              # free the trees

        if self.generic:                                              # the S x S trees
            limit = self.lib.azn_max_simulations()                    # have this much room
        else:                                                         # the 8 x 8 trees
            limit = self.lib.az_max_simulations()                     # have this much
        if simulations > limit:                                       # a tree has a fixed amount of room
            raise ValueError(f"at most {limit} simulations per search")   # say so

        self.net = net                                                # the shared policy/value network
        self.n = num_games                                            # how many games are searched together
        self.sims = simulations                                       # simulations per move
        self.device = torch.device(device)                            # where the network runs
        self.alpha = dirichlet_alpha                                  # how "spiky" the root exploration noise is
        self.noise_weight = noise_weight                              # how much of the root prior is noise

        if self.generic:                                              # the S x S search
            self.handle = self.lib.azn_create(board_size, num_games)  # one tree per game, for this board size
        else:                                                         # Jeffrey's 8 x 8 search
            self.handle = self.lib.az_create(num_games)               # one tree per game
        if not self.handle:                                           # the library refused the board size
            raise ValueError(f"board size {board_size} is not supported (6, 8, 10 or 12)")   # say so

        S = board_size                                                # short name
        self.obs = torch.zeros(num_games, 3, S, S)                    # positions handed to the network (CPU)
        self.mask = torch.zeros(num_games, self.A, dtype=torch.uint8) # their legal actions (CPU)
        self.terminal = torch.zeros(num_games, dtype=torch.uint8)     # which leaves are finished games
        self.visits = torch.zeros(num_games, self.A)                  # the answer
        self.evaluations = 0                                          # network evaluations done (for FLOP counting)
        self.net_seconds = 0.0                                        # time spent in the network (for --profile)

    def __del__(self):
        if getattr(self, "handle", None):                             # only if the trees were made
            self._destroy(self.handle)                                # free them

    @torch.no_grad()                                                  # searching needs no gradients
    def _evaluate(self):
        """Run the network on self.obs; return (priors [n, 65], values [n]) on the CPU."""
        t0 = time.perf_counter()                                      # time the network's share of the search
        was_training = self.net.training                              # remember the network's mode
        self.net.eval()                                               # use the stored normalisation statistics
        logits, value = self.net(self.obs.to(self.device, non_blocking=True))   # ONE batched forward pass
        self.net.train(was_training)                                  # put the mode back

        priors = masked_log_probs(logits.float(), self.mask.to(self.device)).exp()   # legal-only probabilities
        self.evaluations += self.n                                    # count the positions evaluated
        priors, value = priors.cpu(), value.float().cpu()             # back to the CPU for the trees (waits for the GPU)
        self.net_seconds += time.perf_counter() - t0                  # the rest of the search is tree work
        return priors, value                                          # priors [n, 65], values [n]

    def run(self, root_obs, add_noise=False):
        """Search from the given positions. Returns visit counts [n, 65] (a CPU tensor)."""
        root_obs = root_obs.detach().to("cpu", torch.float32).contiguous()   # the trees read CPU memory
        assert root_obs.shape == (self.n, 3, self.size, self.size)    # one position per game
        self._set_roots(self.handle, _addr(root_obs), _addr(self.obs), _addr(self.mask))   # new trees
        priors, _ = self._evaluate()                                  # the network looks at every root

        if add_noise:                                                 # self-play: make the search try other moves too
            legal = self.mask.bool()                                  # where the noise may go
            # Dirichlet noise, step 1: a Gamma sample for every action
            gamma = torch.distributions.Gamma(torch.full_like(priors, self.alpha), 1.0).sample()
            gamma = gamma * legal                                     # only on legal actions
            noise = gamma / gamma.sum(dim=1, keepdim=True).clamp_min(1e-12)   # Dirichlet noise, step 2: normalise
            priors = (1 - self.noise_weight) * priors + self.noise_weight * noise   # mix it into the priors
        priors = priors.contiguous()                                  # the library reads it row by row
        self._expand_roots(self.handle, _addr(priors))                # the roots get their priors

        for _ in range(self.sims):                                    # the simulations
            # SELECT in every tree; the library returns 1 if a tree has no room left
            full = self._select(self.handle, _addr(self.obs), _addr(self.mask), _addr(self.terminal))
            if full:                                                  # a tree ran out of room
                raise RuntimeError("a search tree ran out of room")   # cannot happen with sims <= az_max_simulations
            priors, values = self._evaluate()                         # EVALUATE every leaf in one batch
            self._backup(self.handle, _addr(priors.contiguous()), _addr(values.contiguous()))   # EXPAND + BACKUP

        self._visits(self.handle, _addr(self.visits))                 # read the root visit counts
        return self.visits.clone()                                    # a copy, so the next search cannot change it


class AlphaZeroAgent:
    """Plays the most-visited move after a search (agent interface of eval/match.py)."""

    def __init__(self, net, simulations, device):
        self.net = net                                                # the network that guides the search
        self.sims = simulations                                       # simulations per move
        self.device = torch.device(device)                            # where the network runs
        self._search = None                                           # ONE set of trees, reused (0.5 MB per tree)

    def __call__(self, obs, mask):
        n = obs.shape[0]                                              # how many positions to play
        if self._search is None or self._search.n < n:                # no trees yet, or not enough of them
            # make enough trees for this many positions, on this board size
            self._search = BatchedSearch(self.net, n, self.sims, self.device,
                                         board_size=obs.shape[-1])
        cap = self._search.n                                          # how many positions the trees search at once

        rows = obs.detach().cpu().float()                             # the positions, on the CPU for the trees
        if n < cap:                                                   # fewer positions than trees
            # fill the spare trees with copies of the first position (their answers are ignored)
            rows = torch.cat([rows, rows[:1].expand(cap - n, -1, -1, -1)])
        visits = self._search.run(rows)[:n]                           # search, and keep only the real positions

        visits = visits * mask.cpu().float()                          # only legal actions count
        visits[mask.cpu().sum(dim=1) == 0, -1] = 1                    # (safety) no legal action: pass (last action)
        return visits.argmax(dim=1).to(obs.device)                    # the most-visited legal action
