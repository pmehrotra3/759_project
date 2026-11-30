# ---------------------------------------------------------------------------
# train.py
#
# WarpZero self-play training: an actor-critic network trained with n-step /
# TD(lambda) targets and PPO-clipped policy updates, with NO tree search.
#
#   Run from the project root, for example:
#       python tdzero/train.py --games 4096 --updates 600
#       python tdzero/train.py --amp --graph --overlap --gpus 2     (all speed-ups on)
#
# There are two copies of the network on each GPU:
#   the ACTOR   plays the games (no gradients), and
#   the LEARNER is the one being trained.
# One "update" does this on every GPU:
#   1. SWAP   : the rollout the actor just played becomes the learner's data,
#               and the actor receives the learner's newest weights.
#   2. PLAY   : the actor plays the NEXT rollout: --rollout steps of all the
#               games, one batched forward pass per step.
#   3. LEARN  : the learner looks at the rollout from step 1 again (this time
#               with gradients), builds the TD targets (targets.py), and
#               takes --minibatches x --epochs gradient steps: the critic is pulled towards the
#               targets, the actor is pushed towards actions that turned out
#               better than the critic expected, and an entropy bonus keeps it
#               exploring.
# So the data the learner sees was always played with weights that are one
# update old. That is what makes it possible to PLAY and LEARN at the same time.
#
# The speed-up switches (each one can be turned on by itself, to measure it):
#   --amp      do the network maths in 16-bit floats where that is safe
#   --graph    record the whole PLAY phase once as a CUDA graph and replay it
#              with one call, instead of launching every small GPU job from Python
#   --overlap  run PLAY on its own CUDA stream, so the GPU can work on PLAY and
#              LEARN at the same time instead of one after the other
#              (only the first GPU is recorded: on Euler, PyTorch's graph capture fails on
#              a second GPU, and the measured gain from the graph is about 1%, so the
#              other GPUs simply launch their play phase the normal way)
#   --gpus G   use G GPUs: each plays its own games and computes its own
#              gradients, the gradients are averaged, and every GPU gets the
#              same new weights
#
# NOTE on moving data between GPUs: on Euler, copying a tensor directly from one
# GPU to another (tensor.to("cuda:1")) was measured to be slow AND to return
# wrong numbers, while the same copy routed through the CPU is correct and takes
# about 0.2 ms for the whole network. So gradients and weights always travel
# GPU -> CPU -> GPU here, as one long vector.
# ---------------------------------------------------------------------------
import argparse   # command-line options
import contextlib # a "do nothing" context manager for when a switch is off
import csv        # writing the log file
import os         # file paths
import sys        # to find the other folders
import time       # timing

import torch                      # tensors and automatic gradients
import torch.nn.functional as F   # loss functions
from torch.nn.utils import parameters_to_vector, vector_to_parameters   # weights <-> one long vector

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the project folder
sys.path.insert(0, os.path.join(ROOT, "interface"))                     # so "from env import ..." works
sys.path.insert(0, os.path.join(ROOT, "eval"))                          # so "from match import ..." works

from env import OthelloEnv, children, one_ply_q         # the game environment (CUDA kernels behind it), and one-move lookahead
from net import OthelloNet, sample_actions, masked_log_probs, policy_entropy, count_parameters, hl_gauss_loss   # the shared network
from match import NetAgent, RandomAgent, play_match     # for measuring strength against a random player
from targets import lambda_targets                      # the TD(lambda) targets


def parse_args():
    """Read the command-line options."""
    p = argparse.ArgumentParser(description="WarpZero: actor-critic self-play with n-step TD targets")   # the option reader
    p.add_argument("--games", type=int, default=4096, help="games played side by side on each GPU")       # batch of games
    p.add_argument("--rollout", type=int, default=8, help="steps played between two weight updates")     # T
    p.add_argument("--n-step", type=int, default=3, help="how many steps ahead the TD target looks")     # n
    p.add_argument("--lam", type=float, default=1.0, help="TD(lambda): weight on looking further ahead (1 = only the n-step target)")   # lambda
    p.add_argument("--target", choices=["lambda", "mean"], default="lambda", help="lambda: TD(lambda) average; mean: plain average of the 1..n-step targets")   # how to combine them
    p.add_argument("--updates", type=int, default=600, help="number of weight updates to run")           # length of the run
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")                               # step size of the optimiser
    p.add_argument("--entropy", type=float, default=0.01, help="weight of the entropy bonus")            # exploration pressure
    p.add_argument("--value-coef", type=float, default=0.5, help="weight of the critic's loss")          # balance between the two heads
    p.add_argument("--grad-clip", type=float, default=1.0, help="largest allowed gradient size")         # keeps updates stable
    p.add_argument("--minibatches", type=int, default=1, help="optimizer steps per pass over a rollout (1 = one big step, the original way)")   # more, smaller steps
    p.add_argument("--epochs", type=int, default=1, help="passes over each rollout")                       # reuse each rollout this many times
    p.add_argument("--clip", type=float, default=0.2, help="PPO cap on how far a step may move a move's probability")   # keeps many steps safe
    # ---- techniques from the literature (reports/TD learning improvements for WarpZero.md); all off by default ----
    p.add_argument("--adv-lam", type=float, default=None, help="separate TD(lambda) for the advantage (default: same as --lam)")   # GAE-style split
    p.add_argument("--teacher", type=float, default=0.0, help="weight of the one-move all-children policy target (Muesli CMPO)")   # technique 1
    p.add_argument("--teacher-frac", type=float, default=0.25, help="share of positions that get the teacher target")   # its cost
    p.add_argument("--teacher-beta", type=float, default=2.0, help="how sharply the teacher prefers higher-value moves")   # its sharpness
    p.add_argument("--teacher-clip", type=float, default=1.0, help="cap on each move's boost in the teacher target")   # CMPO clip
    p.add_argument("--value-epochs", type=int, default=0, help="extra value-only passes per rollout (PPG)")   # extra critic training
    p.add_argument("--lr-decay", action="store_true", help="lower the learning rate linearly to 10%% by the end of the run")   # stability
    p.add_argument("--past-frac", type=float, default=0.0, help="share of games played against a frozen past copy")   # stability
    p.add_argument("--snapshot-every", type=int, default=50, help="updates between saving a past copy")   # how often
    p.add_argument("--snapshots", type=int, default=8, help="how many past copies to keep")   # pool size
    p.add_argument("--global-pool", action="store_true", help="KataGo global pooling in every residual block")   # technique 5
    p.add_argument("--value-bins", type=int, default=0, help="> 0: classification value head with this many bins (HL-Gauss)")   # extra
    p.add_argument("--aux", type=float, default=0.0, help="weight of the ownership + final-margin auxiliary losses")   # technique 5
    p.add_argument("--augment", action="store_true", help="random board rotation/reflection for every minibatch")   # 8-fold symmetry
    p.add_argument("--channels", type=int, default=64, help="width of the network")                      # network size
    p.add_argument("--blocks", type=int, default=4, help="number of residual blocks")                    # network size
    p.add_argument("--board-size", type=int, default=8, help="squares along one side of the board (6, 8, 10 or 12)")   # longer games on bigger boards
    p.add_argument("--amp", action="store_true", help="speed-up: 16-bit floats in the network")          # switch 1
    p.add_argument("--graph", action="store_true", help="speed-up: replay the play phase as a CUDA graph")   # switch 2
    p.add_argument("--overlap", action="store_true", help="speed-up: play on its own CUDA stream while learning")   # switch 3
    p.add_argument("--gpus", type=int, default=1, help="speed-up: number of GPUs to use")                # switch 4
    p.add_argument("--compile", action="store_true", help="speed-up: compile the learning network with torch.compile (fused GPU kernels)")   # faster small steps
    p.add_argument("--sync", choices=["step", "update"], default="step",                                 # how several GPUs agree
                   help="step: average gradients at every small step; update: each GPU steps on its own, weights averaged once per update")   # (local SGD)
    p.add_argument("--eval-every", type=int, default=100, help="updates between strength checks (0 = never)")   # how often to play random
    p.add_argument("--eval-games", type=int, default=1024, help="games per strength check")              # size of each check
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda or cpu")   # where to run
    p.add_argument("--seed", type=int, default=759, help="random seed")                                  # for repeatable runs
    p.add_argument("--out", default="results/tdzero", help="folder for the log and the checkpoints")     # where results go
    p.add_argument("--resume", default="", help="checkpoint file to continue from")                      # to continue a run in a new job
    p.add_argument("--time-limit", type=float, default=0, help="stop cleanly after this many minutes (0 = no limit)")   # for 45-minute jobs
    return p.parse_args()                                                                                # the options as an object


def make_net(args, device):
    """The network with the options chosen on the command line."""
    return OthelloNet(args.channels, args.blocks, args.board_size, global_pool=args.global_pool,   # size and pooling
                      value_bins=args.value_bins, aux_heads=args.aux > 0).to(device)   # value head and auxiliary heads


def copy_vector_into(vector, net):
    """Copy a flat weight vector into a network IN PLACE (so a recorded CUDA graph still sees the same memory)."""
    offset = 0                                                       # where the next tensor starts in the vector
    for p in net.parameters():                                       # every weight tensor
        n = p.numel()                                                # how many numbers it holds
        p.data.copy_(vector[offset:offset + n].view_as(p))           # copy them over
        offset += n                                                  # move on


class Rollout:
    """Everything remembered about T steps of N games (plus the position after the last step)."""

    def __init__(self, steps, games, device, size=8):
        self.obs = torch.zeros(steps + 1, games, 3, size, size, device=device)              # the positions; entry T is the one after the last step
        self.mask = torch.zeros(steps, games, size * size + 1, dtype=torch.uint8, device=device)   # which actions were legal
        self.actions = torch.zeros(steps, games, dtype=torch.int64, device=device)          # which action the actor took
        self.rewards = torch.zeros(steps, games, device=device)                             # the result, where a game ended
        self.dones = torch.zeros(steps, games, dtype=torch.bool, device=device)             # where a game ended
        self.logp = torch.zeros(steps, games, device=device)                                # log-probability the actor gave the move it played
        self.own = torch.ones(steps, games, dtype=torch.bool, device=device)                # False where a frozen past copy made the move

    def copy_from(self, other):
        """Copy another rollout into this one (the memory stays where it is, only the numbers move)."""
        self.obs.copy_(other.obs)            # positions
        self.mask.copy_(other.mask)          # legal actions
        self.actions.copy_(other.actions)    # actions taken
        self.rewards.copy_(other.rewards)    # results
        self.dones.copy_(other.dones)        # game ends
        self.logp.copy_(other.logp)          # how likely the actor thought each move was
        self.own.copy_(other.own)            # which moves the learning network made


class Worker:
    """Everything that lives on ONE device: the games, the actor, a learner, and the rollout data."""

    def __init__(self, device, learner, args):
        self.device = device                                              # the GPU (or CPU) this worker owns
        self.cuda = device.type == "cuda"                                 # True on a GPU
        self.args = args                                                  # the options
        self.learner = learner                                            # the network being trained (a replica on GPUs after the first)
        self.learn_net = torch.compile(learner) if (args.compile and device.type == "cuda") else learner   # the same network, optionally compiled, used for learning steps
        with self.on_device():                                            # make this worker's GPU the current one
            self.actor = make_net(args, device)                          # the network that plays
            self.actor.load_state_dict(learner.state_dict())              # start with the learner's weights
            self.actor.requires_grad_(False)                              # the actor never needs gradients
            self.env = OthelloEnv(args.games, device, board_size=args.board_size)   # the games
            self.past = int(args.past_frac * args.games)                  # games 0 .. past-1 are played against a frozen past copy
            self.snap = make_net(args, device) if self.past else None     # that past copy
            if self.snap is not None:                                     # it exists
                self.snap.load_state_dict(learner.state_dict())           # start as the current network
                self.snap.requires_grad_(False)                           # it never learns
            self.snap_colour = (torch.arange(max(self.past, 1), device=device) % 2).to(torch.int32)   # the past copy plays black in even games, white in odd
            self.pool = []                                                # saved past copies, as flat weight vectors
            self.env.reset()                                              # every game at the start position
            self.played = Rollout(args.rollout, args.games, device, args.board_size)   # the rollout the actor is writing
            self.data = Rollout(args.rollout, args.games, device, args.board_size)     # the rollout the learner is reading
            self.stream = torch.cuda.Stream(device) if (args.overlap and self.cuda) else None   # the actor's own stream, if overlapping
            self.graph = None                                             # the recorded play phase, if --graph
            if args.graph and self.cuda and device.index == 0:            # record the play phase once (first GPU only, see the note below)
                for _ in range(2):                                        # play it normally twice first, so that one-time
                    self._play_steps()                                    # set-up work does not end up in the recording
                torch.cuda.synchronize(device)                            # wait for the warm-up
                self.graph = torch.cuda.CUDAGraph()                       # an empty recording
                with torch.cuda.graph(self.graph):                        # everything launched in here is recorded, not run...
                    self._play_steps()                                    # ...including our own game kernel (it uses PyTorch's current stream)

    def on_device(self):
        """Make this worker's GPU the current one for a block of code (does nothing on the CPU)."""
        return torch.cuda.device(self.device) if self.cuda else contextlib.nullcontext()   # PyTorch's "switch GPU" helper

    def autocast(self):
        """16-bit floats for the network when --amp is on (does nothing otherwise)."""
        return torch.autocast("cuda", dtype=torch.float16) if (self.args.amp and self.cuda) else contextlib.nullcontext()   # mixed precision

    @torch.no_grad()                                                      # playing needs no gradients
    def _play_steps(self):
        """PLAY: move every game forward T steps, remembering what happened."""
        env, buf = self.env, self.played                                  # short names
        for t in range(self.args.rollout):                                # one batched step at a time
            buf.obs[t].copy_(env.obs)                                     # remember the positions (env.obs is overwritten by the step)
            buf.mask[t].copy_(env.mask)                                   # remember which actions were legal
            with self.autocast():                                         # optionally in 16-bit floats
                logits, _ = self.actor(buf.obs[t])                        # ONE forward pass for all the games
            logits = logits.float()                                       # full precision for sampling
            if self.past:                                                 # some games are against a past copy
                with self.autocast():                                     # optionally in 16-bit floats
                    snap_logits, _ = self.snap(buf.obs[t][:self.past])    # the past copy looks at those games
                snap_turn = env.side[:self.past] == self.snap_colour       # games where it is the past copy's turn
                logits = torch.cat([torch.where(snap_turn[:, None], snap_logits.float(), logits[:self.past]),   # its move there,
                                    logits[self.past:]])                  # the learning network's move everywhere else
                buf.own[t][:self.past].copy_(~snap_turn)                  # remember which moves were not the learner's
            actions, log_probs = sample_actions(logits, buf.mask[t])     # the actor picks a legal action for every game
            buf.actions[t].copy_(actions)                                 # remember the actions
            buf.logp[t].copy_(log_probs.gather(1, actions.unsqueeze(1)).squeeze(1))   # and how likely the actor thought each one was
            env.step(actions)                                             # the CUDA kernel moves every game forward
            buf.rewards[t].copy_(env.reward)                              # remember the results of games that just ended
            buf.dones[t].copy_(env.done)                                  # remember which games ended
        buf.obs[self.args.rollout].copy_(env.obs)                         # the position after the last step (needed for the targets)

    def start_play(self):
        """Queue the PLAY phase on the GPU. Returns straight away; the GPU does the work in the background."""
        with self.on_device():                                            # this worker's GPU
            run = self.graph.replay if self.graph is not None else self._play_steps   # one replay call, or the normal Python loop
            if self.stream is None:                                       # not overlapping
                run()                                                     # queue it on the normal stream, in front of LEARN
                return                                                    # done
            self.stream.wait_stream(torch.cuda.current_stream(self.device))   # first let SWAP (on the normal stream) finish
            with torch.cuda.stream(self.stream):                          # everything in here goes to the actor's own stream...
                run()                                                     # ...so the GPU is free to interleave it with LEARN

    def swap(self):
        """SWAP: hand the finished rollout to the learner and the newest weights to the actor."""
        with self.on_device():                                            # this worker's GPU
            self.data.copy_from(self.played)                              # the learner gets its own copy of the rollout
            self.actor.load_state_dict(self.learner.state_dict())         # the actor gets the newest weights (copied in place)
            if self.past and self.pool:                                   # past copies exist
                pick = self.pool[torch.randint(len(self.pool), (1,)).item()]   # one at random for this rollout
                copy_vector_into(pick, self.snap)                         # load it in place

    def add_snapshot(self):
        """Save the current learning network as a past copy (keeping the most recent --snapshots)."""
        self.pool.append(parameters_to_vector(self.learner.parameters()).detach().clone())   # a frozen copy of the weights
        self.pool = self.pool[-self.args.snapshots:]                  # forget the oldest ones

    def learn(self, scaler):
        """LEARN: compute the loss on this worker's rollout and its gradients. Returns the three loss parts."""
        args, buf = self.args, self.data                                  # short names
        T, N = args.rollout, args.games                                   # steps and games
        with self.on_device():                                            # this worker's GPU
            with self.autocast():                                         # optionally in 16-bit floats
                logits, value = self.learner(buf.obs.view((T + 1) * N, 3, args.board_size, args.board_size))   # one forward pass over every position of the rollout
            logits = logits.float()[:T * N]                               # action scores for the T steps (not needed for the last position)
            value = value.float().view(T + 1, N)                          # the critic's estimates, seen by the player to move
            values, last_value = value[:T], value[T].detach()             # the T steps, and the position after the last step
            targets = lambda_targets(values.detach(), buf.rewards, buf.dones, last_value,   # TD(lambda): average of the 1..n-step targets
                                     n=args.n_step, lam=args.lam, mode=args.target)   # (fixed numbers, no gradients)
            mask = buf.mask.view(T * N, -1)                               # legal actions, one row per position
            log_probs = masked_log_probs(logits, mask)                    # the learner's policy on those positions
            taken = log_probs.gather(1, buf.actions.view(T * N, 1)).view(T, N)   # log-probability of the action that was played
            advantage = targets - values.detach()                         # how much better things went than the critic expected
            policy_loss = -(taken * advantage).mean()                     # make better-than-expected actions more likely
            value_loss = F.mse_loss(values, targets)                      # pull the critic towards the targets
            entropy = policy_entropy(log_probs, mask).mean()              # how undecided the policy is
            loss = policy_loss + args.value_coef * value_loss - args.entropy * entropy   # the bonus rewards staying undecided
            scaler.scale(loss).backward()                                 # gradients (the scaler keeps 16-bit gradients from vanishing)
        return policy_loss.detach(), value_loss.detach(), entropy.detach(), buf.dones.sum()   # numbers for the log, still on the GPU

    def prepare_minibatches(self):
        """Before the small steps: fix every target for this worker's rollout.

        - value targets: TD(lambda) with --lam; advantages: TD(lambda) with --adv-lam (if given) minus the critic
        - which moves the learning network made (moves by a frozen past copy are not trained on)
        - with --aux: the final owner of every square and the final disc margin, for positions whose
          game ended inside this rollout (other positions are masked out)
        The policy part uses the PPO correction (see minibatch_grad): ratio = (probability of the move
        now) / (probability when it was played), capped once it leaves 1 +/- --clip.
        """
        args, buf = self.args, self.data                                  # short names
        T, N, S = args.rollout, args.games, args.board_size               # steps, games, board side
        with self.on_device():                                            # this worker's GPU
            with torch.no_grad():                                         # the targets are fixed before learning starts
                with self.autocast():                                     # optionally in 16-bit floats
                    _, value = self.learn_net(buf.obs.view((T + 1) * N, 3, S, S))   # the critic on every position of the rollout
                value = value.float().view(T + 1, N)                      # one estimate per step and game
                targets = lambda_targets(value[:T], buf.rewards, buf.dones, value[T],   # value targets: TD(lambda)
                                         n=args.n_step, lam=args.lam, mode=args.target)   # with --lam
                adv_targets = targets if args.adv_lam is None else lambda_targets(   # advantage targets: the same,
                    value[:T], buf.rewards, buf.dones, value[T], n=args.n_step, lam=args.adv_lam, mode=args.target)   # or their own lambda
                self.mb_adv = (adv_targets - value[:T]).reshape(T * N)    # how much better things went than the critic expected
                if args.aux > 0:                                          # auxiliary targets from games that ended here
                    own_t, margin_t, valid = self.final_board_targets()   # see below
                    self.mb_own_t = own_t.reshape(T * N, S * S)           # final owner of every square, per position
                    self.mb_margin_t = margin_t.reshape(T * N)            # final disc margin, per position
                    self.mb_aux_valid = valid.reshape(T * N)              # which positions have these targets
            self.mb_obs = buf.obs[:T].reshape(T * N, 3, S, S)             # every position played, one row each
            self.mb_mask = buf.mask.reshape(T * N, -1)                    # their legal actions
            self.mb_acts = buf.actions.reshape(T * N, 1)                  # the moves that were played
            self.mb_old_logp = buf.logp.reshape(T * N)                    # how likely the actor thought those moves were
            self.mb_targets = targets.reshape(T * N)                      # the critic's targets, one per position
            self.mb_own = buf.own.reshape(T * N)                          # which moves the learning network itself made

    @torch.no_grad()                                                      # targets need no gradients
    def final_board_targets(self):
        """Final owner of every square (+1 mover, -1 opponent) and final disc margin, for every position whose
        game ended inside this rollout. The final board is rebuilt from the last position and the last move
        (the environment restarts finished games straight away). Going back in time, the point of view
        flips at every step, because the player to move changes on every step (passes included)."""
        args, buf = self.args, self.data                                  # short names
        T, N, S = args.rollout, args.games, args.board_size               # steps, games, board side
        own_t = torch.zeros(T, N, S * S, device=self.device)              # targets for every step and game
        margin_t = torch.zeros(T, N, device=self.device)                  # (zero where unknown)
        valid = torch.zeros(T, N, dtype=torch.bool, device=self.device)   # which entries are known
        carry_own = torch.zeros(N, S * S, device=self.device)             # the target one step later, per game
        carry_margin = torch.zeros(N, device=self.device)                 # (same, for the margin)
        carry_valid = torch.zeros(N, dtype=torch.bool, device=self.device)   # whether it is known
        for t in reversed(range(T)):                                      # from the last step back to the first
            carry_own, carry_margin = -carry_own, -carry_margin           # one step earlier, the other player is to move
            done = buf.dones[t].nonzero().flatten()                       # games that ended on this step
            if done.numel():                                              # at least one
                played = torch.zeros(done.numel(), S * S + 1, dtype=torch.bool, device=self.device)   # one move per game:
                played[torch.arange(done.numel(), device=self.device), buf.actions[t][done]] = True   # the move that ended it
                _, _, final, _, _, _ = children(buf.obs[t][done], played) # the final boards, seen by the player after the last mover
                last_mover = (final[:, 1] - final[:, 0]).flatten(1)       # +1 = owned by the player who moved at step t
                carry_own[done] = last_mover                              # that is the target at step t
                carry_margin[done] = last_mover.sum(dim=1) / (S * S)      # final disc margin, scaled to -1..+1
                carry_valid[done] = True                                  # now known for these games
            own_t[t], margin_t[t], valid[t] = carry_own, carry_margin, carry_valid   # store this step's targets
        return own_t, margin_t, valid                                     # all of them

    def new_order(self):
        """A fresh random order of this worker's rollout positions (one per pass)."""
        n = self.args.rollout * self.args.games                           # positions in the rollout
        return torch.randperm(n, device=self.device)                      # shuffled position numbers, on this GPU

    def symmetry(self, obs, mask, acts, own_t):
        """One random rotation/reflection of the board, applied to positions, masks, moves and ownership targets."""
        S = self.args.board_size                                          # board side
        k = int(torch.randint(4, (1,)))                                   # quarter turns: 0..3
        flip = bool(torch.randint(2, (1,)))                               # mirror or not
        grid = torch.arange(S * S, device=self.device).view(S, S)         # square numbers laid out as a board
        grid = torch.rot90(grid, k, (0, 1))                               # turned
        if flip:                                                          # and maybe mirrored
            grid = grid.flip(1)                                           # left-right
        src = grid.flatten()                                              # new square i shows old square src[i]
        dst = torch.empty_like(src)                                       # and the other way round:
        dst[src] = torch.arange(S * S, device=self.device)                # old square j moves to dst[j]
        obs = obs.flatten(2)[:, :, src].view_as(obs)                      # every input plane, rearranged
        mask = torch.cat([mask[:, :S * S][:, src], mask[:, S * S:]], dim=1)   # legal squares rearranged, pass unchanged
        sq = acts.squeeze(1)                                              # the moves played
        acts = torch.where(sq < S * S, dst[sq.clamp(max=S * S - 1)], sq).unsqueeze(1)   # squares move, pass stays pass
        if own_t is not None:                                             # ownership targets
            own_t = own_t[:, src]                                         # rearranged like the board
        return obs, mask, acts, own_t                                     # the transformed minibatch

    def minibatch_grad(self, idx, scaler, value_only=False):
        """Loss and gradients (left in this worker's learner) for the positions idx of the rollout.
        value_only=True: only the value (and auxiliary) losses, for the extra PPG passes.
        Returns (policy loss, value loss, entropy), detached, for the log."""
        args = self.args                                                  # short name
        with self.on_device():                                            # this worker's GPU
            obs, mask, acts = self.mb_obs[idx], self.mb_mask[idx], self.mb_acts[idx]   # this minibatch
            own_t = self.mb_own_t[idx] if args.aux > 0 else None          # its ownership targets, if used
            if args.augment:                                              # random rotation/reflection
                obs, mask, acts, own_t = self.symmetry(obs, mask, acts, own_t)   # applied to everything consistently
            with self.autocast():                                         # optionally in 16-bit floats
                logits, v = self.learn_net(obs)                           # forward pass on the minibatch (compiled if --compile)
            targets = self.mb_targets[idx]                                # the critic's targets
            if args.value_bins:                                           # classification value head
                value_loss = hl_gauss_loss(self.learner.last_value_logits, targets)   # HL-Gauss cross-entropy
            else:                                                         # ordinary value head
                value_loss = F.mse_loss(v.float(), targets)               # squared error
            loss = args.value_coef * value_loss                           # the critic's part
            if args.aux > 0:                                              # auxiliary heads
                own_p, margin_p = self.learner.last_aux                   # their predictions
                ok = self.mb_aux_valid[idx].float()                       # positions with known targets
                n_ok = ok.sum().clamp_min(1.0)                            # how many
                aux = (((own_p.float() - own_t) ** 2).mean(dim=1) * ok).sum() / n_ok   # ownership error
                aux = aux + (((margin_p.float() - self.mb_margin_t[idx]) ** 2) * ok).sum() / n_ok   # plus margin error
                loss = loss + args.aux * aux                              # added with its weight
            log_probs = masked_log_probs(logits.float(), mask)            # the learner's policy, illegal moves removed
            entropy = policy_entropy(log_probs, mask).mean()              # how undecided the policy is
            policy_loss = torch.zeros((), device=self.device)             # stays 0 on value-only passes
            if not value_only:                                            # the policy part
                own = self.mb_own[idx].float()                            # 1 = a move the learning network made
                new_logp = log_probs.gather(1, acts).squeeze(1)           # log-probability of the played move now
                ratio = torch.exp(new_logp - self.mb_old_logp[idx])       # now vs when it was played
                adv = self.mb_adv[idx]                                    # this minibatch's advantages
                clipped = torch.clamp(ratio, 1 - args.clip, 1 + args.clip)   # the ratio, kept near 1
                ppo = -torch.min(ratio * adv, clipped * adv)              # PPO: never push further than the capped ratio allows
                policy_loss = (ppo * own).sum() / own.sum().clamp_min(1.0)   # only the learning network's own moves
                loss = loss + policy_loss - args.entropy * entropy        # plus the exploration bonus
                if args.teacher > 0:                                      # the one-move all-children target
                    n_t = max(1, int(args.teacher_frac * obs.shape[0]))   # how many positions get it
                    q = one_ply_q(self.actor, obs[:n_t], mask[:n_t], self.autocast())   # value of every legal move (previous weights)
                    legal = torch.isfinite(q)                             # where a move exists
                    prior = log_probs[:n_t].detach().exp()                # the current policy, as the prior
                    q0 = torch.where(legal, q, torch.zeros_like(q))       # q with zeros where illegal
                    base = (prior * q0).sum(dim=1, keepdim=True)          # expected value under the prior
                    boost = torch.clamp(args.teacher_beta * (q0 - base), -args.teacher_clip, args.teacher_clip)   # CMPO: capped advantage
                    target = (log_probs[:n_t].detach() + boost).masked_fill(~legal, float("-inf"))   # prior x exp(boost), in logs
                    target = F.log_softmax(target, dim=1)                 # normalised teacher distribution
                    t_p = target.exp()                                    # its probabilities
                    kl = (t_p * (target.masked_fill(~legal, 0.0) - log_probs[:n_t].masked_fill(~legal, 0.0))).sum(dim=1).mean()   # KL(teacher || policy)
                    loss = loss + args.teacher * kl                       # pull the policy towards the teacher
            self.learner.zero_grad(set_to_none=True)                      # forget the last step's gradients
            scaler.scale(loss).backward()                                 # new gradients (scaled for 16-bit safety)
        return policy_loss.detach(), value_loss.detach(), entropy.detach()   # numbers for the log

    def wait(self):
        """Block until this worker's GPU has finished everything that was queued."""
        if self.cuda:                                                     # nothing to wait for on the CPU
            torch.cuda.synchronize(self.device)                           # waits for all streams of this GPU


def save_checkpoint(path, net, optimizer, state, args):
    """Write everything needed to continue the run later."""
    torch.save({"model": net.state_dict(),            # the network weights
                "optimizer": optimizer.state_dict(),  # the optimiser's internal state
                "state": state,                       # counters: updates done, games played, time used
                "channels": net.channels,             # network width, so it can be rebuilt
                "blocks": net.blocks,                 # network depth, so it can be rebuilt
                "board_size": net.board_size,         # board size, so it can be rebuilt
                "net_config": net.config,             # every network option, so it can be rebuilt exactly
                "args": vars(args)}, path)            # the options the run was started with


def main():
    args = parse_args()                                              # read the options
    torch.manual_seed(args.seed)                                     # same random numbers every run
    use_cuda = args.device.startswith("cuda")                        # are we on GPUs?
    gpus = args.gpus if use_cuda else 1                              # the CPU counts as one device
    if use_cuda and gpus > torch.cuda.device_count():                # asked for more GPUs than the job has
        raise SystemExit(f"--gpus {gpus} but only {torch.cuda.device_count()} GPU(s) are visible")   # stop with a clear message
    devices = [torch.device("cuda", i) for i in range(gpus)] if use_cuda else [torch.device("cpu")]   # one device per worker
    os.makedirs(args.out, exist_ok=True)                             # make sure the output folder exists

    net = make_net(args, devices[0])                                 # THE network being trained (lives on the first device)
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)       # the rule that changes the weights
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and use_cuda)   # needed for 16-bit training; does nothing otherwise
    state = {"update": 0, "games": 0, "steps": 0, "seconds": 0.0}    # counters that survive a restart
    if args.resume:                                                  # continue an earlier run
        ckpt = torch.load(args.resume, map_location=devices[0])      # read the checkpoint
        net.load_state_dict(ckpt["model"])                           # restore the weights
        optimizer.load_state_dict(ckpt["optimizer"])                 # restore the optimiser
        state = ckpt["state"]                                        # restore the counters
        print(f"resumed from {args.resume} at update {state['update']}")   # say where we are

    workers = []                                                     # one worker per device
    for i, dev in enumerate(devices):                                # build them
        replica = net if i == 0 else make_net(args, dev)             # the first worker trains THE network directly
        if i > 0:                                                    # the others train a copy of it
            replica.load_state_dict(net.state_dict())                # same weights to start with
        workers.append(Worker(dev, replica, args))                   # games, actor, buffers, stream, graph
    optimizers = [optimizer] + [torch.optim.Adam(w.learner.parameters(), lr=args.lr) for w in workers[1:]]   # one optimiser per GPU (used by --sync update)
    scalers = [scaler] + [torch.amp.GradScaler("cuda", enabled=args.amp and use_cuda) for _ in workers[1:]]   # one 16-bit scaler per GPU
    N, T = args.games, args.rollout                                  # short names
    moves_per_update = gpus * N * T                                  # moves played (and learned from) per update
    many_steps = args.minibatches > 1 or args.epochs > 1             # learn with many small steps instead of one big one
    if many_steps and (N * T) % args.minibatches:                    # every minibatch must be the same size
        raise SystemExit(f"--minibatches must divide games x rollout = {N * T}")   # stop with a clear message
    switches = [name for name, on in (("amp", args.amp), ("graph", args.graph), ("overlap", args.overlap)) if on and use_cuda]   # which speed-ups are on
    print(f"{gpus} x {args.device} | {N} games x {T} steps per GPU per update | network {count_parameters(net):,} weights | "
          f"speed-ups: {', '.join(switches) if switches else 'none'}")   # the setup

    log_path = os.path.join(args.out, "log.csv")                     # one line per update goes here
    new_log = not (args.resume and os.path.exists(log_path))         # start a fresh log unless we are continuing
    log_file = open(log_path, "w" if new_log else "a", newline="")   # open the log
    log = csv.writer(log_file)                                       # writes rows of comma-separated values
    if new_log:                                                      # a fresh log needs its header line
        log.writerow(["update", "seconds", "games", "steps", "games_per_s", "steps_per_s",   # progress and speed
                      "policy_loss", "value_loss", "entropy", "score_vs_random"])            # learning and strength

    for w in workers:                                                # before the first update...
        w.start_play()                                               # ...every actor plays one rollout, so there is data to learn from
    for w in workers:                                                # wait until those rollouts
        w.wait()                                                     # are complete

    run_start = time.perf_counter()                                  # when this job started
    first_update = state["update"]                                   # where this job started counting
    rates = []                                                       # moves/s of every update in this job
    while state["update"] < args.updates:                            # one pass of this loop = one weight update
        t0 = time.perf_counter()                                     # start timing this update
        net.train()                                                  # training mode (normalisation layers use batch statistics)

        for w in workers:                                            # 1. SWAP on every device
            w.swap()                                                 # rollout -> learner, newest weights -> actor
        for w in workers:                                            # 2. PLAY on every device
            w.start_play()                                           # queued; the GPUs work on it while Python carries on
        if args.lr_decay:                                            # lower the learning rate as the run goes on
            done_frac = ((time.perf_counter() - run_start) / 60 / args.time_limit) if args.time_limit else state["update"] / args.updates   # share of the run done
            for opt in optimizers:                                   # every GPU's optimiser
                for group in opt.param_groups:                       # (one group each)
                    group["lr"] = args.lr * max(0.1, 1.0 - done_frac)   # linearly down to 10% of the start value
        if many_steps:                                               # 3. LEARN with many small steps, on every GPU
            for w in workers:                                        # every GPU...
                w.prepare_minibatches()                              # ...fixes the targets for its own rollout
            size = (N * T) // args.minibatches                       # positions per GPU per optimizer step
            passes = [False] * args.epochs + [True] * args.value_epochs   # policy+value passes, then value-only passes (PPG)
            for value_only in passes:                                # passes over the rollouts
                orders = [w.new_order() for w in workers]            # a fresh random order on every GPU
                for k in range(args.minibatches):                    # one optimizer step per minibatch
                    parts = [w.minibatch_grad(o[k * size:(k + 1) * size], sc, value_only)   # gradients on every GPU
                             for w, o, sc in zip(workers, orders, scalers)]   # (each with its own 16-bit scaler)
                    if args.sync == "step" and gpus > 1:             # average the GPUs' gradients at every step
                        total = parameters_to_vector([p.grad for p in net.parameters()]).cpu()   # the first GPU's, on the CPU
                        for w in workers[1:]:                        # every other GPU
                            total += parameters_to_vector([p.grad for p in w.learner.parameters()]).cpu()   # ONE copy each, through the CPU
                        vector_to_parameters((total / gpus).to(devices[0]), [p.grad for p in net.parameters()])   # the average, back on the first GPU
                        stepping = [(net, optimizers[0], scalers[0])]   # only the first GPU's network takes the step...
                    else:                                            # one GPU, or local steps on every GPU (--sync update)
                        stepping = [(w.learner, o, sc) for w, o, sc in zip(workers, optimizers, scalers)]   # every GPU steps on its own
                    for model, opt, sc in stepping:                  # take the step(s)
                        sc.unscale_(opt)                             # undo the 16-bit scaling before measuring the gradients
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)   # limit their size
                        sc.step(opt)                                 # change the weights
                        sc.update()                                  # let the scaler adjust itself
                    if args.sync == "step" and gpus > 1:             # ...and every GPU gets its new weights
                        weights = parameters_to_vector(net.parameters()).detach().cpu()   # the new weights, on the CPU
                        for w in workers[1:]:                        # every other GPU
                            copy_vector_into(weights.to(w.device), w.learner)   # ONE copy each
                    state["optimizer_steps"] = state.get("optimizer_steps", 0) + 1   # count the step
            if args.sync == "update" and gpus > 1:                   # local steps: average the weights once per update
                total = parameters_to_vector(net.parameters()).detach().cpu()   # the first GPU's weights, on the CPU
                for w in workers[1:]:                                # every other GPU
                    total += parameters_to_vector(w.learner.parameters()).detach().cpu()   # ONE copy each, through the CPU
                average = total / gpus                               # the mean of all GPUs' weights
                for w in workers:                                    # every GPU (the first one included)
                    copy_vector_into(average.to(w.device), w.learner)   # takes the average
            stats = [(p[0], p[1], p[2], w.data.dones.sum()) for p, w in zip(parts, workers)]   # last step's losses, and finished games
            if args.past_frac > 0 and state["update"] % args.snapshot_every == 0:   # time to save a past copy
                for w in workers:                                    # on every GPU
                    w.add_snapshot()                                 # keep the current network as a future opponent
        else:                                                        # 3. LEARN with one step per update (the original way)
            for w in workers:                                        # forget the gradients of the last update
                w.learner.zero_grad(set_to_none=True)                # on every replica
            stats = [w.learn(scaler) for w in workers]               # LEARN on every device (also queued, device by device)
            state["optimizer_steps"] = state.get("optimizer_steps", 0) + 1   # one step per update

        if gpus > 1 and not many_steps:                              # bring the other GPUs' gradients to the first one (one-step path)
            total = parameters_to_vector([p.grad for p in net.parameters()])   # the first GPU's gradients as ONE long vector
            for w in workers[1:]:                                    # every other GPU
                flat = parameters_to_vector([p.grad for p in w.learner.parameters()])   # its gradients as one long vector
                total = total + flat.cpu().to(devices[0])            # ONE copy, routed through the CPU (see the note at the top), then add
            vector_to_parameters(total / gpus, [p.grad for p in net.parameters()])   # write the average back into the gradients
        if not many_steps:                                           # (the many-steps path has already changed the weights)
            scaler.unscale_(optimizer)                               # undo the 16-bit scaling before measuring the gradient size
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)   # limit the gradient size
            scaler.step(optimizer)                                   # change the weights
            scaler.update()                                          # let the scaler adjust itself
        if gpus > 1 and not many_steps:                              # give every other GPU the new weights (one-step path)
            weights = parameters_to_vector(net.parameters()).detach().cpu()   # all the weights as ONE long vector, brought to the CPU
            for w in workers[1:]:                                    # every other GPU
                vector_to_parameters(weights.to(w.device), w.learner.parameters())   # ONE copy CPU -> GPU, then written into its replica

        for w in workers:                                            # the end of the update:
            w.wait()                                                 # wait until every GPU has finished PLAY and LEARN

        # ---- bookkeeping ----
        policy_loss = sum(float(s[0]) for s in stats) / gpus         # average over the GPUs
        value_loss = sum(float(s[1]) for s in stats) / gpus          # average over the GPUs
        entropy = sum(float(s[2]) for s in stats) / gpus             # average over the GPUs
        finished = sum(int(s[3]) for s in stats)                     # games that ended in the rollouts just learned from
        dt = time.perf_counter() - t0                                # time this update took
        rates.append(moves_per_update / dt)                          # remember the speed
        state["update"] += 1                                         # one more update done
        state["games"] += finished                                   # total games finished so far
        state["steps"] += moves_per_update                           # total moves played so far
        state["seconds"] += dt                                       # total training time so far (strength checks not included)
        u = state["update"]                                          # short name

        score = ""                                                   # empty unless we check the strength on this update
        is_last = u == args.updates                                  # the final update always gets a strength check
        if args.eval_every and (u % args.eval_every == 0 or is_last):   # time for a strength check
            r = play_match(NetAgent(net, greedy=True), RandomAgent(), args.eval_games, devices[0], board_size=args.board_size)   # the network against a random player
            score = r["score"]                                       # wins + half the draws, as a fraction
            print(f"  update {u}: vs random  {r['wins']} wins, {r['draws']} draws, {r['losses']} losses  (score {score:.3f})")   # show it
            save_checkpoint(os.path.join(args.out, f"checkpoint_{u:06d}.pt"), net, optimizer, state, args)   # keep this version
        log.writerow([u, f"{state['seconds']:.2f}", state["games"], state["steps"], f"{finished / dt:.1f}",   # progress and games/s
                      f"{moves_per_update / dt:.1f}", f"{policy_loss:.5f}", f"{value_loss:.5f}",              # moves/s and losses
                      f"{entropy:.4f}", score])                      # entropy and strength
        log_file.flush()                                             # make sure the line is on disk
        if u % 10 == 0 or is_last:                                   # print a progress line every 10 updates
            print(f"update {u:5d} | {moves_per_update / dt:9.0f} moves/s | {finished / dt:7.0f} games/s | "   # speed
                  f"policy {policy_loss:+.4f} | value {value_loss:.4f} | entropy {entropy:.3f} | "             # learning
                  f"optimizer steps {state['optimizer_steps']}")             # how many weight changes so far

        used_min = (time.perf_counter() - run_start) / 60            # minutes this job has been running
        if args.time_limit and used_min > args.time_limit and not is_last:   # the job is about to run out of time
            print(f"time limit reached after {u - first_update} updates in this job; stopping cleanly")   # say so
            break                                                    # leave the loop; the checkpoint below lets us continue

    save_checkpoint(os.path.join(args.out, "latest.pt"), net, optimizer, state, args)   # always leave a checkpoint to continue from
    log_file.close()                                                 # finish the log
    steady = rates[5:] if len(rates) > 10 else rates                 # leave out the first updates, which include one-time set-up
    print(f"done: {state['update']} updates, {state['games']} games, {state['steps']} moves, "   # totals
          f"{state['seconds']:.1f} s of training")                   # time
    if steady:                                                       # there was at least one update in this job
        print(f"average speed: {sum(steady) / len(steady):.0f} moves/s")   # the number the benchmark compares
    steps_done = state.get("optimizer_steps", 0)                     # optimizer steps taken so far
    print(f"optimizer steps: {steps_done} in {state['seconds']:.0f} s of training = {steps_done / max(state['seconds'], 1e-9):.1f} steps/s")   # update volume per second


if __name__ == "__main__":   # only when run as a program, not when imported
    main()                   # start training
