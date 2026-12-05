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
#               takes --minibatches x --epochs gradient steps: the critic is
#               pulled towards the targets, the actor is pushed towards actions
#               that turned out better than the critic expected, and an entropy
#               bonus keeps it exploring.
# So the data the learner sees was always played with weights that are one
# update old. That is what makes it possible to PLAY and LEARN at the same time.
#
# The speed-up switches (each one can be turned on by itself, to measure it):
#   --amp      do the network maths in 16-bit floats where that is safe
#   --graph    record the whole PLAY phase once as a CUDA graph and replay it
#              with one call, instead of launching every small GPU job from Python
#   --overlap  run PLAY on its own CUDA stream, so the GPU can work on PLAY and
#              LEARN at the same time instead of one after the other
#              (only the first GPU is recorded: on Euler, PyTorch's graph capture
#              fails on a second GPU, and the measured gain from the graph is about
#              1%, so the other GPUs simply launch their play phase the normal way)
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
import argparse                                      # command-line options
# A "do nothing" context manager for when a switch is off
import contextlib
import csv                                           # writing the log file
import os                                            # file paths
import sys                                           # to find the other folders
import time                                          # timing

import torch                                         # tensors and automatic gradients
import torch.nn.functional as F                      # loss functions
# Weights <-> one long vector
from torch.nn.utils import parameters_to_vector, vector_to_parameters

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")   # the project folder
sys.path.insert(0, os.path.join(ROOT, "interface"))  # so "from env import ..." works
sys.path.insert(0, os.path.join(ROOT, "eval"))       # so "from match import ..." works

# The game environment (CUDA kernels behind it), and one-move lookahead
from env import OthelloEnv, children, one_ply_q
# The shared network and its helpers
from net import (OthelloNet, sample_actions, masked_log_probs, policy_entropy,
                 count_parameters, hl_gauss_loss)
# For measuring strength against a random player
from match import NetAgent, RandomAgent, play_match
from profiler import Profiler                        # per-phase timing, with --profile
from targets import lambda_targets                   # the TD(lambda) targets


def parse_args():
    """Read the command-line options."""
    # The option reader
    p = argparse.ArgumentParser(description="WarpZero: actor-critic self-play with n-step TD targets")
    # Batch of games
    p.add_argument("--games", type=int, default=4096, help="games played side by side on each GPU")
    # T
    p.add_argument("--rollout", type=int, default=8, help="steps played between two weight updates")
    # n
    p.add_argument("--n-step", type=int, default=3, help="how many steps ahead the TD target looks")
    # Lambda
    p.add_argument("--lam", type=float, default=1.0,
                   help="TD(lambda): weight on looking further ahead (1 = only the n-step target)")
    # How to combine the 1..n-step targets
    p.add_argument("--target", choices=["lambda", "mean"], default="lambda",
                   help="lambda: TD(lambda) average; mean: plain average of the 1..n-step targets")
    # Length of the run
    p.add_argument("--updates", type=int, default=600, help="number of weight updates to run")
    # Step size of the optimiser
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    # Exploration pressure
    p.add_argument("--entropy", type=float, default=0.01, help="weight of the entropy bonus")
    # Balance between the two heads
    p.add_argument("--value-coef", type=float, default=0.5, help="weight of the critic's loss")
    # Keeps updates stable
    p.add_argument("--grad-clip", type=float, default=1.0, help="largest allowed gradient size")
    # More, smaller steps
    p.add_argument("--minibatches", type=int, default=1,
                   help="optimizer steps per pass over a rollout (1 = one big step, the original way)")
    # Reuse each rollout this many times
    p.add_argument("--epochs", type=int, default=1, help="passes over each rollout")
    # Keeps many steps safe
    p.add_argument("--clip", type=float, default=0.2,
                   help="PPO cap on how far a step may move a move's probability")
    # ---- techniques from the literature, all off by default ----
    # ---- (see reports/TD learning improvements for WarpZero.md) ----
    # GAE-style split
    p.add_argument("--adv-lam", type=float, default=None,
                   help="separate TD(lambda) for the advantage (default: same as --lam)")
    # Technique 1
    p.add_argument("--teacher", type=float, default=0.0,
                   help="weight of the one-move all-children policy target (Muesli CMPO)")
    # Its cost
    p.add_argument("--teacher-frac", type=float, default=0.25,
                   help="share of positions that get the teacher target")
    # Its sharpness
    p.add_argument("--teacher-beta", type=float, default=2.0,
                   help="how sharply the teacher prefers higher-value moves")
    # CMPO clip
    p.add_argument("--teacher-clip", type=float, default=1.0,
                   help="cap on each move's boost in the teacher target")
    # Extra critic training
    p.add_argument("--value-epochs", type=int, default=0,
                   help="extra value-only passes per rollout (PPG)")
    # Stability
    p.add_argument("--lr-decay", action="store_true",
                   help="lower the learning rate linearly to 10%% "
                        "by the end of the run")
    # Stability
    p.add_argument("--past-frac", type=float, default=0.0,
                   help="share of games played against a frozen past copy")
    # How often
    p.add_argument("--snapshot-every", type=int, default=50, help="updates between saving a past copy")
    # Pool size
    p.add_argument("--snapshots", type=int, default=8, help="how many past copies to keep")
    # Technique 5
    p.add_argument("--global-pool", action="store_true",
                   help="KataGo global pooling in every residual block")
    # Extra
    p.add_argument("--value-bins", type=int, default=0,
                   help="> 0: classification value head with this many bins (HL-Gauss)")
    # Technique 5
    p.add_argument("--aux", type=float, default=0.0,
                   help="weight of the ownership + final-margin auxiliary losses")
    # 8-fold symmetry
    p.add_argument("--augment", action="store_true",
                   help="random board rotation/reflection for every minibatch")
    p.add_argument("--channels", type=int, default=64, help="width of the network")   # network size
    # Network size
    p.add_argument("--blocks", type=int, default=4, help="number of residual blocks")
    # Longer games on bigger boards
    p.add_argument("--board-size", type=int, default=8,
                   help="squares along one side of the board (6, 8, 10 or 12)")
    # Switch 1
    p.add_argument("--amp", action="store_true", help="speed-up: 16-bit floats in the network")
    # Switch 2
    p.add_argument("--graph", action="store_true",
                   help="speed-up: replay the play phase as a CUDA graph")
    # Switch 3
    p.add_argument("--overlap", action="store_true",
                   help="speed-up: play on its own CUDA stream while learning")
    # Switch 4
    p.add_argument("--gpus", type=int, default=1, help="speed-up: number of GPUs to use")
    # Faster small steps
    p.add_argument("--compile", action="store_true",
                   help="speed-up: compile the learning network with torch.compile (fused GPU kernels)")
    # How several GPUs agree (local SGD)
    p.add_argument("--sync", choices=["step", "update"], default="step",
                   help="step: average gradients at every small step; "
                        "update: each GPU steps on its own, weights averaged once per update")
    # How often to play random
    p.add_argument("--eval-every", type=int, default=100,
                   help="updates between strength checks (0 = never)")
    # Size of each check
    p.add_argument("--eval-games", type=int, default=1024, help="games per strength check")
    # Where to run
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="cuda or cpu")
    p.add_argument("--seed", type=int, default=759, help="random seed")  # for repeatable runs
    # Where results go
    p.add_argument("--out", default="runs/tdzero", help="folder for the log and the checkpoints")
    # To continue a run in a new job
    p.add_argument("--resume", default="", help="checkpoint file to continue from")
    # For 45-minute jobs
    p.add_argument("--time-limit", type=float, default=0,
                   help="stop cleanly after this many minutes (0 = no limit)")
    # Where the time goes (interface/profiler.py)
    p.add_argument("--profile", action="store_true",
                   help="time every phase of every update on the CPU and GPU, into profile.csv")
    # A full kernel-level trace of a few updates
    p.add_argument("--profile-trace", type=int, default=0,
                   help="also record a PyTorch trace of this many updates into trace.json (implies --profile)")

    return p.parse_args()                                                # the options as an object


def make_net(args, device):
    """The network with the options chosen on the command line."""
    # Size and pooling on the first line, value head and auxiliary heads on the second
    return OthelloNet(args.channels, args.blocks, args.board_size, global_pool=args.global_pool,
                      value_bins=args.value_bins, aux_heads=args.aux > 0).to(device)


def copy_vector_into(vector, net):
    """Copy a flat weight vector into a network IN PLACE (so a recorded CUDA graph still sees the same memory)."""
    # Where the next tensor starts in the vector
    offset = 0
    for p in net.parameters():                                        # every weight tensor
        n = p.numel()                                                 # how many numbers it holds
        p.data.copy_(vector[offset:offset + n].view_as(p))            # copy them over
        offset += n                                                   # move on


class Rollout:
    """Everything remembered about T steps of N games (plus the position after the last step)."""

    def __init__(self, steps, games, device, size=8):
        # The positions; entry T is the one after the last step
        self.obs = torch.zeros(steps + 1, games, 3, size, size, device=device)
        # Which actions were legal
        self.mask = torch.zeros(steps, games, size * size + 1, dtype=torch.uint8, device=device)
        # Which action the actor took
        self.actions = torch.zeros(steps, games, dtype=torch.int64, device=device)
        self.rewards = torch.zeros(steps, games, device=device)   # the result, where a game ended
        # Where a game ended
        self.dones = torch.zeros(steps, games, dtype=torch.bool, device=device)
        # Log-probability the actor gave the move it played
        self.logp = torch.zeros(steps, games, device=device)
        # False where a frozen past copy made the move
        self.own = torch.ones(steps, games, dtype=torch.bool, device=device)

    def copy_from(self, other):
        """Copy another rollout into this one (the memory stays where it is, only the numbers move)."""
        self.obs.copy_(other.obs)                 # positions
        self.mask.copy_(other.mask)               # legal actions
        self.actions.copy_(other.actions)         # actions taken
        self.rewards.copy_(other.rewards)         # results
        self.dones.copy_(other.dones)             # game ends
        self.logp.copy_(other.logp)               # how likely the actor thought each move was
        self.own.copy_(other.own)                 # which moves the learning network made


class Worker:
    """Everything that lives on ONE device: the games, the actor, a learner, and the rollout data."""

    def __init__(self, device, learner, args):
        self.device = device                             # the GPU (or CPU) this worker owns
        self.cuda = device.type == "cuda"                # True on a GPU
        self.args = args                                 # the options
        # The network being trained (a replica on GPUs after the first)
        self.learner = learner
        if args.compile and device.type == "cuda":       # --compile on a GPU
            # The same network, compiled, for learning steps
            self.learn_net = torch.compile(learner)
        else:                                            # no compilation
            self.learn_net = learner                     # learning steps use the network as it is

        with self.on_device():                           # make this worker's GPU the current one
            self.actor = make_net(args, device)          # the network that plays
            self.actor.load_state_dict(learner.state_dict())   # start with the learner's weights
            self.actor.requires_grad_(False)             # the actor never needs gradients
            self.env = OthelloEnv(args.games, device, board_size=args.board_size)   # the games

            # Games 0 .. past-1 are played against a frozen past copy
            self.past = int(args.past_frac * args.games)
            if self.past:                                # some games are against a past copy
                self.snap = make_net(args, device)       # that past copy
            else:                                        # no past-copy games
                self.snap = None                         # so there is no past copy
            if self.snap is not None:                    # it exists
                self.snap.load_state_dict(learner.state_dict())   # start as the current network
                self.snap.requires_grad_(False)          # it never learns
            # The past copy plays black in even games, white in odd
            self.snap_colour = (torch.arange(max(self.past, 1), device=device) % 2).to(torch.int32)
            self.pool = []                               # saved past copies, as flat weight vectors

            self.env.reset()                             # every game at the start position
            # The rollout the actor is writing
            self.played = Rollout(args.rollout, args.games, device, args.board_size)
            # The rollout the learner is reading
            self.data = Rollout(args.rollout, args.games, device, args.board_size)
            if args.overlap and self.cuda:               # overlapping PLAY and LEARN on a GPU
                self.stream = torch.cuda.Stream(device)  # the actor's own stream
            else:                                        # not overlapping
                self.stream = None                       # the actor shares the normal stream

            self.graph = None                            # the recorded play phase, if --graph
            # Record the play phase once (first GPU only, see the note at the top)
            if args.graph and self.cuda and device.index == 0:
                # Play it normally twice first, so that one-time set-up work
                # does not end up in the recording
                for _ in range(2):
                    self._play_steps()                   # one warm-up pass
                torch.cuda.synchronize(device)           # wait for the warm-up
                self.graph = torch.cuda.CUDAGraph()      # an empty recording
                # Everything launched in here is recorded, not run...
                with torch.cuda.graph(self.graph):
                    # ...including our own game kernel (it uses PyTorch's current stream)
                    self._play_steps()

    def on_device(self):
        """Make this worker's GPU the current one for a block of code (does nothing on the CPU)."""
        if self.cuda:                                     # on a GPU
            return torch.cuda.device(self.device)         # PyTorch's "switch GPU" helper
        return contextlib.nullcontext()                   # on the CPU there is nothing to switch

    def autocast(self):
        """16-bit floats for the network when --amp is on (does nothing otherwise)."""
        if self.args.amp and self.cuda:           # mixed precision asked for, on a GPU
            return torch.autocast("cuda", dtype=torch.float16)   # 16-bit floats inside the block
        return contextlib.nullcontext()           # otherwise full precision, nothing changes

    @torch.no_grad()                                 # playing needs no gradients
    def _play_steps(self):
        """PLAY: move every game forward T steps, remembering what happened."""
        env, buf = self.env, self.played            # short names
        for t in range(self.args.rollout):          # one batched step at a time
            # Remember the positions (env.obs is overwritten by the step)
            buf.obs[t].copy_(env.obs)
            buf.mask[t].copy_(env.mask)             # remember which actions were legal
            with self.autocast():                   # optionally in 16-bit floats
                logits, _ = self.actor(buf.obs[t])  # ONE forward pass for all the games
            logits = logits.float()                 # full precision for sampling

            if self.past:                           # some games are against a past copy
                with self.autocast():               # optionally in 16-bit floats
                    # The past copy looks at those games
                    snap_logits, _ = self.snap(buf.obs[t][:self.past])
                # Games where it is the past copy's turn
                snap_turn = env.side[:self.past] == self.snap_colour
                # The past copy's move where it is its turn, the learning network's move otherwise
                mixed = torch.where(snap_turn[:, None], snap_logits.float(), logits[:self.past])
                # Joined with the games it does not play
                logits = torch.cat([mixed, logits[self.past:]])
                # Remember which moves were not the learner's
                buf.own[t][:self.past].copy_(~snap_turn)

            # The actor picks a legal action for every game
            actions, log_probs = sample_actions(logits, buf.mask[t])
            buf.actions[t].copy_(actions)           # remember the actions
            # And how likely the actor thought each one was
            buf.logp[t].copy_(log_probs.gather(1, actions.unsqueeze(1)).squeeze(1))
            env.step(actions)                       # the CUDA kernel moves every game forward
            buf.rewards[t].copy_(env.reward)        # remember the results of games that just ended
            buf.dones[t].copy_(env.done)            # remember which games ended

        # The position after the last step (needed for the targets)
        buf.obs[self.args.rollout].copy_(env.obs)

    def start_play(self, prof=None):
        """Queue the PLAY phase on the GPU. Returns straight away; the GPU does the work in the background.
        prof: the Profiler, which times the phase on the stream it really runs on."""
        if prof is not None:             # profiling this update
            timed = prof.phase("play")   # timers stamped on the stream current inside the 'with'
        else:                            # the first rollout, before the loop
            timed = contextlib.nullcontext()   # not timed
        with self.on_device():           # this worker's GPU
            if self.graph is not None:   # the play phase was recorded
                run = self.graph.replay  # one replay call does it all
            else:                        # no recording
                run = self._play_steps   # the normal Python loop

            if self.stream is None:      # not overlapping
                with timed:              # timed on the normal stream
                    run()                # queue it on the normal stream, in front of LEARN
                return                   # done
            # First let SWAP (on the normal stream) finish
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            # Everything in here goes to the actor's own stream...
            with torch.cuda.stream(self.stream):
                with timed:              # ...timers included, so the GPU time is PLAY's own...
                    run()                # ...and the GPU is free to interleave it with LEARN

    def swap(self):
        """SWAP: hand the finished rollout to the learner and the newest weights to the actor."""
        with self.on_device():                     # this worker's GPU
            self.data.copy_from(self.played)       # the learner gets its own copy of the rollout
            # The actor gets the newest weights (copied in place)
            self.actor.load_state_dict(self.learner.state_dict())
            if self.past and self.pool:            # past copies exist
                # One at random for this rollout
                pick = self.pool[torch.randint(len(self.pool), (1,)).item()]
                copy_vector_into(pick, self.snap)  # load it in place

    def add_snapshot(self):
        """Save the current learning network as a past copy (keeping the most recent --snapshots)."""
        # A frozen copy of the weights
        self.pool.append(parameters_to_vector(self.learner.parameters()).detach().clone())
        self.pool = self.pool[-self.args.snapshots:]                  # forget the oldest ones

    def learn(self, scaler):
        """LEARN: compute the loss on this worker's rollout and its gradients. Returns the three loss parts."""
        args, buf = self.args, self.data                       # short names
        T, N = args.rollout, args.games                        # steps and games
        with self.on_device():                                 # this worker's GPU
            with self.autocast():                              # optionally in 16-bit floats
                # One forward pass over every position of the rollout
                logits, value = self.learner(
                    buf.obs.view((T + 1) * N, 3, args.board_size, args.board_size))
            # Action scores for the T steps (not needed for the last position)
            logits = logits.float()[:T * N]
            # The critic's estimates, seen by the player to move
            value = value.float().view(T + 1, N)
            # The T steps, and the position after the last step
            values, last_value = value[:T], value[T].detach()

            # TD(lambda): average of the 1..n-step targets (fixed numbers, no gradients)
            targets = lambda_targets(values.detach(), buf.rewards, buf.dones, last_value,
                                     n=args.n_step, lam=args.lam, mode=args.target)
            mask = buf.mask.view(T * N, -1)                    # legal actions, one row per position
            # The learner's policy on those positions
            log_probs = masked_log_probs(logits, mask)
            # Log-probability of the action that was played
            taken = log_probs.gather(1, buf.actions.view(T * N, 1)).view(T, N)
            # How much better things went than the critic expected
            advantage = targets - values.detach()

            # Make better-than-expected actions more likely
            policy_loss = -(taken * advantage).mean()
            value_loss = F.mse_loss(values, targets)           # pull the critic towards the targets
            entropy = policy_entropy(log_probs, mask).mean()   # how undecided the policy is
            # The bonus rewards staying undecided
            loss = policy_loss + args.value_coef * value_loss - args.entropy * entropy
            # Gradients (the scaler keeps 16-bit gradients from vanishing)
            scaler.scale(loss).backward()

        # Numbers for the log, still on the GPU
        return policy_loss.detach(), value_loss.detach(), entropy.detach(), buf.dones.sum()

    def prepare_minibatches(self):
        """Before the small steps: fix every target for this worker's rollout.

        - value targets: TD(lambda) with --lam; advantages: TD(lambda) with --adv-lam (if given) minus the critic
        - which moves the learning network made (moves by a frozen past copy are not trained on)
        - with --aux: the final owner of every square and the final disc margin, for positions whose
          game ended inside this rollout (other positions are masked out)
        The policy part uses the PPO correction (see minibatch_grad): ratio = (probability of the move
        now) / (probability when it was played), capped once it leaves 1 +/- --clip.
        """
        args, buf = self.args, self.data                        # short names
        T, N, S = args.rollout, args.games, args.board_size     # steps, games, board side
        with self.on_device():                                  # this worker's GPU
            # The targets are fixed before learning starts
            with torch.no_grad():
                with self.autocast():                           # optionally in 16-bit floats
                    # The critic on every position
                    _, value = self.learn_net(buf.obs.view((T + 1) * N, 3, S, S))
                value = value.float().view(T + 1, N)            # one estimate per step and game

                # Value targets: TD(lambda) with --lam
                targets = lambda_targets(value[:T], buf.rewards, buf.dones, value[T],
                                         n=args.n_step, lam=args.lam, mode=args.target)
                # No separate lambda for the advantage
                if args.adv_lam is None:
                    adv_targets = targets                       # use the value targets
                else:                                           # --adv-lam was given
                    # Advantage targets with their own lambda, otherwise built the same way
                    adv_targets = lambda_targets(value[:T], buf.rewards, buf.dones, value[T],
                                                 n=args.n_step, lam=args.adv_lam, mode=args.target)
                # How much better things went than the critic expected
                self.mb_adv = (adv_targets - value[:T]).reshape(T * N)

                # Auxiliary targets from games that ended here
                if args.aux > 0:
                    own_t, margin_t, valid = self.final_board_targets()   # see below
                    # Final owner of every square, per position
                    self.mb_own_t = own_t.reshape(T * N, S * S)
                    self.mb_margin_t = margin_t.reshape(T * N)  # final disc margin, per position
                    self.mb_aux_valid = valid.reshape(T * N)    # which positions have these targets

            # Every position played, one row each
            self.mb_obs = buf.obs[:T].reshape(T * N, 3, S, S)
            self.mb_mask = buf.mask.reshape(T * N, -1)          # their legal actions
            self.mb_acts = buf.actions.reshape(T * N, 1)        # the moves that were played
            # How likely the actor thought those moves were
            self.mb_old_logp = buf.logp.reshape(T * N)
            # The critic's targets, one per position
            self.mb_targets = targets.reshape(T * N)
            # Which moves the learning network itself made
            self.mb_own = buf.own.reshape(T * N)

    @torch.no_grad()                                 # targets need no gradients
    def final_board_targets(self):
        """Final owner of every square (+1 mover, -1 opponent) and final disc margin, for every position whose
        game ended inside this rollout. The final board is rebuilt from the last position and the last move
        (the environment restarts finished games straight away). Going back in time, the point of view
        flips at every step, because the player to move changes on every step (passes included)."""
        args, buf = self.args, self.data                       # short names
        T, N, S = args.rollout, args.games, args.board_size    # steps, games, board side
        own_t = torch.zeros(T, N, S * S, device=self.device)   # targets for every step and game
        margin_t = torch.zeros(T, N, device=self.device)       # (zero where unknown)
        valid = torch.zeros(T, N, dtype=torch.bool, device=self.device)   # which entries are known
        carry_own = torch.zeros(N, S * S, device=self.device)  # the target one step later, per game
        carry_margin = torch.zeros(N, device=self.device)      # (same, for the margin)
        carry_valid = torch.zeros(N, dtype=torch.bool, device=self.device)   # whether it is known

        # From the last step back to the first
        for t in reversed(range(T)):
            # One step earlier, the other player is to move
            carry_own, carry_margin = -carry_own, -carry_margin
            done = buf.dones[t].nonzero().flatten()            # games that ended on this step
            if done.numel():                                   # at least one
                # One move per game, as a row of flags...
                played = torch.zeros(done.numel(), S * S + 1, dtype=torch.bool, device=self.device)
                # ...with only the move that ended the game set
                played[torch.arange(done.numel(), device=self.device), buf.actions[t][done]] = True
                # The final boards, seen by the player after the last mover
                _, _, final, _, _, _ = children(buf.obs[t][done], played)
                # +1 = owned by the player who moved at step t
                last_mover = (final[:, 1] - final[:, 0]).flatten(1)
                carry_own[done] = last_mover                   # that is the target at step t
                # Final disc margin, scaled to -1..+1
                carry_margin[done] = last_mover.sum(dim=1) / (S * S)
                carry_valid[done] = True                       # now known for these games
            # Store this step's targets
            own_t[t], margin_t[t], valid[t] = carry_own, carry_margin, carry_valid

        return own_t, margin_t, valid                          # all of them

    def new_order(self):
        """A fresh random order of this worker's rollout positions (one per pass)."""
        n = self.args.rollout * self.args.games           # positions in the rollout
        return torch.randperm(n, device=self.device)      # shuffled position numbers, on this GPU

    def symmetry(self, obs, mask, acts, own_t):
        """One random rotation/reflection of the board, applied to positions, masks, moves and ownership targets."""
        S = self.args.board_size                              # board side
        k = int(torch.randint(4, (1,)))                       # quarter turns: 0..3
        flip = bool(torch.randint(2, (1,)))                   # mirror or not

        # Square numbers laid out as a board
        grid = torch.arange(S * S, device=self.device).view(S, S)
        grid = torch.rot90(grid, k, (0, 1))                   # turned
        if flip:                                              # and maybe mirrored
            grid = grid.flip(1)                               # left-right
        src = grid.flatten()                                  # new square i shows old square src[i]
        dst = torch.empty_like(src)                           # and the other way round:
        dst[src] = torch.arange(S * S, device=self.device)    # old square j moves to dst[j]

        obs = obs.flatten(2)[:, :, src].view_as(obs)          # every input plane, rearranged
        # Legal squares rearranged, the pass flag unchanged
        mask = torch.cat([mask[:, :S * S][:, src], mask[:, S * S:]], dim=1)
        sq = acts.squeeze(1)                                  # the moves played
        # Squares move with the board, a pass stays a pass
        acts = torch.where(sq < S * S, dst[sq.clamp(max=S * S - 1)], sq).unsqueeze(1)
        if own_t is not None:                                 # ownership targets
            own_t = own_t[:, src]                             # rearranged like the board

        return obs, mask, acts, own_t                         # the transformed minibatch

    def minibatch_grad(self, idx, scaler, value_only=False):
        """Loss and gradients (left in this worker's learner) for the positions idx of the rollout.
        value_only=True: only the value (and auxiliary) losses, for the extra PPG passes.
        Returns (policy loss, value loss, entropy), detached, for the log."""
        args = self.args                                       # short name
        with self.on_device():                                 # this worker's GPU
            # This minibatch's positions, legal moves and moves played
            obs, mask, acts = self.mb_obs[idx], self.mb_mask[idx], self.mb_acts[idx]
            if args.aux > 0:                                   # auxiliary heads in use
                own_t = self.mb_own_t[idx]                     # this minibatch's ownership targets
            else:                                              # no auxiliary heads
                own_t = None                                   # nothing to transform or train on
            if args.augment:                                   # random rotation/reflection
                # Applied to everything consistently
                obs, mask, acts, own_t = self.symmetry(obs, mask, acts, own_t)

            with self.autocast():                              # optionally in 16-bit floats
                # Forward pass on the minibatch (compiled if --compile)
                logits, v = self.learn_net(obs)
            targets = self.mb_targets[idx]                     # the critic's targets
            if args.value_bins:                                # classification value head
                # HL-Gauss cross-entropy
                value_loss = hl_gauss_loss(self.learner.last_value_logits, targets)
            else:                                              # ordinary value head
                value_loss = F.mse_loss(v.float(), targets)    # squared error
            loss = args.value_coef * value_loss                # the critic's part

            if args.aux > 0:                                   # auxiliary heads
                own_p, margin_p = self.learner.last_aux        # their predictions
                ok = self.mb_aux_valid[idx].float()            # positions with known targets
                n_ok = ok.sum().clamp_min(1.0)                 # how many
                # Ownership error, averaged over the positions with known targets
                aux = (((own_p.float() - own_t) ** 2).mean(dim=1) * ok).sum() / n_ok
                # Plus the margin error, averaged the same way
                aux = aux + (((margin_p.float() - self.mb_margin_t[idx]) ** 2) * ok).sum() / n_ok
                loss = loss + args.aux * aux                   # added with its weight

            # The learner's policy, illegal moves removed
            log_probs = masked_log_probs(logits.float(), mask)
            entropy = policy_entropy(log_probs, mask).mean()   # how undecided the policy is
            policy_loss = torch.zeros((), device=self.device)  # stays 0 on value-only passes
            if not value_only:                                 # the policy part
                # 1 = a move the learning network made
                own = self.mb_own[idx].float()
                # Log-probability of the played move now
                new_logp = log_probs.gather(1, acts).squeeze(1)
                ratio = torch.exp(new_logp - self.mb_old_logp[idx])   # now vs when it was played
                adv = self.mb_adv[idx]                         # this minibatch's advantages
                # The ratio, kept near 1
                clipped = torch.clamp(ratio, 1 - args.clip, 1 + args.clip)
                # PPO: never push further than the capped ratio allows
                ppo = -torch.min(ratio * adv, clipped * adv)
                # Only the learning network's own moves
                policy_loss = (ppo * own).sum() / own.sum().clamp_min(1.0)
                loss = loss + policy_loss - args.entropy * entropy   # plus the exploration bonus

                if args.teacher > 0:                           # the one-move all-children target
                    # How many positions get it
                    n_t = max(1, int(args.teacher_frac * obs.shape[0]))
                    # Value of every legal move, judged by the actor (previous weights)
                    q = one_ply_q(self.actor, obs[:n_t], mask[:n_t], self.autocast())
                    legal = torch.isfinite(q)                  # where a move exists
                    prior = log_probs[:n_t].detach().exp()     # the current policy, as the prior
                    q0 = torch.where(legal, q, torch.zeros_like(q))   # q with zeros where illegal
                    base = (prior * q0).sum(dim=1, keepdim=True)   # expected value under the prior
                    # CMPO: the advantage of each move, scaled and capped
                    boost = torch.clamp(args.teacher_beta * (q0 - base),
                                        -args.teacher_clip, args.teacher_clip)
                    # Prior x exp(boost), in logs, with illegal moves removed
                    target = (log_probs[:n_t].detach() + boost).masked_fill(~legal, float("-inf"))
                    target = F.log_softmax(target, dim=1)      # normalised teacher distribution
                    t_p = target.exp()                         # its probabilities
                    # Log-ratio of teacher to policy, zero on illegal moves
                    diff = (target.masked_fill(~legal, 0.0)
                            - log_probs[:n_t].masked_fill(~legal, 0.0))
                    kl = (t_p * diff).sum(dim=1).mean()        # KL(teacher || policy)
                    loss = loss + args.teacher * kl            # pull the policy towards the teacher

            self.learner.zero_grad(set_to_none=True)           # forget the last step's gradients
            # New gradients (scaled for 16-bit safety)
            scaler.scale(loss).backward()

        return policy_loss.detach(), value_loss.detach(), entropy.detach()   # numbers for the log

    def wait(self):
        """Block until this worker's GPU has finished everything that was queued."""
        if self.cuda:                                         # nothing to wait for on the CPU
            torch.cuda.synchronize(self.device)               # waits for all streams of this GPU


def save_checkpoint(path, net, optimizer, state, args):
    """Write everything needed to continue the run later."""
    torch.save({"model": net.state_dict(),            # the network weights
                "optimizer": optimizer.state_dict(),  # the optimiser's internal state
                "state": state,                       # counters: updates done, games played, time used
                "channels": net.channels,             # network width, so it can be rebuilt
                "blocks": net.blocks,                 # network depth, so it can be rebuilt
                "board_size": net.board_size,         # board size, so it can be rebuilt
                "net_config": net.config,             # all network options, to rebuild it exactly
                "args": vars(args)}, path)            # the options the run was started with


def main():
    args = parse_args()                                # read the options
    torch.manual_seed(args.seed)                       # same random numbers every run
    use_cuda = args.device.startswith("cuda")          # are we on GPUs?
    if use_cuda:                                       # on GPUs
        gpus = args.gpus                               # as many as were asked for
    else:                                              # on the CPU
        gpus = 1                                       # the CPU counts as one device
    if use_cuda and gpus > torch.cuda.device_count():  # asked for more GPUs than the job has
        # Stop with a clear message
        raise SystemExit(f"--gpus {gpus} but only {torch.cuda.device_count()} GPU(s) are visible")
    if use_cuda:                                       # one device per worker
        devices = [torch.device("cuda", i) for i in range(gpus)]   # the GPUs, numbered 0 .. gpus-1
    else:                                              # no GPUs
        devices = [torch.device("cpu")]                # the CPU is the only device
    os.makedirs(args.out, exist_ok=True)               # make sure the output folder exists

    # THE network being trained (lives on the first device)
    net = make_net(args, devices[0])
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)   # the rule that changes the weights
    # Needed for 16-bit training; does nothing otherwise
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and use_cuda)
    # Counters that survive a restart
    state = {"update": 0, "games": 0, "steps": 0, "seconds": 0.0}
    if args.resume:                                    # continue an earlier run
        ckpt = torch.load(args.resume, map_location=devices[0])   # read the checkpoint
        net.load_state_dict(ckpt["model"])             # restore the weights
        optimizer.load_state_dict(ckpt["optimizer"])   # restore the optimiser
        state = ckpt["state"]                          # restore the counters
        print(f"resumed from {args.resume} at update {state['update']}")   # say where we are

    workers = []                                       # one worker per device
    for i, dev in enumerate(devices):                  # build them
        if i == 0:                                     # the first worker
            replica = net                              # trains THE network directly
        else:                                          # the others
            replica = make_net(args, dev)              # train a copy of it
        if i > 0:                                      # a copy
            replica.load_state_dict(net.state_dict())  # same weights to start with
        workers.append(Worker(dev, replica, args))     # games, actor, buffers, stream, graph
    # One optimiser per GPU (the extra ones are used by --sync update)
    optimizers = [optimizer] + [torch.optim.Adam(w.learner.parameters(), lr=args.lr)
                                for w in workers[1:]]
    # One 16-bit scaler per GPU
    scalers = [scaler] + [torch.amp.GradScaler("cuda", enabled=args.amp and use_cuda)
                          for _ in workers[1:]]

    N, T = args.games, args.rollout                    # short names
    moves_per_update = gpus * N * T                    # moves played (and learned from) per update
    # Learn with many small steps instead of one big one
    many_steps = args.minibatches > 1 or args.epochs > 1
    if many_steps and (N * T) % args.minibatches:      # every minibatch must be the same size
        # Stop with a clear message
        raise SystemExit(f"--minibatches must divide games x rollout = {N * T}")
    # The speed-up switches
    flags = (("amp", args.amp), ("graph", args.graph), ("overlap", args.overlap))
    switches = [name for name, on in flags if on and use_cuda]   # the names of the ones that are on
    # Print the setup
    print(f"{gpus} x {args.device} | {N} games x {T} steps per GPU per update | "
          f"network {count_parameters(net):,} weights | "
          f"speed-ups: {', '.join(switches) if switches else 'none'}")

    log_path = os.path.join(args.out, "log.csv")       # one line per update goes here
    # Start a fresh log unless we are continuing
    new_log = not (args.resume and os.path.exists(log_path))
    log_file = open(log_path, "w" if new_log else "a", newline="")   # open the log
    log = csv.writer(log_file)                         # writes rows of comma-separated values
    if new_log:                                        # a fresh log needs its header line
        # The column names: progress and speed, then learning and strength
        log.writerow(["update", "seconds", "games", "steps", "games_per_s", "steps_per_s",
                      "policy_loss", "value_loss", "entropy", "score_vs_random"])

    for w in workers:                                  # before the first update...
        # ...every actor plays one rollout, so there is data to learn from
        w.start_play()
    for w in workers:                                  # wait until those rollouts
        w.wait()                                       # are complete

    # Per-phase timing (does nothing unless --profile or --profile-trace is given)
    prof = Profiler(args.out, devices[0], enabled=args.profile, trace_steps=args.profile_trace)
    run_start = time.perf_counter()                    # when this job started
    first_update = state["update"]                     # where this job started counting
    rates = []                                         # moves/s of every update in this job
    while state["update"] < args.updates:              # one pass of this loop = one weight update
        t0 = time.perf_counter()                       # start timing this update
        prof.start_step()                              # and the profiler's step
        # Training mode (normalisation layers use batch statistics)
        net.train()

        with prof.phase("swap"):                      # timed as SWAP
            for w in workers:                              # 1. SWAP on every device
                w.swap()                                   # rollout -> learner, newest weights -> actor
        for w in workers:                              # 2. PLAY on every device
            # Queued; the GPUs work on it while Python carries on
            w.start_play(prof)

        if args.lr_decay:                              # lower the learning rate as the run goes on
            if args.time_limit:                        # the run is measured in minutes
                # Share of the time used
                done_frac = (time.perf_counter() - run_start) / 60 / args.time_limit
            else:                                      # the run is measured in updates
                done_frac = state["update"] / args.updates   # share of the updates done
            for opt in optimizers:                     # every GPU's optimiser
                for group in opt.param_groups:         # (one group each)
                    # Linearly down to 10% of the start value
                    group["lr"] = args.lr * max(0.1, 1.0 - done_frac)

        # 3. LEARN with many small steps, on every GPU
        if many_steps:
            with prof.phase("targets"):               # timed as TARGETS
                for w in workers:                          # every GPU...
                    w.prepare_minibatches()                # ...fixes the targets for its own rollout
            size = (N * T) // args.minibatches         # positions per GPU per optimizer step
            # Policy+value passes, then value-only passes (PPG)
            passes = [False] * args.epochs + [True] * args.value_epochs
            with prof.phase("learn"):                 # timed as LEARN
                for value_only in passes:                  # passes over the rollouts
                    orders = [w.new_order() for w in workers]   # a fresh random order on every GPU
                    for k in range(args.minibatches):      # one optimizer step per minibatch
                        # Gradients on every GPU, each with its own 16-bit scaler
                        parts = [w.minibatch_grad(o[k * size:(k + 1) * size], sc, value_only)
                                 for w, o, sc in zip(workers, orders, scalers)]

                        # Part of LEARN, timed only when gradients really travel between GPUs
                        with prof.phase("learn.sync", when=args.sync == "step" and gpus > 1):
                            # Average the GPUs' gradients at every step
                            if args.sync == "step" and gpus > 1:
                                # The first GPU's gradients, on the CPU
                                total = parameters_to_vector([p.grad for p in net.parameters()]).cpu()
                                for w in workers[1:]:          # every other GPU
                                    # ONE copy each, through the CPU, added on
                                    total += parameters_to_vector(
                                        [p.grad for p in w.learner.parameters()]).cpu()
                                # The average, written back into the first GPU's gradients
                                vector_to_parameters((total / gpus).to(devices[0]),
                                                     [p.grad for p in net.parameters()])
                                # Only the first GPU's network takes the step...
                                stepping = [(net, optimizers[0], scalers[0])]
                            else:                          # or every GPU steps on its own (--sync update)
                                # Every GPU steps on its own
                                stepping = [(w.learner, o, sc)
                                            for w, o, sc in zip(workers, optimizers, scalers)]

                        for model, opt, sc in stepping:    # take the step(s)
                            # Undo the 16-bit scaling before measuring the gradients
                            sc.unscale_(opt)
                            # Limit their size
                            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                            sc.step(opt)                   # change the weights
                            sc.update()                    # let the scaler adjust itself
                        # Part of LEARN: new weights to every GPU (timed only when that happens)
                        with prof.phase("learn.sync", when=args.sync == "step" and gpus > 1):
                            if args.sync == "step" and gpus > 1:   # ...and every GPU gets its new weights
                                # The new weights, on the CPU
                                weights = parameters_to_vector(net.parameters()).detach().cpu()
                                for w in workers[1:]:          # every other GPU
                                    copy_vector_into(weights.to(w.device), w.learner)   # ONE copy each
                        # Count the step
                        state["optimizer_steps"] = state.get("optimizer_steps", 0) + 1

            # Local steps: average the weights once per update
            # Timed as SYNC when the weights really are averaged over the GPUs
            with prof.phase("sync", when=args.sync == "update" and gpus > 1):
                if args.sync == "update" and gpus > 1:
                    # The first GPU's weights, on the CPU
                    total = parameters_to_vector(net.parameters()).detach().cpu()
                    for w in workers[1:]:                  # every other GPU
                        # ONE copy each, through the CPU, added on
                        total += parameters_to_vector(w.learner.parameters()).detach().cpu()
                    average = total / gpus                 # the mean of all GPUs' weights
                    for w in workers:                      # every GPU (the first one included)
                        copy_vector_into(average.to(w.device), w.learner)   # takes the average
            # Last step's losses, and the finished games, per GPU
            stats = [(p[0], p[1], p[2], w.data.dones.sum()) for p, w in zip(parts, workers)]
            # Time to save a past copy
            if args.past_frac > 0 and state["update"] % args.snapshot_every == 0:
                with prof.phase("snapshot"):          # timed as SNAPSHOT
                    for w in workers:                  # on every GPU
                        # Keep the current network as a future opponent
                        w.add_snapshot()
        else:                                      # 3. LEARN with one step per update (the old way)
            with prof.phase("learn"):                 # timed as LEARN
                for w in workers:                          # forget the gradients of the last update
                    w.learner.zero_grad(set_to_none=True)  # on every replica
                # LEARN on every device (also queued, device by device)
                stats = [w.learn(scaler) for w in workers]
                state["optimizer_steps"] = state.get("optimizer_steps", 0) + 1   # one step per update

        # The rest of the one-step path's LEARN (nothing happens here on the many-steps path)
        with prof.phase("learn", when=not many_steps):
            # Bring the other GPUs' gradients to the first one (one-step path)
            if gpus > 1 and not many_steps:
                # The first GPU's gradients as ONE long vector
                total = parameters_to_vector([p.grad for p in net.parameters()])
                for w in workers[1:]:                      # every other GPU
                    # Its gradients as one long vector
                    flat = parameters_to_vector([p.grad for p in w.learner.parameters()])
                    # ONE copy, routed through the CPU (see the note at the top), then add
                    total = total + flat.cpu().to(devices[0])
                # Write the average back into the gradients
                vector_to_parameters(total / gpus, [p.grad for p in net.parameters()])
            # (the many-steps path has already changed the weights)
            if not many_steps:
                # Undo the 16-bit scaling before measuring the gradient size
                scaler.unscale_(optimizer)
                # Limit the gradient size
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
                scaler.step(optimizer)                     # change the weights
                scaler.update()                            # let the scaler adjust itself
            # Give every other GPU the new weights (one-step path)
            if gpus > 1 and not many_steps:
                # All the weights as ONE long vector, brought to the CPU
                weights = parameters_to_vector(net.parameters()).detach().cpu()
                for w in workers[1:]:                      # every other GPU
                    # ONE copy CPU -> GPU, then written into its replica
                    vector_to_parameters(weights.to(w.device), w.learner.parameters())

        with prof.phase("wait", gpu=False):           # timed as WAIT: Python idle until the GPU is done
            for w in workers:                              # the end of the update:
                # Wait until every GPU has finished PLAY and LEARN
                w.wait()

        # ---- bookkeeping ----
        policy_loss = sum(float(s[0]) for s in stats) / gpus   # average over the GPUs
        value_loss = sum(float(s[1]) for s in stats) / gpus   # average over the GPUs
        entropy = sum(float(s[2]) for s in stats) / gpus   # average over the GPUs
        # Games that ended in the rollouts just learned from
        finished = sum(int(s[3]) for s in stats)
        dt = time.perf_counter() - t0                  # time this update took
        rates.append(moves_per_update / dt)            # remember the speed
        state["update"] += 1                           # one more update done
        state["games"] += finished                     # total games finished so far
        state["steps"] += moves_per_update             # total moves played so far
        # Total training time so far (strength checks not included)
        state["seconds"] += dt
        u = state["update"]                            # short name

        # Empty unless we check the strength on this update
        score = ""
        # The final update always gets a strength check
        is_last = u == args.updates
        if args.eval_every and (u % args.eval_every == 0 or is_last):   # time for a strength check
            with prof.phase("eval"):                  # timed as EVAL (not training time)
                # The network against a random player
                r = play_match(NetAgent(net, greedy=True), RandomAgent(), args.eval_games, devices[0],
                               board_size=args.board_size)
                score = r["score"]                         # wins + half the draws, as a fraction
                # Show the result
                print(f"  update {u}: vs random  {r['wins']} wins, {r['draws']} draws, "
                      f"{r['losses']} losses  (score {score:.3f})")
                # Keep this version
                save_checkpoint(os.path.join(args.out, f"checkpoint_{u:06d}.pt"),
                                net, optimizer, state, args)

        # The log row: progress and games/s, then moves/s and losses, then entropy and strength
        log.writerow([u, f"{state['seconds']:.2f}", state["games"], state["steps"],
                      f"{finished / dt:.1f}", f"{moves_per_update / dt:.1f}",
                      f"{policy_loss:.5f}", f"{value_loss:.5f}", f"{entropy:.4f}", score])
        log_file.flush()                               # make sure the line is on disk
        prof.end_step()                                # this update's times -> profile.csv
        if u % 10 == 0 or is_last:                     # print a progress line every 10 updates
            # Speed, then learning, then how many weight changes so far
            print(f"update {u:5d} | {moves_per_update / dt:9.0f} moves/s | "
                  f"{finished / dt:7.0f} games/s | "
                  f"policy {policy_loss:+.4f} | value {value_loss:.4f} | entropy {entropy:.3f} | "
                  f"optimizer steps {state['optimizer_steps']}")

        used_min = (time.perf_counter() - run_start) / 60   # minutes this job has been running
        # The job is about to run out of time
        if args.time_limit and used_min > args.time_limit and not is_last:
            # Say so
            print(f"time limit reached after {u - first_update} updates in this job; stopping cleanly")
            # Leave the loop; the checkpoint below lets us continue
            break

    # Always leave a checkpoint to continue from
    save_checkpoint(os.path.join(args.out, "latest.pt"), net, optimizer, state, args)
    log_file.close()                                   # finish the log
    prof.close()                                       # finish profile.csv and print where the time went
    if len(rates) > 10:                                # enough updates to be picky
        # Leave out the first updates, which include one-time set-up
        steady = rates[5:]
    else:                                              # a short job
        steady = rates                                 # use every update
    # Print the totals
    print(f"done: {state['update']} updates, {state['games']} games, {state['steps']} moves, "
          f"{state['seconds']:.1f} s of training")
    if steady:                                         # there was at least one update in this job
        # The number the benchmark compares
        print(f"average speed: {sum(steady) / len(steady):.0f} moves/s")
    steps_done = state.get("optimizer_steps", 0)       # optimizer steps taken so far
    # Print the update volume per second
    print(f"optimizer steps: {steps_done} in {state['seconds']:.0f} s of training = "
          f"{steps_done / max(state['seconds'], 1e-9):.1f} steps/s")


if __name__ == "__main__":                           # only when run as a program, not when imported
    main()                                           # start training
