# train.py
#
# WarpZero self-play training: an actor-critic network trained with n-step /
# TD(lambda) targets and PPO-clipped policy updates. No tree search.
#
#   python tdzero/train.py --games 4096 --updates 600
#   python tdzero/train.py --amp --graph --overlap --gpus 2     (all speed-ups on)
#
# Each GPU holds two copies of the network: the actor plays (no gradients), the
# learner trains. One update is SWAP (the actor's finished rollout becomes the
# learner's data and the actor takes the learner's newest weights), then PLAY
# (the actor plays the next rollout) and LEARN (the learner trains on the
# swapped-in one). The learner therefore always trains on data played with
# weights one update old; that is what lets PLAY and LEARN overlap on the GPU.
#
# Speed-up switches, each measurable on its own:
#   --amp      float16 autocast in the network
#   --graph    capture the PLAY phase once as a CUDA graph and replay it. GPU 0
#              only: capture failed on a second GPU on Euler and the gain is
#              about 1%, so the other GPUs launch play the normal way.
#   --overlap  PLAY on its own CUDA stream so the GPU interleaves it with LEARN
#   --gpus G   one worker per GPU, each playing its own games. --sync step
#              averages gradients every optimizer step; --sync update lets each
#              GPU step alone and averages the weights once per update (local SGD).
#
# Cross-GPU data always goes GPU -> CPU -> GPU as one flat vector. On Euler a
# direct tensor.to("cuda:1") was slow and returned wrong numbers; through the
# CPU it is correct and takes about 0.2 ms for the whole network.
import argparse
import contextlib
import csv
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "interface"))
sys.path.insert(0, os.path.join(ROOT, "eval"))

from env import OthelloEnv, children, one_ply_q
from net import (OthelloNet, sample_actions, masked_log_probs, policy_entropy,
                 count_parameters, hl_gauss_loss)
from match import NetAgent, RandomAgent, play_match
from profiler import Profiler
from targets import lambda_targets


def parse_args():
    """Command-line options."""
    p = argparse.ArgumentParser(description="WarpZero: actor-critic self-play with n-step TD targets")
    p.add_argument("--games", type=int, default=4096, help="games played side by side on each GPU")
    p.add_argument("--rollout", type=int, default=8, help="steps played between two weight updates")
    p.add_argument("--n-step", type=int, default=3, help="how many steps ahead the TD target looks")
    p.add_argument("--lam", type=float, default=1.0,
                   help="TD(lambda): weight on looking further ahead (1 = only the n-step target)")
    p.add_argument("--target", choices=["lambda", "mean"], default="lambda",
                   help="lambda: TD(lambda) average; mean: plain average of the 1..n-step targets")
    p.add_argument("--updates", type=int, default=600, help="number of weight updates to run")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")
    p.add_argument("--entropy", type=float, default=0.01, help="weight of the entropy bonus")
    p.add_argument("--value-coef", type=float, default=0.5, help="weight of the critic's loss")
    p.add_argument("--grad-clip", type=float, default=1.0, help="largest allowed gradient size")
    p.add_argument("--minibatches", type=int, default=1,
                   help="optimizer steps per pass over a rollout (1 = one big step, the original way)")
    p.add_argument("--epochs", type=int, default=1, help="passes over each rollout")
    p.add_argument("--clip", type=float, default=0.2,
                   help="PPO cap on how far a step may move a move's probability")
    # Techniques from the literature, all off by default
    # (see reports/TD learning improvements for WarpZero.md).
    p.add_argument("--adv-lam", type=float, default=None,
                   help="separate TD(lambda) for the advantage (default: same as --lam)")
    p.add_argument("--teacher", type=float, default=0.0,
                   help="weight of the one-move all-children policy target (Muesli CMPO)")
    p.add_argument("--teacher-frac", type=float, default=0.25,
                   help="share of positions that get the teacher target")
    p.add_argument("--teacher-beta", type=float, default=2.0,
                   help="how sharply the teacher prefers higher-value moves")
    p.add_argument("--teacher-clip", type=float, default=1.0,
                   help="cap on each move's boost in the teacher target")
    p.add_argument("--value-epochs", type=int, default=0,
                   help="extra value-only passes per rollout (PPG)")
    p.add_argument("--lr-decay", action="store_true",
                   help="lower the learning rate linearly to 10%% "
                        "by the end of the run")
    p.add_argument("--past-frac", type=float, default=0.0,
                   help="share of games played against a frozen past copy")
    p.add_argument("--snapshot-every", type=int, default=50, help="updates between saving a past copy")
    p.add_argument("--snapshots", type=int, default=8, help="how many past copies to keep")
    p.add_argument("--global-pool", action="store_true",
                   help="KataGo global pooling in every residual block")
    p.add_argument("--value-bins", type=int, default=0,
                   help="> 0: classification value head with this many bins (HL-Gauss)")
    p.add_argument("--aux", type=float, default=0.0,
                   help="weight of the ownership + final-margin auxiliary losses")
    p.add_argument("--augment", action="store_true",
                   help="random board rotation/reflection for every minibatch")
    p.add_argument("--channels", type=int, default=64, help="width of the network")
    p.add_argument("--blocks", type=int, default=4, help="number of residual blocks")
    p.add_argument("--board-size", type=int, default=8,
                   help="squares along one side of the board (6, 8, 10 or 12)")
    p.add_argument("--amp", action="store_true", help="speed-up: 16-bit floats in the network")
    p.add_argument("--graph", action="store_true",
                   help="speed-up: replay the play phase as a CUDA graph")
    p.add_argument("--overlap", action="store_true",
                   help="speed-up: play on its own CUDA stream while learning")
    p.add_argument("--gpus", type=int, default=1, help="speed-up: number of GPUs to use")
    p.add_argument("--compile", action="store_true",
                   help="speed-up: compile the learning network with torch.compile (fused GPU kernels)")
    p.add_argument("--sync", choices=["step", "update"], default="step",
                   help="step: average gradients at every small step; "
                        "update: each GPU steps on its own, weights averaged once per update")
    p.add_argument("--eval-every", type=int, default=100,
                   help="updates between strength checks (0 = never)")
    p.add_argument("--eval-games", type=int, default=1024, help="games per strength check")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="cuda or cpu")
    p.add_argument("--seed", type=int, default=759, help="random seed")
    p.add_argument("--out", default="runs/tdzero", help="folder for the log and the checkpoints")
    p.add_argument("--resume", default="", help="checkpoint file to continue from")
    p.add_argument("--time-limit", type=float, default=0,
                   help="stop cleanly after this many minutes (0 = no limit)")
    p.add_argument("--profile", action="store_true",
                   help="time every phase of every update on the CPU and GPU, into profile.csv")
    p.add_argument("--profile-trace", type=int, default=0,
                   help="also record a PyTorch trace of this many updates into trace.json (implies --profile)")

    return p.parse_args()


def make_net(args, device):
    """The network with the options chosen on the command line."""
    return OthelloNet(args.channels, args.blocks, args.board_size, global_pool=args.global_pool,
                      value_bins=args.value_bins, aux_heads=args.aux > 0).to(device)


def copy_vector_into(vector, net):
    """Copy a flat weight vector into a network in place, so a captured CUDA graph keeps seeing the same memory."""
    offset = 0
    for p in net.parameters():
        n = p.numel()
        p.data.copy_(vector[offset:offset + n].view_as(p))
        offset += n


class Rollout:
    """T steps of N games, plus the position after the last step (obs has T + 1 rows)."""

    def __init__(self, steps, games, device, size=8):
        self.obs = torch.zeros(steps + 1, games, 3, size, size, device=device)
        self.mask = torch.zeros(steps, games, size * size + 1, dtype=torch.uint8, device=device)
        self.actions = torch.zeros(steps, games, dtype=torch.int64, device=device)
        self.rewards = torch.zeros(steps, games, device=device)
        self.dones = torch.zeros(steps, games, dtype=torch.bool, device=device)
        # logp: the actor's log-probability of the move it played, for the PPO ratio.
        # own: False where a frozen past copy made the move.
        self.logp = torch.zeros(steps, games, device=device)
        self.own = torch.ones(steps, games, dtype=torch.bool, device=device)

    def copy_from(self, other):
        """Copy another rollout's contents into this one's existing memory."""
        self.obs.copy_(other.obs)
        self.mask.copy_(other.mask)
        self.actions.copy_(other.actions)
        self.rewards.copy_(other.rewards)
        self.dones.copy_(other.dones)
        self.logp.copy_(other.logp)
        self.own.copy_(other.own)


class Worker:
    """Everything that lives on one device: the games, the actor, a learner, and the rollout buffers."""

    def __init__(self, device, learner, args):
        self.device = device
        self.cuda = device.type == "cuda"
        self.args = args
        self.learner = learner
        if args.compile and device.type == "cuda":
            self.learn_net = torch.compile(learner)
        else:
            self.learn_net = learner

        with self.on_device():
            self.actor = make_net(args, device)
            self.actor.load_state_dict(learner.state_dict())
            self.actor.requires_grad_(False)
            self.env = OthelloEnv(args.games, device, board_size=args.board_size)

            # Games 0 .. past-1 are played against a frozen past copy, which takes
            # black in even games and white in odd ones.
            self.past = int(args.past_frac * args.games)
            if self.past:
                self.snap = make_net(args, device)
            else:
                self.snap = None
            if self.snap is not None:
                self.snap.load_state_dict(learner.state_dict())
                self.snap.requires_grad_(False)
            self.snap_colour = (torch.arange(max(self.past, 1), device=device) % 2).to(torch.int32)
            self.pool = []

            self.env.reset()
            # played: the rollout the actor is writing. data: the one the learner reads.
            self.played = Rollout(args.rollout, args.games, device, args.board_size)
            self.data = Rollout(args.rollout, args.games, device, args.board_size)
            if args.overlap and self.cuda:
                self.stream = torch.cuda.Stream(device)
            else:
                self.stream = None

            # CUDA graph capture of the play phase, GPU 0 only (see the header).
            # Two warm-up passes first so one-time set-up work stays out of the capture.
            self.graph = None
            if args.graph and self.cuda and device.index == 0:
                for _ in range(2):
                    self._play_steps()
                torch.cuda.synchronize(device)
                self.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.graph):
                    self._play_steps()

    def on_device(self):
        """Make this worker's GPU current for a block of code (no-op on the CPU)."""
        if self.cuda:
            return torch.cuda.device(self.device)
        return contextlib.nullcontext()

    def autocast(self):
        """float16 autocast when --amp is on, otherwise a no-op."""
        if self.args.amp and self.cuda:
            return torch.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def _play_steps(self):
        """PLAY: advance every game T steps, one batched forward pass per step."""
        env, buf = self.env, self.played
        for t in range(self.args.rollout):
            # env.obs is overwritten by step(), so copy it out first.
            buf.obs[t].copy_(env.obs)
            buf.mask[t].copy_(env.mask)
            with self.autocast():
                logits, _ = self.actor(buf.obs[t])
            logits = logits.float()

            # Past-copy games: substitute the snapshot's logits where it is its turn
            # and mark those moves so the learner skips them.
            if self.past:
                with self.autocast():
                    snap_logits, _ = self.snap(buf.obs[t][:self.past])
                snap_turn = env.side[:self.past] == self.snap_colour
                mixed = torch.where(snap_turn[:, None], snap_logits.float(), logits[:self.past])
                logits = torch.cat([mixed, logits[self.past:]])
                buf.own[t][:self.past].copy_(~snap_turn)

            actions, log_probs = sample_actions(logits, buf.mask[t])
            buf.actions[t].copy_(actions)
            buf.logp[t].copy_(log_probs.gather(1, actions.unsqueeze(1)).squeeze(1))
            env.step(actions)
            buf.rewards[t].copy_(env.reward)
            buf.dones[t].copy_(env.done)

        # The position after the last step bootstraps the targets.
        buf.obs[self.args.rollout].copy_(env.obs)

    def start_play(self, prof=None):
        """Queue the PLAY phase on the GPU and return at once.

        prof: the Profiler; its timers land on whichever stream is current inside the block."""
        if prof is not None:
            timed = prof.phase("play")
        else:
            timed = contextlib.nullcontext()
        with self.on_device():
            if self.graph is not None:
                run = self.graph.replay
            else:
                run = self._play_steps

            if self.stream is None:
                with timed:
                    run()
                return
            # --overlap: wait for SWAP on the default stream, then launch PLAY on the
            # actor's own stream so the GPU can interleave it with LEARN.
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                with timed:
                    run()

    def swap(self):
        """SWAP: the finished rollout goes to the learner, the newest weights to the actor."""
        with self.on_device():
            self.data.copy_from(self.played)
            self.actor.load_state_dict(self.learner.state_dict())
            # A random past copy from the pool is the opponent for the next rollout.
            if self.past and self.pool:
                pick = self.pool[torch.randint(len(self.pool), (1,)).item()]
                copy_vector_into(pick, self.snap)

    def add_snapshot(self):
        """Save the current learner as a frozen past copy, keeping the most recent --snapshots."""
        self.pool.append(parameters_to_vector(self.learner.parameters()).detach().clone())
        self.pool = self.pool[-self.args.snapshots:]

    def learn(self, scaler):
        """LEARN, one-step path: loss and gradients on this worker's rollout. Returns the loss parts for the log."""
        args, buf = self.args, self.data
        T, N = args.rollout, args.games
        with self.on_device():
            with self.autocast():
                logits, value = self.learner(
                    buf.obs.view((T + 1) * N, 3, args.board_size, args.board_size))
            logits = logits.float()[:T * N]
            value = value.float().view(T + 1, N)
            values, last_value = value[:T], value[T].detach()

            # Targets are fixed numbers; the advantage is how much better things
            # went than the critic expected.
            targets = lambda_targets(values.detach(), buf.rewards, buf.dones, last_value,
                                     n=args.n_step, lam=args.lam, mode=args.target)
            mask = buf.mask.view(T * N, -1)
            log_probs = masked_log_probs(logits, mask)
            taken = log_probs.gather(1, buf.actions.view(T * N, 1)).view(T, N)
            advantage = targets - values.detach()

            policy_loss = -(taken * advantage).mean()
            value_loss = F.mse_loss(values, targets)
            entropy = policy_entropy(log_probs, mask).mean()
            loss = policy_loss + args.value_coef * value_loss - args.entropy * entropy
            scaler.scale(loss).backward()

        return policy_loss.detach(), value_loss.detach(), entropy.detach(), buf.dones.sum()

    def prepare_minibatches(self):
        """Fix every target for this worker's rollout before the small steps.

        Value targets use --lam; advantages use --adv-lam if given (else the same targets) minus the
        critic. Moves made by a frozen past copy are flagged so the policy loss skips them. With --aux,
        final ownership and disc margin are added for positions whose game ended inside the rollout.
        """
        args, buf = self.args, self.data
        T, N, S = args.rollout, args.games, args.board_size
        with self.on_device():
            with torch.no_grad():
                with self.autocast():
                    _, value = self.learn_net(buf.obs.view((T + 1) * N, 3, S, S))
                value = value.float().view(T + 1, N)

                targets = lambda_targets(value[:T], buf.rewards, buf.dones, value[T],
                                         n=args.n_step, lam=args.lam, mode=args.target)
                if args.adv_lam is None:
                    adv_targets = targets
                else:
                    adv_targets = lambda_targets(value[:T], buf.rewards, buf.dones, value[T],
                                                 n=args.n_step, lam=args.adv_lam, mode=args.target)
                self.mb_adv = (adv_targets - value[:T]).reshape(T * N)

                if args.aux > 0:
                    own_t, margin_t, valid = self.final_board_targets()
                    self.mb_own_t = own_t.reshape(T * N, S * S)
                    self.mb_margin_t = margin_t.reshape(T * N)
                    self.mb_aux_valid = valid.reshape(T * N)

            # Flattened to one row per position, for indexing by minibatch.
            self.mb_obs = buf.obs[:T].reshape(T * N, 3, S, S)
            self.mb_mask = buf.mask.reshape(T * N, -1)
            self.mb_acts = buf.actions.reshape(T * N, 1)
            self.mb_old_logp = buf.logp.reshape(T * N)
            self.mb_targets = targets.reshape(T * N)
            self.mb_own = buf.own.reshape(T * N)

    @torch.no_grad()
    def final_board_targets(self):
        """Final owner of every square (+1 mover, -1 opponent) and final disc margin, for positions whose
        game ended inside this rollout. The final board is rebuilt from the last position and the last
        move, because the environment restarts finished games at once. Walking back in time the point
        of view flips every step, since the player to move changes every step, passes included."""
        args, buf = self.args, self.data
        T, N, S = args.rollout, args.games, args.board_size
        own_t = torch.zeros(T, N, S * S, device=self.device)
        margin_t = torch.zeros(T, N, device=self.device)
        valid = torch.zeros(T, N, dtype=torch.bool, device=self.device)
        carry_own = torch.zeros(N, S * S, device=self.device)
        carry_margin = torch.zeros(N, device=self.device)
        carry_valid = torch.zeros(N, dtype=torch.bool, device=self.device)

        for t in reversed(range(T)):
            carry_own, carry_margin = -carry_own, -carry_margin
            done = buf.dones[t].nonzero().flatten()
            if done.numel():
                # Replay only the game-ending move through children() to get the final board.
                played = torch.zeros(done.numel(), S * S + 1, dtype=torch.bool, device=self.device)
                played[torch.arange(done.numel(), device=self.device), buf.actions[t][done]] = True
                _, _, final, _, _, _ = children(buf.obs[t][done], played)
                # final is seen by the player after the last mover, so plane 1 minus
                # plane 0 is +1 on squares owned by the mover at step t.
                last_mover = (final[:, 1] - final[:, 0]).flatten(1)
                carry_own[done] = last_mover
                carry_margin[done] = last_mover.sum(dim=1) / (S * S)
                carry_valid[done] = True
            own_t[t], margin_t[t], valid[t] = carry_own, carry_margin, carry_valid

        return own_t, margin_t, valid

    def new_order(self):
        """A fresh random permutation of this worker's rollout positions."""
        n = self.args.rollout * self.args.games
        return torch.randperm(n, device=self.device)

    def symmetry(self, obs, mask, acts, own_t):
        """One random rotation/reflection applied to positions, masks, moves and ownership targets."""
        S = self.args.board_size
        k = int(torch.randint(4, (1,)))
        flip = bool(torch.randint(2, (1,)))

        # src[i] is the old square shown at new square i; dst is its inverse.
        grid = torch.arange(S * S, device=self.device).view(S, S)
        grid = torch.rot90(grid, k, (0, 1))
        if flip:
            grid = grid.flip(1)
        src = grid.flatten()
        dst = torch.empty_like(src)
        dst[src] = torch.arange(S * S, device=self.device)

        # The pass flag (last mask column, action S*S) is left where it is.
        obs = obs.flatten(2)[:, :, src].view_as(obs)
        mask = torch.cat([mask[:, :S * S][:, src], mask[:, S * S:]], dim=1)
        sq = acts.squeeze(1)
        acts = torch.where(sq < S * S, dst[sq.clamp(max=S * S - 1)], sq).unsqueeze(1)
        if own_t is not None:
            own_t = own_t[:, src]

        return obs, mask, acts, own_t

    def minibatch_grad(self, idx, scaler, value_only=False):
        """Loss and gradients (left in the learner) for the rollout positions idx.

        value_only=True trains only the value (and auxiliary) heads, for the extra PPG passes.
        Returns (policy loss, value loss, entropy), detached."""
        args = self.args
        with self.on_device():
            obs, mask, acts = self.mb_obs[idx], self.mb_mask[idx], self.mb_acts[idx]
            if args.aux > 0:
                own_t = self.mb_own_t[idx]
            else:
                own_t = None
            if args.augment:
                obs, mask, acts, own_t = self.symmetry(obs, mask, acts, own_t)

            with self.autocast():
                logits, v = self.learn_net(obs)
            targets = self.mb_targets[idx]
            if args.value_bins:
                value_loss = hl_gauss_loss(self.learner.last_value_logits, targets)
            else:
                value_loss = F.mse_loss(v.float(), targets)
            loss = args.value_coef * value_loss

            # Auxiliary losses average over the positions whose final board is known.
            if args.aux > 0:
                own_p, margin_p = self.learner.last_aux
                ok = self.mb_aux_valid[idx].float()
                n_ok = ok.sum().clamp_min(1.0)
                aux = (((own_p.float() - own_t) ** 2).mean(dim=1) * ok).sum() / n_ok
                aux = aux + (((margin_p.float() - self.mb_margin_t[idx]) ** 2) * ok).sum() / n_ok
                loss = loss + args.aux * aux

            log_probs = masked_log_probs(logits.float(), mask)
            entropy = policy_entropy(log_probs, mask).mean()
            policy_loss = torch.zeros((), device=self.device)
            if not value_only:
                # PPO: ratio = p(move now) / p(move when played). Several small steps on
                # one rollout would otherwise let the policy drift; taking the min with
                # the clipped ratio removes any incentive to move past 1 +/- clip.
                # Only the learner's own moves count, not the past copy's.
                own = self.mb_own[idx].float()
                new_logp = log_probs.gather(1, acts).squeeze(1)
                ratio = torch.exp(new_logp - self.mb_old_logp[idx])
                adv = self.mb_adv[idx]
                clipped = torch.clamp(ratio, 1 - args.clip, 1 + args.clip)
                ppo = -torch.min(ratio * adv, clipped * adv)
                policy_loss = (ppo * own).sum() / own.sum().clamp_min(1.0)
                loss = loss + policy_loss - args.entropy * entropy

                # Muesli-style CMPO teacher: the actor's one-ply value of every legal
                # move gives a target prior * exp(clip(beta * (q - baseline))); the
                # policy is pulled towards it by KL on a share of the positions.
                if args.teacher > 0:
                    n_t = max(1, int(args.teacher_frac * obs.shape[0]))
                    q = one_ply_q(self.actor, obs[:n_t], mask[:n_t], self.autocast())
                    legal = torch.isfinite(q)
                    prior = log_probs[:n_t].detach().exp()
                    q0 = torch.where(legal, q, torch.zeros_like(q))
                    base = (prior * q0).sum(dim=1, keepdim=True)
                    boost = torch.clamp(args.teacher_beta * (q0 - base),
                                        -args.teacher_clip, args.teacher_clip)
                    target = (log_probs[:n_t].detach() + boost).masked_fill(~legal, float("-inf"))
                    target = F.log_softmax(target, dim=1)
                    t_p = target.exp()
                    diff = (target.masked_fill(~legal, 0.0)
                            - log_probs[:n_t].masked_fill(~legal, 0.0))
                    kl = (t_p * diff).sum(dim=1).mean()
                    loss = loss + args.teacher * kl

            self.learner.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()

        return policy_loss.detach(), value_loss.detach(), entropy.detach()

    def wait(self):
        """Block until everything queued on this worker's GPU has finished."""
        if self.cuda:
            torch.cuda.synchronize(self.device)


def save_checkpoint(path, net, optimizer, state, args):
    """Everything needed to continue the run later; the eval scripts read the same format."""
    torch.save({"model": net.state_dict(),
                "optimizer": optimizer.state_dict(),
                "state": state,
                "channels": net.channels,
                "blocks": net.blocks,
                "board_size": net.board_size,
                "net_config": net.config,
                "args": vars(args)}, path)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    use_cuda = args.device.startswith("cuda")
    if use_cuda:
        gpus = args.gpus
    else:
        gpus = 1
    if use_cuda and gpus > torch.cuda.device_count():
        raise SystemExit(f"--gpus {gpus} but only {torch.cuda.device_count()} GPU(s) are visible")
    if use_cuda:
        devices = [torch.device("cuda", i) for i in range(gpus)]
    else:
        devices = [torch.device("cpu")]
    os.makedirs(args.out, exist_ok=True)

    # The network being trained lives on the first device; other GPUs get replicas.
    net = make_net(args, devices[0])
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and use_cuda)
    state = {"update": 0, "games": 0, "steps": 0, "seconds": 0.0}
    if args.resume:
        ckpt = torch.load(args.resume, map_location=devices[0])
        net.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        state = ckpt["state"]
        print(f"resumed from {args.resume} at update {state['update']}")

    workers = []
    for i, dev in enumerate(devices):
        if i == 0:
            replica = net
        else:
            replica = make_net(args, dev)
        if i > 0:
            replica.load_state_dict(net.state_dict())
        workers.append(Worker(dev, replica, args))
    # One optimizer and scaler per GPU; the extra ones are only used by --sync update.
    optimizers = [optimizer] + [torch.optim.Adam(w.learner.parameters(), lr=args.lr)
                                for w in workers[1:]]
    scalers = [scaler] + [torch.amp.GradScaler("cuda", enabled=args.amp and use_cuda)
                          for _ in workers[1:]]

    N, T = args.games, args.rollout
    moves_per_update = gpus * N * T
    many_steps = args.minibatches > 1 or args.epochs > 1
    if many_steps and (N * T) % args.minibatches:
        raise SystemExit(f"--minibatches must divide games x rollout = {N * T}")
    flags = (("amp", args.amp), ("graph", args.graph), ("overlap", args.overlap))
    switches = [name for name, on in flags if on and use_cuda]
    print(f"{gpus} x {args.device} | {N} games x {T} steps per GPU per update | "
          f"network {count_parameters(net):,} weights | "
          f"speed-ups: {', '.join(switches) if switches else 'none'}")

    log_path = os.path.join(args.out, "log.csv")
    new_log = not (args.resume and os.path.exists(log_path))
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["update", "seconds", "games", "steps", "games_per_s", "steps_per_s",
                      "policy_loss", "value_loss", "entropy", "score_vs_random"])

    # One rollout up front, so the first SWAP has something to hand over.
    for w in workers:
        w.start_play()
    for w in workers:
        w.wait()

    prof = Profiler(args.out, devices[0], enabled=args.profile, trace_steps=args.profile_trace)
    run_start = time.perf_counter()
    first_update = state["update"]
    rates = []
    while state["update"] < args.updates:
        t0 = time.perf_counter()
        prof.start_step()
        net.train()

        # SWAP, then queue PLAY; the GPU works on it while Python goes on to LEARN.
        with prof.phase("swap"):
            for w in workers:
                w.swap()
        for w in workers:
            w.start_play(prof)

        # --lr-decay: linearly down to 10% of the start value by the end of the run.
        if args.lr_decay:
            if args.time_limit:
                done_frac = (time.perf_counter() - run_start) / 60 / args.time_limit
            else:
                done_frac = state["update"] / args.updates
            for opt in optimizers:
                for group in opt.param_groups:
                    group["lr"] = args.lr * max(0.1, 1.0 - done_frac)

        # LEARN, many small steps: --epochs policy+value passes, then --value-epochs
        # value-only passes (PPG), each pass in a fresh random order on every GPU.
        if many_steps:
            with prof.phase("targets"):
                for w in workers:
                    w.prepare_minibatches()
            size = (N * T) // args.minibatches
            passes = [False] * args.epochs + [True] * args.value_epochs
            with prof.phase("learn"):
                for value_only in passes:
                    orders = [w.new_order() for w in workers]
                    for k in range(args.minibatches):
                        parts = [w.minibatch_grad(o[k * size:(k + 1) * size], sc, value_only)
                                 for w, o, sc in zip(workers, orders, scalers)]

                        # --sync step: average the gradients through the CPU, step GPU 0
                        # only, then broadcast its weights. Otherwise every GPU steps alone.
                        with prof.phase("learn.sync", when=args.sync == "step" and gpus > 1):
                            if args.sync == "step" and gpus > 1:
                                total = parameters_to_vector([p.grad for p in net.parameters()]).cpu()
                                for w in workers[1:]:
                                    total += parameters_to_vector(
                                        [p.grad for p in w.learner.parameters()]).cpu()
                                vector_to_parameters((total / gpus).to(devices[0]),
                                                     [p.grad for p in net.parameters()])
                                stepping = [(net, optimizers[0], scalers[0])]
                            else:
                                stepping = [(w.learner, o, sc)
                                            for w, o, sc in zip(workers, optimizers, scalers)]

                        for model, opt, sc in stepping:
                            sc.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                            sc.step(opt)
                            sc.update()
                        with prof.phase("learn.sync", when=args.sync == "step" and gpus > 1):
                            if args.sync == "step" and gpus > 1:
                                weights = parameters_to_vector(net.parameters()).detach().cpu()
                                for w in workers[1:]:
                                    copy_vector_into(weights.to(w.device), w.learner)
                        state["optimizer_steps"] = state.get("optimizer_steps", 0) + 1

            # --sync update (local SGD): each GPU took its own steps; average the
            # weights once per update, through the CPU.
            with prof.phase("sync", when=args.sync == "update" and gpus > 1):
                if args.sync == "update" and gpus > 1:
                    total = parameters_to_vector(net.parameters()).detach().cpu()
                    for w in workers[1:]:
                        total += parameters_to_vector(w.learner.parameters()).detach().cpu()
                    average = total / gpus
                    for w in workers:
                        copy_vector_into(average.to(w.device), w.learner)
            stats = [(p[0], p[1], p[2], w.data.dones.sum()) for p, w in zip(parts, workers)]
            if args.past_frac > 0 and state["update"] % args.snapshot_every == 0:
                with prof.phase("snapshot"):
                    for w in workers:
                        w.add_snapshot()
        else:
            # LEARN, one big step per update (the original way).
            with prof.phase("learn"):
                for w in workers:
                    w.learner.zero_grad(set_to_none=True)
                stats = [w.learn(scaler) for w in workers]
                state["optimizer_steps"] = state.get("optimizer_steps", 0) + 1

        # Rest of the one-step path: average gradients onto GPU 0, step, broadcast the
        # weights. Nothing here runs on the many-steps path.
        with prof.phase("learn", when=not many_steps):
            if gpus > 1 and not many_steps:
                total = parameters_to_vector([p.grad for p in net.parameters()])
                for w in workers[1:]:
                    flat = parameters_to_vector([p.grad for p in w.learner.parameters()])
                    total = total + flat.cpu().to(devices[0])
                vector_to_parameters(total / gpus, [p.grad for p in net.parameters()])
            if not many_steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            if gpus > 1 and not many_steps:
                weights = parameters_to_vector(net.parameters()).detach().cpu()
                for w in workers[1:]:
                    vector_to_parameters(weights.to(w.device), w.learner.parameters())

        with prof.phase("wait", gpu=False):
            for w in workers:
                w.wait()

        # Bookkeeping: losses averaged over the GPUs, counters that survive a restart.
        policy_loss = sum(float(s[0]) for s in stats) / gpus
        value_loss = sum(float(s[1]) for s in stats) / gpus
        entropy = sum(float(s[2]) for s in stats) / gpus
        finished = sum(int(s[3]) for s in stats)
        dt = time.perf_counter() - t0
        rates.append(moves_per_update / dt)
        state["update"] += 1
        state["games"] += finished
        state["steps"] += moves_per_update
        state["seconds"] += dt
        u = state["update"]

        # Strength check against a random player plus a checkpoint; always on the last update.
        score = ""
        is_last = u == args.updates
        if args.eval_every and (u % args.eval_every == 0 or is_last):
            with prof.phase("eval"):
                r = play_match(NetAgent(net, greedy=True), RandomAgent(), args.eval_games, devices[0],
                               board_size=args.board_size)
                score = r["score"]
                print(f"  update {u}: vs random  {r['wins']} wins, {r['draws']} draws, "
                      f"{r['losses']} losses  (score {score:.3f})")
                save_checkpoint(os.path.join(args.out, f"checkpoint_{u:06d}.pt"),
                                net, optimizer, state, args)

        log.writerow([u, f"{state['seconds']:.2f}", state["games"], state["steps"],
                      f"{finished / dt:.1f}", f"{moves_per_update / dt:.1f}",
                      f"{policy_loss:.5f}", f"{value_loss:.5f}", f"{entropy:.4f}", score])
        log_file.flush()
        prof.end_step()
        if u % 10 == 0 or is_last:
            print(f"update {u:5d} | {moves_per_update / dt:9.0f} moves/s | "
                  f"{finished / dt:7.0f} games/s | "
                  f"policy {policy_loss:+.4f} | value {value_loss:.4f} | entropy {entropy:.3f} | "
                  f"optimizer steps {state['optimizer_steps']}")

        used_min = (time.perf_counter() - run_start) / 60
        if args.time_limit and used_min > args.time_limit and not is_last:
            print(f"time limit reached after {u - first_update} updates in this job; stopping cleanly")
            break

    save_checkpoint(os.path.join(args.out, "latest.pt"), net, optimizer, state, args)
    log_file.close()
    prof.close()
    # The first updates include one-time set-up, so leave them out of the average.
    if len(rates) > 10:
        steady = rates[5:]
    else:
        steady = rates
    print(f"done: {state['update']} updates, {state['games']} games, {state['steps']} moves, "
          f"{state['seconds']:.1f} s of training")
    if steady:
        print(f"average speed: {sum(steady) / len(steady):.0f} moves/s")
    steps_done = state.get("optimizer_steps", 0)
    print(f"optimizer steps: {steps_done} in {state['seconds']:.0f} s of training = "
          f"{steps_done / max(state['seconds'], 1e-9):.1f} steps/s")


if __name__ == "__main__":
    main()
