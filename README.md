# WarpZero

ECE 759 final project (Fall 2026): Rethinking AlphaZero for massively parallel GPU-based self-play in Othello.

WarpZero trains an Othello agent with **no tree search during self-play**. Thousands of games run side by side on the GPU, one network forward pass picks a move for every game at once, and an actor-critic learns from multi-step TD targets. It is compared against an **AlphaZero baseline** that searches before every self-play move. Both use the same game engine and the same network.

Every number in this file was measured on the Euler cluster's NVIDIA RTX 4000 Ada GPUs.

## Final scoreboard

WarpZero against AlphaZero, **equal hardware**: one GPU each, about 30 minutes of training each, the same network, AlphaZero searching 32 simulations per self-play move. WarpZero's score (wins + half the draws); 1,000 games network-only, 200 with search.

| Board (game length) | WarpZero recipe | Networks only | WarpZero network vs AlphaZero + search | Both searching |
|---|---|---|---|---|
| 8×8 (≈60 moves) | 3-move lookahead + stability | **83.0%** (821–18–161) | **59.0%** (115–6–79) | **82.5%** (161–8–31) |
| 10×10 (≈96 moves) | 8-move lookahead + stability | **94.2%** (940–4–56) | **81.2%** (161–3–36) | **88.7%** (176–3–21) |
| 12×12 (≈140 moves) | 8-move lookahead + stability, 64 small steps | **92.6%** (924–5–71) | **87.0%** (174–0–26) | **89.7%** (179–1–20) |

All recipes share `--minibatches 16 --epochs 2 --lr 3e-4 --lr-decay --past-frac 0.2` (many small PPO-style steps per rollout, learning-rate decay, 20% of games against frozen past copies). The 10×10 and 12×12 runs add `--n-step 8 --lam 0.9`; the 12×12 run uses `--minibatches 64` (see Update volume below). The best lookahead depends on game length: the 8-move lookahead only ties AlphaZero-with-search on 8×8 (49.7%), and the 3-move lookahead loses it on 12×12.

Against the **Edax** engine on 8×8 (network only, 100 games per level): the 8×8 recipe beats level 0 (83–2–15) and level 1 (54–1–45), and scores 14–3–83 at level 2, a ladder score of 2.15.

**Scaled (4 GPUs, local SGD):** 3.2× the self-play moves per second of one GPU (56,456 against 17,614 on 12×12), but no extra strength within 30 minutes (86.6% / 72.0% / 87.3% on 12×12). At this training length the number of optimizer updates limits strength, not the amount of data.

Jobs: training 125471 (8×8), 125451 (10×10), 125782 (12×12); comparisons 125529, 125463, 125798; Edax ladder 125532; scaled 125447 / 125461. AlphaZero runs 125335, 125379, 125381. Every training setting was run once, with no repeat seeds.

## The proposal's three questions (WarpZero v2 against AlphaZero, 1 GPU, ~30 minutes each)

**1. Is it faster?** Self-play moves and games per second over the whole training run, learning included:

| Board | WarpZero v2 moves/s | AlphaZero moves/s | WarpZero v2 games/s | AlphaZero games/s |
|---|---|---|---|---|
| 8×8 | 45,245 | 4,025 (11.2× fewer) | 743 | 66.3 |
| 10×10 | 18,821 | 2,800 (6.7× fewer) | 194 | 28.8 |
| 12×12 | 21,441 | 1,722 (12.5× fewer) | 151 | 12.2 |

**2. Does it learn faster?** In one Elo pool per board (all checkpoints of both runs plus a random player at 0, 200 games per pairing), WarpZero v2 is ahead from the first checkpoint and leads by about 300 / 350 / 380 Elo on 8×8 / 10×10 / 12×12 after ~28 minutes (+1,014 vs +717, +1,017 vs +662, +931 vs +548).

**3. Is it more efficient, or just using the GPU better?** At the compute AlphaZero used in its whole run, WarpZero v2 is still stronger:

| Board | AlphaZero total compute | AlphaZero Elo | WarpZero v2 Elo at that compute | WarpZero v2 total compute |
|---|---|---|---|---|
| 8×8 | 9.8 PFLOPs | +717 | ≈ +879 | 25.0 PFLOPs |
| 10×10 | 10.7 PFLOPs | +662 | ≈ +917 | 16.2 PFLOPs |
| 12×12 | 9.8 PFLOPs | +548 | ≈ +728 | 25.6 PFLOPs |

On 12×12 AlphaZero is more efficient early, up to about 4 PFLOPs. Compute counting (`eval/flops.py`): AlphaZero records one forward pass per search simulation plus its learning steps; WarpZero v2 spends 8.325 forward-pass equivalents per self-play move (choosing the move 1, past-copy opponent 0.2, value targets 1.125, two learning passes 6). `rate_checkpoints.py` assumes 4 for WarpZero runs that do not record their compute, so its FLOP column undercounts these runs by 2.08×; the numbers here are corrected. AlphaZero's CPU tree work is not counted. Elo pools: jobs 125529, 125463, 125798.

## Where the gains come from (controlled experiments, 12×12, 1 GPU, 30 minutes each)

Each row changes one thing in WarpZero v2 and is compared with AlphaZero (WarpZero's score: networks only / WarpZero network vs AlphaZero + search / both searching):

| Change | Networks | vs AZ + search | Both search |
|---|---|---|---|
| WarpZero v2: 8-step TD(λ = 0.9), each position used twice | 92.6% | 87.0% | 89.7% |
| (a) each position used **once**, same number of optimizer steps (`--minibatches 128 --epochs 1`) | 93.8% | 76.5% | 90.2% |
| (b) TD target replaced by a 32-step target **without bootstrapping** (`--rollout 32 --n-step 32 --lam 1.0`) | 59.9% | **37.2%** | 52.2% |
| (c) WarpZero v2 against AlphaZero **with the same training tricks** (`--lr-decay --train-steps 4`) | 91.5% | 85.8% | 91.5% |

Jobs 128288–128290 (training), 128308–128310 (comparison).

- **TD bootstrapping is the main ingredient.** With everything else equal, replacing the 8-step TD target with a target that only uses the actual results (no bootstrapping from the network's own values) drops the score against AlphaZero with search from 87.0% to 37.2%. Caveat: that run's 32-move rollouts also made 20% fewer optimizer steps (118,784 against 147,968), so part of the drop may come from that.
- **Using each position twice is a minor help.** Without it WarpZero still beats AlphaZero in every matchup; reuse adds strength only against AlphaZero with search (87.0% against 76.5%).
- **AlphaZero does not gain from the same tricks.** With learning-rate decay and 4 optimizer steps per self-play step (15,476 updates instead of 5,631, but 2.05M self-play moves instead of 2.95M), it did no better against WarpZero v2 (85.8% against 87.0% vs AZ + search).
- **Still a training choice:** taking many small update steps instead of one big step per rollout. That is standard for PPO-style actor-critic training rather than something specific to WarpZero, but it is required: with one big step per rollout the original WarpZero lost on the larger boards.

## Folders

| Folder | What is in it |
|---|---|
| `interface/` | Shared by both agents: the Othello engine (8×8 bitboards in `othello.cuh`, `rules.cuh`; any even board size in `othello_n.cuh`), the batched step-by-step environment (`env.cuh`, CPU and CUDA), the bridge that lets the CUDA kernels write straight into PyTorch tensors (`env_lib.cu`, `env.py`), the shared network (`net.py`), tests, and the throughput benchmark. |
| `tdzero/` | WarpZero: actor-critic self-play with n-step / TD(λ) targets (`targets.py`, `train.py`), speed-up switches, and Slurm jobs for training, speed-up measurements and setting sweeps. |
| `alphazero/` | The AlphaZero baseline. `mcts.cuh` is Jeffrey Wang's single-game search (finished here); `mcts_n.cuh` is the same search for any board size; `az_lib.cpp` + `az.py` search many games at once (trees on the CPU with OpenMP, network evaluations batched on the GPU); `train.py` trains it. |
| `eval/` | Matches between agents (`match.py`), Elo fitting (`elo.py`), compute counting (`flops.py`), checkpoint rating in one shared pool (`rate_checkpoints.py`), head-to-head matches, games against the Edax engine and the Edax ladder, and plots. |
| `results/` | Job outputs copied back from Euler (not in git). |

## Running on Euler

The Mac is the source of truth; Euler holds a copy at `~/759_project`.

```bash
./sync_to_euler.sh          # send the code to Euler
./sync_to_euler.sh pull     # bring job results back into results/
```

One-time setup on Euler: a Python environment with PyTorch in `~/envs/warpzero` (`conda create -p ~/envs/warpzero python=3.11 && ~/envs/warpzero/bin/pip install torch numpy`). Edax is downloaded and built by the first Edax job. Every job script loads `nvidia/cuda/13.0.0` and compiles what it needs. Submit every job from the project root:

| What | Command |
|---|---|
| All interface tests (rules, environment, bridge, network, bigger boards) | `sbatch interface/run_tests.sh` |
| Game-engine benchmark: CUDA graphs, OpenMP, multi-GPU | `sbatch interface/run_bench.sh` |
| Train WarpZero (30 min, all single-GPU speed-ups on) | `sbatch tdzero/run_train.sh --updates 100000 --time-limit 30` |
| Train AlphaZero (30 min, 512 games, 32 simulations) | `sbatch alphazero/run_train.sh` |
| Either one on a bigger board | add `--board-size 10` (or 6, 12) |
| Measure every training speed-up switch | `sbatch tdzero/run_speedups.sh` |
| Several WarpZero settings, one after another | `sbatch tdzero/run_sweep.sh "lam08=--lam 0.8" "mb16=--minibatches 16"` |
| Rate checkpoints of several runs in one Elo pool | `python eval/rate_checkpoints.py RUN_A RUN_B ...` (inside a GPU job) |
| WarpZero vs AlphaZero: shared pool + head-to-head | `sbatch eval/run_compare.sh results/tdzero_JOB results/alphazero_JOB` |
| Edax ladder over a run's checkpoints (CPU only) | `sbatch eval/run_ladder.sh results/RUN --max-checkpoints 6 --games 100` |
| Matches against Edax at fixed levels | `sbatch eval/run_edax.sh results/RUN/latest.pt` |
| Plots (on the Mac, from pulled results) | `python eval/plots.py RUN_A RUN_B --label WarpZero --label AlphaZero --out results/plots` |

## Results (8×8, both agents trained ~28 minutes on one GPU)

### Who is stronger

| | WarpZero | AlphaZero |
|---|---|---|
| Self-play speed | 59,700 moves/s | 4,025 moves/s |
| Elo after 1 / 10 / ~28 min (one shared pool, random = 0) | +104 / +516 / **+779** | +332 / +653 / +735 |
| Elo at ~10 PFLOPs of training compute | about +690 | about +735 |
| Edax ladder at the end, network only (100 games/level) | 1.29 | 1.16 |
| Edax ladder with 32-simulation search at play time | 1.43 | 1.41 |

Head to head, final networks (job 125367):

| WarpZero plays with | AlphaZero plays with | Games | WarpZero W–D–L |
|---|---|---|---|
| network only | network only | 1,000 | **609–19–372** (61.9%) |
| 32-simulation search | 32-simulation search | 200 | 89–6–105 (46.0%) |
| network only | 32-simulation search | 200 | 58–4–138 (30.0%) |

**Reading:** AlphaZero learns faster at first, because a search-improved move distribution is a much richer training signal than one sampled move and a single advantage number. WarpZero draws level at about 16 minutes and finishes ahead, because it trains on 15 times more self-play per second. Per unit of compute AlphaZero is still slightly ahead. Neither agent beats Edax at level 1 yet (one move of lookahead); both beat level 0.

The Edax ladder: play 100 games at Edax level 0, 1, 2, ... and climb while scoring at least 50%. Ladder score = levels beaten + score at the first level not beaten.

**Score against a random player is misleading.** Both networks pass 95% within minutes and then sit near 98%. By that measure AlphaZero looked far better throughout; the shared Elo pool and head-to-head matches show it is not.

### WarpZero variants (8×8, 30 minutes each, one shared pool of their own)

| Variant (`tdzero/train.py` options) | Elo at the end | Edax ladder at the end |
|---|---|---|
| `--minibatches 16 --epochs 2 --lr 3e-4` (16 small steps, 2 passes) | **+1,025** | **2.17** (beats level 1: 49–6–45) |
| `--minibatches 16` (16 small steps) | +954 | 2.11 (beats level 1: 53–2–45) |
| `--n-step 8 --lam 0.9` (look 8 moves ahead) | +916 | 1.35 |
| `--target mean` (plain average of the 1-, 2- and 3-step targets; rated in the second pool, job 125411) | +884 | 1.30 |
| defaults (3 steps, one big step per rollout) | +823 | 1.34 |
| `--lam 0.8` | +589 (peaked +831) | 1.21 |
| `--lam 0.5` | +573 (peaked +728) | 1.15 |
| `--lam 0` (1 step only) | +480 (peaked +644) | 1.13 |

Jobs 125386 (pool), 125387–125388 (ladder). Many smaller optimizer steps per rollout (with the PPO correction) is the biggest gain; looking further ahead helps; mixing in shorter lookaheads (λ < 1) hurts and makes training unstable.

The best variant against the same AlphaZero network (job 125397): networks only **799–26–175** (81.2%); WarpZero network against AlphaZero *with* 32-simulation search **115–4–81** (58.5%); both searching **159–5–36** (80.7%).

### Longer games (bigger boards, original WarpZero settings, 30 minutes each)

| Board | Typical game | Self-play moves/s (WarpZero / AlphaZero) | Elo at the end (WarpZero / AlphaZero) | WarpZero vs AlphaZero, networks |
|---|---|---|---|---|
| 8×8 | 60 moves | 59,700 / 4,025 | +779 / +735 | 609–19–372 |
| 10×10 | 96 moves | 42,750 / 2,800 | +330 / +799 | 44–8–948 |
| 12×12 | 140 moves | 26,465 / 1,722 | +175 / +747 | 55–7–938 |

Jobs 125378–125381 (training), 125395–125396 (comparison). With the original settings, WarpZero's 3-step targets have to carry the game result back across a much longer game, and it falls far behind. AlphaZero, which trains every position on the final result, is barely affected.

The improved WarpZero (`--minibatches 16 --epochs 2 --lr 3e-4`) on the same boards, against the same AlphaZero runs (jobs 125398–125399 training, 125409–125410 comparison):

| Board | Elo at the end (WarpZero / AlphaZero) | Networks only | WarpZero network vs AlphaZero + search | Both searching |
|---|---|---|---|---|
| 10×10 | +984 / +756 | **827–14–159** (83.4%) | **127–5–68** (64.7%) | **159–7–34** (81.2%) |
| 12×12 | +886 / +745 | **560–22–418** (57.1%) | 36–2–162 (18.5%) | **108–9–83** (56.2%) |

With many small updates WarpZero beats AlphaZero on every board size network to network and when both search. The one result it still loses is 12×12 against AlphaZero with search at play time; its 12×12 Elo curve was still rising steeply when the 30 minutes ran out (it played 13,900 moves/s there, against 19,100 on 10×10).

### Everything from the literature report, on 12×12 (1 GPU, 30 minutes each, vs the same AlphaZero)

Every row adds one thing to the improved recipe (`--minibatches 16 --epochs 2 --lr 3e-4`). Scores are WarpZero's: networks only / WarpZero network vs AlphaZero with 32-simulation search / both searching. Report: `reports/TD learning improvements for WarpZero.md` (not in git).

| Added | Option | Updates in 30 min | Networks | vs AZ + search | Both search |
|---|---|---|---|---|---|
| nothing (3-move lookahead) | | 760 | 57.1% | 18.5% | 56.2% |
| **8-move lookahead, λ = 0.9** | `--n-step 8 --lam 0.9` | 960 | **91.9%** | **74.0%** | **90.5%** |
| 16-move lookahead | `--rollout 16 --n-step 16 --lam 0.9` | 386 | 69.8% | 43.8% | 70.3% |
| **stability: lr decay + 20% games vs past copies** | `--lr-decay --past-frac 0.2` | 749 | **89.8%** | **78.5%** | **94.8%** |
| one-move all-children teacher | `--teacher 1.0` | 503 | 80.5% | 57.8% | 70.3% |
| 8-fold symmetry | `--augment` | 960 | 70.9% | 37.2% | 54.7% |
| KataGo pooling + ownership/margin heads | `--global-pool --aux 0.5` | 771 | 32.4% | 12.0% | 36.0% |
| HL-Gauss value + 2 value-only passes | `--value-bins 51 --value-epochs 2` | 564 | 15.1% | 4.3% | 6.8% |
| all of the above together | | 281 | 8.8% | 3.0% | 6.5% |

Jobs 125413–125426 (training), 125419–125420 and 125438–125443 (comparison). Longer lookahead and the stability package help most; the teacher helps despite costing a third of the updates; the KataGo heads and the classification value head hurt badly in 30-minute runs, and switching everything on mostly measures how much they slow training.

The 8-move recipe on the other boards (jobs 125431–125432, 125444–125445): **10×10 93.0% / 78.5% / 95.3%**; **8×8 83.0% / 49.0% / 81.5%** (it ties AlphaZero-with-search on 8×8, where the 3-move recipe won 58.5%).

**One-move lookahead at play time** (job 125448, 12×12, 8-move recipe): choosing moves by the value of every child position scored 83.4% against AlphaZero's network and 63.2% against AlphaZero with search, worse than playing the policy network directly (91.9% / 74.0%). WarpZero's policy is stronger than its value head.

### One recipe for every board: 8-move lookahead + stability package (1 GPU, 30 minutes)

`--minibatches 16 --epochs 2 --lr 3e-4 --n-step 8 --lam 0.9 --lr-decay --past-frac 0.2`, against the same AlphaZero runs (jobs 125450–125453 training, 125462–125465 comparison, 125466 Edax ladder):

| Board | Networks | vs AZ + search | Both search |
|---|---|---|---|
| 8×8 | 83.5% (827–16–157) | 49.7% (98–3–99), a tie | 77.5% |
| 10×10 | **94.2%** (940–4–56) | **81.2%** (161–3–36) | **88.7%** |
| 12×12 | **90.6%** (904–5–91) | **78.2%** (156–1–43) | **89.0%** |
| 12×12 with `--teacher 1.0` added | 83.3% | 59.5% | 76.0% |

On 8×8 this recipe beats Edax at level 1 by the end of training (62–6–32, ladder score 2.12). The one cell not won is 8×8 against AlphaZero with search, where the older 3-move recipe scored 58.5%; three more 8×8 variants are training (jobs 125471–125473).

**Scaled (4 GPUs, local SGD, 8-move recipe without the stability package; job 125447, comparison 125461):** 56,456 moves/s, 99.5M moves and 759 updates in 30 minutes. Against AlphaZero: 86.6% / 72.0% / 87.3%, no better than the same recipe on one GPU (91.9% / 74.0% / 90.5% with 960 updates). In 30-minute runs the number of optimizer updates, not the amount of self-play data, limits strength, so more GPUs did not buy more strength.

### Update volume (12×12)

In 30-minute runs strength follows the number of optimizer updates, so the update rate matters more than the self-play rate. Splitting each 32,768-position rollout into more, smaller steps raises it sharply at the same self-play speed (job 125764, 6 minutes per setting, one GPU):

| Small steps per rollout | Self-play moves/s | Optimizer steps/s |
|---|---|---|
| 16 | 13,769 | 13.4 |
| 32 | 15,843 | 30.9 |
| 64 | 16,859 | 65.8 |
| 64, network compiled (`--compile`) | 18,234 | 70.9 |

Compiling adds only about 8%, and with 16 steps its start-up cost made a 6-minute run slower (9.0 steps/s). Splitting the same 4,096 games over more GPUs (local SGD, job 125765) gives 17.0 / 34.4 / 38.3 steps/s on 1 / 2 / 4 GPUs.

Strength after 30 minutes on one GPU, against AlphaZero (jobs 125782–125783 training, 125798–125799 comparison):

| Small steps per rollout | Networks | vs AZ + search | Both search |
|---|---|---|---|
| 16 | 90.6% | 78.2% | 89.0% |
| 32 | 89.4% | 69.0% | 85.5% |
| **64** | **92.6%** (924–5–71) | **87.0%** (174–0–26) | **89.7%** (179–1–20) |

### Asynchronous training (12×12)

`tdzero/train_async.py`: actor processes play self-play without stopping and queue every rollout (with each move's probability and each position's value); the learner keeps the 4 most recent rollouts and takes optimizer steps continuously on random minibatches, publishing its weights through shared CPU memory every 16 steps. Value targets come from the actors' recorded values, and the PPO ratio corrects for the weight lag (6–7 versions on average at 512 positions per step).

Speed, 8 minutes per setting (jobs 125807–125808):

| GPUs | Self-play moves/s | Learner steps/s, 2,048 per step | Learner steps/s, 512 per step |
|---|---|---|---|
| 1 (shared by actor and learner) | 55,651–56,926 | 10.4 | 56.9 |
| 2 (learner + 1 actor) | 108,562–109,356 | 22.7 | 111.7 |
| 4 (learner + 3 actors) | 278,496–298,907 | 21.1 | 86.4 |

Two earlier versions failed on Euler: the first never started learning because it drained the queue before every step while the actors kept refilling it, and the second recomputed every rollout's targets with the learner's network, which held the learner to 3–6 steps/s.

Strength after 30 minutes against AlphaZero (jobs 125810–125811 training, 125825–125826 comparison), next to the synchronous runs:

| 12×12, 30 min | Steps/s | Moves/s | Networks | vs AZ + search | Both search |
|---|---|---|---|---|---|
| synchronous, 64 small steps, 1 GPU | 65.8 (6-min test) | 16,859 (6-min test) | 92.6% | **87.0%** | 89.7% |
| asynchronous, 1 GPU (equal hardware) | 45.0 | 43,643 | 89.7% | 72.5% | **92.0%** |
| asynchronous, 4 GPUs (scaled) | 96.7 | 281,396 | **94.2%** | 80.2% | 91.0% |
| synchronous, 4 GPUs, games split (scaled; jobs 125789, 125806) | 38.7 | 39,707 | 93.1% | 81.0% | 91.0% |

Asynchronous training produces far more self-play (507 million moves in 30 minutes on 4 GPUs) and the strongest network-to-network result, but it does not beat the synchronous 64-step recipe against AlphaZero with search. Our reading, not yet tested: its data is several weight versions old, its targets come from the actors' older values, and with 512-position steps it uses each position about once at most, while the synchronous recipe uses every position twice. Raw update count is not the whole story; how fresh and how well-used the data is matters too.

#### With a staleness limit (`--max-lag 4 --max-reuse 2`)

Rollouts played with weights more than 4 versions behind the learner are dropped from the buffer (also on arrival), and a rollout is removed once every position was used twice. Same 30-minute 12×12 setting, 512 positions per step (jobs 128204–128206 training, 128245–128247 comparison):

| GPUs | Steps/s | Moves/s | Avg lag | Uses per position | Networks | vs AZ + search | Both search |
|---|---|---|---|---|---|---|---|
| 1 (equal hardware) | 42.0 | 45,815 | 3.2 | 0.48 | 86.0% | 69.5% | 88.5% |
| 2 (learner + 1 actor) | 97.6 | 88,442 | 3.3 | 0.58 | **94.2%** (939–5–56) | **86.5%** (173–0–27) | **94.0%** (188–0–12) |
| 4 (learner + 3 actors) | 96.1 | 258,823 | 3.6 | 0.19 | 92.8% | 84.5% | 88.7% |

The limit halves the data's age (3–4 versions instead of 6–7). With the learner on its own GPU, that lifts the score against AlphaZero with search from 80.2% (4 GPUs, no limit) to 86.5% (2 GPUs), level with the synchronous 64-step recipe (87.0%), and gives the best both-searching score of any run (94.0%). On one shared GPU it does not help (69.5%). No rollout was ever used twice: the learner takes in at most about 50,000 positions per second, so rollouts went stale before it came back to them, and with 3 actors 81% of the self-play was thrown away. More actors than the learner can use only add waste.

### Multi-GPU (12×12, 8 minutes per setting)

| | 1 GPU | 2 GPUs | 4 GPUs |
|---|---|---|---|
| gradients averaged at every small step (`--sync step`, job 125415) | 17,742 moves/s | 15,133 (0.85×) | 16,837 (0.95×) |
| local SGD, weights averaged once per update (`--sync update`, job 125427) | 17,614 moves/s | 32,574 (1.85×) | 46,411 (2.63×) |

Averaging through the CPU at every one of the 32 small steps per update makes the GPUs wait on each other; averaging once per update scales.

### Speed

Game engine, random players, step-by-step environment (job 125115):

| Setup | Game-steps per second |
|---|---|
| CPU, 1 core | 5.3 million |
| CPU, 8 OpenMP threads | 24.1 million (4.5×; 3.9× on 4 threads) |
| 1 GPU | 28–51 million (by batch size) |
| 2 GPUs, one OpenMP thread per GPU | 51.8 million (1.83×) |

Whole random games in one kernel reach 68–83 million games/s, about 390× one CPU core (jobs 125091–125093).

WarpZero training, each switch on its own (job 125176, 4,096 games per GPU):

| Switch | Moves/s | Speed-up |
|---|---|---|
| none | 37,950 | 1.00× |
| `--amp` (16-bit maths) | 71,285 | 1.88× |
| `--graph` (play phase as a CUDA graph) | 37,733 | 0.99× |
| `--overlap` (play on its own CUDA stream) | 39,282 | 1.04× |
| all three | 75,806 | 2.00× |
| `--gpus 2` | 74,683 | 1.97× |
| `--gpus 2` + all three | 94,232 | 2.48× |

### Negative results and problems found

- **CUDA graphs gave nothing** (0.99–1.02×), in the game engine and in training. A step takes about 75 µs even with 256 games, and in training the network keeps the GPU busy, so there is no launch overhead left to remove.
- **Stream overlap gave 1.04×**, for the same reason.
- **Two GPUs scale poorly once the other switches are on:** 1.24× over one GPU with everything on, against 1.97× with nothing else on.
- **Direct GPU-to-GPU copies on Euler returned wrong data** (every element different from the source) and were slow (5.5 s per update). All cross-GPU copies now go through the CPU, which is correct and takes 0.2 ms.
- **PyTorch's CUDA graph capture fails on a second GPU** on Euler, so the graph is recorded on the first GPU only.
- **Score against a random player** saturated and pointed the wrong way (see above).

## Still untested or not done

- 8×8 against AlphaZero with search needs the 3-move recipe (59.0%); the 8-move recipes tie it (49.0–49.7%). Adding the one-move teacher made 8×8 worse (44.0% and 35.2%).
- More GPUs raise throughput (2.63–3.2× on 4 GPUs) but not strength within 30 minutes.
- Every result comes from a single training run per setting; differences of a few dozen Elo between variants are within run-to-run noise.
- Chess was suggested and deliberately not attempted: a correct GPU chess engine is a large job, and learning would not be visible within 45-minute jobs on these GPUs.
- No run trained longer than about 30 minutes, and neither agent beats Edax level 1, so the long-run ranking of the two methods is still open.
- Multi-GPU training was only measured for speed and a 300-update learning check, not for a full run.
