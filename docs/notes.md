# WarpZero: the long notes

This is the full write-up with every table and every sweep we ran. The short version is the top-level [README](../README.md); the polished version is the [report](../report/main.pdf). Numbers here are the same as there.

---

**Rethinking AlphaZero for massively parallel GPU self-play in Othello**
ECE 759 (High Performance Computing), University of Wisconsin–Madison, Fall 2026
Pranav Mehrotra · Jeffrey Wang · Snikitha Siddavatam

WarpZero trains an Othello agent with **no tree search during self-play**. Thousands of games run side by side on the GPU, with one CUDA thread per game. A single batched forward pass of the network picks the next move in every game at once, and an actor-critic learns from multi-step temporal-difference (TD) targets. We compare it with an **AlphaZero baseline**, which runs a 32-simulation Monte Carlo tree search before every self-play move. Both agents use the same game engine, the same network and the same hardware.

**Result.** At equal hardware (one GPU, about 30 minutes of training each), WarpZero beats AlphaZero on 8×8, 10×10 and 12×12 boards in every matchup:
- network against network;
- WarpZero's network against AlphaZero searching at play time;
- both sides searching.

It plays 6.7–12.5× more self-play moves per second, leads in Elo throughout training, and learns more per FLOP: compared at the same amount of network compute, its Elo is higher at every point. Controlled experiments trace the gain to the TD target, not to training tricks.

A results page with interactive charts is in [`index.html`](../index.html). It can be served with GitHub Pages or opened locally.

![Elo over training time](figures/elo_vs_time.png)

All numbers were measured on NVIDIA RTX 4000 Ada GPUs of the Euler cluster at UW–Madison.

---

## Contents

1. [Results](#results)
2. [Where the gains come from](#where-the-gains-come-from)
3. [Method](#method)
4. [Findings along the way](#findings-along-the-way)
5. [Repository layout](#repository-layout)
6. [Building and running](#building-and-running)
7. [Limitations](#limitations)
8. [References](#references)

---

## Results

### Scoreboard at equal hardware

Each cell is WarpZero's score against AlphaZero (wins plus half the draws):
- **Networks only:** 1,000 games.
- **vs AlphaZero + search:** WarpZero's network plays AlphaZero with 32-simulation search; 200 games.
- **Both searching:** both sides use 32-simulation search; 200 games.

Every match starts from 6 random opening moves, and colours alternate.

| Board (typical game) | WarpZero setting | Networks only | vs AlphaZero + search | Both searching |
|---|---|---|---|---|
| 8×8 (≈ 60 moves) | 3-step TD | **83.0%** (821–18–161) | **59.0%** (115–6–79) | **82.5%** (161–8–31) |
| 10×10 (≈ 96 moves) | 8-step TD(λ = 0.9) | **94.2%** (940–4–56) | **81.2%** (161–3–36) | **88.7%** (176–3–21) |
| 12×12 (≈ 140 moves) | 8-step TD(λ = 0.9), 64 minibatches | **92.6%** (924–5–71) | **87.0%** (174–0–26) | **89.7%** (179–1–20) |

**Against the Edax engine (8×8, network only, 100 games per level):**

| Edax level | 0 | 1 | 2 |
|---|---|---|---|
| WarpZero (W–D–L) | 83–2–15 | 54–1–45 | 14–3–83 |

That gives an Edax ladder score of 2.15 (levels beaten, plus the score at the first level not beaten).

**Asynchronous WarpZero, 12×12, two GPUs** (one learner GPU and one actor GPU): 94.2% / 86.5% / 94.0%. This is the best both-searching score of any run.

### The proposal's three questions

**1. Is it faster?** Self-play throughput over each whole 30-minute run, learning included.

| Board | WarpZero moves/s | AlphaZero moves/s | Ratio | WarpZero games/s | AlphaZero games/s |
|---|---|---|---|---|---|
| 8×8 | 45,245 | 4,025 | **11.2×** | 743 | 66.3 |
| 10×10 | 18,821 | 2,800 | **6.7×** | 194 | 28.8 |
| 12×12 | 21,441 | 1,722 | **12.5×** | 151 | 12.2 |

The asynchronous version reaches 259,000–299,000 moves/s on four GPUs.

<img src="figures/throughput.png" alt="Self-play throughput" width="480">

**2. Does it learn faster?** We built one Elo pool per board size: every checkpoint of both runs, plus a random player fixed at Elo 0, with 200 games per pairing. WarpZero is ahead from the first checkpoint onwards (figure above). After about 28 minutes the gap is roughly 300 Elo on 8×8, 350 on 10×10 and 380 on 12×12:

| Board | WarpZero Elo | AlphaZero Elo |
|---|---|---|
| 8×8 | +1,014 | +717 |
| 10×10 | +1,017 | +662 |
| 12×12 | +931 | +548 |

**3. Is it more efficient, or does it just use the GPU better?** We compare Elo against the network arithmetic each run spent.

| Board | AlphaZero's total compute | AlphaZero Elo | WarpZero Elo at that compute | WarpZero's total compute |
|---|---|---|---|---|
| 8×8 | 9.8 PFLOPs | +717 | **≈ +879** | 25.0 PFLOPs |
| 10×10 | 10.7 PFLOPs | +662 | **≈ +917** | 16.2 PFLOPs |
| 12×12 | 9.8 PFLOPs | +548 | **≈ +728** | 25.6 PFLOPs |

On 12×12 AlphaZero is more efficient up to about 4 PFLOPs, and WarpZero passes it after that.

How compute is counted ([`eval/flops.py`](../eval/flops.py)):
- Convolutions and fully connected layers count 2 FLOPs per multiply-add, and a backward pass counts as two forward passes.
- AlphaZero records one forward pass per search simulation, plus its learning steps.
- WarpZero spends 8.325 forward-pass equivalents per self-play move:

  | Part | Forward passes |
  |---|---|
  | choosing the move | 1 |
  | past-copy opponent | 0.2 |
  | value targets | 1.125 |
  | two learning passes | 6 |

- AlphaZero's CPU tree work is not counted, which favours AlphaZero.

![Elo against training compute](figures/elo_vs_flops.png)

---

## Where the gains come from

These controlled experiments run on 12×12, with one GPU and 30 minutes each. Each row changes one thing.

| Change | Networks only | vs AlphaZero + search | Both searching |
|---|---|---|---|
| WarpZero: 8-step TD(λ = 0.9) target, each position used in two passes | 92.6% | 87.0% | 89.7% |
| Each position used **once**, same number of optimizer steps | 93.8% | 76.5% | 90.2% |
| Value target looks **32 steps** ahead with λ = 1 (bootstraps only at the end of each 32-move rollout) | 59.9% | **37.2%** | 52.2% |
| AlphaZero given the **same training tricks** (learning-rate decay, 4× the optimizer steps) | 91.5% | 85.8% | 91.5% |

![Attribution experiments](figures/attribution.png)

- **The TD target is the main ingredient.** Replacing the 8-step TD(λ) target with a 32-step target that rarely bootstraps drops WarpZero from 87.0% to 37.2% against AlphaZero with search. Everything else is unchanged except the rollout length, which this target requires. Earlier sweeps point the same way:
  - The best horizon is intermediate. One-step TD (λ = 0) was the weakest setting on 8×8. A 16-step target was weaker than an 8-step one on 12×12, though it also got far fewer updates.
  - The longer rollouts also cut the number of optimizer steps by 20% (118,784 against 147,968), so part of the drop may come from that.
  - A target that never bootstraps (the full game result alone) was not tested on WarpZero. AlphaZero, which trains its value head on full game results, is the closest comparison.
- **Reusing data helps only a little.** With each position used once, WarpZero still wins every matchup. Reuse adds strength only against AlphaZero with search (87.0% against 76.5%).
- **The tricks do not help AlphaZero.** With learning-rate decay and four times as many optimizer steps, AlphaZero's score against WarpZero moved from 13.0% to 14.2% with search, which is within noise.
- **One training choice is required:** many small PPO-style minibatch steps per rollout instead of one large gradient step. This is standard actor-critic practice rather than something specific to WarpZero, but without it WarpZero loses on the larger boards.

---

## Method

### Game engine (`interface/`)

- **8×8 engine:** Othello on 64-bit bitboards ([`othello.cuh`](../interface/othello.cuh), [`rules.cuh`](../interface/rules.cuh)).
- **Larger boards:** a one-byte-per-square engine for any even board size up to 12×12 ([`othello_n.cuh`](../interface/othello_n.cuh)).
- **One source for CPU and GPU:** every rule is a host-and-device function, so the same code compiles for the CPU (with OpenMP) and for CUDA. The tests check that both give identical games from the same seed.
- **Batched environment** ([`env.cuh`](../interface/env.cuh)): one kernel advances every game by one move. For every game it:
  - applies the chosen move and handles passes;
  - restarts finished games;
  - writes the legal-move mask and the network's input planes.
- **Link to PyTorch:** the environment is built as a shared library ([`env_lib.cu`](../interface/env_lib.cu)) and driven from Python through ctypes ([`env.py`](../interface/env.py)). Its kernels write directly into PyTorch-owned GPU tensors on PyTorch's current stream, so nothing goes through the CPU.

### Network ([`interface/net.py`](../interface/net.py))

Both agents use the same network:
- a residual CNN with 4 blocks and 64 channels;
- a policy head with one output per square, plus pass;
- a tanh value head that scores the position for the side to move.

### WarpZero (`tdzero/`)

The synchronous learner is [`train.py`](../tdzero/train.py):
- **Self-play:** 4,096 games per GPU. The actor samples each move from the masked policy, and 20% of games are played against frozen past copies of the network.
- **Value targets:** TD(λ) over n steps ([`targets.py`](../tdzero/targets.py)). The sign flips every ply, because the side to move changes, including after a pass. Finished games use the real result.
- **Policy update:** PPO-clipped actor-critic. Each 32,768-position rollout is split into 16–64 minibatches and used for 2 passes. Learning rate 3·10⁻⁴, decayed to 10% by the end of training.
- **Speed switches:**
  - `--amp`: 16-bit maths;
  - `--graph`: the play phase is recorded as a CUDA graph;
  - `--overlap`: play runs on its own CUDA stream;
  - `--gpus N`: local SGD across GPUs, with weights averaged once per update.

The asynchronous variant is [`train_async.py`](../tdzero/train_async.py):
- **Actors and learner:** actor processes on their own GPUs play continuously and queue each rollout with its move probabilities and position values. A learner on another GPU takes optimizer steps continuously on random minibatches of 512 positions.
- **Weights:** the learner publishes new weights every 16 steps through shared CPU memory.
- **Staleness limit:** a buffer drops any rollout played more than 4 weight versions ago (`--max-lag 4`), and retires a rollout once each position has been used twice (`--max-reuse 2`).
- **Off-policy correction:** the PPO ratio corrects for the lag between the weights a rollout was played with and the learner's current weights.

### AlphaZero baseline (`alphazero/`)

- **Search code:**
  - [`mcts.cuh`](../alphazero/mcts.cuh): PUCT tree search for one game, written by Jeffrey Wang;
  - [`mcts_n.cuh`](../alphazero/mcts_n.cuh): the same search for any board size;
  - [`az_lib.cpp`](../alphazero/az_lib.cpp) + [`az.py`](../alphazero/az.py): searches hundreds of games at once, with the trees on the CPU (OpenMP) and network evaluations batched on the GPU.
- **Training** ([`train.py`](../alphazero/train.py)):
  - 512 games, 32 simulations per move, Dirichlet noise at the root;
  - a replay buffer;
  - policy targets from visit counts and value targets from game results.

### Evaluation (`eval/`)

- **Matches:** [`match.py`](../eval/match.py) plays any two agents, including search at play time on either side.
- **Elo:** [`elo.py`](../eval/elo.py) and [`rate_checkpoints.py`](../eval/rate_checkpoints.py) fit one Elo scale over every checkpoint of several runs.
- **Edax:** [`edax.py`](../eval/edax.py) and [`edax_ladder.py`](../eval/edax_ladder.py) play the Edax engine. The ladder climbs levels while the agent scores at least 50%.

We rate agents in a shared pool and head-to-head rather than against a random player. Both agents pass 95% against random within minutes and then saturate, so that measure cannot separate them.

---

## Findings along the way

All on one GPU with 30-minute runs unless stated. Scores are WarpZero's against AlphaZero, in the order networks only / vs AlphaZero + search / both searching.

**Many small updates matter most.** The first WarpZero took one gradient step per rollout. It won on 8×8 but lost badly on longer games:
- 10×10: 44–8–948 network to network;
- 12×12: 55–7–938.

Splitting each rollout into PPO-clipped minibatches was the largest single improvement. On 12×12, more minibatches per rollout gave more optimizer steps per second, and a higher score against AlphaZero with search:

| Minibatches per rollout | Optimizer steps/s | vs AlphaZero + search |
|---|---|---|
| 16 | 13.4 | 78.2% |
| 32 | 30.9 | 69.0% |
| 64 | 65.8 | **87.0%** |

**The lookahead should match the game length.**
- **8×8:** a 3-step target is best. The 8-step target only ties AlphaZero with search (49.7%).
- **12×12:** the 8-step target lifts the score against AlphaZero with search from 18.5% to 74.0%. A 16-step target falls back to 43.8%.
- **λ < 1 mixes in shorter targets.** On 8×8 every λ below 1 was worse than λ = 1:

  | λ | Elo at the end | Peak Elo |
  |---|---|---|
  | 1 | +823 | — |
  | 0.8 | +589 | +831 |
  | 0.5 | +573 | +728 |
  | 0 | +480 | +644 |

  The λ < 1 runs also collapsed after peaking.

**Techniques from the literature (12×12, each added to the 16-minibatch, 3-step setting):**

| Added | Networks | vs AZ + search | Both searching |
|---|---|---|---|
| nothing | 57.1% | 18.5% | 56.2% |
| 8-step TD(λ = 0.9) | **91.9%** | 74.0% | 90.5% |
| learning-rate decay + 20% games against past copies | 89.8% | **78.5%** | **94.8%** |
| one-ply "all children" policy teacher (Muesli-style) | 80.5% | 57.8% | 70.3% |
| 8-fold board symmetry augmentation | 70.9% | 37.2% | 54.7% |
| KataGo global pooling + ownership / margin heads | 32.4% | 12.0% | 36.0% |
| HL-Gauss classification value head | 15.1% | 4.3% | 6.8% |

The 8-step target and the stability package helped most, and both are in the final setting.
- **Helped, but less:** the teacher and symmetry augmentation. Added to the final 12×12 setting, the teacher hurt (59.5% against 78.2% vs AlphaZero with search). Augmentation was not tried on the final setting.
- **Hurt badly:** the KataGo heads and the HL-Gauss value head. Both cut the number of optimizer steps a 30-minute run gets.

Choosing moves at play time by one-ply value lookahead was also weaker than playing the policy directly (63.2% against 74.0% vs AlphaZero with search).

**Asynchronous training with a staleness limit (12×12):**

| Setup | Optimizer steps/s | Self-play moves/s | Average data age | Networks | vs AZ + search | Both searching |
|---|---|---|---|---|---|---|
| 1 GPU (shared) | 42.0 | 45,815 | 3.2 versions | 86.0% | 69.5% | 88.5% |
| 2 GPUs (learner + 1 actor) | 97.6 | 88,442 | 3.3 versions | **94.2%** | **86.5%** | **94.0%** |
| 4 GPUs (learner + 3 actors) | 96.1 | 258,823 | 3.6 versions | 92.8% | 84.5% | 88.7% |

- **The limit matters.** Without it the data was 6–7 weight versions old, and 4 GPUs scored only 80.2% against AlphaZero with search.
- **The learner is the bottleneck.** It takes in about 50,000 positions per second, so with three actors 81% of the self-play is never used.

**Systems measurements:**

The game engine alone, with random players:
- 5.3 M steps/s on one CPU core;
- 24.1 M steps/s with 8 OpenMP threads;
- 28–51 M steps/s on one GPU;
- 68–83 M whole games/s when a single kernel plays each game to the end.

Each training speed switch on its own, 8×8, against a baseline of 37,950 moves/s:

| Switch | Speed-up |
|---|---|
| `--amp` | 1.88× |
| `--overlap` | 1.04× |
| `--graph` | 0.99× |
| all three | 2.00× |
| two GPUs with all three | 2.48× |

CUDA graphs and stream overlap give almost nothing, because a step already keeps the GPU busy and there is little launch overhead to remove.

Multi-GPU scaling on 12×12:

| Method | 2 GPUs | 4 GPUs |
|---|---|---|
| Local SGD (weights averaged once per update) | 1.85× | 2.63× |
| Gradients averaged at every minibatch | 0.85× | 0.95× |

On Euler, direct GPU-to-GPU copies returned wrong data, so every cross-GPU transfer goes through CPU memory. PyTorch's CUDA graph capture also fails on a second GPU, so only GPU 0 records a graph.

---

## Repository layout

The project has four code folders, one for each part of the system, plus the documentation and the run outputs. Each code folder has its own `README.md` describing every file in it.

```
759_project/
├── interface/      the game and the network, shared by both agents
├── tdzero/         WarpZero: search-free self-play training
├── alphazero/      the AlphaZero baseline it is compared with
├── eval/           matches, Elo, FLOP counting, Edax, and the per-run graph page
├── docs/           figures for this README and the script that draws them
├── runs/           one folder per Slurm job: logs, checkpoints, tables, graphs (not in git)
├── index.html      the results page (open in a browser or serve with GitHub Pages)
├── sync_to_euler.sh   copy the code to the cluster / bring run folders back
└── README.md       this file: the full write-up
```

How the parts fit together:

```
interface/            tdzero/  alphazero/          eval/                      runs/
game engine + env  →  training (self-play)  →  rating and matches  →  one folder per job
network (net.py)      writes log.csv and       writes elo.csv,            results.html inside
                      checkpoints              head_to_head.csv            each folder
```

| Folder | What is in it | Details |
|---|---|---|
| [`interface/`](../interface/) | The Othello engines (8×8 bitboards, and any even size up to 12×12), the batched step-by-step environment that runs on both CPU and GPU, the ctypes bridge that lets the CUDA kernels write into PyTorch tensors, the shared residual network, the tests, and the engine benchmark. Nothing here knows about either learning algorithm. | [interface/README.md](../interface/README.md) |
| [`tdzero/`](../tdzero/) | WarpZero. `targets.py` builds the TD(λ) value targets, `train.py` is the synchronous learner, `train_async.py` the actor/learner version, and the `run_*.sh` scripts are the Slurm jobs for training, sweeps and speed measurements. | [tdzero/README.md](../tdzero/README.md) |
| [`alphazero/`](../alphazero/) | The baseline. The tree search for one game (`mcts.cuh`), for any board size (`mcts_n.cuh`), batched over many games on the CPU (`az_lib.cpp` + `az.py`) and on the GPU (`az_gpu.cu` + `az_gpu.py`), the training loop, and tests against an exact endgame solver. | [alphazero/README.md](../alphazero/README.md) |
| [`eval/`](../eval/) | Everything that measures strength: the match runner, Elo fitting, the shared checkpoint pool, head-to-head matches with optional search, FLOP counting, the Edax engine and ladder, and `report.py`, which draws a run folder's graph page. | [eval/README.md](../eval/README.md) |
| [`docs/`]() | `make_figures.py` and the four PNG figures it draws for this README from the final numbers. | — |
| `runs/` | Created by the jobs. Not tracked in git; synced back from Euler with `./sync_to_euler.sh pull`. | below |

Conventions that hold everywhere:
- **Code is written on the laptop and run on Euler.** `./sync_to_euler.sh` copies the code over; jobs are submitted from the project root with `sbatch`; `./sync_to_euler.sh pull` brings the run folders back.
- **The written results live only in this README.** Graph pages (`results.html`) hold graphs and nothing else.

### Run folders

Every Slurm job makes its own folder, `runs/<kind>_<job id>/`, and everything it produces goes in there:

| File | Written by |
|---|---|
| `job.out` | Slurm: everything the job printed. |
| `log.csv`, `checkpoint_*.pt`, `latest.pt` | Training: one log row per update, and the saved networks. |
| `profile.csv`, `trace.json` | Training with `--profile` / `--profile-trace N` ([`interface/profiler.py`](../interface/profiler.py)): the CPU and GPU time of every phase of every step, and a full trace of N steps (open it at [ui.perfetto.dev](https://ui.perfetto.dev)). |
| `elo.csv` | `eval/rate_checkpoints.py`: Elo of each checkpoint. |
| `head_to_head.csv`, `ladder.csv` | The comparison and Edax ladder jobs. |
| `results.html` | `eval/report.py`: a page of graphs for that run, and nothing else. Open it in a browser. |
| `profile.html` | `eval/report.py`, for runs trained with `--profile`: the interactive profile explorer (pick steps on a timeline, CPU or GPU time, per-phase statistics). Linked from `results.html`. |

Jobs that train several settings in a row (sweeps, scaling, speed-ups) put each setting in a sub-folder, and their `results.html` draws all of them on the same axes. `runs/index.html` lists every run that has a graph page, grouped by job kind; `./sync_to_euler.sh pull` rebuilds it after bringing the folders back (`python eval/report.py --index runs` does it by hand). The written results live in this README.

---

## Building and running

You need a CUDA GPU, CUDA 12 or later, Python 3.11 and PyTorch. On Euler, every job script loads `nvidia/cuda/13.0.0` and compiles what it needs.

One-time Python setup:

```bash
conda create -p ~/envs/warpzero python=3.11
~/envs/warpzero/bin/pip install torch numpy matplotlib
```

To send the code to Euler and bring results back:

```bash
./sync_to_euler.sh        # send the code to ~/759_project on Euler
./sync_to_euler.sh pull   # bring the run folders back into runs/ (logs, tables and graph pages; no checkpoints)
```

Submit every job from the project root:

| What | Command |
|---|---|
| All tests (rules, environment, bridge, network, larger boards) | `sbatch interface/run_tests.sh` |
| Game-engine benchmark (OpenMP, CUDA graphs, multi-GPU) | `sbatch interface/run_bench.sh` |
| Train WarpZero, 12×12 (scoreboard setting) | `sbatch tdzero/run_train.sh --board-size 12 --minibatches 64 --epochs 2 --lr 3e-4 --n-step 8 --lam 0.9 --lr-decay --past-frac 0.2 --updates 100000 --time-limit 30` |
| Train WarpZero, 8×8 | `sbatch tdzero/run_train.sh --minibatches 16 --epochs 2 --lr 3e-4 --lr-decay --past-frac 0.2 --updates 100000 --time-limit 30` |
| Train asynchronous WarpZero, 12×12 (learner + 1 actor GPU) | `sbatch tdzero/run_async_train.sh` |
| Asynchronous speed on 1, 2 and 4 GPUs | `sbatch tdzero/run_async.sh --minibatch 512` |
| Train AlphaZero (512 games, 32 simulations) | `sbatch alphazero/run_train.sh --board-size 12` |
| Compare two runs (shared Elo pool + three head-to-head matches) | `sbatch eval/run_compare.sh runs/WARPZERO_RUN runs/ALPHAZERO_RUN` |
| Edax ladder over a run's checkpoints | `sbatch eval/run_ladder.sh runs/RUN --max-checkpoints 6 --games 100` |
| Measure each training speed switch | `sbatch tdzero/run_speedups.sh` |
| Profile both agents phase by phase (CPU and GPU time, memory, a trace) | `sbatch eval/run_profile.sh` |
| Profile any single training run | add `--profile` (and optionally `--profile-trace 3`) to its options |
| Redraw a run's graph page by hand | `python eval/report.py runs/RUN` |
| Redraw the README figures | `python docs/make_figures.py` |

`run_train.sh` turns on `--amp --graph --overlap` by default. To train on a different board, add `--board-size 10` (or 6, or 12). Edax is downloaded and built by the first Edax job.

<details>
<summary>Euler job IDs behind each result</summary>

| Result | Training jobs | Comparison jobs |
|---|---|---|
| Scoreboard: 8×8 / 10×10 / 12×12 | 125471 / 125451 / 125782 | 125529 / 125463 / 125798 |
| AlphaZero runs: 8×8 / 10×10 / 12×12 | 125335 / 125379 / 125381 | — |
| Edax ladder, 8×8 | — | 125532 |
| Attribution experiments | 128288–128290 | 128308–128310 |
| Lookahead and literature sweep, 12×12 | 125413–125426, 125450–125453 | 125419–125420, 125438–125443, 125462–125465 |
| Minibatch count, 12×12 | 125764 (speed), 125782–125783 | 125798–125799 |
| Asynchronous training with staleness limit | 128204–128206 | 128245–128247 |
| λ sweep, 8×8 | 125386–125388 | — |
| Multi-GPU scaling | 125415, 125427, 125765 | — |
| Engine and training speed switches | 125091–125093, 125115, 125176 | — |

</details>

---

## Limitations

- **One run per setting.** Each setting was trained once, with one seed. Differences of a few points between variants are within run-to-run noise.
- **Short training only.** Every run lasted about 30 minutes, because Euler's instruction partition limits jobs to 45 minutes. The long-run ranking of the two methods is untested.
- **The baseline is lightly tuned.** AlphaZero uses 32 simulations per move. Stronger variants were not run, for example more simulations or Gumbel AlphaZero, which is designed to work with few simulations.
- **No never-bootstrapping WarpZero.** The attribution experiment compares 8-step and 32-step targets. A WarpZero trained only on full game results was not run.
- **Not yet at Edax level 2.** WarpZero beats Edax at level 1 on 8×8 but not at level 2.

---

## References

1. D. Silver et al. *A general reinforcement learning algorithm that masters chess, shogi, and Go through self-play.* Science, 2018. (AlphaZero)
2. D. Silver et al. *Mastering the game of Go with deep neural networks and tree search.* Nature, 2016. (AlphaGo)
3. R. S. Sutton. *Learning to predict by the methods of temporal differences.* Machine Learning, 1988.
4. G. Tesauro. *Temporal difference learning and TD-Gammon.* Communications of the ACM, 1995.
5. J. Schulman et al. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
6. J. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR, 2016.
7. L. Espeholt et al. *IMPALA: Scalable Distributed Deep-RL with Importance Weighted Actor-Learner Architectures.* ICML, 2018.
8. M. Hessel et al. *Muesli: Combining Improvements in Policy Optimization.* ICML, 2021.
9. D. J. Wu. *Accelerating Self-Play Learning in Go* (KataGo). arXiv:1902.10565, 2019.
10. I. Danihelka et al. *Policy improvement by planning with Gumbel.* ICLR, 2022.
11. R. Delorme. *Edax*, an Othello engine. https://github.com/abulmo/edax-reversi

## License

MIT. See [LICENSE](../LICENSE).
