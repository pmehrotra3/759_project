# WarpZero

ECE 759 final project (Fall 2026): Rethinking AlphaZero for massively parallel GPU-based self-play in Othello.

WarpZero trains an Othello agent with **no tree search during self-play**. Thousands of games run side by side on the GPU, one network forward pass picks a move for every game at once, and an actor-critic learns from multi-step TD targets. It is compared against an **AlphaZero baseline** that searches before every self-play move. Both use the same game engine and the same network.

Every number in this file was measured on the Euler cluster's NVIDIA RTX 4000 Ada GPUs.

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

- WarpZero variants (TD(λ) sweep, many smaller updates) and the bigger boards (10×10, 12×12) are being rated; see the results page and the commit history for their numbers.
- Chess was suggested and deliberately not attempted: a correct GPU chess engine is a large job, and learning would not be visible within 45-minute jobs on these GPUs.
- No run trained longer than about 30 minutes, and neither agent beats Edax level 1, so the long-run ranking of the two methods is still open.
- Multi-GPU training was only measured for speed and a 300-update learning check, not for a full run.
