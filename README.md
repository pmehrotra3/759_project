# WarpZero

**Rethinking AlphaZero for massively parallel GPU self-play in Othello**
ECE 759, High Performance Computing, UW–Madison, Fall 2026
Pranav Mehrotra · Jeffrey Wang · Snikitha Siddavatam

## What this is

AlphaZero learns a board game by playing itself, but before every single move it runs a tree search: 32 small network calls, one after another, with pointer-chasing tree work in between. That is a bad fit for a GPU, and it means the network cannot learn anything about a position until the whole game is over.

WarpZero drops the search from self-play. 4,096 Othello games run side by side on one GPU, one CUDA thread per game. One batched forward pass of the network picks the next move in every game at once. The value of a position is learned from the network's own estimate a few moves later (a TD target), so nothing waits for the end of the game.

We then asked the obvious question: at the same hardware and the same wall-clock time, does the search-free agent actually beat AlphaZero? It does, on 8×8, 10×10 and 12×12 boards, in every matchup we tried.

![Elo over training time](docs/figures/elo_vs_time.png)

*Elo above a random player over 30 minutes of training on one RTX 4000 Ada. Every saved checkpoint of both runs is rated in one shared pool.*

## The results in one table

WarpZero's score against our AlphaZero baseline after 30 minutes each on one GPU (wins plus half the draws):

| Board | Networks only, 1,000 games | WarpZero's net vs AlphaZero + 32-sim search, 200 games | Both searching, 200 games |
|---|---|---|---|
| 8×8 | **83.0%** | **59.0%** | **82.5%** |
| 10×10 | **94.2%** | **81.2%** | **88.7%** |
| 12×12 | **92.6%** | **87.0%** | **89.7%** |

The three questions from our proposal:

1. **Is it faster?** Yes. 6.7× to 12.5× more self-play moves per second over a whole run, learning included (45k vs 4k moves/s on 8×8).
2. **Does it learn faster?** Yes. Ahead from the first checkpoint on every board, and 300 to 380 Elo ahead after 28 minutes.
3. **Is it more efficient, or just using the GPU better?** More efficient. At the compute AlphaZero spent in its whole run, WarpZero is already 160 to 255 Elo ahead.

The gain comes from the TD target, not from training tricks. Swap the 8-step target for one that only looks at the game result and WarpZero's 87% against searching AlphaZero becomes 37%. Give AlphaZero the same tricks and nothing changes.

On 8×8 WarpZero beats the Edax engine at level 1 and loses at level 2.

All the numbers, the sweeps and the negative results are in [docs/notes.md](docs/notes.md). The polished write-up is the [report](report/main.pdf). There is also a small interactive results page in [index.html](index.html).

## How the code is arranged

Four folders, one per part of the system. The game and the network are shared, so the two agents differ only in how they train.

```
759_project/
├── interface/   the game engine (CUDA + CPU), the PyTorch bridge, the shared network
├── tdzero/      WarpZero: search-free self-play training
├── alphazero/   the AlphaZero baseline (Jeffrey's MCTS, CPU and GPU versions)
├── eval/        matches, Elo, FLOP counting, Edax, per-run graph pages
├── docs/        figures, the long notes, the script that draws the figures
├── report/      the final report (LaTeX + PDF)
├── runs/        one folder per Slurm job: logs, checkpoints, graphs (not in git)
└── sync_to_euler.sh   push the code to the cluster, pull the run folders back
```

Data flows left to right: `interface/` plays the games, `tdzero/` or `alphazero/` trains on them and writes `log.csv` plus checkpoints into `runs/<job>/`, `eval/` rates the checkpoints and writes `elo.csv`, `head_to_head.csv` and a `results.html` page into the same folder.

### Where to start reading

If you only read five files, read these, in this order:

1. [interface/othello.cuh](interface/othello.cuh): Othello on two 64-bit bitboards, Snikitha's engine. A move is a few shifts and masks. Every function is marked host-and-device, so the same code compiles for the CPU and for CUDA.
2. [interface/env_lib.cu](interface/env_lib.cu): the batched environment. One kernel advances every game by one move: apply the action, handle passes, restart finished games in place, write the legal-move mask and the network's input planes.
3. [interface/env.py](interface/env.py): the bridge. PyTorch allocates the tensors, Python hands their raw addresses and PyTorch's CUDA stream to the compiled library through ctypes, and the kernels write straight into that memory. Nothing crosses the CPU.
4. [tdzero/targets.py](tdzero/targets.py): the TD(λ) targets. The one rule that caused most of our bugs is here: a value is always from the point of view of the player to move, so it flips sign every ply, including after a pass.
5. [tdzero/train.py](tdzero/train.py): the training loop. Each update is swap, play, learn: the actor plays 8 moves in 4,096 games, the learner trains on the rollout from one update ago with PPO-style minibatches, and the two overlap on separate CUDA streams.

Then, depending on what you care about:

- **The baseline:** [alphazero/mcts.cuh](alphazero/mcts.cuh) is the PUCT search for one game, [alphazero/az.py](alphazero/az.py) runs 512 of them at once with the trees on the CPU and the network calls batched on the GPU, and [alphazero/train.py](alphazero/train.py) is the training loop.
- **How strength is measured:** [eval/match.py](eval/match.py) plays any two agents, [eval/rate_checkpoints.py](eval/rate_checkpoints.py) builds the shared Elo pool, [eval/head_to_head.py](eval/head_to_head.py) runs the three matchups in the table above, [eval/flops.py](eval/flops.py) counts compute.
- **Where the time goes:** [interface/profiler.py](interface/profiler.py) times every phase of every step with CUDA events; `--profile` on either trainer turns it on, and [eval/report.py](eval/report.py) draws the interactive profile page.
- **Multi-GPU and asynchronous training:** the `--gpus` switch in [tdzero/train.py](tdzero/train.py) (local SGD, weights averaged once per update) and the actor/learner version in [tdzero/train_async.py](tdzero/train_async.py).

Each code folder has its own short README listing every file in it.

## Running it

Everything runs on the Euler cluster through Slurm; the laptop is only for editing. You need a CUDA GPU, CUDA 12 or later, Python 3.11 and PyTorch. One-time setup on Euler:

```bash
conda create -p ~/envs/warpzero python=3.11
~/envs/warpzero/bin/pip install torch numpy matplotlib
```

The usual loop:

```bash
./sync_to_euler.sh                 # copy the code to ~/759_project on Euler
sbatch interface/run_tests.sh      # rules, environment, bridge, network tests on a GPU
sbatch tdzero/run_train.sh --board-size 8 --minibatches 16 --epochs 2 --lr 3e-4 --lr-decay --past-frac 0.2 --time-limit 30
sbatch alphazero/run_train.sh --board-size 8
sbatch eval/run_compare.sh runs/WARPZERO_RUN runs/ALPHAZERO_RUN   # Elo pool + the three head-to-head matchups
./sync_to_euler.sh pull            # bring the run folders back (logs, tables, graph pages; no checkpoints)
```

Other jobs worth knowing: `tdzero/run_speedups.sh` measures each speed switch on its own, `eval/run_ladder.sh` climbs the Edax levels, `eval/run_profile.sh` profiles both agents phase by phase, and `python docs/make_figures.py` redraws the figures in this README. `run_train.sh` turns on `--amp --graph --overlap` by default; add `--board-size 10` or `12` for the bigger boards.

To rebuild the report: `cd report && tectonic main.tex` (or any LaTeX with IEEEtran).

## Things we learned the hard way

- **Many small updates beat one big one.** Our first WarpZero took one gradient step per rollout. It won on 8×8 and lost 44–8–948 on 10×10. PPO minibatches fixed it.
- **The lookahead has to match the game length.** 3 steps is right for 8×8; the 140-move 12×12 games need 8 steps with λ = 0.9. 16 steps is already too far.
- **CUDA graphs and stream overlap barely helped** (0.99× and 1.04×). The batches are big enough that launch overhead does not matter. Mixed precision (1.88×) and a second GPU (2.48× in total) are where the speed came from.
- **On Euler, GPU-to-GPU copies returned wrong data**, so every cross-GPU transfer goes through CPU memory. It costs 0.2 ms for the whole network.

## Limits

One run per setting, so differences of a few points are noise. Every run is 30 minutes because the instruction partition caps jobs at 45. The baseline uses 32 simulations and was not tuned further. See the report for the full list.

## Who did what

Pranav Mehrotra: the original idea and proposal, WarpZero, the CUDA environment and the PyTorch bridge, the shared network, the evaluation code, the experiments, the deck with Snikitha, and editing of the report. Jeffrey Wang: the AlphaZero baseline, the PUCT search and its GPU port, most of the report. Snikitha Siddavatam: the bitboard game engine in `interface/`, the profiler and the profile page, the presentation template work.

## References

Silver et al., AlphaZero (Science 2018) · Sutton, TD learning (1988) · Tesauro, TD-Gammon (1995) · Schulman et al., PPO (2017) and GAE (2016) · Espeholt et al., IMPALA (2018) · Hessel et al., Muesli (2021) · Wu, KataGo (2019) · Danihelka et al., Gumbel AlphaZero (2022) · Delorme, Edax. Full citations are in the report.

MIT license, see [LICENSE](LICENSE).
