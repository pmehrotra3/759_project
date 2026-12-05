# interface

The code both agents share: the Othello engine, the batched game environment, the bridge from CUDA to PyTorch, and the network.

## Game engine

| File | Contents |
|---|---|
| `othello.cuh` | 8×8 Othello on 64-bit bitboards: move generation and flips. Every function is `HD` (host and device), so the same code runs on the CPU and in CUDA kernels. |
| `rules.cuh` | The shared rules: the start position, game over, the result for the side to move, the 65 actions (squares 0–63, 64 = pass) and the random number generator. |
| `othello_n.cuh` | The same game for any even board size up to 12×12, one byte per square. It has its own environment and a kernel that lists every child position. |
| `game_logic.cuh`, `random_player.cuh`, `gpu_game_runner.cuh` | Whole random games, one CUDA thread per game. Used by the throughput benchmark. |
| `play.cu` | Play a game in the terminal. |

## Batched environment and PyTorch bridge

| File | Contents |
|---|---|
| `env.cuh` | Steps every game by one move:<br>• applies the move and handles passes;<br>• restarts finished games;<br>• writes the legal-move mask and the network input planes.<br>It has the same CPU (OpenMP) and CUDA code paths. |
| `env_lib.cu` | Builds the environment into a shared library (`libothello_env.so`) with a C interface. |
| `env.py` | `OthelloEnv(n, device, board_size)`. It loads the library with ctypes, and its kernels write directly into PyTorch-owned GPU tensors on PyTorch's current stream. |

## Network

| File | Contents |
|---|---|
| `net.py` | `OthelloNet`:<br>• a residual CNN with 4 blocks and 64 channels by default;<br>• a policy head (S²+1 actions) and a tanh value head.<br>It also has masked sampling, log-probabilities and entropy helpers, and optional KataGo-style pooling, auxiliary heads and HL-Gauss value bins. |

## Tests and benchmarks

| File | Checks |
|---|---|
| `test_rules.cu`, `test_env.cu` | The rules and the environment, comparing CPU and GPU results from the same seed. |
| `test_bridge.py`, `test_env_n.py`, `test_net.py` | The bridge, the larger-board engine, and the network (shapes, and that illegal moves get zero probability). |
| `bench_throughput.cu` | Game-steps per second: one CPU core, OpenMP, one GPU, CUDA graphs and multiple GPUs. |
| `profiler.py` | `Profiler`, used by both trainers with `--profile`. It records:<br>• the CPU (wall-clock) time and the GPU time (CUDA events, on the stream each phase really ran on) of every phase of every step, into `profile.csv`;<br>• the peak GPU memory of every step;<br>• a summary table at the end of the job.<br>`--profile-trace N` adds a full PyTorch trace (`trace.json`, for [Perfetto](https://ui.perfetto.dev)), and every phase is an NVTX range for Nsight Systems. When it is off it costs nothing. |

To build and run on Euler:

```bash
sbatch interface/run_tests.sh   # every test
sbatch interface/run_bench.sh   # the throughput benchmark
make -C interface               # build locally (needs nvcc)
```
