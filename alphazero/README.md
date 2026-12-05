# alphazero — the baseline

AlphaZero self-play with a PUCT Monte Carlo tree search before every move. It uses the same game engine and the same network as WarpZero.

## Files

| File | Contents |
|---|---|
| `mcts.cuh` | Tree search for one 8×8 game. Jeffrey Wang wrote `add_node`, `puct_score`, `select_action` and `select_leaf`; `expand`, `backup` and `best_action` complete it. |
| `rules_extra.cuh` | The shared rules from `interface/rules.cuh`, under the names the search uses. |
| `fake_net.cuh`, `test_mcts.cpp` | A stand-in network and step-by-step checks of the single-game search. |
| `mcts_n.cuh` | The same search for any board size. |
| `az_lib.cpp`, `az.py` | Batched search: hundreds of trees on the CPU (OpenMP), with the leaf evaluations of all games sent to the GPU network in one batch per simulation. Includes `AlphaZeroAgent`, which `eval/` uses for search at play time. |
| `train.py` | Self-play with search, a replay buffer, and training on visit-count policy targets and game-result value targets. |
| `test_az.py`, `test_az_n.py` | The batched search checked against an exact endgame solver, on 8×8 and on larger boards. |
| `az_gpu.cu`, `az_gpu.py` | The same batched search with the trees on the GPU: one CUDA thread per game, and the network's input and answers never leave the GPU. `GpuBatchedSearch` and `GpuAlphaZeroAgent` are drop-in replacements for `BatchedSearch` and `AlphaZeroAgent` (8×8 only). |
| `test_az_gpu.py`, `run_gpu_test.sh` | The GPU search checked against the CPU search (identical visit counts) and the exact endgame solver, and the Slurm job that builds and runs that test. |

## Training settings used in the comparisons

These are run by `run_train.sh`:
- 512 games side by side;
- 32 simulations per move;
- Dirichlet noise at the root;
- 30 minutes on one GPU and 8 CPU cores.

```bash
sbatch alphazero/run_train.sh                  # 8x8
sbatch alphazero/run_train.sh --board-size 12  # 12x12
```

`train.py --profile` times every phase of every move step into `profile.csv`: the search (split into the network's share and the tree work), recording positions, the game step, labelling finished games, learning and waiting for the GPU. `--profile-trace N` also records a full trace of N move steps into `trace.json`. See `interface/profiler.py`.

## GPU search

`train.py --gpu-search` keeps the search trees and the games on the GPU (`az_gpu.cu`) instead of the CPU (`az_lib.cpp`). Without noise, both searches give identical visit counts from the same positions, so the switch changes speed only.

```bash
sbatch alphazero/run_gpu_test.sh              # build and test it (must end with ALL CHECKS PASSED)
sbatch alphazero/run_train.sh --gpu-search    # 8x8 training with the GPU search
```
