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
