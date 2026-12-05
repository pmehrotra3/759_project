# tdzero — WarpZero

Search-free self-play with an actor-critic trained on TD targets.

## Files

| File | Contents |
|---|---|
| `targets.py` | n-step and TD(λ) value targets. The sign flips every ply because the side to move changes, including after a pass. Finished games use the real result. |
| `train.py` | The synchronous learner. Each GPU plays 4,096 games, gathers a rollout of `--rollout` moves, and then takes `--minibatches × --epochs` PPO-clipped steps on it. |
| `train_async.py` | The asynchronous learner, in the style of IMPALA:<br>• actor processes play without stopping;<br>• the learner trains continuously from a buffer with a staleness limit and a reuse budget;<br>• weights are shared through CPU memory. |
| `test_targets.py` | Checks the targets, including the sign flip on passes. |

## Main options of `train.py`

| Option | Meaning | Final setting |
|---|---|---|
| `--board-size` | 6, 8, 10 or 12 | — |
| `--n-step`, `--lam` | Target horizon and TD(λ) weight | 3 and 1.0 on 8×8; 8 and 0.9 on 10×10 and 12×12 |
| `--minibatches`, `--epochs` | PPO steps per rollout | 16 × 2 (64 × 2 on 12×12) |
| `--lr`, `--lr-decay` | Learning rate, decayed linearly to 10% | 3e-4, on |
| `--past-frac` | Share of games played against frozen past copies | 0.2 |
| `--amp`, `--graph`, `--overlap` | 16-bit maths, CUDA graph for play, play on its own stream | on |
| `--gpus N`, `--sync update` | Local SGD across N GPUs | — |
| `--profile`, `--profile-trace N` | Time every phase of every update (swap, play, targets, learn, wait) into `profile.csv`; optionally a full trace of N updates into `trace.json`. See `interface/profiler.py`. | off |

These options were tested in the experiments, but are not part of the final setting: `--teacher`, `--augment`, `--global-pool`, `--aux`, `--value-bins`, `--target mean` and `--compile`. The top-level README explains why each was left out.

## Main options of `train_async.py`

| Option | Meaning |
|---|---|
| `--learner-gpu`, `--actor-gpus` | Where learning and self-play run, for example `0` and `1,2,3` |
| `--minibatch` | Positions per optimizer step (512 in the final runs) |
| `--max-lag` | Drop rollouts played more than this many weight versions ago |
| `--max-reuse` | Retire a rollout once each position was used this many times |

## Slurm jobs

All are submitted from the project root.

| Script | Runs |
|---|---|
| `run_train.sh` | One training run. Options are passed through to `train.py`. |
| `run_async_train.sh` | One 30-minute asynchronous run (learner + 1 actor GPU). |
| `run_async.sh` | Asynchronous speed on 1, 2 and 4 GPUs. |
| `run_sweep.sh` | Several settings one after another, for example `"lam08=--lam 0.8"`. |
| `run_speedups.sh` | Each speed switch on its own, then all together. |
| `run_updates.sh` | Optimizer steps per second for each minibatch count. |
| `run_scale.sh` | Each GPU plays its own 4,096 games, on 1, 2 and 4 GPUs. |
| `run_strong.sh` | The same 4,096 games split over 1, 2 and 4 GPUs. |
