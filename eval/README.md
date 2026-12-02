# eval

Measures how strong and how efficient the agents are.

## Files

| File | Contents |
|---|---|
| `match.py` | Plays any two agents against each other, many games at once, with random openings and alternating colours. Agents: `NetAgent`, `RandomAgent`, `OnePlyAgent`, and AlphaZero search through `alphazero/az.py`. |
| `elo.py` | Fits Elo ratings to match results, with a random player fixed at 0. |
| `rate_checkpoints.py` | Puts every checkpoint of one or more runs into a single Elo pool. Records Elo against training time and against FLOPs. |
| `flops.py` | Counts the network's arithmetic per forward pass for any board size. |
| `head_to_head.py` | Final network against final network. `--sims-a` / `--sims-b` add search at play time to either side. |
| `edax.py` | Plays against the Edax engine through its GTP interface. |
| `edax_ladder.py` | Climbs the Edax levels while scoring at least 50%. Ladder score = levels beaten + the score at the first level not beaten. |
| `report.py` | Writes `results.html` into a run folder: graphs of whatever tables are there (training log, Elo, head-to-head, ladder). Each job runs it at the end. |

## Slurm jobs

| Script | Runs |
|---|---|
| `run_compare.sh WZ_RUN AZ_RUN` | The full comparison: a shared Elo pool, plus three head-to-head matches (networks only, WarpZero vs AlphaZero with search, both searching). Its folder gets both Elo tables, `head_to_head.csv` and the graph page. |
| `run_eval.sh RUN` | The Elo pool for one run. |
| `run_ladder.sh RUN [...]` | The Edax ladder over a run's checkpoints (CPU only). |
| `run_edax.sh CHECKPOINT` | Matches against Edax at fixed levels. |
