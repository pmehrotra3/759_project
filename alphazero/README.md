# alphazero

The AlphaZero baseline that WarpZero is compared against: self-play with tree search.

- `mcts.cuh`: the search for one game (Jeffrey Wang wrote add_node, puct_score,
  select_action and select_leaf; expand, backup and best_action were finished on this branch).
- `rules_extra.cuh`: the shared rules from `interface/rules.cuh`, under the names the search uses.
- `fake_net.cuh` and `test_mcts.cpp`: a stand-in network and the single-game test.
- `az_lib.cpp` + `az.py`: the search for many games at once, with the real network
  (trees on the CPU with OpenMP, network evaluations batched on the GPU).
- `train.py`: AlphaZero training (learn from search visit counts and game results).
- `test_az.py`: checks the search against an exact endgame solver.
