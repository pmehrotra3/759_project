#!/usr/bin/env bash
# Slurm job: build and run every test in interface/ on an Euler GPU.
# Submit from the project root with:  sbatch interface/run_tests.sh
# Eight cores because test 7 shares its search trees between OpenMP threads.

#SBATCH --job-name=othello_tests
#SBATCH --partition=instruction
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --output=runs/tests_%j.out

# A failed test fails the whole job.
set -e
module load nvidia/cuda/13.0.0
cd "$SLURM_SUBMIT_DIR/interface"

# Everything the job produces goes into its own folder; the Slurm log is moved there at exit.
RUN="$SLURM_SUBMIT_DIR/runs/tests_$SLURM_JOB_ID"
mkdir -p "$RUN"
trap 'mv -f "$SLURM_SUBMIT_DIR/runs/tests_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

make clean && make test_rules test_env run_games libothello_env.so
./test_rules
./test_env
./run_games 1000000 256 100000

# The Python tests use the environment set up in ~/envs/warpzero.
"$HOME/envs/warpzero/bin/python" test_net.py
"$HOME/envs/warpzero/bin/python" test_bridge.py
"$HOME/envs/warpzero/bin/python" test_env_n.py

# S x S search: same visit counts as the 8 x 8 search, sane on 10 x 10 and 12 x 12
make -C ../alphazero libaz.so
"$HOME/envs/warpzero/bin/python" ../alphazero/test_az_n.py
echo "ALL TEST PROGRAMS PASSED"
