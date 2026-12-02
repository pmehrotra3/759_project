#!/usr/bin/env bash
# Slurm job: build and run every test in interface/ on an Euler GPU.
# Submit from the project root with:  sbatch interface/run_tests.sh

# Name shown in the queue
#SBATCH --job-name=othello_tests
# The class partition (jobs can run for at most 45 minutes)
#SBATCH --partition=instruction
# Ask for one GPU
#SBATCH --gres=gpu:1
# Eight CPU cores: the search trees in test 7 are shared between them with OpenMP
#SBATCH --cpus-per-task=8
# Stop the job if it runs longer than 10 minutes
#SBATCH --time=00:10:00
# Write everything the job prints into runs/, named with the job number (moved into the job folder at the end)
#SBATCH --output=runs/tests_%j.out

# Stop at the first command that fails, so a failed test fails the whole job
set -e
# Load the CUDA compiler (nvcc is not available until this is done)
module load nvidia/cuda/13.0.0
# Go to the folder with the code (the job starts in the folder it was submitted from)
cd "$SLURM_SUBMIT_DIR/interface"
# This job's folder: everything it produces goes in here
RUN="$SLURM_SUBMIT_DIR/runs/tests_$SLURM_JOB_ID"
# Create it
mkdir -p "$RUN"
# When the job ends, move the Slurm log into the folder too
trap 'mv -f "$SLURM_SUBMIT_DIR/runs/tests_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
# Print which GPU and driver we got
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
# Compile the tests and the throughput program from scratch
make clean && make test_rules test_env run_games libothello_env.so
# Test 1: the shared rules, on the CPU and on the GPU
./test_rules
# Test 2: the step-by-step environment, GPU compared with CPU after every step
./test_env
# Test 3: one million random games on the GPU, 100,000 of them checked against the CPU
./run_games 1000000 256 100000
# Test 4: the shared network (PyTorch), using the Python environment set up in ~/envs/warpzero
"$HOME/envs/warpzero/bin/python" test_net.py
# Test 5: the bridge: CUDA kernels writing straight into PyTorch tensors
"$HOME/envs/warpzero/bin/python" test_bridge.py
# Test 6: the S x S engine (bigger boards): same games as the bitboard engine on 8 x 8,
#         GPU == CPU on every size
"$HOME/envs/warpzero/bin/python" test_env_n.py
# Test 7: the S x S search: same visit counts as Jeffrey's search on 8 x 8, sane on 10 x 10 and 12 x 12
make -C ../alphazero libaz.so
"$HOME/envs/warpzero/bin/python" ../alphazero/test_az_n.py
# Reached only if every test passed
echo "ALL TEST PROGRAMS PASSED"
