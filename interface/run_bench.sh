#!/usr/bin/env bash
# Slurm job: measure CUDA graphs, OpenMP and multi-GPU on the game environment.
# Submit from the project root with:  sbatch interface/run_bench.sh
# Two GPUs for the multi-GPU part, eight cores for the OpenMP part.

#SBATCH --job-name=othello_bench
#SBATCH --partition=instruction
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --time=00:10:00
#SBATCH --output=runs/bench_%j.out

set -e
module load nvidia/cuda/13.0.0
cd "$SLURM_SUBMIT_DIR/interface"

# Everything the job produces goes into its own folder; the Slurm log is moved there at exit.
RUN="$SLURM_SUBMIT_DIR/runs/bench_$SLURM_JOB_ID"
mkdir -p "$RUN"
trap 'mv -f "$SLURM_SUBMIT_DIR/runs/bench_$SLURM_JOB_ID.out" "$RUN/job.out"' EXIT
nvidia-smi --query-gpu=index,name,memory.total --format=csv
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

# test_env first: the benchmark is only worth reading if GPU and CPU still agree.
make bench_throughput test_env
./test_env
./bench_throughput
