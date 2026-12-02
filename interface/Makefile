# Build everything:        make
# Build for one GPU type:  make ARCH=sm_89
# Run the GPU test:        ./run_games [num_games] [threads_per_block] [games_to_check_on_cpu] [seed]
# Play by hand (no GPU):   make play && ./play

# The CUDA compiler (can be replaced from the command line)
NVCC  ?= nvcc
# The normal C++ compiler, used for programs that do not need a GPU
CXX   ?= g++
# Optional GPU architecture, empty means "let nvcc decide"
ARCH  ?=
# Compiler flags for GPU programs: optimise, C++17, and the architecture if one was given
FLAGS  = -O3 -std=c++17 $(if $(ARCH),-arch=$(ARCH),)
# Compiler flags for CPU programs: optimise, C++17, all warnings (except for OpenMP pragmas and
# GPU-only helpers that a CPU build does not use), treat .cu files as C++
CPUFLAGS = -O2 -std=c++17 -Wall -Wno-unknown-pragmas -Wno-unused-function -x c++

# The default target: the GPU throughput test
all: run_games

# The GPU throughput test, rebuilt when any file it includes changes
run_games: run_games.cu gpu_game_runner.cuh game_logic.cuh rules.cuh othello.cuh
	$(NVCC) $(FLAGS) run_games.cu -o run_games

# The interactive game, built with the normal compiler so it runs on any machine
play: play.cu othello.cuh
	$(CXX) $(CPUFLAGS) play.cu -o play

# The rules test with its GPU part (needs nvcc, so build this on Euler)
test_rules: test_rules.cu rules.cuh othello.cuh
	$(NVCC) $(FLAGS) test_rules.cu -o test_rules

# The rules test without the GPU part (runs on any machine)
test_rules_cpu: test_rules.cu rules.cuh othello.cuh
	$(CXX) $(CPUFLAGS) test_rules.cu -o test_rules_cpu

# The environment test with its GPU part (needs nvcc, so build this on Euler)
test_env: test_env.cu random_player.cuh env.cuh rules.cuh othello.cuh
	$(NVCC) $(FLAGS) test_env.cu -o test_env

# The environment test without the GPU part (runs on any machine)
test_env_cpu: test_env.cu random_player.cuh env.cuh rules.cuh othello.cuh
	$(CXX) $(CPUFLAGS) test_env.cu -o test_env_cpu

# The environment as a shared library for Python, with the GPU path (needs nvcc, so build this on Euler)
libothello_env.so: env_lib.cu env.cuh othello_n.cuh rules.cuh othello.cuh
	$(NVCC) $(FLAGS) -shared -Xcompiler -fPIC env_lib.cu -o libothello_env.so.tmp
	# swap the new library in with one rename: programs already running keep the old file and are not disturbed
	mv -f libothello_env.so.tmp libothello_env.so

# The same library with only the CPU path (builds on any machine)
libothello_env_cpu.so: env_lib.cu env.cuh othello_n.cuh rules.cuh othello.cuh
	$(CXX) $(CPUFLAGS) -shared -fPIC env_lib.cu -o libothello_env_cpu.so

# The throughput benchmark: CUDA graphs, OpenMP and multi-GPU (needs nvcc, so build this on Euler)
bench_throughput: bench_throughput.cu random_player.cuh env.cuh rules.cuh othello.cuh
	$(NVCC) $(FLAGS) -Xcompiler -fopenmp bench_throughput.cu -o bench_throughput -lgomp

# Delete the compiled programs and libraries
clean:
	rm -f run_games play test_rules test_rules_cpu test_env test_env_cpu bench_throughput \
	      libothello_env.so libothello_env_cpu.so

# These names are commands, not files
.PHONY: all clean
