# Build everything:        make
# Build for one GPU type:  make ARCH=sm_89
# Run the GPU test:        ./run_games [num_games] [threads_per_block] [games_to_check_on_cpu] [seed]
# Play by hand (no GPU):   make play && ./play
#
# Targets ending in _cpu (and play, libothello_env_cpu.so) build with g++ on any machine;
# the rest need nvcc, so build those on Euler.

NVCC  ?= nvcc
CXX   ?= g++
ARCH  ?=
FLAGS  = -O3 -std=c++17 $(if $(ARCH),-arch=$(ARCH),)
# -x c++ makes g++ accept the .cu files; the GPU-only helpers they contain are then unused.
CPUFLAGS = -O2 -std=c++17 -Wall -Wno-unknown-pragmas -Wno-unused-function -x c++

all: run_games

run_games: run_games.cu gpu_game_runner.cuh game_logic.cuh rules.cuh othello.cuh
	$(NVCC) $(FLAGS) run_games.cu -o run_games

play: play.cu othello.cuh
	$(CXX) $(CPUFLAGS) play.cu -o play

test_rules: test_rules.cu rules.cuh othello.cuh
	$(NVCC) $(FLAGS) test_rules.cu -o test_rules

test_rules_cpu: test_rules.cu rules.cuh othello.cuh
	$(CXX) $(CPUFLAGS) test_rules.cu -o test_rules_cpu

test_env: test_env.cu random_player.cuh env.cuh rules.cuh othello.cuh
	$(NVCC) $(FLAGS) test_env.cu -o test_env

test_env_cpu: test_env.cu random_player.cuh env.cuh rules.cuh othello.cuh
	$(CXX) $(CPUFLAGS) test_env.cu -o test_env_cpu

# The shared library for Python (env.py); -fPIC is required for a .so.
libothello_env.so: env_lib.cu env.cuh othello_n.cuh rules.cuh othello.cuh
	$(NVCC) $(FLAGS) -shared -Xcompiler -fPIC env_lib.cu -o libothello_env.so.tmp
	# swap the new library in with one rename: programs already running keep the old file and are not disturbed
	mv -f libothello_env.so.tmp libothello_env.so

libothello_env_cpu.so: env_lib.cu env.cuh othello_n.cuh rules.cuh othello.cuh
	$(CXX) $(CPUFLAGS) -shared -fPIC env_lib.cu -o libothello_env_cpu.so

bench_throughput: bench_throughput.cu random_player.cuh env.cuh rules.cuh othello.cuh
	$(NVCC) $(FLAGS) -Xcompiler -fopenmp bench_throughput.cu -o bench_throughput -lgomp

clean:
	rm -f run_games play test_rules test_rules_cpu test_env test_env_cpu bench_throughput \
	      libothello_env.so libothello_env_cpu.so

.PHONY: all clean
