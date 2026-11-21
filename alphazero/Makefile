# Build the batched search library that az.py loads.
#   On Euler (Linux, with OpenMP):  make libaz.so
#   On a Mac (no OpenMP):           make libaz.so OPENMP=
#   Jeffrey's single-game test:     make test_mcts && ./test_mcts

# The C++ compiler
CXX ?= g++
# OpenMP switch: share the trees between CPU threads (leave empty to build without it)
OPENMP ?= -fopenmp
# Optimise, C++17, all warnings except for things a CPU-only build does not use, treat .cuh as C++
FLAGS = -O3 -std=c++17 -Wall -Wno-unknown-pragmas -Wno-unused-function

# The headers the library is built from (rebuild when any of them changes)
HEADERS = mcts.cuh fake_net.cuh rules_extra.cuh ../interface/env.cuh ../interface/rules.cuh ../interface/othello.cuh

# The shared library for Python
libaz.so: az_lib.cpp $(HEADERS)
	$(CXX) $(FLAGS) $(OPENMP) -shared -fPIC az_lib.cpp -o libaz.so

# Jeffrey's single-game search test (uses the fake network)
test_mcts: test_mcts.cpp $(HEADERS)
	$(CXX) $(FLAGS) test_mcts.cpp -o test_mcts

# Delete what was built
clean:
	rm -f libaz.so test_mcts

# These names are commands, not files
.PHONY: clean
