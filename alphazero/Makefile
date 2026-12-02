# Build the batched search library that az.py loads.
#   On Euler (Linux, with OpenMP):  make libaz.so
#   On a Mac (no OpenMP):           make libaz.so OPENMP=
#   Jeffrey's single-game test:     make test_mcts && ./test_mcts
#   The GPU search (Euler, nvcc):   make libaz_gpu.so        (add ARCH=sm_89 for the RTX 4000 Ada)
#   The GPU search, CPU path only:  make libaz_gpu_cpu.so    (any machine, for testing)

# The C++ compiler
CXX ?= g++
# OpenMP switch: share the trees between CPU threads (leave empty to build without it)
OPENMP ?= -fopenmp
# Optimise, C++17, all warnings except for things a CPU-only build does not use, treat .cuh as C++
FLAGS = -O3 -std=c++17 -Wall -Wno-unknown-pragmas -Wno-unused-function

# The CUDA compiler and the GPU type for the GPU search (empty ARCH means "let nvcc decide")
NVCC ?= nvcc
ARCH ?=
# -fmad=false: no fused multiply-adds, so the GPU rounds exactly like the CPU and the two searches
# give identical visit counts (test_az_gpu.py checks this)
NVFLAGS = -O3 -std=c++17 -fmad=false $(if $(ARCH),-arch=$(ARCH),)

# The headers the library is built from (rebuild when any of them changes)
HEADERS = mcts.cuh mcts_n.cuh fake_net.cuh rules_extra.cuh ../interface/env.cuh ../interface/othello_n.cuh ../interface/rules.cuh ../interface/othello.cuh

# The shared library for Python
libaz.so: az_lib.cpp $(HEADERS)
# Compile with OpenMP into a position-independent shared library, under a temporary name
	$(CXX) $(FLAGS) $(OPENMP) -shared -fPIC az_lib.cpp -o libaz.so.tmp
	# swap the new library in with one rename: programs already running keep the old file and are not disturbed
	mv -f libaz.so.tmp libaz.so

# The GPU search library for Python (needs nvcc, so build this on Euler)
libaz_gpu.so: az_gpu.cu $(HEADERS)
# Compile the kernels and the host code with nvcc, under a temporary name
	$(NVCC) $(NVFLAGS) -shared -Xcompiler -fPIC az_gpu.cu -o libaz_gpu.so.tmp
	# swap the new library in with one rename, as for libaz.so
	mv -f libaz_gpu.so.tmp libaz_gpu.so

# The same library with only its CPU path (builds on any machine; -x c++ reads the .cu file as C++)
libaz_gpu_cpu.so: az_gpu.cu $(HEADERS)
# Compile with g++: the kernels are skipped, the azg_* functions keep their CPU loops
	$(CXX) $(FLAGS) -x c++ -shared -fPIC az_gpu.cu -o libaz_gpu_cpu.so

# Jeffrey's single-game search test (uses the fake network)
test_mcts: test_mcts.cpp $(HEADERS)
# A plain program, no OpenMP needed
	$(CXX) $(FLAGS) test_mcts.cpp -o test_mcts

# Delete what was built
clean:
# The two libraries, the test program and the CPU-only library
	rm -f libaz.so test_mcts libaz_gpu.so libaz_gpu_cpu.so

# These names are commands, not files
.PHONY: clean
