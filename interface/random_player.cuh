#pragma once // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// random_player.cuh
//
// A player that picks a random legal action, for driving the environment in
// tests and benchmarks without a neural network. The same code runs on the
// CPU and on the GPU and gives the same actions from the same seed.
// ---------------------------------------------------------------------------
#include "env.cuh" // the environment arrays and the rules

// Pick a random legal action for one game: a legal square, or pass if there is none.
HD int pick_random_action(uint64_t black, uint64_t white, int side, uint64_t *rng) {
    uint64_t legal = (side == 0) ? legal_moves(black, white)    // black to move
                                 : legal_moves(white, black);   // white to move
    return legal ? random_move(legal, rng) : PASS_ACTION;       // random legal square, or pass
}

// Starting random state for game i, so every game gets its own stream of numbers.
HD uint64_t rng_start(uint64_t seed, int i) {
    return seed ^ ((uint64_t)i * 0xd1b54a32d192ed03ULL);        // mix the game number into the seed
}

#ifdef __CUDACC__ // everything in this block only exists when built with nvcc

// Kernel: thread i sets the starting random state of game i.
__global__ void seed_kernel(uint64_t *rng, int n, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;        // which game this thread owns
    if (i < n) rng[i] = rng_start(seed, i);               // same formula as the CPU side
}

// Kernel: thread i picks a random legal action for game i.
__global__ void pick_kernel(EnvArrays e, int32_t *actions, uint64_t *rng) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;        // which game this thread owns
    if (i < e.n) actions[i] = pick_random_action(e.black[i], e.white[i], e.side[i], &rng[i]);   // same function as the CPU side
}

#endif // end of the GPU-only block
