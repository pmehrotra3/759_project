#pragma once
// random_player.cuh
//
// A player that picks a random legal action, for driving the environment in
// tests and benchmarks without a network. Same code and same seed on CPU and
// GPU give the same actions.
#include "env.cuh"

// A random legal square, or pass if there is none.
HD int pick_random_action(uint64_t black, uint64_t white, int side, uint64_t *rng) {
    uint64_t legal;
    if (side == 0) {
        legal = legal_moves(black, white);
    } else {
        legal = legal_moves(white, black);
    }

    if (legal) {
        return random_move(legal, rng);
    }
    return PASS_ACTION;
}

// Starting random state for game i, so every game gets its own stream.
HD uint64_t rng_start(uint64_t seed, int i) {
    return seed ^ ((uint64_t)i * 0xd1b54a32d192ed03ULL);
}

#ifdef __CUDACC__

// Thread i owns game i and touches only index i.
__global__ void seed_kernel(uint64_t *rng, int n, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        rng[i] = rng_start(seed, i);
    }
}

__global__ void pick_kernel(EnvArrays e, int32_t *actions, uint64_t *rng) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < e.n) {
        actions[i] = pick_random_action(e.black[i], e.white[i], e.side[i], &rng[i]);
    }
}

#endif
