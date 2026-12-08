#pragma once
// env.cuh
//
// Step-by-step environment: many games side by side, one action per game per
// step. All state lives in flat arrays with one entry (or row) per game, so a
// GPU thread owns game i and touches only index i; no locks are needed. A
// finished game restarts in the same slot inside the step. The per-game
// functions are HD, so the CPU loop and the GPU kernel run the same code.
#include <cstddef>
#include "rules.cuh"

// Row sizes. obs is 3 planes of 64 squares: my discs, their discs, my legal moves.
#define OBS_PLANES 3
#define OBS_SIZE   (OBS_PLANES * 64)
#define MASK_SIZE  NUM_ACTIONS

// status[i] after a step; the two flags can be combined.
#define STATUS_DONE    1
#define STATUS_ILLEGAL 2

// The pointers may be CPU or GPU memory; the functions below say which they expect.
struct EnvArrays {
    int       n;
    uint64_t *black;    // [n]
    uint64_t *white;    // [n]
    int32_t  *side;     // [n]            0 = black to move, 1 = white
    float    *obs;      // [n * OBS_SIZE] network input, seen by the player to move
    uint8_t  *mask;     // [n * MASK_SIZE] 1 where an action is legal
    float    *reward;   // [n]            result of a game that just finished, seen by the
                        //                player who made the last action; 0 while still going
    uint8_t  *status;   // [n]            STATUS_ flags for the last step
};

// Write the mask row and the obs row for one game. Pass is legal only when no square is,
// so every row has at least one legal action.
HD void env_write_outputs(const Board &b, float *obs, uint8_t *mask) {
    uint64_t me    = (b.side == 0) ? b.black : b.white;
    uint64_t opp   = (b.side == 0) ? b.white : b.black;
    uint64_t legal = legal_moves(me, opp);

    for (int sq = 0; sq < 64; sq++) {
        float m = (float)((me    >> sq) & 1);
        float o = (float)((opp   >> sq) & 1);
        float l = (float)((legal >> sq) & 1);
        obs[sq]       = m;
        obs[64 + sq]  = o;
        obs[128 + sq] = l;
        mask[sq]      = (uint8_t)((legal >> sq) & 1);
    }

    mask[PASS_ACTION] = (legal == 0) ? 1 : 0;
}

HD void env_reset_one(const EnvArrays &e, int i) {
    Board b = start_position();
    e.black[i]  = b.black;
    e.white[i]  = b.white;
    e.side[i]   = b.side;
    e.reward[i] = 0.0f;
    e.status[i] = 0;

    env_write_outputs(b, e.obs + (size_t)i * OBS_SIZE, e.mask + (size_t)i * MASK_SIZE);
}

HD void env_step_one(const EnvArrays &e, int i, int action) {
    Board b;
    b.black = e.black[i];
    b.white = e.white[i];
    b.side  = e.side[i];
    uint8_t status = 0;

    // An illegal action is replaced by the first legal one and flagged, so a bad
    // action can never corrupt a board.
    uint64_t legal = legal_now(b);
    bool ok;
    if (legal == 0) {
        ok = (action == PASS_ACTION);
    } else {
        ok = (action >= 0 && action < 64 && ((legal >> action) & 1));
    }
    if (!ok) {
        if (legal == 0) {
            action = PASS_ACTION;
        } else {
            action = lowest_bit(legal);
        }
        status |= STATUS_ILLEGAL;
    }

    b = apply_action(b, action);
    float reward = 0.0f;

    // After apply_action the side to move is the opponent of whoever just played, so the
    // result is negated to be seen by the player who made the last action. Restart finished
    // games here so no slot sits idle.
    if (is_game_over(b)) {
        reward = -result_for_side_to_move(b);
        status |= STATUS_DONE;
        b = start_position();
    }

    e.black[i]  = b.black;
    e.white[i]  = b.white;
    e.side[i]   = b.side;
    e.reward[i] = reward;
    e.status[i] = status;
    env_write_outputs(b, e.obs + (size_t)i * OBS_SIZE, e.mask + (size_t)i * MASK_SIZE);
}

// CPU versions. With -fopenmp the loop is shared between threads (games are independent);
// without it the pragma is ignored.
static inline void env_reset_cpu(const EnvArrays &e) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < e.n; i++) {
        env_reset_one(e, i);
    }
}

static inline void env_step_cpu(const EnvArrays &e, const int32_t *actions) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < e.n; i++) {
        env_step_one(e, i, actions[i]);
    }
}

// GPU versions: one thread per game. All pointers must be GPU memory.
#ifdef __CUDACC__
#include <cuda_runtime.h>

#define ENV_THREADS_PER_BLOCK 256

__global__ void env_reset_kernel(EnvArrays e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < e.n) {
        env_reset_one(e, i);
    }
}

__global__ void env_step_kernel(EnvArrays e, const int32_t *actions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < e.n) {
        env_step_one(e, i, actions[i]);
    }
}

// Both launchers return as soon as the kernel is queued on 'stream'.
static inline void env_reset_gpu(const EnvArrays &e, cudaStream_t stream = 0) {
    int blocks = (e.n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    env_reset_kernel<<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e);
}

static inline void env_step_gpu(const EnvArrays &e, const int32_t *actions, cudaStream_t stream = 0) {
    int blocks = (e.n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    env_step_kernel<<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e, actions);
}
#endif
