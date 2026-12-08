#pragma once
// othello_n.cuh
//
// Othello on an S x S board (S even: 6, 8, 10, 12), one byte per square
// (0 empty, 1 black, 2 white), since a bitboard cannot hold more than 64
// squares. Same rules and conventions as othello.cuh: sq = row * S + col,
// actions 0..S*S-1 place a disc, S*S is pass, black starts on the main
// diagonal of the centre four and moves first. On 8 x 8 it must produce the
// same games as the bitboard engine (test_env_n.py checks). The second half
// is the step environment for S x S, the same job as env.cuh.
#include <cstddef>
#include <cstdint>
#include "env.cuh"

// Direction d as (row step, col step): right, left, down, up, then the diagonals.
#define NDIRS 8

HD int dir_row(int d) {
    const int r[8] = {0, 0, 1, -1, 1, 1, -1, -1};
    return r[d];
}

HD int dir_col(int d) {
    const int c[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    return c[d];
}

template <int S>
HD void start_cells(uint8_t *c) {
    for (int sq = 0; sq < S * S; sq++) {
        c[sq] = 0;
    }

    int h = S / 2;
    c[(h - 1) * S + (h - 1)] = 1;
    c[h * S + h] = 1;
    c[(h - 1) * S + h] = 2;
    c[h * S + (h - 1)] = 2;
}

// How many discs would flip in direction d if 'me' played on empty (row, col). 0 = none.
template <int S>
HD int flips_in_dir(const uint8_t *c, int row, int col, int d, uint8_t me) {
    uint8_t opp = 3 - me;
    int r = row + dir_row(d), k = col + dir_col(d);
    int count = 0;

    while (r >= 0 && r < S && k >= 0 && k < S && c[r * S + k] == opp) {
        count++;
        r += dir_row(d);
        k += dir_col(d);
    }

    // The run only counts if it ends on one of our discs, still on the board.
    if (count > 0 && r >= 0 && r < S && k >= 0 && k < S && c[r * S + k] == me) {
        return count;
    }
    return 0;
}

template <int S>
HD bool is_legal(const uint8_t *c, int sq, uint8_t me) {
    if (c[sq] != 0) {
        return false;
    }

    int row = sq / S, col = sq % S;
    for (int d = 0; d < NDIRS; d++) {
        if (flips_in_dir<S>(c, row, col, d, me)) {
            return true;
        }
    }
    return false;
}

template <int S>
HD bool has_legal(const uint8_t *c, uint8_t me) {
    for (int sq = 0; sq < S * S; sq++) {
        if (is_legal<S>(c, sq, me)) {
            return true;
        }
    }
    return false;
}

// Play sq for 'me' (assumed legal): flip the captured runs, then place the disc.
template <int S>
HD void play_cell(uint8_t *c, int sq, uint8_t me) {
    int row = sq / S, col = sq % S;

    for (int d = 0; d < NDIRS; d++) {
        int n = flips_in_dir<S>(c, row, col, d, me);
        int r = row, k = col;
        for (int i = 0; i < n; i++) {
            r += dir_row(d);
            k += dir_col(d);
            c[r * S + k] = me;
        }
    }

    c[sq] = me;
}

// Result seen by 'me': +1 win, 0 draw, -1 loss. Only meaningful when the game is over.
template <int S>
HD float result_for(const uint8_t *c, uint8_t me) {
    int diff = 0;
    for (int sq = 0; sq < S * S; sq++) {
        if (c[sq] == me) {
            diff += 1;
        } else if (c[sq] != 0) {
            diff -= 1;
        }
    }

    if (diff > 0) {
        return 1.0f;
    }
    if (diff < 0) {
        return -1.0f;
    }
    return 0.0f;
}

// Network input (3 planes of S*S: mine, theirs, my legal moves) and the action mask
// (S*S + 1 entries, the last is pass, legal only when no square is). Returns the legal count.
template <int S>
HD int write_outputs_n(const uint8_t *c, uint8_t me, float *obs, uint8_t *mask) {
    int legal_count = 0;

    for (int sq = 0; sq < S * S; sq++) {
        bool legal = is_legal<S>(c, sq, me);
        obs[sq] = (c[sq] == me) ? 1.0f : 0.0f;
        obs[S * S + sq] = (c[sq] != 0 && c[sq] != me) ? 1.0f : 0.0f;
        obs[2 * S * S + sq] = legal ? 1.0f : 0.0f;
        mask[sq] = legal ? 1 : 0;
        legal_count += legal ? 1 : 0;
    }

    mask[S * S] = (legal_count == 0) ? 1 : 0;
    return legal_count;
}

// Many S x S games in flat arrays, same layout idea as EnvArrays in env.cuh.
struct EnvNArrays {
    int       n;
    uint8_t  *cells;    // [n * S*S]          one byte per square
    int32_t  *side;     // [n]                0 = black to move, 1 = white
    float    *obs;      // [n * 3 * S*S]      network input, seen by the player to move
    uint8_t  *mask;     // [n * (S*S + 1)]    1 where an action is legal
    float    *reward;   // [n]                result of a game that just finished,
                        //                    seen by the player who made the last move
    uint8_t  *status;   // [n]                STATUS_ flags for the last step
};

template <int S>
HD void envn_reset_one(const EnvNArrays &e, int i) {
    uint8_t *c = e.cells + (size_t)i * S * S;
    start_cells<S>(c);
    e.side[i] = 0;
    e.reward[i] = 0.0f;
    e.status[i] = 0;

    write_outputs_n<S>(c, 1, e.obs + (size_t)i * 3 * S * S, e.mask + (size_t)i * (S * S + 1));
}

// Same behaviour as env_step_one in env.cuh.
template <int S>
HD void envn_step_one(const EnvNArrays &e, int i, int action) {
    // Work on a private copy; much faster than touching global memory per square.
    uint8_t board[S * S];
    const uint8_t *g = e.cells + (size_t)i * S * S;
    for (int sq = 0; sq < S * S; sq++) {
        board[sq] = g[sq];
    }
    int side = e.side[i];
    uint8_t me = (uint8_t)(side + 1);
    uint8_t status = 0;

    // An illegal action is replaced by the first legal one and flagged.
    int first = -1;
    for (int sq = 0; sq < S * S && first < 0; sq++) {
        if (is_legal<S>(board, sq, me)) {
            first = sq;
        }
    }
    bool ok;
    if (first < 0) {
        ok = (action == S * S);
    } else {
        ok = (action >= 0 && action < S * S && is_legal<S>(board, action, me));
    }
    if (!ok) {
        if (first < 0) {
            action = S * S;
        } else {
            action = first;
        }
        status |= STATUS_ILLEGAL;
    }

    // The turn always switches, also on a pass.
    if (action != S * S) {
        play_cell<S>(board, action, me);
    }
    side ^= 1;
    uint8_t next = (uint8_t)(side + 1);
    float reward = 0.0f;

    // Game over when neither player can move. The reward is for the player who made the
    // last move, hence the sign flip. Restart in place so the slot keeps producing games.
    float *obs = e.obs + (size_t)i * 3 * S * S;
    uint8_t *mask = e.mask + (size_t)i * (S * S + 1);
    int legal = write_outputs_n<S>(board, next, obs, mask);
    if (legal == 0 && !has_legal<S>(board, 3 - next)) {
        reward = -result_for<S>(board, next);
        status |= STATUS_DONE;
        start_cells<S>(board);
        side = 0;
        write_outputs_n<S>(board, 1, obs, mask);
    }

    uint8_t *out = e.cells + (size_t)i * S * S;
    for (int sq = 0; sq < S * S; sq++) {
        out[sq] = board[sq];
    }
    e.side[i] = side;
    e.reward[i] = reward;
    e.status[i] = status;
}

// CPU versions, shared between threads when built with OpenMP.
template <int S>
static inline void envn_reset_cpu(const EnvNArrays &e) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < e.n; i++) {
        envn_reset_one<S>(e, i);
    }
}
template <int S>
static inline void envn_step_cpu(const EnvNArrays &e, const int32_t *actions) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < e.n; i++) {
        envn_step_one<S>(e, i, actions[i]);
    }
}

// Children for one-move lookahead: the position after one action, rebuilt from the
// parent's input planes (plane 0 = mover, plane 1 = opponent). The child's planes are
// written for the player to move in the child, i.e. the opponent. A finished child gets
// is_term set and term_value = the real result for that player. Works on 8 x 8 too,
// so the bitboard environment uses it as well.
template <int S>
HD void child_one(const float *parent_obs, int action, float *obs, uint8_t *mask,
                  float *term_value, uint8_t *is_term) {
    uint8_t c[S * S];
    for (int sq = 0; sq < S * S; sq++) {
        if (parent_obs[sq] > 0.5f) {
            c[sq] = 1;
        } else if (parent_obs[S * S + sq] > 0.5f) {
            c[sq] = 2;
        } else {
            c[sq] = 0;
        }
    }

    if (action != S * S) {
        play_cell<S>(c, action, 1);
    }
    int legal = write_outputs_n<S>(c, 2, obs, mask);
    bool over = (legal == 0 && !has_legal<S>(c, 1));
    *is_term = over ? 1 : 0;
    *term_value = over ? result_for<S>(c, 2) : 0.0f;
    // Keep one action legal in a finished child so a softmax over its mask stays defined.
    if (over) {
        mask[S * S] = 1;
    }
}

template <int S>
static inline void children_cpu(int k, const float *parents, const int32_t *parent, const int32_t *action,
                                float *obs, uint8_t *mask, float *term, uint8_t *is_term) {
    #pragma omp parallel for schedule(static)
    for (int j = 0; j < k; j++) {
        child_one<S>(parents + (size_t)parent[j] * 3 * S * S, action[j], obs + (size_t)j * 3 * S * S,
                     mask + (size_t)j * (S * S + 1), term + j, is_term + j);
    }
}

// GPU versions: one thread per child or per game, queued on the given stream.
#ifdef __CUDACC__
template <int S>
__global__ void children_kernel(int k, const float *parents, const int32_t *parent, const int32_t *action,
                                float *obs, uint8_t *mask, float *term, uint8_t *is_term) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < k) {
        child_one<S>(parents + (size_t)parent[j] * 3 * S * S, action[j], obs + (size_t)j * 3 * S * S,
                     mask + (size_t)j * (S * S + 1), term + j, is_term + j);
    }
}
template <int S>
static inline void children_gpu(int k, const float *parents, const int32_t *parent, const int32_t *action,
                                float *obs, uint8_t *mask, float *term, uint8_t *is_term,
                                cudaStream_t stream) {
    int blocks = (k + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    children_kernel<S><<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(k, parents, parent, action,
                                                                     obs, mask, term, is_term);
}
#endif

#ifdef __CUDACC__
template <int S>
__global__ void envn_reset_kernel(EnvNArrays e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < e.n) {
        envn_reset_one<S>(e, i);
    }
}
template <int S>
__global__ void envn_step_kernel(EnvNArrays e, const int32_t *actions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < e.n) {
        envn_step_one<S>(e, i, actions[i]);
    }
}
template <int S>
static inline void envn_reset_gpu(const EnvNArrays &e, cudaStream_t stream) {
    int blocks = (e.n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    envn_reset_kernel<S><<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e);
}
template <int S>
static inline void envn_step_gpu(const EnvNArrays &e, const int32_t *actions, cudaStream_t stream) {
    int blocks = (e.n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    envn_step_kernel<S><<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e, actions);
}
#endif
