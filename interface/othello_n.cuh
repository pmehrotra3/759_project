#pragma once // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// othello_n.cuh
//
// Othello on an S x S board (S even: 6, 8, 10, 12), for testing how the two
// agents behave when games get longer (10 x 10 lasts about 96 moves, 12 x 12
// about 140). The 8 x 8 engine in othello.cuh stores a board in two 64-bit
// numbers, which cannot hold more than 64 squares; this one stores ONE BYTE
// PER SQUARE instead:  0 = empty, 1 = black, 2 = white.
//
// The rules are exactly the same as on 8 x 8, and so are the conventions:
//   - squares are numbered sq = row * S + col
//   - actions 0 .. S*S-1 place a disc, action S*S is "pass"
//   - black starts on the main diagonal of the centre four squares and moves first
//     (on 8 x 8 that is squares 27 and 36, the same as rules.cuh)
// On 8 x 8 this engine must produce exactly the same games as the bitboard
// engine; test_env_n.py checks that.
//
// The second half of the file is the step-by-step environment (the same job
// as env.cuh, for S x S boards): many games in flat arrays, one action per
// game per step, finished games restart, and every step writes the network
// input planes and the legal-action mask.
// ---------------------------------------------------------------------------
#include <cstddef>    // size_t
#include <cstdint>    // uint8_t, int32_t
#include "env.cuh"    // HD, STATUS_DONE, STATUS_ILLEGAL (shared with the 8 x 8 environment)

// The 8 directions as (row step, column step)
#define NDIRS 8                                           // how many directions there are

// Row step of direction d: right, left, down, up, then the diagonals
HD int dir_row(int d) {
    const int r[8] = {0, 0, 1, -1, 1, 1, -1, -1};         // the row step of each direction
    return r[d];                                          // the one asked for
}

// Column step of direction d (the matching column steps)
HD int dir_col(int d) {
    const int c[8] = {1, -1, 0, 0, 1, -1, 1, -1};         // the column step of each direction
    return c[d];                                          // the one asked for
}

// ---------------------------------------------------------------------------
// The rules, for one board stored as S*S bytes
// ---------------------------------------------------------------------------

// Put the four starting discs on an empty board.
template <int S>
HD void start_cells(uint8_t *c) {
    for (int sq = 0; sq < S * S; sq++) {              // every square
        c[sq] = 0;                                    // empty
    }

    int h = S / 2;                                    // the centre
    c[(h - 1) * S + (h - 1)] = 1;                     // black, top-left of the centre four
    c[h * S + h] = 1;                                 // black, bottom-right of the centre four
    c[(h - 1) * S + h] = 2;                           // white, top-right of the centre four
    c[h * S + (h - 1)] = 2;                           // white, bottom-left of the centre four
}

// Would 'me' playing on empty square (row, col) flip anything in direction d?
// Returns how many discs would flip in that direction (0 = none).
template <int S>
HD int flips_in_dir(const uint8_t *c, int row, int col, int d, uint8_t me) {
    uint8_t opp = 3 - me;                             // the other player's colour (1 <-> 2)
    int r = row + dir_row(d), k = col + dir_col(d);   // the first square in that direction
    int count = 0;                                    // opponent discs passed so far

    // Walk over the opponent's discs while we stay on the board
    while (r >= 0 && r < S && k >= 0 && k < S && c[r * S + k] == opp) {
        count++;                                      // one more that would flip
        r += dir_row(d);                              // keep walking
        k += dir_col(d);                              // in the same direction
    }

    // The line ends on our disc (and is still on the board): those discs flip
    if (count > 0 && r >= 0 && r < S && k >= 0 && k < S && c[r * S + k] == me) {
        return count;                                 // how many
    }
    // Ran off the board, hit an empty square, or nothing to flip
    return 0;
}

// Is it legal for 'me' to play on square sq?
template <int S>
HD bool is_legal(const uint8_t *c, int sq, uint8_t me) {
    if (c[sq] != 0) {                                 // the square is taken
        return false;                                 // the square must be empty
    }

    int row = sq / S, col = sq % S;                   // its row and column
    for (int d = 0; d < NDIRS; d++) {                 // try every direction
        if (flips_in_dir<S>(c, row, col, d, me)) {    // something flips that way
            return true;                              // one flip is enough
        }
    }
    return false;                                     // flips nothing: not legal
}

// Does 'me' have any legal square at all?
template <int S>
HD bool has_legal(const uint8_t *c, uint8_t me) {
    for (int sq = 0; sq < S * S; sq++) {              // every square
        if (is_legal<S>(c, sq, me)) {                 // this one is legal
            return true;                              // found one
        }
    }
    return false;                                     // none
}

// Play square sq for 'me' (assumed legal): place the disc and flip the captured lines.
template <int S>
HD void play_cell(uint8_t *c, int sq, uint8_t me) {
    int row = sq / S, col = sq % S;                   // its row and column

    for (int d = 0; d < NDIRS; d++) {                 // every direction
        int n = flips_in_dir<S>(c, row, col, d, me);  // how many discs flip that way
        int r = row, k = col;                         // start at the new disc
        for (int i = 0; i < n; i++) {                 // flip them one by one
            r += dir_row(d);                          // next square in that direction
            k += dir_col(d);                          // (both coordinates)
            c[r * S + k] = me;                        // it becomes ours
        }
    }

    c[sq] = me;                                       // and place the new disc
}

// Result seen by 'me' (only meaningful when the game is over): +1 win, 0 draw, -1 loss.
template <int S>
HD float result_for(const uint8_t *c, uint8_t me) {
    int diff = 0;                                     // my discs minus theirs
    for (int sq = 0; sq < S * S; sq++) {              // every square
        if (c[sq] == me) {                            // one of mine
            diff += 1;                                // +1 for mine
        } else if (c[sq] != 0) {                      // one of theirs
            diff -= 1;                                // -1 for theirs
        }
    }

    if (diff > 0) {                                   // I have more discs
        return 1.0f;                                  // a win
    }
    if (diff < 0) {                                   // I have fewer discs
        return -1.0f;                                 // a loss
    }
    return 0.0f;                                      // equal: a draw
}

// Write one game's network input (3 planes of S*S: mine, theirs, my legal moves) and
// its legal-action mask (S*S + 1 entries, the last one is pass). Returns how many squares are legal.
template <int S>
HD int write_outputs_n(const uint8_t *c, uint8_t me, float *obs, uint8_t *mask) {
    int legal_count = 0;                              // legal squares found

    for (int sq = 0; sq < S * S; sq++) {              // every square
        bool legal = is_legal<S>(c, sq, me);          // can I play here?
        obs[sq] = (c[sq] == me) ? 1.0f : 0.0f;                        // plane 0: my discs
        obs[S * S + sq] = (c[sq] != 0 && c[sq] != me) ? 1.0f : 0.0f;  // plane 1: their discs
        obs[2 * S * S + sq] = legal ? 1.0f : 0.0f;                    // plane 2: my legal moves
        mask[sq] = legal ? 1 : 0;                     // the same, as the action mask
        legal_count += legal ? 1 : 0;                 // count it
    }

    mask[S * S] = (legal_count == 0) ? 1 : 0;         // pass is allowed only when no square is
    return legal_count;                               // for the caller's game-over test
}

// ---------------------------------------------------------------------------
// The environment: many S x S games in flat arrays
// ---------------------------------------------------------------------------
struct EnvNArrays {
    int       n;        // how many games
    uint8_t  *cells;    // [n * S*S]          the boards, one byte per square
    int32_t  *side;     // [n]                who is to move: 0 = black, 1 = white
    float    *obs;      // [n * 3 * S*S]      network input, seen by the player to move
    uint8_t  *mask;     // [n * (S*S + 1)]    1 where an action is legal
    float    *reward;   // [n]                result of a game that just finished,
                        //                    seen by the player who made the last move
    uint8_t  *status;   // [n]                STATUS_ flags for what happened on the last step
};

// Put game i at the start position and write its outputs.
template <int S>
HD void envn_reset_one(const EnvNArrays &e, int i) {
    uint8_t *c = e.cells + (size_t)i * S * S;         // this game's board
    start_cells<S>(c);                                // the four starting discs
    e.side[i] = 0;                                    // black to move
    e.reward[i] = 0.0f;                               // nothing has finished yet
    e.status[i] = 0;                                  // nothing has happened yet

    // The obs and mask rows for black, who moves first
    write_outputs_n<S>(c, 1, e.obs + (size_t)i * 3 * S * S, e.mask + (size_t)i * (S * S + 1));
}

// Move game i forward by one action (same behaviour as env_step_one in env.cuh).
template <int S>
HD void envn_step_one(const EnvNArrays &e, int i, int action) {
    // A private copy of the board (faster than working in global memory)
    uint8_t board[S * S];
    const uint8_t *g = e.cells + (size_t)i * S * S;   // this game's board in the shared arrays
    for (int sq = 0; sq < S * S; sq++) {              // every square
        board[sq] = g[sq];                            // copy it in
    }
    int side = e.side[i];                             // who is to move
    uint8_t me = (uint8_t)(side + 1);                 // their colour: 1 = black, 2 = white
    uint8_t status = 0;                               // flags for this step

    // ---- make sure the action is legal (a bad action can never corrupt a board) ----
    int first = -1;                                   // the lowest legal square, if any
    for (int sq = 0; sq < S * S && first < 0; sq++) { // scan until one is found
        if (is_legal<S>(board, sq, me)) {             // this square is legal
            first = sq;                               // remember it
        }
    }
    bool ok;                                          // is the given action allowed?
    if (first < 0) {                                  // no legal square
        ok = (action == S * S);                       // only a pass is allowed
    } else {                                          // there are legal squares
        ok = (action >= 0 && action < S * S && is_legal<S>(board, action, me));   // it must be one of them
    }
    if (!ok) {                                        // not legal
        if (first < 0) {                              // nothing to play
            action = S * S;                           // play pass instead
        } else {                                      // there is something to play
            action = first;                           // play the first legal square instead
        }
        status |= STATUS_ILLEGAL;                     // and report it
    }

    // ---- play it ----
    if (action != S * S) {                            // a real move (a pass changes nothing)
        play_cell<S>(board, action, me);              // place the disc and flip
    }
    side ^= 1;                                        // the turn always switches
    uint8_t next = (uint8_t)(side + 1);               // the new player to move
    float reward = 0.0f;                              // stays 0 unless the game just ended

    // ---- outputs for the new mover, and the game-over test ----
    float *obs = e.obs + (size_t)i * 3 * S * S;       // this game's network input
    uint8_t *mask = e.mask + (size_t)i * (S * S + 1); // this game's legal mask
    int legal = write_outputs_n<S>(board, next, obs, mask);   // the new mover's legal squares
    if (legal == 0 && !has_legal<S>(board, 3 - next)) {       // neither player can move: game over
        // Seen by the player who made the last move (the other one)
        reward = -result_for<S>(board, next);
        status |= STATUS_DONE;                        // tell the caller the game finished
        start_cells<S>(board);                        // restart straight away
        side = 0;                                     // black to move in the new game
        write_outputs_n<S>(board, 1, obs, mask);      // outputs for the new game
    }

    // ---- store the new state ----
    uint8_t *out = e.cells + (size_t)i * S * S;       // this game's board in the shared arrays
    for (int sq = 0; sq < S * S; sq++) {              // every square
        out[sq] = board[sq];                          // copy it back
    }
    e.side[i] = side;                                 // who is to move
    e.reward[i] = reward;                             // the result (0 if still playing)
    e.status[i] = status;                             // the flags
}

// CPU versions: one loop over the games (shared between CPU threads when built with OpenMP)
template <int S>
static inline void envn_reset_cpu(const EnvNArrays &e) {
    #pragma omp parallel for schedule(static)         // games are independent
    for (int i = 0; i < e.n; i++) {                   // every game
        envn_reset_one<S>(e, i);                      // restart it
    }
}
// Step every game by its action, the same way.
template <int S>
static inline void envn_step_cpu(const EnvNArrays &e, const int32_t *actions) {
    #pragma omp parallel for schedule(static)         // games are independent
    for (int i = 0; i < e.n; i++) {                   // every game
        envn_step_one<S>(e, i, actions[i]);           // step it
    }
}

// ---------------------------------------------------------------------------
// Children: the position after each legal move, for one-move lookahead.
// Each child is described by (parent row, action). The parent is given as
// network input (plane 0 = the mover's discs, plane 1 = the other player's).
// The child's network input is written from the point of view of the player
// to move in the child (the opponent). If the child is a finished game,
// is_term is set and term_value holds the real result, seen by that player.
// Works the same on 8 x 8 boards, so the bitboard environment can use it too.
// ---------------------------------------------------------------------------
template <int S>
HD void child_one(const float *parent_obs, int action, float *obs, uint8_t *mask,
                  float *term_value, uint8_t *is_term) {
    uint8_t c[S * S];                                 // the board, one byte per square
    for (int sq = 0; sq < S * S; sq++) {              // rebuild it from the parent's input planes
        if (parent_obs[sq] > 0.5f) {                  // plane 0 is on
            c[sq] = 1;                                // 1 = the parent's mover
        } else if (parent_obs[S * S + sq] > 0.5f) {   // plane 1 is on
            c[sq] = 2;                                // 2 = the other player
        } else {                                      // neither plane is on
            c[sq] = 0;                                // empty
        }
    }

    if (action != S * S) {                            // a real move (a pass changes nothing)
        play_cell<S>(c, action, 1);                   // play it for the parent's mover
    }
    // The child's input, seen by the other player (now to move)
    int legal = write_outputs_n<S>(c, 2, obs, mask);
    bool over = (legal == 0 && !has_legal<S>(c, 1));  // neither player can move: the game is over
    *is_term = over ? 1 : 0;                          // report it
    *term_value = over ? result_for<S>(c, 2) : 0.0f;  // the real result, seen by the child's mover
    if (over) {                                       // a finished game
        // Keep one action "legal" so a network's softmax stays defined
        mask[S * S] = 1;
    }
}

// CPU version: one loop over the children.
template <int S>
static inline void children_cpu(int k, const float *parents, const int32_t *parent, const int32_t *action,
                                float *obs, uint8_t *mask, float *term, uint8_t *is_term) {
    #pragma omp parallel for schedule(static)         // children are independent
    for (int j = 0; j < k; j++) {                     // every child
        // Build it: its parent's planes in, its row in every output
        child_one<S>(parents + (size_t)parent[j] * 3 * S * S, action[j], obs + (size_t)j * 3 * S * S,
                     mask + (size_t)j * (S * S + 1), term + j, is_term + j);
    }
}

#ifdef __CUDACC__ // GPU versions: one thread per game (only when built with nvcc)
// Kernel: thread j builds child j.
template <int S>
__global__ void children_kernel(int k, const float *parents, const int32_t *parent, const int32_t *action,
                                float *obs, uint8_t *mask, float *term, uint8_t *is_term) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;    // which child this thread owns
    if (j < k) {                                      // threads past the end do nothing
        // Build it: its parent's planes in, its row in every output
        child_one<S>(parents + (size_t)parent[j] * 3 * S * S, action[j], obs + (size_t)j * 3 * S * S,
                     mask + (size_t)j * (S * S + 1), term + j, is_term + j);
    }
}
// Build every child on the GPU, queued on 'stream'.
template <int S>
static inline void children_gpu(int k, const float *parents, const int32_t *parent, const int32_t *action,
                                float *obs, uint8_t *mask, float *term, uint8_t *is_term,
                                cudaStream_t stream) {
    int blocks = (k + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;   // enough blocks for every child
    // One thread per child
    children_kernel<S><<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(k, parents, parent, action,
                                                                     obs, mask, term, is_term);
}
#endif // end of the children GPU block

#ifdef __CUDACC__ // GPU versions: one thread per game (only when built with nvcc)
// Kernel: thread i restarts game i.
template <int S>
__global__ void envn_reset_kernel(EnvNArrays e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;    // which game this thread owns
    if (i < e.n) {                                    // threads past the end do nothing
        envn_reset_one<S>(e, i);                      // restart it
    }
}
// Kernel: thread i moves game i forward by actions[i].
template <int S>
__global__ void envn_step_kernel(EnvNArrays e, const int32_t *actions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;    // which game this thread owns
    if (i < e.n) {                                    // threads past the end do nothing
        envn_step_one<S>(e, i, actions[i]);           // step it
    }
}
// Restart every game on the GPU, queued on 'stream'.
template <int S>
static inline void envn_reset_gpu(const EnvNArrays &e, cudaStream_t stream) {
    int blocks = (e.n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;   // enough blocks for every game
    envn_reset_kernel<S><<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e);   // one thread per game
}
// Step every game on the GPU, queued on 'stream'.
template <int S>
static inline void envn_step_gpu(const EnvNArrays &e, const int32_t *actions, cudaStream_t stream) {
    int blocks = (e.n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;   // enough blocks for every game
    envn_step_kernel<S><<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e, actions);   // one thread per game
}
#endif // end of the GPU-only block
