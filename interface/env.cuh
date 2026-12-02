#pragma once // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// env.cuh
//
// The step-by-step game environment: many Othello games played side by side,
// ONE action per game per step. This is what self-play training talks to:
//
//     reset            -> every game is at the start position
//     repeat:
//         the network looks at obs + mask and picks one action per game
//         step(actions) -> every game moves forward by that one action
//
// All the state lives in flat arrays (one entry, or one row, per game), so a
// GPU thread can own game i and touch only index i of every array. No thread
// ever touches another thread's game, so no locks are needed.
//
// What one step does for game i:
//   1. plays actions[i] (0..63 = a square, 64 = pass)
//   2. if the game is now over: stores the result in reward[i], sets
//      status[i], and restarts the game from the start position
//   3. writes the legal-move mask and the network input planes for the new
//      position, ready for the next forward pass
//
// Passing: when the player to move has no legal square, the mask has only
// PASS_ACTION switched on, so the network "chooses" pass like any other
// action. A pass is a normal step: the turn changes and nothing else does.
//
// The per-game functions are HD, so the CPU version and the GPU kernel run
// exactly the same code and give exactly the same arrays.
// ---------------------------------------------------------------------------
#include <cstddef>   // this gives us size_t (an integer big enough to index any array)
#include "rules.cuh" // start position, legal moves, game over, apply_action

// ---------------------------------------------------------------------------
// Sizes of the per-game rows
// ---------------------------------------------------------------------------
#define OBS_PLANES 3                   // network input planes: my discs, their discs, my legal moves
#define OBS_SIZE   (OBS_PLANES * 64)   // numbers per game in obs: 3 planes of 8 x 8 squares
#define MASK_SIZE  NUM_ACTIONS         // numbers per game in mask: one per action (64 squares + pass)

// ---------------------------------------------------------------------------
// Meaning of status[i] after a step (the two values can be added together)
// ---------------------------------------------------------------------------
#define STATUS_DONE    1   // the game finished on this step and was restarted
#define STATUS_ILLEGAL 2   // the action given was not legal, a legal one was played instead

// ---------------------------------------------------------------------------
// The arrays that hold all the games. The pointers can point at CPU memory or
// at GPU memory; the functions below say which kind they expect.
// ---------------------------------------------------------------------------
struct EnvArrays {
    int       n;        // how many games there are
    uint64_t *black;    // [n]            black's discs in each game
    uint64_t *white;    // [n]            white's discs in each game
    int32_t  *side;     // [n]            who is to move: 0 = black, 1 = white
    float    *obs;      // [n * OBS_SIZE] network input, seen by the player to move
    uint8_t  *mask;     // [n * MASK_SIZE] 1 where an action is legal, 0 where it is not
    float    *reward;   // [n]            result of a game that just finished, seen by the
                        //                player who made the last action (+1 win, 0 draw, -1 loss);
                        //                0 while the game is still going
    uint8_t  *status;   // [n]            STATUS_ flags for what happened on the last step
};

// ---------------------------------------------------------------------------
// Per-game building blocks (same code on CPU and GPU)
// ---------------------------------------------------------------------------

// Write the mask row and the obs row for one game from its board.
HD void env_write_outputs(const Board &b, float *obs, uint8_t *mask) {
    uint64_t me    = (b.side == 0) ? b.black : b.white;   // discs of the player to move
    uint64_t opp   = (b.side == 0) ? b.white : b.black;   // discs of the other player
    uint64_t legal = legal_moves(me, opp);                // squares the player to move can play

    for (int sq = 0; sq < 64; sq++) {                     // go through all 64 squares
        float m = (float)((me    >> sq) & 1);             // 1 if my disc is on this square
        float o = (float)((opp   >> sq) & 1);             // 1 if their disc is on this square
        float l = (float)((legal >> sq) & 1);             // 1 if I can play on this square
        obs[sq]       = m;                                // plane 0: my discs
        obs[64 + sq]  = o;                                // plane 1: their discs
        obs[128 + sq] = l;                                // plane 2: my legal moves
        mask[sq]      = (uint8_t)((legal >> sq) & 1);     // the same legal bit, as the action mask
    }

    // Pass is allowed only when there is no legal square
    mask[PASS_ACTION] = (legal == 0) ? 1 : 0;
}

// Put game i at the start position and write its outputs.
HD void env_reset_one(const EnvArrays &e, int i) {
    Board b = start_position();                           // the standard start
    e.black[i]  = b.black;                                // store black's discs
    e.white[i]  = b.white;                                // store white's discs
    e.side[i]   = b.side;                                 // store who is to move
    e.reward[i] = 0.0f;                                   // nothing has finished yet
    e.status[i] = 0;                                      // nothing has happened yet

    // The obs and mask rows of game i
    env_write_outputs(b, e.obs + (size_t)i * OBS_SIZE, e.mask + (size_t)i * MASK_SIZE);
}

// Move game i forward by one action.
HD void env_step_one(const EnvArrays &e, int i, int action) {
    Board b;                                              // load game i into a local board
    b.black = e.black[i];                                 // black's discs
    b.white = e.white[i];                                 // white's discs
    b.side  = e.side[i];                                  // who is to move
    uint8_t status = 0;                                   // flags for what happens on this step

    // ---- make sure the action is legal, so a bad action can never corrupt a board ----
    uint64_t legal = legal_now(b);                        // squares the player to move can play
    bool ok;                                              // is the given action allowed?
    if (legal == 0) {                                     // no legal square
        ok = (action == PASS_ACTION);                     // only a pass is allowed
    } else {                                              // there are legal squares
        ok = (action >= 0 && action < 64 && ((legal >> action) & 1));   // it must be one of them
    }
    if (!ok) {                                            // the action was not legal
        if (legal == 0) {                                 // nothing to play
            action = PASS_ACTION;                         // play pass instead
        } else {                                          // there is something to play
            action = lowest_bit(legal);                   // play the first legal square instead
        }
        status |= STATUS_ILLEGAL;                         // and report it so the caller can notice
    }

    // ---- play it ----
    b = apply_action(b, action);                          // place the disc (or pass); the turn switches
    float reward = 0.0f;                                  // stays 0 unless the game just ended

    // ---- if the game is over: record the result and start a new game ----
    if (is_game_over(b)) {                                // neither player can move any more
        // The mover is now the OTHER player, so flip the sign
        reward = -result_for_side_to_move(b);
        status |= STATUS_DONE;                            // tell the caller this game finished
        // Restart straight away so this slot keeps producing games
        b = start_position();
    }

    // ---- store the new state and the outputs for the next forward pass ----
    e.black[i]  = b.black;                                // store black's discs
    e.white[i]  = b.white;                                // store white's discs
    e.side[i]   = b.side;                                 // store who is to move
    e.reward[i] = reward;                                 // store the result (0 if still playing)
    e.status[i] = status;                                 // store the flags
    // The obs and mask rows of game i
    env_write_outputs(b, e.obs + (size_t)i * OBS_SIZE, e.mask + (size_t)i * MASK_SIZE);
}

// ---------------------------------------------------------------------------
// CPU version: the arrays are in normal memory, one loop over the games
// Built with OpenMP (-fopenmp) the loop is shared between CPU threads; the
// number of threads is set with OMP_NUM_THREADS or omp_set_num_threads().
// Built without OpenMP the pragma is ignored and one thread does everything.
// ---------------------------------------------------------------------------

// Restart every game. All pointers in e must be CPU memory.
static inline void env_reset_cpu(const EnvArrays &e) {
    // With OpenMP: split the games over the CPU threads (games never touch each other)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < e.n; i++) {                       // one game after another on each thread
        env_reset_one(e, i);                              // restart it
    }
}

// Step every game by its action. All pointers must be CPU memory.
static inline void env_step_cpu(const EnvArrays &e, const int32_t *actions) {
    // With OpenMP: split the games over the CPU threads (games never touch each other)
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < e.n; i++) {                       // one game after another on each thread
        env_step_one(e, i, actions[i]);                   // step it
    }
}

// ---------------------------------------------------------------------------
// GPU version: the arrays are in GPU memory, one thread per game
// ---------------------------------------------------------------------------
#ifdef __CUDACC__ // everything in this block only exists when built with nvcc
#include <cuda_runtime.h> // cudaStream_t and the CUDA error type

#define ENV_THREADS_PER_BLOCK 256 // how many games each block of GPU threads handles

// Kernel: thread i restarts game i.
__global__ void env_reset_kernel(EnvArrays e) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;        // which game this thread owns
    if (i < e.n) {                                        // threads past the end do nothing
        env_reset_one(e, i);                              // restart it
    }
}

// Kernel: thread i moves game i forward by actions[i].
__global__ void env_step_kernel(EnvArrays e, const int32_t *actions) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;        // which game this thread owns
    if (i < e.n) {                                        // threads past the end do nothing
        env_step_one(e, i, actions[i]);                   // step it
    }
}

// Restart every game on the GPU. All pointers in e must be GPU memory.
// The call returns as soon as the kernel is queued on 'stream' (0 = the default stream).
static inline void env_reset_gpu(const EnvArrays &e, cudaStream_t stream = 0) {
    // Enough blocks to cover every game
    int blocks = (e.n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    env_reset_kernel<<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e);        // one thread per game
}

// Step every game on the GPU. All pointers, including actions, must be GPU memory.
// The call returns as soon as the kernel is queued on 'stream' (0 = the default stream).
static inline void env_step_gpu(const EnvArrays &e, const int32_t *actions, cudaStream_t stream = 0) {
    // Enough blocks to cover every game
    int blocks = (e.n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    env_step_kernel<<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e, actions);   // one thread per game
}
#endif // end of the GPU-only block
