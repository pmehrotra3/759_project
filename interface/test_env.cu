// ---------------------------------------------------------------------------
// test_env.cu
//
// Checks the step-by-step game environment in env.cuh.
//   On any machine (CPU only):  make test_env_cpu && ./test_env_cpu
//   On Euler (CPU + GPU):       make test_env     && ./test_env
//
// The CPU part checks what one step does in situations we set up by hand.
// The GPU part runs the same games on the GPU and on the CPU from the same
// seed and compares EVERY array after EVERY step, then measures the speed.
// ---------------------------------------------------------------------------
#include <chrono>   // timing the CPU side
#include <cstdio>   // printf
#include <cstdlib>  // exit
#include <cstring>  // memcmp, used to compare whole arrays
#include <vector>   // std::vector, used to own the CPU arrays
#include "env.cuh"  // the code being tested

// Print one check and stop the program at the first failure.
static void check(bool ok, const char *what) {
    if (ok) { printf("  ok    %s\n", what); return; }   // passed: say so and carry on
    printf("  FAIL  %s\n", what);                       // failed: say which check
    exit(1);                                            // and stop with an error code
}

// Owns CPU memory for n games and exposes it as an EnvArrays.
struct HostEnv {
    std::vector<uint64_t> black, white;   // the discs
    std::vector<int32_t>  side;           // who is to move
    std::vector<float>    obs, reward;    // network input and results
    std::vector<uint8_t>  mask, status;   // legal actions and step flags
    EnvArrays e;                          // the same memory, as the pointers env.cuh wants

    explicit HostEnv(int n)                                     // make room for n games
        : black(n), white(n), side(n), obs((size_t)n * OBS_SIZE), reward(n),
          mask((size_t)n * MASK_SIZE), status(n) {              // size every array
        e.n = n;                                                // number of games
        e.black = black.data();                                 // point at the black array
        e.white = white.data();                                 // point at the white array
        e.side = side.data();                                   // point at the side array
        e.obs = obs.data();                                     // point at the obs array
        e.mask = mask.data();                                   // point at the mask array
        e.reward = reward.data();                               // point at the reward array
        e.status = status.data();                               // point at the status array
    }
};

// Put a hand-made position into game i and refresh its outputs.
static void set_position(HostEnv &h, int i, uint64_t black, uint64_t white, int side) {
    h.black[i] = black;                                         // black's discs
    h.white[i] = white;                                         // white's discs
    h.side[i]  = side;                                          // who is to move
    Board b = {black, white, side};                             // the same thing as a Board
    env_write_outputs(b, h.e.obs + (size_t)i * OBS_SIZE, h.e.mask + (size_t)i * MASK_SIZE);   // rewrite obs and mask
}

// Count how many entries of game i's mask are switched on.
static int mask_count(const HostEnv &h, int i) {
    int c = 0;                                                  // running count
    for (int a = 0; a < MASK_SIZE; a++) c += h.mask[(size_t)i * MASK_SIZE + a];   // add up the 0/1 entries
    return c;                                                   // number of legal actions
}

// Add up one obs plane of game i (= how many squares are switched on in it).
static int plane_count(const HostEnv &h, int i, int plane) {
    float c = 0;                                                // running sum
    for (int sq = 0; sq < 64; sq++) c += h.obs[(size_t)i * OBS_SIZE + plane * 64 + sq];   // add the 64 squares
    return (int)c;                                              // the entries are 0 or 1, so this is a count
}

// The lowest-numbered legal action of game i (pass if it has no legal square).
static int first_legal(const HostEnv &h, int i) {
    Board b = {h.black[i], h.white[i], h.side[i]};              // game i as a Board
    uint64_t legal = legal_now(b);                              // squares the player to move can play
    return legal ? lowest_bit(legal) : PASS_ACTION;             // first legal square, or pass
}

// Pick a random legal action for one game: a legal square, or pass if there is none.
// Used by the test to drive the games the same way on the CPU and the GPU.
HD int pick_random_action(uint64_t black, uint64_t white, int side, uint64_t *rng) {
    uint64_t legal = (side == 0) ? legal_moves(black, white)    // black to move
                                 : legal_moves(white, black);   // white to move
    return legal ? random_move(legal, rng) : PASS_ACTION;       // random legal square, or pass
}

// Starting random state for game i, so every game gets its own stream of numbers.
HD uint64_t rng_start(uint64_t seed, int i) {
    return seed ^ ((uint64_t)i * 0xd1b54a32d192ed03ULL);        // mix the game number into the seed
}

// The hand-made situations. Runs entirely on the CPU.
static void cpu_checks() {
    HostEnv h(4);                                               // four games are plenty for these checks
    int32_t act[4];                                             // one action per game

    printf("Check 1: reset\n");                                 // heading
    env_reset_cpu(h.e);                                         // restart every game
    check(h.side[0] == 0 && h.reward[0] == 0.0f && h.status[0] == 0, "black to move, no reward, no flags");   // clean start
    check(mask_count(h, 0) == 4 && h.mask[20] && h.mask[29] && h.mask[34] && h.mask[43],
          "mask has exactly the 4 opening moves");              // e6, f5, c4, d3
    check(h.mask[PASS_ACTION] == 0, "pass is not allowed when there are legal squares");   // pass is off
    check(h.obs[27] == 1.0f && h.obs[36] == 1.0f && plane_count(h, 0, 0) == 2, "plane 0 = the mover's 2 discs");   // black's discs
    check(h.obs[64 + 28] == 1.0f && h.obs[64 + 35] == 1.0f && plane_count(h, 0, 1) == 2, "plane 1 = the other player's 2 discs");   // white's discs
    check(h.obs[128 + 43] == 1.0f && plane_count(h, 0, 2) == 4, "plane 2 = the 4 legal moves");   // same as the mask

    printf("Check 2: one normal step, and one illegal action\n");   // heading
    act[0] = 43; act[1] = 0; act[2] = 20; act[3] = 29;          // game 0 plays d3, game 1 plays an ILLEGAL square
    env_step_cpu(h.e, act);                                     // step all four games
    check(h.side[0] == 1 && h.status[0] == 0 && h.reward[0] == 0.0f, "after d3 it is white's turn, game continues");   // normal step
    check(plane_count(h, 0, 0) == 1 && plane_count(h, 0, 1) == 4, "obs is now seen by white: 1 own disc, 4 of black's");   // perspective flipped
    check(h.status[1] == STATUS_ILLEGAL, "an illegal action is reported in status");   // flagged
    check(h.side[1] == 1 && count_discs(h.black[1]) == 4 && (h.black[1] >> 20) & 1,
          "and the first legal square (20) was played instead");   // board is still valid

    printf("Check 3: passing\n");                               // heading
    set_position(h, 2, 1ULL << 0, 1ULL << 1, 1);                // black on square 0, white on square 1, WHITE to move
    check(mask_count(h, 2) == 1 && h.mask[2 * MASK_SIZE + PASS_ACTION] == 1, "white has no square, so the mask allows only pass");   // forced pass
    act[0] = first_legal(h, 0); act[1] = first_legal(h, 1);     // games 0 and 1 just make some legal move
    act[2] = PASS_ACTION; act[3] = first_legal(h, 3);           // game 2 passes, game 3 makes some legal move
    env_step_cpu(h.e, act);                                     // step
    check(h.side[2] == 0 && h.black[2] == 1ULL && h.white[2] == 2ULL, "a pass switches the turn and moves no discs");   // board untouched
    check(h.status[2] == 0 && h.reward[2] == 0.0f, "a pass is a normal step: no flags, no reward");   // nothing special
    check(mask_count(h, 2) == 1 && h.mask[2 * MASK_SIZE + 2] == 1, "black can now capture by playing square 2");   // black's only move

    printf("Check 4: the end of a game\n");                     // heading
    set_position(h, 0, 0x0000000ffffffffcULL, 0xfffffff000000002ULL, 0);   // one empty square (0), black to move and ahead
    set_position(h, 1, 0x0000000000000004ULL, ~0x0000000000000005ULL, 0);  // one empty square (0), black to move and far behind
    act[0] = 0; act[1] = 0;                                     // both games play the last empty square
    act[2] = first_legal(h, 2); act[3] = first_legal(h, 3);     // games 2 and 3 just make some legal move
    env_step_cpu(h.e, act);                                     // step
    check(h.status[0] == STATUS_DONE && h.reward[0] == 1.0f, "the mover filled the board and won: done, reward +1");   // win for the last mover
    check(h.status[1] == STATUS_DONE && h.reward[1] == -1.0f, "the mover filled the board and lost: done, reward -1");  // loss for the last mover
    Board s = start_position();                                 // what a restarted game must look like
    check(h.black[0] == s.black && h.white[0] == s.white && h.side[0] == 0, "a finished game is restarted from the start position");   // auto-restart
    check(mask_count(h, 0) == 4 && plane_count(h, 0, 0) == 2, "and its mask and obs describe the new game");   // outputs refreshed
}

#ifdef __CUDACC__ // everything in this block only exists when built with nvcc

// Stop with a message if a CUDA call failed.
#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err_), __FILE__, __LINE__);            \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// Owns GPU memory for n games (plus actions and random states) as an EnvArrays.
struct DeviceEnv {
    EnvArrays e;                 // the game arrays, all in GPU memory
    int32_t  *actions = nullptr; // [n] the action each game will play next
    uint64_t *rng     = nullptr; // [n] the random state of each game (used by the test only)

    explicit DeviceEnv(int n) {                                              // make room for n games
        e.n = n;                                                             // number of games
        CUDA_CHECK(cudaMalloc(&e.black,  sizeof(uint64_t) * n));             // black's discs
        CUDA_CHECK(cudaMalloc(&e.white,  sizeof(uint64_t) * n));             // white's discs
        CUDA_CHECK(cudaMalloc(&e.side,   sizeof(int32_t)  * n));             // who is to move
        CUDA_CHECK(cudaMalloc(&e.obs,    sizeof(float) * (size_t)n * OBS_SIZE));     // network input
        CUDA_CHECK(cudaMalloc(&e.mask,   sizeof(uint8_t) * (size_t)n * MASK_SIZE));  // legal actions
        CUDA_CHECK(cudaMalloc(&e.reward, sizeof(float)    * n));             // results
        CUDA_CHECK(cudaMalloc(&e.status, sizeof(uint8_t)  * n));             // step flags
        CUDA_CHECK(cudaMalloc(&actions,  sizeof(int32_t)  * n));             // actions
        CUDA_CHECK(cudaMalloc(&rng,      sizeof(uint64_t) * n));             // random states
    }
    ~DeviceEnv() {                                                           // give all the GPU memory back
        cudaFree(e.black); cudaFree(e.white); cudaFree(e.side);              // board arrays
        cudaFree(e.obs); cudaFree(e.mask); cudaFree(e.reward); cudaFree(e.status);   // output arrays
        cudaFree(actions); cudaFree(rng);                                    // test arrays
    }
};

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

// Copy one GPU array back and compare it byte for byte with the CPU array.
template <typename T>
static bool same_as_host(const T *dev, const std::vector<T> &host, std::vector<T> &scratch) {
    scratch.resize(host.size());                                             // make room for the copy
    CUDA_CHECK(cudaMemcpy(scratch.data(), dev, sizeof(T) * host.size(), cudaMemcpyDeviceToHost));   // GPU -> CPU
    return memcmp(scratch.data(), host.data(), sizeof(T) * host.size()) == 0;   // identical bytes?
}

// Run the same games on GPU and CPU and compare everything after every step.
static void gpu_compare(int n, int steps, uint64_t seed) {
    printf("Check 5: GPU and CPU give identical arrays (%d games, %d steps)\n", n, steps);   // heading
    int blocks = (n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;    // blocks needed to cover every game
    HostEnv h(n);                                                            // the CPU copy of the games
    DeviceEnv d(n);                                                          // the GPU copy of the games
    std::vector<int32_t>  h_actions(n);                                      // CPU actions
    std::vector<uint64_t> h_rng(n);                                          // CPU random states
    for (int i = 0; i < n; i++) h_rng[i] = rng_start(seed, i);               // seed the CPU side
    seed_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.rng, n, seed);          // seed the GPU side the same way
    env_reset_cpu(h.e);                                                      // restart on the CPU
    env_reset_gpu(d.e);                                                      // restart on the GPU

    std::vector<uint64_t> s64; std::vector<int32_t> s32;                     // scratch space for the comparisons
    std::vector<float> sf; std::vector<uint8_t> s8;                          // scratch space for the comparisons
    long long finished = 0, illegal = 0, passes = 0;                         // things we count along the way
    int bad_step = -1;                                                       // first step where something differed
    for (int t = 0; t <= steps && bad_step < 0; t++) {                       // t = 0 compares the reset itself
        if (t > 0) {                                                         // from step 1 on: pick actions and step
            for (int i = 0; i < n; i++)                                      // CPU: pick an action for every game
                h_actions[i] = pick_random_action(h.black[i], h.white[i], h.side[i], &h_rng[i]);   // random legal action
            for (int i = 0; i < n; i++) passes += (h_actions[i] == PASS_ACTION);   // count the passes
            env_step_cpu(h.e, h_actions.data());                             // CPU: step
            pick_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.e, d.actions, d.rng);   // GPU: pick
            env_step_gpu(d.e, d.actions);                                    // GPU: step
            for (int i = 0; i < n; i++) {                                    // count what happened on this step
                finished += (h.status[i] & STATUS_DONE) ? 1 : 0;             // games that ended
                illegal  += (h.status[i] & STATUS_ILLEGAL) ? 1 : 0;          // actions that were replaced
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());                                 // wait for the GPU and check for errors
        bool same = same_as_host(d.e.black, h.black, s64)                    // black's discs
                 && same_as_host(d.e.white, h.white, s64)                    // white's discs
                 && same_as_host(d.e.side, h.side, s32)                      // who is to move
                 && same_as_host(d.e.obs, h.obs, sf)                         // network input
                 && same_as_host(d.e.mask, h.mask, s8)                       // legal actions
                 && same_as_host(d.e.reward, h.reward, sf)                   // results
                 && same_as_host(d.e.status, h.status, s8);                  // step flags
        if (t > 0) same = same && same_as_host(d.actions, h_actions, s32);   // the actions that were played
        if (!same) bad_step = t;                                             // remember the first mismatch
    }
    if (bad_step >= 0) printf("        first difference at step %d\n", bad_step);   // say where it went wrong
    printf("        games finished: %lld, passes played: %lld, illegal actions: %lld\n", finished, passes, illegal);   // what was covered
    check(bad_step < 0, "all 7 arrays and the actions are identical after every step");   // the main result
    check(finished > 0 && passes > 0, "the run covered finished games and passes");       // make sure the hard cases happened
    check(illegal == 0, "no illegal actions were produced");                 // random legal actions are always legal
}

// Measure how many game-steps per second the GPU environment does.
static void gpu_speed(int n, int steps, uint64_t seed) {
    int blocks = (n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;    // blocks needed to cover every game
    DeviceEnv d(n);                                                          // the games, on the GPU
    seed_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.rng, n, seed);          // seed the random states
    env_reset_gpu(d.e);                                                      // restart every game
    pick_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.e, d.actions, d.rng);   // warm-up pick (not timed)
    env_step_gpu(d.e, d.actions);                                            // warm-up step (not timed)
    CUDA_CHECK(cudaDeviceSynchronize());                                     // wait for the warm-up to finish
    cudaEvent_t t0, t1;                                                      // GPU timers
    CUDA_CHECK(cudaEventCreate(&t0));                                        // create the start timer
    CUDA_CHECK(cudaEventCreate(&t1));                                        // create the stop timer
    CUDA_CHECK(cudaEventRecord(t0));                                         // start timing
    for (int t = 0; t < steps; t++) {                                        // the timed loop
        pick_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.e, d.actions, d.rng);   // pick an action per game
        env_step_gpu(d.e, d.actions);                                        // step every game
    }
    CUDA_CHECK(cudaEventRecord(t1));                                         // stop timing
    CUDA_CHECK(cudaEventSynchronize(t1));                                    // wait until the GPU reaches the stop timer
    float ms = 0;                                                            // elapsed time in milliseconds
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));                           // read the elapsed time
    cudaEventDestroy(t0); cudaEventDestroy(t1);                              // tidy up the timers
    double per_sec = (double)n * steps / (ms / 1e3);                         // game-steps per second
    printf("        %8d games x %d steps: %9.3f ms  ->  %.3e game-steps/s  (%.1f us per batched step)\n",
           n, steps, ms, per_sec, 1e3 * ms / steps);                         // one line per batch size
}

// Measure the CPU environment the same way, on one core, for comparison.
static void cpu_speed(int n, int steps, uint64_t seed) {
    HostEnv h(n);                                                            // the games, on the CPU
    std::vector<int32_t>  actions(n);                                        // actions
    std::vector<uint64_t> rng(n);                                            // random states
    for (int i = 0; i < n; i++) rng[i] = rng_start(seed, i);                 // seed
    env_reset_cpu(h.e);                                                      // restart every game
    auto t0 = std::chrono::high_resolution_clock::now();                     // start timing
    for (int t = 0; t < steps; t++) {                                        // the timed loop
        for (int i = 0; i < n; i++)                                          // pick an action per game
            actions[i] = pick_random_action(h.black[i], h.white[i], h.side[i], &rng[i]);   // random legal action
        env_step_cpu(h.e, actions.data());                                   // step every game
    }
    auto t1 = std::chrono::high_resolution_clock::now();                     // stop timing
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();  // elapsed milliseconds
    printf("        %8d games x %d steps: %9.3f ms  ->  %.3e game-steps/s  (CPU, 1 core)\n",
           n, steps, ms, (double)n * steps / (ms / 1e3));                    // same format as the GPU line
}
#endif // end of the GPU-only block

int main() {
    cpu_checks();                                                            // the hand-made situations
#ifdef __CUDACC__ // only when built with nvcc
    int count = 0;                                                           // how many GPUs the machine has
    check(cudaGetDeviceCount(&count) == cudaSuccess && count > 0, "a GPU is available");   // need at least one
    gpu_compare(4096, 400, 759);                                             // compare everything, every step
    printf("Speed (pick a random action + step, per game):\n");              // heading for the timings
    cpu_speed(65536, 50, 759);                                               // one CPU core, for reference
    gpu_speed(4096, 200, 759);                                               // small batch
    gpu_speed(65536, 200, 759);                                              // medium batch
    gpu_speed(1048576, 200, 759);                                            // about one million games
#else             // built with a normal compiler
    printf("Check 5: GPU part skipped (built without CUDA)\n");              // be clear that it did not run
#endif            // end of the choice
    printf("\nALL CHECKS PASSED\n");                                         // reached only if nothing failed
    return 0;                                                                // success
}
