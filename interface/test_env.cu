// test_env.cu
//
// Checks the step environment in env.cuh: hand-made situations on the CPU, then
// (with nvcc) the same games on GPU and CPU with every array compared after
// every step, plus timings.
//   On any machine (CPU only):  make test_env_cpu && ./test_env_cpu
//   On Euler (CPU + GPU):       make test_env     && ./test_env
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "random_player.cuh"

// Print one check and stop at the first failure.
static void check(bool ok, const char *what) {
    if (ok) {
        printf("  ok    %s\n", what);
        return;
    }
    printf("  FAIL  %s\n", what);
    exit(1);
}

// CPU memory for n games, exposed as the EnvArrays pointers env.cuh wants.
struct HostEnv {
    std::vector<uint64_t> black, white;
    std::vector<int32_t>  side;
    std::vector<float>    obs, reward;
    std::vector<uint8_t>  mask, status;
    EnvArrays e;

    explicit HostEnv(int n)
        : black(n), white(n), side(n), obs((size_t)n * OBS_SIZE), reward(n),
          mask((size_t)n * MASK_SIZE), status(n) {
        e.n = n;
        e.black = black.data();
        e.white = white.data();
        e.side = side.data();
        e.obs = obs.data();
        e.mask = mask.data();
        e.reward = reward.data();
        e.status = status.data();
    }
};

// Put a hand-made position into game i and refresh its obs and mask rows.
static void set_position(HostEnv &h, int i, uint64_t black, uint64_t white, int side) {
    h.black[i] = black;
    h.white[i] = white;
    h.side[i]  = side;
    Board b = {black, white, side};
    env_write_outputs(b, h.e.obs + (size_t)i * OBS_SIZE, h.e.mask + (size_t)i * MASK_SIZE);
}

static int mask_count(const HostEnv &h, int i) {
    int c = 0;
    for (int a = 0; a < MASK_SIZE; a++) {
        c += h.mask[(size_t)i * MASK_SIZE + a];
    }
    return c;
}

// Number of squares switched on in one obs plane of game i.
static int plane_count(const HostEnv &h, int i, int plane) {
    float c = 0;
    for (int sq = 0; sq < 64; sq++) {
        c += h.obs[(size_t)i * OBS_SIZE + plane * 64 + sq];
    }
    return (int)c;
}

// Lowest legal action of game i, or pass if it has none.
static int first_legal(const HostEnv &h, int i) {
    Board b = {h.black[i], h.white[i], h.side[i]};
    uint64_t legal = legal_now(b);
    if (legal) {
        return lowest_bit(legal);
    }
    return PASS_ACTION;
}

static void cpu_checks() {
    HostEnv h(4);
    int32_t act[4];

    printf("Check 1: reset\n");
    env_reset_cpu(h.e);
    check(h.side[0] == 0 && h.reward[0] == 0.0f && h.status[0] == 0, "black to move, no reward, no flags");
    check(mask_count(h, 0) == 4 && h.mask[20] && h.mask[29] && h.mask[34] && h.mask[43],
          "mask has exactly the 4 opening moves");
    check(h.mask[PASS_ACTION] == 0, "pass is not allowed when there are legal squares");
    check(h.obs[27] == 1.0f && h.obs[36] == 1.0f && plane_count(h, 0, 0) == 2,
          "plane 0 = the mover's 2 discs");
    check(h.obs[64 + 28] == 1.0f && h.obs[64 + 35] == 1.0f && plane_count(h, 0, 1) == 2,
          "plane 1 = the other player's 2 discs");
    check(h.obs[128 + 43] == 1.0f && plane_count(h, 0, 2) == 4, "plane 2 = the 4 legal moves");

    // Game 1 plays an illegal square on purpose; the first legal one (20) must be played instead.
    printf("Check 2: one normal step, and one illegal action\n");
    act[0] = 43;
    act[1] = 0;
    act[2] = 20;
    act[3] = 29;
    env_step_cpu(h.e, act);
    check(h.side[0] == 1 && h.status[0] == 0 && h.reward[0] == 0.0f,
          "after d3 it is white's turn, game continues");
    check(plane_count(h, 0, 0) == 1 && plane_count(h, 0, 1) == 4,
          "obs is now seen by white: 1 own disc, 4 of black's");
    check(h.status[1] == STATUS_ILLEGAL, "an illegal action is reported in status");
    check(h.side[1] == 1 && count_discs(h.black[1]) == 4 && (h.black[1] >> 20) & 1,
          "and the first legal square (20) was played instead");

    // Black on square 0, white on square 1, white to move: white has nothing to capture.
    printf("Check 3: passing\n");
    set_position(h, 2, 1ULL << 0, 1ULL << 1, 1);
    check(mask_count(h, 2) == 1 && h.mask[2 * MASK_SIZE + PASS_ACTION] == 1,
          "white has no square, so the mask allows only pass");
    act[0] = first_legal(h, 0);
    act[1] = first_legal(h, 1);
    act[2] = PASS_ACTION;
    act[3] = first_legal(h, 3);
    env_step_cpu(h.e, act);
    check(h.side[2] == 0 && h.black[2] == 1ULL && h.white[2] == 2ULL,
          "a pass switches the turn and moves no discs");
    check(h.status[2] == 0 && h.reward[2] == 0.0f, "a pass is a normal step: no flags, no reward");
    check(mask_count(h, 2) == 1 && h.mask[2 * MASK_SIZE + 2] == 1,
          "black can now capture by playing square 2");

    // One empty square (0) left, black to move: ahead in game 0, far behind in game 1.
    printf("Check 4: the end of a game\n");
    set_position(h, 0, 0x0000000ffffffffcULL, 0xfffffff000000002ULL, 0);
    set_position(h, 1, 0x0000000000000004ULL, ~0x0000000000000005ULL, 0);
    act[0] = 0;
    act[1] = 0;
    act[2] = first_legal(h, 2);
    act[3] = first_legal(h, 3);
    env_step_cpu(h.e, act);
    check(h.status[0] == STATUS_DONE && h.reward[0] == 1.0f,
          "the mover filled the board and won: done, reward +1");
    check(h.status[1] == STATUS_DONE && h.reward[1] == -1.0f,
          "the mover filled the board and lost: done, reward -1");
    Board s = start_position();
    check(h.black[0] == s.black && h.white[0] == s.white && h.side[0] == 0,
          "a finished game is restarted from the start position");
    check(mask_count(h, 0) == 4 && plane_count(h, 0, 0) == 2, "and its mask and obs describe the new game");
}

#ifdef __CUDACC__

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err_), __FILE__, __LINE__);            \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// GPU memory for n games, plus the actions and per-game random states the test needs.
struct DeviceEnv {
    EnvArrays e;
    int32_t  *actions = nullptr;
    uint64_t *rng     = nullptr;

    explicit DeviceEnv(int n) {
        e.n = n;
        CUDA_CHECK(cudaMalloc(&e.black,  sizeof(uint64_t) * n));
        CUDA_CHECK(cudaMalloc(&e.white,  sizeof(uint64_t) * n));
        CUDA_CHECK(cudaMalloc(&e.side,   sizeof(int32_t)  * n));
        CUDA_CHECK(cudaMalloc(&e.obs,    sizeof(float) * (size_t)n * OBS_SIZE));
        CUDA_CHECK(cudaMalloc(&e.mask,   sizeof(uint8_t) * (size_t)n * MASK_SIZE));
        CUDA_CHECK(cudaMalloc(&e.reward, sizeof(float)    * n));
        CUDA_CHECK(cudaMalloc(&e.status, sizeof(uint8_t)  * n));
        CUDA_CHECK(cudaMalloc(&actions,  sizeof(int32_t)  * n));
        CUDA_CHECK(cudaMalloc(&rng,      sizeof(uint64_t) * n));
    }
    ~DeviceEnv() {
        cudaFree(e.black);
        cudaFree(e.white);
        cudaFree(e.side);
        cudaFree(e.obs);
        cudaFree(e.mask);
        cudaFree(e.reward);
        cudaFree(e.status);
        cudaFree(actions);
        cudaFree(rng);
    }
};

// Copy one GPU array back and compare it byte for byte with the CPU array.
template <typename T>
static bool same_as_host(const T *dev, const std::vector<T> &host, std::vector<T> &scratch) {
    scratch.resize(host.size());
    CUDA_CHECK(cudaMemcpy(scratch.data(), dev, sizeof(T) * host.size(), cudaMemcpyDeviceToHost));
    return memcmp(scratch.data(), host.data(), sizeof(T) * host.size()) == 0;
}

// Same seed on both sides, so the actions and every array must agree after every step.
static void gpu_compare(int n, int steps, uint64_t seed) {
    printf("Check 5: GPU and CPU give identical arrays (%d games, %d steps)\n", n, steps);
    int blocks = (n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    HostEnv h(n);
    DeviceEnv d(n);
    std::vector<int32_t>  h_actions(n);
    std::vector<uint64_t> h_rng(n);
    for (int i = 0; i < n; i++) {
        h_rng[i] = rng_start(seed, i);
    }
    seed_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.rng, n, seed);
    env_reset_cpu(h.e);
    env_reset_gpu(d.e);

    // Scratch space per element type for the copies back.
    std::vector<uint64_t> s64;
    std::vector<int32_t> s32;
    std::vector<float> sf;
    std::vector<uint8_t> s8;
    long long finished = 0, illegal = 0, passes = 0;
    int bad_step = -1;

    // t = 0 compares the reset itself.
    for (int t = 0; t <= steps && bad_step < 0; t++) {
        if (t > 0) {
            for (int i = 0; i < n; i++) {
                h_actions[i] = pick_random_action(h.black[i], h.white[i], h.side[i], &h_rng[i]);
            }
            for (int i = 0; i < n; i++) {
                passes += (h_actions[i] == PASS_ACTION);
            }
            env_step_cpu(h.e, h_actions.data());
            pick_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.e, d.actions, d.rng);
            env_step_gpu(d.e, d.actions);
            for (int i = 0; i < n; i++) {
                finished += (h.status[i] & STATUS_DONE) ? 1 : 0;
                illegal  += (h.status[i] & STATUS_ILLEGAL) ? 1 : 0;
            }
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        bool same = same_as_host(d.e.black, h.black, s64)
                 && same_as_host(d.e.white, h.white, s64)
                 && same_as_host(d.e.side, h.side, s32)
                 && same_as_host(d.e.obs, h.obs, sf)
                 && same_as_host(d.e.mask, h.mask, s8)
                 && same_as_host(d.e.reward, h.reward, sf)
                 && same_as_host(d.e.status, h.status, s8);
        if (t > 0) {
            same = same && same_as_host(d.actions, h_actions, s32);
        }
        if (!same) {
            bad_step = t;
        }
    }

    if (bad_step >= 0) {
        printf("        first difference at step %d\n", bad_step);
    }
    printf("        games finished: %lld, passes played: %lld, illegal actions: %lld\n",
           finished, passes, illegal);
    check(bad_step < 0, "all 7 arrays and the actions are identical after every step");
    // The run must have exercised the hard cases, or the comparison proves little.
    check(finished > 0 && passes > 0, "the run covered finished games and passes");
    check(illegal == 0, "no illegal actions were produced");
}

// Game-steps per second for pick + step on the GPU, after one untimed warm-up.
static void gpu_speed(int n, int steps, uint64_t seed) {
    int blocks = (n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
    DeviceEnv d(n);
    seed_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.rng, n, seed);
    env_reset_gpu(d.e);
    pick_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.e, d.actions, d.rng);
    env_step_gpu(d.e, d.actions);
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    CUDA_CHECK(cudaEventCreate(&t0));
    CUDA_CHECK(cudaEventCreate(&t1));
    CUDA_CHECK(cudaEventRecord(t0));
    for (int t = 0; t < steps; t++) {
        pick_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(d.e, d.actions, d.rng);
        env_step_gpu(d.e, d.actions);
    }
    CUDA_CHECK(cudaEventRecord(t1));
    CUDA_CHECK(cudaEventSynchronize(t1));

    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    double per_sec = (double)n * steps / (ms / 1e3);
    printf("        %8d games x %d steps: %9.3f ms  ->  %.3e game-steps/s  (%.1f us per batched step)\n",
           n, steps, ms, per_sec, 1e3 * ms / steps);
}

// The same measurement on one CPU core, for comparison.
static void cpu_speed(int n, int steps, uint64_t seed) {
    HostEnv h(n);
    std::vector<int32_t>  actions(n);
    std::vector<uint64_t> rng(n);
    for (int i = 0; i < n; i++) {
        rng[i] = rng_start(seed, i);
    }
    env_reset_cpu(h.e);

    auto t0 = std::chrono::high_resolution_clock::now();
    for (int t = 0; t < steps; t++) {
        for (int i = 0; i < n; i++) {
            actions[i] = pick_random_action(h.black[i], h.white[i], h.side[i], &rng[i]);
        }
        env_step_cpu(h.e, actions.data());
    }
    auto t1 = std::chrono::high_resolution_clock::now();

    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("        %8d games x %d steps: %9.3f ms  ->  %.3e game-steps/s  (CPU, 1 core)\n",
           n, steps, ms, (double)n * steps / (ms / 1e3));
}
#endif

int main() {
    cpu_checks();
#ifdef __CUDACC__
    int count = 0;
    check(cudaGetDeviceCount(&count) == cudaSuccess && count > 0, "a GPU is available");
    gpu_compare(4096, 400, 759);
    printf("Speed (pick a random action + step, per game):\n");
    cpu_speed(65536, 50, 759);
    gpu_speed(4096, 200, 759);
    gpu_speed(65536, 200, 759);
    gpu_speed(1048576, 200, 759);
#else
    printf("Check 5: GPU part skipped (built without CUDA)\n");
#endif
    printf("\nALL CHECKS PASSED\n");
    return 0;
}
