// ---------------------------------------------------------------------------
// bench_throughput.cu
//
// Measures three of the speed-up ideas from the proposal on the game
// environment itself (random players, no neural network), each with an
// on/off comparison:
//
//   Part A  CUDA graphs : record the kernel launches of many steps once, then
//                         replay the whole recording with ONE call, instead of
//                         launching every kernel separately.
//   Part B  OpenMP      : share the CPU version of the environment between
//                         1, 2, 4, ... CPU threads.
//   Part C  multi-GPU   : one OpenMP thread drives each GPU; every GPU plays
//                         its own set of games at the same time.
//
// Build and run on Euler:  make bench_throughput && ./bench_throughput
// ---------------------------------------------------------------------------
#include <chrono>   // wall-clock timing
#include <cstdio>   // printf
#include <cstdlib>  // exit
#include <vector>   // std::vector
#include <omp.h>    // OpenMP: omp_set_num_threads, omp_get_max_threads
#include "random_player.cuh" // the environment plus a random player to drive it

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

// Seconds since some fixed moment, for timing.
static double now() {
    // The most precise clock available
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();   // as a number of seconds
}

// n games in the memory of the GPU that is current when this is created.
struct GpuGames {
    EnvArrays e;                 // the game arrays, in GPU memory
    int32_t  *actions = nullptr; // [n] the action each game plays next
    uint64_t *rng     = nullptr; // [n] the random state of each game
    int blocks;                  // how many blocks of threads cover all the games

    GpuGames(int n, uint64_t seed) {                                         // allocate, seed and restart
        e.n = n;                                                             // number of games
        blocks = (n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;    // enough blocks to cover them
        CUDA_CHECK(cudaMalloc(&e.black,  sizeof(uint64_t) * n));             // black's discs
        CUDA_CHECK(cudaMalloc(&e.white,  sizeof(uint64_t) * n));             // white's discs
        CUDA_CHECK(cudaMalloc(&e.side,   sizeof(int32_t)  * n));             // who is to move
        CUDA_CHECK(cudaMalloc(&e.obs,    sizeof(float) * (size_t)n * OBS_SIZE));     // network input
        CUDA_CHECK(cudaMalloc(&e.mask,   sizeof(uint8_t) * (size_t)n * MASK_SIZE));  // legal actions
        CUDA_CHECK(cudaMalloc(&e.reward, sizeof(float)    * n));             // results
        CUDA_CHECK(cudaMalloc(&e.status, sizeof(uint8_t)  * n));             // step flags
        CUDA_CHECK(cudaMalloc(&actions,  sizeof(int32_t)  * n));             // actions
        CUDA_CHECK(cudaMalloc(&rng,      sizeof(uint64_t) * n));             // random states
        // Give every game its own random stream
        seed_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(rng, n, seed);
        // Every game at the start position
        env_reset_gpu(e);
        CUDA_CHECK(cudaDeviceSynchronize());                                 // wait until that is done
    }
    ~GpuGames() {                                                            // give all the GPU memory back
        cudaFree(e.black);                                                   // black's discs
        cudaFree(e.white);                                                   // white's discs
        cudaFree(e.side);                                                    // who is to move
        cudaFree(e.obs);                                                     // network input
        cudaFree(e.mask);                                                    // legal actions
        cudaFree(e.reward);                                                  // results
        cudaFree(e.status);                                                  // step flags
        cudaFree(actions);                                                   // actions
        cudaFree(rng);                                                       // random states
    }
    // Queue one step (pick an action for every game, then play it) on a stream.
    void queue_step(cudaStream_t stream) {
        pick_kernel<<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e, actions, rng);   // kernel 1: pick
        env_step_gpu(e, actions, stream);                                    // kernel 2: play
    }
    // A number that depends on every board, to check two runs ended in the same place.
    uint64_t fingerprint() {
        std::vector<uint64_t> b(e.n), w(e.n);                                // CPU copies of the boards
        // Black's discs
        CUDA_CHECK(cudaMemcpy(b.data(), e.black, sizeof(uint64_t) * e.n, cudaMemcpyDeviceToHost));
        // White's discs
        CUDA_CHECK(cudaMemcpy(w.data(), e.white, sizeof(uint64_t) * e.n, cudaMemcpyDeviceToHost));
        uint64_t h = 0;                                                      // the fingerprint so far
        for (int i = 0; i < e.n; i++) {                                      // every game
            h = (h ^ b[i] ^ (w[i] << 1)) * 0x9e3779b97f4a7c15ULL;            // mix it in
        }
        // Equal boards give equal fingerprints
        return h;
    }
};

// ---------------------------------------------------------------------------
// Part A: CUDA graphs
// ---------------------------------------------------------------------------
// Play 'rounds' x 'steps_per_graph' steps of n games, with and without a graph.
static void part_a(int n, int steps_per_graph, int rounds) {
    // Our own stream (graphs are recorded from a stream)
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));                                   // create it
    // Time without (0) and with (1) the graph
    double seconds[2];
    // Final fingerprints of the two runs
    uint64_t prints[2];

    for (int use_graph = 0; use_graph < 2; use_graph++) {                    // the on/off switch
        // Same games and seed for both runs
        GpuGames g(n, 759);
        cudaGraph_t graph = nullptr;                                         // the recording
        // The recording, made ready to run
        cudaGraphExec_t exec = nullptr;
        if (use_graph) {                                                     // record the launches once
            // From now on launches are recorded, not run
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int s = 0; s < steps_per_graph; s++) {                      // every step of one round
                g.queue_step(stream);                                        // "launch" its two kernels
            }
            // Stop recording and get the graph
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            // Turn it into something that can be launched
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        }

        // warm-up round (not timed), identical in both modes so the games stay in step
        if (use_graph) {                                                     // graph mode
            CUDA_CHECK(cudaGraphLaunch(exec, stream));                       // one call replays every kernel
        } else {                                                             // plain mode
            for (int s = 0; s < steps_per_graph; s++) {                      // every step of one round
                g.queue_step(stream);                                        // launch its kernels one by one
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));                           // wait for the warm-up

        double t0 = now();                                                   // start timing
        for (int r = 0; r < rounds; r++) {                                   // the timed rounds
            if (use_graph) {                                                 // graph: one call per round
                CUDA_CHECK(cudaGraphLaunch(exec, stream));                   // replay the recording
            } else {                                        // no graph: two launches per step
                for (int s = 0; s < steps_per_graph; s++) {                  // every step of the round
                    g.queue_step(stream);                                    // launch its kernels
                }
            }
        }
        // Wait until the GPU has finished everything
        CUDA_CHECK(cudaStreamSynchronize(stream));
        seconds[use_graph] = now() - t0;                                     // elapsed time
        prints[use_graph] = g.fingerprint();                                 // where the games ended up
        if (use_graph) {                                                     // tidy up the recording
            cudaGraphExecDestroy(exec);                                      // the launchable copy
            cudaGraphDestroy(graph);                                         // and the graph itself
        }
    }

    double steps = (double)rounds * steps_per_graph;                         // steps that were timed
    // Microseconds per step both ways, the speed-up, and whether the games matched
    printf("  %7d games: launches %7.2f us/step | graph %7.2f us/step | speedup %.2fx | same result: %s\n",
           n, 1e6 * seconds[0] / steps, 1e6 * seconds[1] / steps,
           seconds[0] / seconds[1], prints[0] == prints[1] ? "yes" : "NO");
    if (prints[0] != prints[1]) {                                            // the two runs differ
        // A graph must not change the games
        exit(1);
    }
    cudaStreamDestroy(stream);                                               // tidy up the stream
}

// ---------------------------------------------------------------------------
// Part B: OpenMP on the CPU version of the environment
// ---------------------------------------------------------------------------
// Returns game-steps per second for n games and 'steps' steps on 'threads' CPU threads.
static double part_b(int n, int steps, int threads, uint64_t *print_out) {
    // The on/off switch: how many CPU threads to use
    omp_set_num_threads(threads);
    std::vector<uint64_t> black(n), white(n), rng(n);                        // boards and random states
    std::vector<int32_t> side(n), actions(n);                                // side to move and actions
    std::vector<float> obs((size_t)n * OBS_SIZE), reward(n);                 // network input and results
    std::vector<uint8_t> mask((size_t)n * MASK_SIZE), status(n);             // legal actions and flags
    // The same memory, as the EnvArrays the environment wants
    EnvArrays e = {n, black.data(), white.data(), side.data(), obs.data(), mask.data(),
                   reward.data(), status.data()};
    for (int i = 0; i < n; i++) {                                            // every game
        rng[i] = rng_start(759, i);                                          // seed it
    }
    // Every game at the start position
    env_reset_cpu(e);

    double t0 = now();                                                       // start timing
    for (int s = 0; s < steps; s++) {                                        // the timed steps
        // Share the picking between the threads too
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {                                        // one action per game
            actions[i] = pick_random_action(black[i], white[i], side[i], &rng[i]);   // random legal action
        }
        // Play them (this loop is OpenMP-parallel inside)
        env_step_cpu(e, actions.data());
    }
    double seconds = now() - t0;                                             // elapsed time

    // Fingerprint of the final boards
    uint64_t h = 0;
    for (int i = 0; i < n; i++) {                                            // every game
        h = (h ^ black[i] ^ (white[i] << 1)) * 0x9e3779b97f4a7c15ULL;        // mix it in
    }
    *print_out = h;                                                          // hand it back for comparison
    return (double)n * steps / seconds;                                      // game-steps per second
}

// ---------------------------------------------------------------------------
// Part C: several GPUs, one OpenMP thread per GPU
// ---------------------------------------------------------------------------
// Returns total game-steps per second when 'gpus' GPUs each play n games for 'steps' steps.
static double part_c(int gpus, int n, int steps) {
    double start = 0, stop = 0;                                              // shared start and stop times
    #pragma omp parallel num_threads(gpus)                                   // one CPU thread per GPU
    {
        int d = omp_get_thread_num();                                        // this thread's GPU number
        // Everything this thread does goes to GPU d
        CUDA_CHECK(cudaSetDevice(d));
        // This GPU's own games (different seed per GPU)
        GpuGames g(n, 759 + d);
        g.queue_step(0);                                                     // warm-up step (not timed)
        CUDA_CHECK(cudaDeviceSynchronize());                                 // wait for the warm-up

        // Wait here until every GPU is ready
        #pragma omp barrier
        #pragma omp master                                                   // one thread only...
        start = now();                                                       // ...starts the clock
        #pragma omp barrier                                                  // everyone begins together
        for (int s = 0; s < steps; s++) {                                    // every step
            g.queue_step(0);                                                 // queue it on this GPU
        }
        // Wait until this GPU has finished
        CUDA_CHECK(cudaDeviceSynchronize());
        // Wait until every GPU has finished
        #pragma omp barrier
        #pragma omp master                                                   // one thread only...
        stop = now();                                                        // ...stops the clock
    }
    return (double)gpus * n * steps / (stop - start);                        // total game-steps per second
}

// Run the three parts one after another.
int main() {
    // How many GPUs this job was given
    int gpu_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&gpu_count));                              // ask CUDA
    // How many CPU threads this job was given
    int cpu_threads = omp_get_max_threads();
    cudaDeviceProp prop;                                                     // details of GPU 0
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));                           // ask CUDA
    printf("%d x %s, %d CPU threads\n\n", gpu_count, prop.name, cpu_threads);   // the hardware

    printf("Part A: CUDA graphs (64 steps = 128 kernel launches recorded per graph)\n");   // heading
    // Tiny batch: launch overhead dominates
    part_a(256, 64, 200);
    part_a(4096, 64, 200);                                                   // small batch
    part_a(65536, 64, 20);                                                   // medium batch
    // Large batch: the kernels themselves dominate
    part_a(1048576, 64, 2);

    printf("\nPart B: OpenMP, CPU environment (65536 games x 50 steps)\n");  // heading
    // Fingerprint of the 1-thread run
    uint64_t base_print = 0;
    double base = 0;                                                         // speed of the 1-thread run
    for (int t = 1; t <= cpu_threads; t *= 2) {                              // 1, 2, 4, ... threads
        uint64_t print = 0;                                                  // fingerprint of this run
        double rate = part_b(65536, 50, t, &print);                          // measure
        if (t == 1) {                                                        // the first run
            base = rate;                                                     // remember the 1-thread speed
            base_print = print;                                              // and its fingerprint
        }
        // Speed, speed-up, and whether the games matched
        printf("  %2d threads: %.3e game-steps/s | speedup %5.2fx | same result: %s\n",
               t, rate, rate / base, print == base_print ? "yes" : "NO");
        if (print != base_print) {                                           // the games changed
            // Threads must not change the games
            return 1;
        }
    }

    // Heading
    printf("\nPart C: multi-GPU, one OpenMP thread per GPU (1048576 games per GPU x 100 steps)\n");
    double one = 0;                                                          // speed with one GPU
    for (int g = 1; g <= gpu_count; g++) {                                   // 1, 2, ... GPUs
        double rate = part_c(g, 1048576, 100);                               // measure
        if (g == 1) {                                                        // the first run
            one = rate;                                                      // remember the 1-GPU number
        }
        // Speed and scaling
        printf("  %d GPU%s: %.3e game-steps/s | speedup %.2fx\n", g, g > 1 ? "s" : " ", rate, rate / one);
    }
    if (gpu_count < 2) {                                                     // nothing to scale over
        // Be clear when it could not be measured
        printf("  (only one GPU in this job, so there is nothing to compare)\n");
    }

    printf("\nBENCHMARK DONE\n");                                            // finished
    return 0;                                                                // success
}
