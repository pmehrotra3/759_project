// bench_throughput.cu
//
// Three speed-up ideas measured on the environment alone (random players, no
// network), each with an on/off comparison:
//   Part A  CUDA graphs: record many steps' kernel launches once, replay with one call
//   Part B  OpenMP: the CPU environment on 1, 2, 4, ... threads
//   Part C  multi-GPU: one OpenMP thread drives each GPU
// Build and run on Euler:  make bench_throughput && ./bench_throughput
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <omp.h>
#include "random_player.cuh"

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s at %s:%d\n",                       \
                    cudaGetErrorString(err_), __FILE__, __LINE__);            \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// Wall-clock seconds.
static double now() {
    using clock = std::chrono::high_resolution_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// n games in the memory of whichever GPU is current when this is constructed,
// seeded and reset. queue_step() puts one pick + step on a stream.
struct GpuGames {
    EnvArrays e;
    int32_t  *actions = nullptr;
    uint64_t *rng     = nullptr;
    int blocks;

    GpuGames(int n, uint64_t seed) {
        e.n = n;
        blocks = (n + ENV_THREADS_PER_BLOCK - 1) / ENV_THREADS_PER_BLOCK;
        CUDA_CHECK(cudaMalloc(&e.black,  sizeof(uint64_t) * n));
        CUDA_CHECK(cudaMalloc(&e.white,  sizeof(uint64_t) * n));
        CUDA_CHECK(cudaMalloc(&e.side,   sizeof(int32_t)  * n));
        CUDA_CHECK(cudaMalloc(&e.obs,    sizeof(float) * (size_t)n * OBS_SIZE));
        CUDA_CHECK(cudaMalloc(&e.mask,   sizeof(uint8_t) * (size_t)n * MASK_SIZE));
        CUDA_CHECK(cudaMalloc(&e.reward, sizeof(float)    * n));
        CUDA_CHECK(cudaMalloc(&e.status, sizeof(uint8_t)  * n));
        CUDA_CHECK(cudaMalloc(&actions,  sizeof(int32_t)  * n));
        CUDA_CHECK(cudaMalloc(&rng,      sizeof(uint64_t) * n));
        seed_kernel<<<blocks, ENV_THREADS_PER_BLOCK>>>(rng, n, seed);
        env_reset_gpu(e);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    ~GpuGames() {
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
    void queue_step(cudaStream_t stream) {
        pick_kernel<<<blocks, ENV_THREADS_PER_BLOCK, 0, stream>>>(e, actions, rng);
        env_step_gpu(e, actions, stream);
    }
    // Hash of every board, to check that two runs ended in the same place.
    uint64_t fingerprint() {
        std::vector<uint64_t> b(e.n), w(e.n);
        CUDA_CHECK(cudaMemcpy(b.data(), e.black, sizeof(uint64_t) * e.n, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(w.data(), e.white, sizeof(uint64_t) * e.n, cudaMemcpyDeviceToHost));
        uint64_t h = 0;
        for (int i = 0; i < e.n; i++) {
            h = (h ^ b[i] ^ (w[i] << 1)) * 0x9e3779b97f4a7c15ULL;
        }
        return h;
    }
};

// Part A: 'rounds' x 'steps_per_graph' steps of n games, with plain launches and
// with one graph per round. Both runs must end on the same fingerprint.
static void part_a(int n, int steps_per_graph, int rounds) {
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    double seconds[2];
    uint64_t prints[2];

    for (int use_graph = 0; use_graph < 2; use_graph++) {
        GpuGames g(n, 759);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        // While capturing, the launches are recorded rather than run.
        if (use_graph) {
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (int s = 0; s < steps_per_graph; s++) {
                g.queue_step(stream);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        }

        // One untimed warm-up round, identical in both modes so the games stay in step.
        if (use_graph) {
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
        } else {
            for (int s = 0; s < steps_per_graph; s++) {
                g.queue_step(stream);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        double t0 = now();
        for (int r = 0; r < rounds; r++) {
            if (use_graph) {
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
            } else {
                for (int s = 0; s < steps_per_graph; s++) {
                    g.queue_step(stream);
                }
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        seconds[use_graph] = now() - t0;
        prints[use_graph] = g.fingerprint();
        if (use_graph) {
            cudaGraphExecDestroy(exec);
            cudaGraphDestroy(graph);
        }
    }

    double steps = (double)rounds * steps_per_graph;
    printf("  %7d games: launches %7.2f us/step | graph %7.2f us/step | speedup %.2fx | same result: %s\n",
           n, 1e6 * seconds[0] / steps, 1e6 * seconds[1] / steps,
           seconds[0] / seconds[1], prints[0] == prints[1] ? "yes" : "NO");
    if (prints[0] != prints[1]) {
        exit(1);
    }
    cudaStreamDestroy(stream);
}

// Part B: game-steps per second for the CPU environment on 'threads' threads.
// The final fingerprint goes to *print_out so runs with different thread counts can be compared.
static double part_b(int n, int steps, int threads, uint64_t *print_out) {
    omp_set_num_threads(threads);
    std::vector<uint64_t> black(n), white(n), rng(n);
    std::vector<int32_t> side(n), actions(n);
    std::vector<float> obs((size_t)n * OBS_SIZE), reward(n);
    std::vector<uint8_t> mask((size_t)n * MASK_SIZE), status(n);
    EnvArrays e = {n, black.data(), white.data(), side.data(), obs.data(), mask.data(),
                   reward.data(), status.data()};
    for (int i = 0; i < n; i++) {
        rng[i] = rng_start(759, i);
    }
    env_reset_cpu(e);

    // Picking is shared between threads here; env_step_cpu is parallel inside.
    double t0 = now();
    for (int s = 0; s < steps; s++) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n; i++) {
            actions[i] = pick_random_action(black[i], white[i], side[i], &rng[i]);
        }
        env_step_cpu(e, actions.data());
    }
    double seconds = now() - t0;

    uint64_t h = 0;
    for (int i = 0; i < n; i++) {
        h = (h ^ black[i] ^ (white[i] << 1)) * 0x9e3779b97f4a7c15ULL;
    }
    *print_out = h;
    return (double)n * steps / seconds;
}

// Part C: total game-steps per second when 'gpus' GPUs each play n games, one
// OpenMP thread per GPU. Barriers make every GPU start and stop together.
static double part_c(int gpus, int n, int steps) {
    double start = 0, stop = 0;
    #pragma omp parallel num_threads(gpus)
    {
        int d = omp_get_thread_num();
        CUDA_CHECK(cudaSetDevice(d));
        GpuGames g(n, 759 + d);
        g.queue_step(0);
        CUDA_CHECK(cudaDeviceSynchronize());

        #pragma omp barrier
        #pragma omp master
        start = now();
        #pragma omp barrier
        for (int s = 0; s < steps; s++) {
            g.queue_step(0);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        #pragma omp barrier
        #pragma omp master
        stop = now();
    }
    return (double)gpus * n * steps / (stop - start);
}

int main() {
    int gpu_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&gpu_count));
    int cpu_threads = omp_get_max_threads();
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("%d x %s, %d CPU threads\n\n", gpu_count, prop.name, cpu_threads);

    // Launch overhead dominates at tiny batches; the kernels themselves at large ones.
    printf("Part A: CUDA graphs (64 steps = 128 kernel launches recorded per graph)\n");
    part_a(256, 64, 200);
    part_a(4096, 64, 200);
    part_a(65536, 64, 20);
    part_a(1048576, 64, 2);

    printf("\nPart B: OpenMP, CPU environment (65536 games x 50 steps)\n");
    uint64_t base_print = 0;
    double base = 0;
    for (int t = 1; t <= cpu_threads; t *= 2) {
        uint64_t print = 0;
        double rate = part_b(65536, 50, t, &print);
        if (t == 1) {
            base = rate;
            base_print = print;
        }
        printf("  %2d threads: %.3e game-steps/s | speedup %5.2fx | same result: %s\n",
               t, rate, rate / base, print == base_print ? "yes" : "NO");
        if (print != base_print) {
            return 1;
        }
    }

    printf("\nPart C: multi-GPU, one OpenMP thread per GPU (1048576 games per GPU x 100 steps)\n");
    double one = 0;
    for (int g = 1; g <= gpu_count; g++) {
        double rate = part_c(g, 1048576, 100);
        if (g == 1) {
            one = rate;
        }
        printf("  %d GPU%s: %.3e game-steps/s | speedup %.2fx\n", g, g > 1 ? "s" : " ", rate, rate / one);
    }
    if (gpu_count < 2) {
        printf("  (only one GPU in this job, so there is nothing to compare)\n");
    }

    printf("\nBENCHMARK DONE\n");
    return 0;
}
