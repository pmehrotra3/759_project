// ---------------------------------------------------------------------------
// run_games.cu
//
// Plays N random Othello games on the GPU, prints the results and the
// throughput, then replays some of the same games on the CPU to check that
// the GPU got exactly the same answers (and to compare speed).
//
// Usage: ./run_games [num_games] [threads_per_block] [games_to_check_on_cpu] [seed]
// ---------------------------------------------------------------------------
#include <chrono>              // timing the CPU replay
#include <cstdio>              // printf
#include <cstdlib>             // atoi, strtoull
#include <cstring>             // string helpers (not used at the moment)
#include "gpu_game_runner.cuh" // the GPU runner, game logic and GameStats

// Print one block of totals under a heading
static void print_stats(const char *label, const GameStats &s) {
    double g = (double)s.games();                                     // the number of games, for percentages
    printf("%s\n", label);                                            // the heading
    printf("  games played : %lld\n", s.games());                     // how many games
    printf("  black wins   : %lld (%.2f%%)\n", s.black_wins, 100.0 * s.black_wins / g);   // black's wins
    printf("  white wins   : %lld (%.2f%%)\n", s.white_wins, 100.0 * s.white_wins / g);   // white's wins
    printf("  draws        : %lld (%.2f%%)\n", s.draws, 100.0 * s.draws / g);             // the draws
    printf("  avg moves    : %.2f\n", s.total_moves / g);             // average discs placed per game
}

// Read the options, play on the GPU, then check some games on the CPU.
int main(int argc, char **argv) {
    int num_games      = argc > 1 ? atoi(argv[1]) : 1000000;          // how many games to play on the GPU
    int threads        = argc > 2 ? atoi(argv[2]) : 256;              // threads per block
    int cpu_check      = argc > 3 ? atoi(argv[3]) : 100000;           // how many games to replay on the CPU
    uint64_t seed      = argc > 4 ? strtoull(argv[4], nullptr, 10) : 759;   // the random seed
    // Cannot check more games than were played
    if (cpu_check > num_games) {
        cpu_check = num_games;                                        // check them all
    }

    // ---- which GPU are we on? ----
    int device_count = 0;                                             // how many GPUs there are
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {   // none, or CUDA is broken
        printf("No NVIDIA GPU found.\n");                             // say so
        return 1;                                                     // and stop with an error code
    }
    cudaDeviceProp prop;                                              // details of GPU 0
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));                    // ask CUDA
    printf("GPU: %s (compute %d.%d, %d SMs)\n\n", prop.name, prop.major, prop.minor,
           prop.multiProcessorCount);                                 // the hardware

    GpuGameRunner runner(num_games, threads);                         // GPU memory for every game
    runner.run(seed + 1);                 // warm-up launch (not timed)
    float gpu_ms = runner.run(seed);      // the timed run
    GameStats gpu = runner.stats();                                   // totals over the GPU games

    print_stats("=== GPU results ===", gpu);                          // show them
    printf("  kernel time  : %.3f ms  (%d threads/block)\n", gpu_ms, threads);   // how long the kernel took
    printf("  throughput   : %.3e games/s, %.3e moves/s\n\n",
           num_games / (gpu_ms / 1e3), gpu.total_moves / (gpu_ms / 1e3));   // games and moves per second

    // ---- replay the first cpu_check games on the CPU and compare ----
    if (cpu_check > 0) {                                              // the user asked for a check
        GameStats cpu;                                                // totals over the replayed games
        int mismatches = 0;                                           // games where the CPU disagreed
        auto t0 = std::chrono::high_resolution_clock::now();          // start timing
        for (int i = 0; i < cpu_check; i++) {                         // every game to check
            GameResult r = play_random_game(seed, i);                 // replay it on the CPU
            cpu.add(r);                                               // add it to the totals
            const GameResult &g = runner.results()[i];                // what the GPU got for the same game
            // Differs
            if (r.black != g.black || r.white != g.white || r.moves != g.moves || r.winner != g.winner) {
                mismatches++;                                         // count it
            }
        }
        auto t1 = std::chrono::high_resolution_clock::now();          // stop timing
        double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();   // elapsed milliseconds

        print_stats("=== CPU check (same seeds) ===", cpu);           // show the CPU totals
        printf("  cpu time     : %.3f ms\n", cpu_ms);                 // how long the replay took
        printf("  throughput   : %.3e games/s (1 core)\n", cpu_check / (cpu_ms / 1e3));   // games per second
        printf("  speedup      : %.1fx (GPU vs 1 CPU core)\n",
               // GPU games per ms over CPU games per ms
               (num_games / gpu_ms) / (cpu_check / cpu_ms));
        printf("  GPU == CPU   : %s (%d / %d games differ)\n",
               mismatches == 0 ? "PASS" : "FAIL", mismatches, cpu_check);   // the comparison
        if (mismatches) {                                             // the GPU got something wrong
            return 1;                                                 // stop with an error code
        }
    }
    return 0;                                                         // success
}
