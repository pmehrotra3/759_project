#pragma once // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// gpu_game_runner.cuh
//
// GpuGameRunner: plays many Othello games at once on the GPU.
// One CUDA thread plays one whole game. The class owns the GPU memory,
// launches the kernel, times it, and copies the results back.
//
//   GpuGameRunner runner(1000000);      // room for 1M games
//   float ms = runner.run(seed);        // play them, returns kernel time in ms
//   GameStats s = runner.stats();       // wins / draws / moves
// ---------------------------------------------------------------------------
#include <cstdio>           // fprintf, for the error message
#include <cstdlib>          // exit
#include <vector>           // std::vector, holds the results on the CPU side
#include <cuda_runtime.h>   // cudaMalloc, cudaMemcpy, events
#include "game_logic.cuh"   // play_random_game and GameResult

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

// One thread = one game
__global__ void play_games_kernel(GameResult *out, int num_games, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;    // which game this thread owns
    if (i < num_games) {                              // threads past the end do nothing
        out[i] = play_random_game(seed, i);           // play it and store the result
    }
}

// Totals over a batch of games
struct GameStats {
    long long black_wins = 0, white_wins = 0, draws = 0, total_moves = 0;   // the running totals

    // Add one finished game to the totals
    void add(const GameResult &r) {
        if (r.winner == 0) {                          // black won
            black_wins++;                             // one more black win
        } else if (r.winner == 1) {                   // white won
            white_wins++;                             // one more white win
        } else {                                      // nobody won
            draws++;                                  // one more draw
        }
        total_moves += r.moves;                       // discs placed in this game
    }

    // How many games have been added
    long long games() const {
        return black_wins + white_wins + draws;       // every game ends one of these ways
    }
};

// Owns the GPU memory for a batch of games, plays them and copies the results back
class GpuGameRunner {
public:
    // Reserve GPU memory for num_games results and create the timers
    explicit GpuGameRunner(int num_games, int threads_per_block = 256)
        : num_games_(num_games), threads_(threads_per_block), host_(num_games) {   // remember the sizes
        CUDA_CHECK(cudaMalloc(&dev_, sizeof(GameResult) * num_games_));   // one result per game on the GPU
        CUDA_CHECK(cudaEventCreate(&start_));         // the start timer
        CUDA_CHECK(cudaEventCreate(&stop_));          // the stop timer
    }

    // Give the GPU memory and the timers back
    ~GpuGameRunner() {
        cudaFree(dev_);                               // the results array
        cudaEventDestroy(start_);                     // the start timer
        cudaEventDestroy(stop_);                      // the stop timer
    }

    GpuGameRunner(const GpuGameRunner &) = delete;              // no copies: the GPU memory has one owner
    GpuGameRunner &operator=(const GpuGameRunner &) = delete;   // no assignment either

    // Play all games on the GPU and copy the results back.
    // Returns the time spent in the kernel only, in milliseconds.
    float run(uint64_t seed) {
        int blocks = (num_games_ + threads_ - 1) / threads_;   // enough blocks to cover every game
        CUDA_CHECK(cudaEventRecord(start_));          // start timing
        play_games_kernel<<<blocks, threads_>>>(dev_, num_games_, seed);   // one thread per game
        CUDA_CHECK(cudaEventRecord(stop_));           // stop timing (when the kernel is done)
        CUDA_CHECK(cudaGetLastError());               // make sure the launch was accepted
        CUDA_CHECK(cudaEventSynchronize(stop_));      // wait until the GPU reaches the stop timer

        float ms = 0;                                 // the elapsed time
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));   // read it from the timers
        CUDA_CHECK(cudaMemcpy(host_.data(), dev_, sizeof(GameResult) * num_games_,
                              cudaMemcpyDeviceToHost));   // bring the results back to the CPU
        return ms;                                    // kernel time only
    }

    // The results of the last run, on the CPU
    const std::vector<GameResult> &results() const {
        return host_;                                 // the copied-back array
    }

    // How many games this runner plays
    int num_games() const {
        return num_games_;                            // fixed when the runner was made
    }

    // Totals over the last run
    GameStats stats() const {
        GameStats s;                                  // start from zero
        for (const GameResult &r : host_) {           // every game
            s.add(r);                                 // add it to the totals
        }
        return s;                                     // the totals
    }

private:
    int num_games_;                                   // how many games
    int threads_;                                     // threads per block for the kernel
    GameResult *dev_ = nullptr;                       // the results, in GPU memory
    std::vector<GameResult> host_;                    // the results, copied to the CPU
    cudaEvent_t start_, stop_;                        // the GPU timers
};
