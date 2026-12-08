// test_rules.cu
//
// Checks the shared rules in rules.cuh against known facts about Othello, then
// (with nvcc) plays the same random games on GPU and CPU and compares them.
//   On any machine (CPU only):  make test_rules_cpu && ./test_rules_cpu
//   On Euler (CPU + GPU):       make test_rules     && ./test_rules
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "rules.cuh"

// Print one check and stop at the first failure.
static void check(bool ok, const char *what) {
    if (ok) {
        printf("  ok    %s\n", what);
        return;
    }
    printf("  FAIL  %s\n", what);
    exit(1);
}

// Count every sequence of exactly 'depth' actions from b (perft). A pass is one action
// and a finished game is one sequence. The Othello totals are published, so this tests
// move generation, flipping, passing and game-over detection at once.
static long long perft(const Board &b, int depth) {
    if (depth == 0) {
        return 1;
    }
    if (is_game_over(b)) {
        return 1;
    }

    uint64_t legal = legal_now(b);
    if (legal == 0) {
        return perft(apply_action(b, PASS_ACTION), depth - 1);
    }

    long long total = 0;
    for (uint64_t m = legal; m; m &= m - 1) {
        total += perft(apply_action(b, lowest_bit(m)), depth - 1);
    }
    return total;
}

// Play one random game with rules.cuh only and hash every position along the way,
// so two games get the same fingerprint only if they were identical move for move.
HD uint64_t game_fingerprint(uint64_t seed, int game_id) {
    uint64_t rng  = seed ^ ((uint64_t)game_id * 0xd1b54a32d192ed03ULL);
    uint64_t hash = 0;
    Board b = start_position();

    while (!is_game_over(b)) {
        uint64_t legal = legal_now(b);
        int action;
        if (legal) {
            action = random_move(legal, &rng);
        } else {
            action = PASS_ACTION;
        }
        b = apply_action(b, action);
        hash = (hash ^ b.black) * 0x9e3779b97f4a7c15ULL;
        hash = (hash ^ b.white) * 0xbf58476d1ce4e5b9ULL;
        hash = (hash ^ (uint64_t)(b.side + 1) ^ ((uint64_t)action << 8)) * 0x94d049bb133111ebULL;
    }

    float r = result_for_side_to_move(b);
    return hash ^ (uint64_t)(int)(r + 2.0f);   // result as 1, 2 or 3
}

#ifdef __CUDACC__
#include <cuda_runtime.h>

__global__ void fingerprint_kernel(uint64_t *out, int n, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = game_fingerprint(seed, i);
    }
}

// n games on the GPU, each replayed on the CPU; every fingerprint must match.
static void gpu_checks() {
    printf("Check 6: GPU plays the same games as the CPU\n");
    int count = 0;
    check(cudaGetDeviceCount(&count) == cudaSuccess && count > 0, "a GPU is available");
    const int n = 200000;
    const uint64_t seed = 759;

    uint64_t *dev = nullptr;
    check(cudaMalloc(&dev, sizeof(uint64_t) * n) == cudaSuccess, "GPU memory allocated");
    fingerprint_kernel<<<(n + 255) / 256, 256>>>(dev, n, seed);
    check(cudaDeviceSynchronize() == cudaSuccess, "kernel ran without errors");
    std::vector<uint64_t> gpu(n);
    check(cudaMemcpy(gpu.data(), dev, sizeof(uint64_t) * n, cudaMemcpyDeviceToHost) == cudaSuccess,
          "results copied back");
    cudaFree(dev);

    int differ = 0;
    for (int i = 0; i < n; i++) {
        if (gpu[i] != game_fingerprint(seed, i)) {
            differ++;
        }
    }
    printf("        %d of %d games differ\n", differ, n);
    check(differ == 0, "every game is identical on GPU and CPU");
}
#endif

int main() {
    printf("Check 1: the start position\n");
    Board s = start_position();
    check(s.side == 0, "black moves first");
    check(count_discs(s.black) == 2 && count_discs(s.white) == 2, "two discs each");
    uint64_t expect = (1ULL << 20) | (1ULL << 29) | (1ULL << 34) | (1ULL << 43);   // e6, f5, c4, d3
    check(legal_now(s) == expect, "black's 4 legal moves are e6, f5, c4, d3");
    check(!is_game_over(s), "the game is not over at the start");

    printf("Check 2: playing a move and passing\n");
    Board a = apply_action(s, 43);
    check(a.side == 1, "after a move it is white's turn");
    check(count_discs(a.black) == 4 && count_discs(a.white) == 1, "d3 places one disc and flips one");
    check(s.side == 0 && count_discs(s.black) == 2, "apply_action does not change the board it was given");
    Board p = apply_action(s, PASS_ACTION);
    check(p.side == 1 && p.black == s.black && p.white == s.white, "a pass only switches the turn");

    // Full board, top half black and bottom half white, then shift one square to break the tie.
    printf("Check 3: game over and the result\n");
    Board f;
    f.black = 0x00000000ffffffffULL;
    f.white = 0xffffffff00000000ULL;
    f.side  = 0;
    check(is_game_over(f), "a full board is game over");
    check(result_for_side_to_move(f) == 0.0f, "32 against 32 is a draw");
    f.black = 0x00000001ffffffffULL;
    f.white = 0xfffffffe00000000ULL;
    check(result_for_side_to_move(f) == 1.0f, "black ahead, black to move: +1");
    f.side = 1;
    check(result_for_side_to_move(f) == -1.0f, "black ahead, white to move: -1");
    // Empty squares but nothing to capture: still game over.
    Board e;
    e.black = 0x00000000000000ffULL;
    e.white = 0;
    e.side  = 1;
    check(is_game_over(e), "no discs to capture means game over, even with empty squares");
    check(result_for_side_to_move(e) == -1.0f, "white has nothing and is to move: -1");

    printf("Check 4: counting all move sequences (perft)\n");
    const long long known[] = {1, 4, 12, 56, 244, 1396, 8200, 55092, 390216, 3005288};
    bool perft_ok = true;
    for (int d = 1; d <= 9; d++) {
        long long got = perft(s, d);
        printf("        depth %d: %lld (expected %lld)\n", d, got, known[d]);
        if (got != known[d]) {
            perft_ok = false;
        }
    }
    check(perft_ok, "every depth matches the published Othello totals");

    printf("Check 5: random numbers\n");
    uint64_t r1 = 42, r2 = 42;
    bool same = true;
    for (int i = 0; i < 1000; i++) {
        if (next_random(&r1) != next_random(&r2)) {
            same = false;
        }
    }
    check(same, "the same seed gives the same numbers");
    // random_move over four allowed squares: never outside the mask, and roughly uniform.
    uint64_t mask = (1ULL << 3) | (1ULL << 17) | (1ULL << 40) | (1ULL << 63);
    int hits[64] = {0};
    uint64_t rng = 7;
    for (int i = 0; i < 40000; i++) {
        hits[random_move(mask, &rng)]++;
    }
    int outside = 0;
    for (int q = 0; q < 64; q++) {
        if (!((mask >> q) & 1)) {
            outside += hits[q];
        }
    }
    check(outside == 0, "random_move only picks squares from the mask");
    bool even = true;
    for (uint64_t m = mask; m; m &= m - 1) {
        int h = hits[lowest_bit(m)];
        if (h < 9500 || h > 10500) {   // about 10,000 each expected
            even = false;
        }
    }
    check(even, "each allowed square is picked about equally often");

#ifdef __CUDACC__
    gpu_checks();
#else
    printf("Check 6: GPU part skipped (built without CUDA), checking the fingerprint on the CPU only\n");
    check(game_fingerprint(759, 5) == game_fingerprint(759, 5), "the same game gives the same fingerprint");
    check(game_fingerprint(759, 5) != game_fingerprint(759, 6),
          "different games give different fingerprints");
#endif

    printf("\nALL CHECKS PASSED\n");
    return 0;
}
