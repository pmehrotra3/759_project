// ---------------------------------------------------------------------------
// test_rules.cu
//
// Checks the shared rules in rules.cuh.
//   On any machine (CPU only):  make test_rules_cpu && ./test_rules_cpu
//   On Euler (CPU + GPU):       make test_rules     && ./test_rules
//
// The CPU part checks the rules against facts we know about Othello.
// The GPU part plays the same random games on the GPU and on the CPU using
// only rules.cuh, and checks that every position along the way was identical.
// ---------------------------------------------------------------------------
#include <cstdio>    // printf
#include <cstdlib>   // exit
#include <vector>    // std::vector, used to hold the GPU results on the CPU side
#include "rules.cuh" // the code being tested

// Print one check and stop the program at the first failure.
static void check(bool ok, const char *what) {
    if (ok) {                                           // passed
        printf("  ok    %s\n", what);                   // say so
        return;                                         // and carry on
    }
    printf("  FAIL  %s\n", what);                       // failed: say which check
    exit(1);                                            // and stop with an error code
}

// Count every sequence of exactly 'depth' actions from board b ("perft").
// A pass counts as one action. A finished game counts as one sequence.
// The totals for Othello are well known, so this tests move generation,
// flipping, passing and game-over detection all at once.
static long long perft(const Board &b, int depth) {
    if (depth == 0) {                                       // used up all the actions
        return 1;                                           // one sequence found
    }
    if (is_game_over(b)) {                                  // the game ended early
        return 1;                                           // counts as one sequence
    }

    uint64_t legal = legal_now(b);                          // squares the player to move can play
    if (legal == 0) {                                       // no move: the only action is a pass
        return perft(apply_action(b, PASS_ACTION), depth - 1);   // count below the pass
    }

    long long total = 0;                                    // running total over all the legal moves
    for (uint64_t m = legal; m; m &= m - 1) {               // go through the set bits one at a time
        total += perft(apply_action(b, lowest_bit(m)), depth - 1);   // play that square and count below it
    }
    return total;                                           // sequences found below this position
}

// Play one random game using only rules.cuh and return a fingerprint of it.
// The fingerprint mixes in every position of the game, so two games only get
// the same fingerprint if they were identical move for move.
HD uint64_t game_fingerprint(uint64_t seed, int game_id) {
    // Each game gets its own random stream
    uint64_t rng  = seed ^ ((uint64_t)game_id * 0xd1b54a32d192ed03ULL);
    uint64_t hash = 0;                                                    // the fingerprint so far
    Board b = start_position();                                           // begin from the standard start

    while (!is_game_over(b)) {                                            // until nobody can move
        // Squares the player to move can play
        uint64_t legal = legal_now(b);
        int action;                                                       // what gets played
        if (legal) {                                                      // there is a legal square
            action = random_move(legal, &rng);                            // pick one at random
        } else {                                                          // none
            action = PASS_ACTION;                                         // pass
        }
        b = apply_action(b, action);                                      // play it
        // Mix black's discs into the fingerprint
        hash = (hash ^ b.black) * 0x9e3779b97f4a7c15ULL;
        // Mix white's discs into the fingerprint
        hash = (hash ^ b.white) * 0xbf58476d1ce4e5b9ULL;
        // Mix in the side to move and the action
        hash = (hash ^ (uint64_t)(b.side + 1) ^ ((uint64_t)action << 8)) * 0x94d049bb133111ebULL;
    }

    // Final result for the player to move
    float r = result_for_side_to_move(b);
    return hash ^ (uint64_t)(int)(r + 2.0f);                              // mix the result in too (1, 2 or 3)
}

#ifdef __CUDACC__ // everything in this block only exists when built with nvcc
#include <cuda_runtime.h> // cudaMalloc, cudaMemcpy and friends

// One GPU thread plays one game and stores its fingerprint.
__global__ void fingerprint_kernel(uint64_t *out, int n, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // which game this thread is responsible for
    if (i < n) {                                     // threads past the end do nothing
        out[i] = game_fingerprint(seed, i);          // play it and store the fingerprint
    }
}

// Run n games on the GPU and compare every fingerprint with the CPU.
static void gpu_checks() {
    printf("Check 6: GPU plays the same games as the CPU\n");   // heading for this group of checks
    int count = 0;                                                         // how many GPUs the machine has
    // Need at least one
    check(cudaGetDeviceCount(&count) == cudaSuccess && count > 0, "a GPU is available");
    const int n = 200000;                                                  // how many games to compare
    const uint64_t seed = 759;                                             // the seed both sides use

    uint64_t *dev = nullptr;                                               // GPU memory for the fingerprints
    check(cudaMalloc(&dev, sizeof(uint64_t) * n) == cudaSuccess, "GPU memory allocated");   // reserve it
    // One thread per game, 256 per block
    fingerprint_kernel<<<(n + 255) / 256, 256>>>(dev, n, seed);
    // Wait for it and check for errors
    check(cudaDeviceSynchronize() == cudaSuccess, "kernel ran without errors");
    std::vector<uint64_t> gpu(n);                                          // CPU-side copy of the GPU results
    check(cudaMemcpy(gpu.data(), dev, sizeof(uint64_t) * n, cudaMemcpyDeviceToHost) == cudaSuccess,
          "results copied back");                                          // bring the fingerprints back
    cudaFree(dev);                                                         // give the GPU memory back

    int differ = 0;                                                        // games where GPU and CPU disagree
    for (int i = 0; i < n; i++) {                                          // go through every game
        if (gpu[i] != game_fingerprint(seed, i)) {                         // replay it on the CPU and compare
            differ++;                                                      // one more disagreement
        }
    }
    printf("        %d of %d games differ\n", differ, n);                  // show the count
    check(differ == 0, "every game is identical on GPU and CPU");          // there must be none
}
#endif // end of the GPU-only block

// Run every check, then the GPU comparison when built with nvcc.
int main() {
    printf("Check 1: the start position\n");                               // heading
    Board s = start_position();                                            // the board under test
    check(s.side == 0, "black moves first");                               // side to move
    check(count_discs(s.black) == 2 && count_discs(s.white) == 2, "two discs each");   // disc counts
    uint64_t expect = (1ULL << 20) | (1ULL << 29) | (1ULL << 34) | (1ULL << 43);       // e6, f5, c4, d3
    // The known opening moves
    check(legal_now(s) == expect, "black's 4 legal moves are e6, f5, c4, d3");
    check(!is_game_over(s), "the game is not over at the start");          // obviously

    printf("Check 2: playing a move and passing\n");                       // heading
    Board a = apply_action(s, 43);                                         // black plays d3
    check(a.side == 1, "after a move it is white's turn");                 // the turn switched
    // 2+1+1 and 2-1
    check(count_discs(a.black) == 4 && count_discs(a.white) == 1, "d3 places one disc and flips one");
    // Passed by value
    check(s.side == 0 && count_discs(s.black) == 2, "apply_action does not change the board it was given");
    Board p = apply_action(s, PASS_ACTION);                                // a pass from the start position
    // Discs untouched
    check(p.side == 1 && p.black == s.black && p.white == s.white, "a pass only switches the turn");

    printf("Check 3: game over and the result\n");                         // heading
    Board f;                                                               // a full board: nobody can move
    f.black = 0x00000000ffffffffULL;                                       // black owns the top 32 squares
    f.white = 0xffffffff00000000ULL;                                       // white owns the bottom 32 squares
    f.side  = 0;                                                           // black to move
    check(is_game_over(f), "a full board is game over");                   // no empty squares left
    check(result_for_side_to_move(f) == 0.0f, "32 against 32 is a draw");  // equal discs
    f.black = 0x00000001ffffffffULL;                                       // now black owns 33 squares
    f.white = 0xfffffffe00000000ULL;                                       // and white owns 31
    check(result_for_side_to_move(f) == 1.0f, "black ahead, black to move: +1");    // the mover is winning
    f.side = 1;                                                            // same discs, white to move
    check(result_for_side_to_move(f) == -1.0f, "black ahead, white to move: -1");   // the mover is losing
    // A board with empty squares but no moves
    Board e;
    e.black = 0x00000000000000ffULL;                                       // black owns only the top row
    e.white = 0;                                                           // white has no discs at all
    e.side  = 1;                                                           // white to move
    // Nobody can flip anything
    check(is_game_over(e), "no discs to capture means game over, even with empty squares");
    check(result_for_side_to_move(e) == -1.0f, "white has nothing and is to move: -1");   // white lost

    printf("Check 4: counting all move sequences (perft)\n");              // heading
    // Published totals for depth 0..9
    const long long known[] = {1, 4, 12, 56, 244, 1396, 8200, 55092, 390216, 3005288};
    // Becomes false if any depth is wrong
    bool perft_ok = true;
    for (int d = 1; d <= 9; d++) {                                         // check every depth up to 9
        long long got = perft(s, d);                                       // count with our rules
        printf("        depth %d: %lld (expected %lld)\n", d, got, known[d]);   // show both numbers
        if (got != known[d]) {                                             // a mismatch
            perft_ok = false;                                              // remember it
        }
    }
    check(perft_ok, "every depth matches the published Othello totals");   // all nine must match

    printf("Check 5: random numbers\n");                                   // heading
    // Two generators with the same seed
    uint64_t r1 = 42, r2 = 42;
    // Becomes false if they ever differ
    bool same = true;
    for (int i = 0; i < 1000; i++) {                                       // compare 1000 numbers
        if (next_random(&r1) != next_random(&r2)) {                        // they differ
            same = false;                                                  // remember it
        }
    }
    check(same, "the same seed gives the same numbers");                   // needed for CPU == GPU
    uint64_t mask = (1ULL << 3) | (1ULL << 17) | (1ULL << 40) | (1ULL << 63);   // four allowed squares
    int hits[64] = {0};                                                    // how often each square was picked
    uint64_t rng = 7;                                                      // generator for this check
    for (int i = 0; i < 40000; i++) {                                      // pick 40,000 times
        hits[random_move(mask, &rng)]++;                                   // count the square that came out
    }
    int outside = 0;                                                       // picks that were not in the mask
    for (int q = 0; q < 64; q++) {                                         // every square
        if (!((mask >> q) & 1)) {                                          // not an allowed square
            outside += hits[q];                                            // add up the picks on it
        }
    }
    check(outside == 0, "random_move only picks squares from the mask");   // must be none
    // Becomes false if a square is picked too rarely or too often
    bool even = true;
    // Go through the four allowed squares
    for (uint64_t m = mask; m; m &= m - 1) {
        int h = hits[lowest_bit(m)];                                       // how often this one was picked
        if (h < 9500 || h > 10500) {                                       // too far from the expected count
            even = false;                                                  // about 10,000 each is expected
        }
    }
    check(even, "each allowed square is picked about equally often");      // roughly uniform

#ifdef __CUDACC__ // only when built with nvcc
    gpu_checks(); // run the GPU comparison
#else             // built with a normal compiler
    // Be clear about what ran
    printf("Check 6: GPU part skipped (built without CUDA), checking the fingerprint on the CPU only\n");
    // Repeatable
    check(game_fingerprint(759, 5) == game_fingerprint(759, 5), "the same game gives the same fingerprint");
    // Sensitive
    check(game_fingerprint(759, 5) != game_fingerprint(759, 6),
          "different games give different fingerprints");
#endif            // end of the choice

    printf("\nALL CHECKS PASSED\n");   // reached only if nothing failed
    return 0;                          // success
}
