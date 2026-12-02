#pragma once // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// rules_extra.cuh
//
// The names the search code (mcts.cuh, fake_net.cuh, test_mcts.cpp) was
// written with, mapped onto the ONE shared set of rules in
// interface/rules.cuh. So AlphaZero and WarpZero play exactly the same game:
// same start position, same game-over test, same random numbers.
//
// (The first version of this file had its own copies of these helpers, with
// the start colours swapped: black on 28 and 35 instead of 27 and 36.)
// ---------------------------------------------------------------------------
#include "../interface/rules.cuh" // NUM_ACTIONS, PASS_ACTION, start_position, legal_now, is_game_over, ...

// Number of set bits (= discs on a bitboard). Same as count_discs.
HD int popcount64(uint64_t x) {
    return count_discs(x);                          // just a second name
}

// Index of the lowest set bit. x must not be 0. Same as lowest_bit.
HD int lowest_square(uint64_t x) {
    return lowest_bit(x);                           // just a second name
}

// The standard start position. Same as start_position.
HD Board start_board() {
    return start_position();                        // just a second name
}

// The random number generator. Same as next_random.
HD uint64_t splitmix64(uint64_t *s) {
    return next_random(s);                          // just a second name
}

// Pick one set bit of 'moves' at random. Same as random_move.
HD int random_square(uint64_t moves, uint64_t *rng) {
    return random_move(moves, rng);                 // just a second name
}
