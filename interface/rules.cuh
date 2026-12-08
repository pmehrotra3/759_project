#pragma once
// rules.cuh
//
// The one shared place for the rules on top of othello.cuh: start position,
// game over, result, action numbering and the random generator. Every agent
// and test uses these, and every function is HD so CPU and GPU agree exactly.
#include "othello.cuh"

// Actions: 0..63 place a disc on that square (sq = row * 8 + col), 64 = pass.
#define NUM_ACTIONS 65
#define PASS_ACTION 64

// Index of the lowest set bit (0..63). x must not be 0.
HD int lowest_bit(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __ffsll((long long)x) - 1;
#else
    return __builtin_ctzll(x);
#endif
}

// Standard start: black on d5 (27) and e4 (36), white on e5 (28) and d4 (35). Black moves first.
HD Board start_position() {
    Board b;
    b.black = (1ULL << 27) | (1ULL << 36);
    b.white = (1ULL << 28) | (1ULL << 35);
    b.side  = 0;
    return b;
}

HD uint64_t legal_now(const Board &b) {
    if (b.side == 0) {
        return legal_moves(b.black, b.white);
    }
    return legal_moves(b.white, b.black);
}

// The game is over when neither player has a legal move.
HD bool is_game_over(const Board &b) {
    return legal_moves(b.black, b.white) == 0 &&
           legal_moves(b.white, b.black) == 0;
}

// Result seen by the player to move in b: +1 win, 0 draw, -1 loss. Only meaningful when over.
HD float result_for_side_to_move(const Board &b) {
    int diff = count_discs(b.black) - count_discs(b.white);
    if (b.side == 1) {
        diff = -diff;
    }

    if (diff > 0) {
        return 1.0f;
    }
    if (diff < 0) {
        return -1.0f;
    }
    return 0.0f;
}

// Board after 'action' (0..63 or PASS_ACTION). The side to move always switches,
// also on a pass. Assumes the action is legal. b is a copy, so the caller's board is untouched.
HD Board apply_action(Board b, int action) {
    int sq = action;
    if (action == PASS_ACTION) {
        sq = -1;
    }
    make_move(b, sq);
    return b;
}

// splitmix64. Integer-only, so CPU and GPU produce the same sequence from the same seed.
HD uint64_t next_random(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Pick one of the set bits in 'moves' uniformly at random. moves must not be 0.
HD int random_move(uint64_t moves, uint64_t *rng) {
    int k = (int)(next_random(rng) % (uint64_t)count_discs(moves));
    while (k--) {
        moves &= moves - 1;   // drop the lowest set bit
    }
    return lowest_bit(moves);
}
