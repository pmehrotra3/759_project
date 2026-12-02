#pragma once // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// rules.cuh
//
// The ONE shared place for the rules of the game that sit on top of the board
// in othello.cuh. Every agent (TD and AlphaZero) and every test uses these, so
// they all agree on the start position, when the game ends, who won, how an
// action is numbered, and which random numbers come out of a seed.
//
// Every function is HD, so the same code runs on the CPU and inside a CUDA
// kernel and gives exactly the same answer in both places.
// ---------------------------------------------------------------------------
#include "othello.cuh" // the board, shift, get_flips, make_move, legal_moves, count_discs

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------
// An "action" is the number the network and the game use to talk about a move:
//   0..63 = place a disc on that square (sq = row * 8 + col),  64 = pass.
#define NUM_ACTIONS 65 // 64 squares plus the pass action
#define PASS_ACTION 64 // the number that means "I have no move, I pass"

// ---------------------------------------------------------------------------
// Bit helper
// ---------------------------------------------------------------------------
// Index of the lowest set bit (0..63). x must not be 0.
HD int lowest_bit(uint64_t x) {
#ifdef __CUDA_ARCH__                       // compiling the GPU version of this function
    return __ffsll((long long)x) - 1;      // GPU instruction: position of first set bit, counted from 1
#else                                      // compiling the CPU version of this function
    return __builtin_ctzll(x);             // CPU instruction: number of zero bits below the first set bit
#endif                                     // end of the CPU / GPU choice
}

// ---------------------------------------------------------------------------
// Positions
// ---------------------------------------------------------------------------
// The standard start: black on d5 (27) and e4 (36), white on e5 (28) and d4 (35).
HD Board start_position() {
    Board b;                                   // the board we are going to fill in
    b.black = (1ULL << 27) | (1ULL << 36);     // black's two starting discs
    b.white = (1ULL << 28) | (1ULL << 35);     // white's two starting discs
    b.side  = 0;                               // black always moves first
    return b;                                  // hand the finished board back
}

// Legal moves for whoever is to move in b (bit i set = square i is legal).
HD uint64_t legal_now(const Board &b) {
    if (b.side == 0) {                             // black to move: black is "me"
        return legal_moves(b.black, b.white);      // black's legal squares
    }
    return legal_moves(b.white, b.black);          // white to move: white is "me"
}

// The game is over when neither player has a legal move.
HD bool is_game_over(const Board &b) {
    return legal_moves(b.black, b.white) == 0 &&   // black cannot move
           legal_moves(b.white, b.black) == 0;     // and white cannot move either
}

// Final result seen by the player TO MOVE in b: +1 win, 0 draw, -1 loss.
// Only meaningful when the game is over.
HD float result_for_side_to_move(const Board &b) {
    int diff = count_discs(b.black) - count_discs(b.white);   // more than 0 means black is ahead
    if (b.side == 1) {                                        // white to move
        diff = -diff;                                         // look at it from white's side
    }

    if (diff > 0) {                                           // the mover has more discs
        return 1.0f;                                          // a win
    }
    if (diff < 0) {                                           // the mover has fewer discs
        return -1.0f;                                         // a loss
    }
    return 0.0f;                                              // equal discs: a draw
}

// Return the board after playing 'action' (0..63, or PASS_ACTION).
// The side to move always switches, also on a pass. Assumes the action is legal.
HD Board apply_action(Board b, int action) {
    int sq = action;                                     // the square to play
    if (action == PASS_ACTION) {                         // a pass
        sq = -1;                                         // make_move uses -1 to mean pass
    }
    make_move(b, sq);                                    // place the disc (or pass) and switch turns
    return b;                                            // b was passed by value, so this is a new board
}

// ---------------------------------------------------------------------------
// Random numbers
// ---------------------------------------------------------------------------
// Small random number generator ("splitmix64"). It only uses integer maths, so
// the CPU and the GPU produce exactly the same numbers from the same seed.
HD uint64_t next_random(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);       // move the state forward by a fixed odd step
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;      // scramble the bits (first mix)
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;      // scramble the bits (second mix)
    return z ^ (z >> 31);                             // final mix, this is the random number
}

// Pick one of the set bits in 'moves' at random. moves must not be 0.
HD int random_move(uint64_t moves, uint64_t *rng) {
    // Which of the set bits to take (0 = lowest)
    int k = (int)(next_random(rng) % (uint64_t)count_discs(moves));
    while (k--) {                                                     // k times
        moves &= moves - 1;                                           // drop the lowest set bit
    }
    return lowest_bit(moves);                                         // the lowest bit left is our pick
}
