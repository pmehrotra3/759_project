#pragma once // read this file only once even if it is included multiple times
#include <cstdint> // this gives us uint64_t
#ifdef __CUDACC__ // if gpu compiler is reading the file
#define HD  __host__ __device__ __forceinline__ // this means the function can be called from both CPU and GPU
#define HDR __host__ __device__        // recursive functions cannot be force-inlined
#else                                  // compiling with g++
#define HD  static inline              // plain inline function for the CPU build
#define HDR static                     // plain function for the CPU build
#endif                                 // end of the compiler choice

// ---------------------------------------------------------------------------
// Step 1: the board as two 64-bit numbers
// ---------------------------------------------------------------------------
struct Board{
    uint64_t black;   // one bit per square: 1 where black has a disc
    uint64_t white;   // one bit per square: 1 where white has a disc
    int side;   // 0 = black to move, 1 = white to move
};

// Squares are numbered sq = row * 8 + col (0 = top-left, 63 = bottom-right)

// ---------------------------------------------------------------------------
// Step 2: shift a bitboard one step in a direction
// ---------------------------------------------------------------------------
// Masks that stop discs wrapping from one edge of the board to the other
#define NOT_COL0 0xfefefefefefefefeULL   // every square except column 0
#define NOT_COL7 0x7f7f7f7f7f7f7f7fULL   // every square except column 7

// Move every bit one step in direction d (0..7)
HD uint64_t shift(uint64_t b, int d) {
    switch (d) {                             // pick the direction
        case 0: return (b << 1) & NOT_COL0;  // right
        case 1: return (b >> 1) & NOT_COL7;  // left
        case 2: return  b << 8;              // down
        case 3: return  b >> 8;              // up
        case 4: return (b << 9) & NOT_COL0;  // down-right
        case 5: return (b << 7) & NOT_COL7;  // down-left
        case 6: return (b >> 7) & NOT_COL0;  // up-right
        default:return (b >> 9) & NOT_COL7;  // up-left
    }
}

// ---------------------------------------------------------------------------
// Step 3: which discs flip
// ---------------------------------------------------------------------------
// Which opponent discs flip if 'me' plays on square sq
HD uint64_t get_flips(uint64_t me, uint64_t opp, int sq) {
    uint64_t move  = 1ULL << sq;              // the square being played, as a single bit
    uint64_t flips = 0;                       // every disc that flips, collected over all directions

    for (int d = 0; d < 8; d++) {             // try each of the 8 directions
        uint64_t line = 0;                    // the opponent discs passed so far in this direction
        uint64_t x = shift(move, d);          // the first square next to the move
        while (x & opp) {          // keep walking over opponent discs
            line |= x;                        // remember this disc as a candidate
            x = shift(x, d);                  // and step one further
        }
        if (x & me) {                         // the line ends on our disc, so it is captured
            flips |= line;                    // every disc on the line flips
        }
    }

    return flips;                             // all the discs that change colour
}

// ---------------------------------------------------------------------------
// Step 4: make a move
// ---------------------------------------------------------------------------
// Assumes the move is legal. sq = -1 means pass.
HD void make_move(Board &b, int sq) {
    if (sq >= 0) {                                      // a real move (not a pass)
        uint64_t &me  = (b.side == 0) ? b.black : b.white;   // the mover's discs
        uint64_t &opp = (b.side == 0) ? b.white : b.black;   // the other player's discs
        uint64_t flips = get_flips(me, opp, sq);        // which discs change colour
        me  |= (1ULL << sq) | flips;  // place the new disc and take the flipped ones
        opp &= ~flips;                // the opponent loses the flipped discs
    }
    b.side ^= 1;                      // switch turns
}

// ---------------------------------------------------------------------------
// Step 5: legal move generation
// ---------------------------------------------------------------------------
// Returns a bitboard with a 1 on every square 'me' can legally play
HD uint64_t legal_moves(uint64_t me, uint64_t opp) {
    uint64_t empty = ~(me | opp), moves = 0;              // the empty squares, and the answer so far

    for (int d = 0; d < 8; d++) {                         // each of the 8 directions
        uint64_t x = shift(me, d) & opp;                      // opponent discs next to ours
        for (int i = 0; i < 5; i++) {                         // extend along the line (6 discs at most)
            x |= shift(x, d) & opp;                           // one more opponent disc further on
        }
        moves |= shift(x, d) & empty;                         // the empty square at the end of the line
    }

    return moves;                                         // every legal square
}

// ---------------------------------------------------------------------------
// Step 6: who won
// ---------------------------------------------------------------------------
// Count how many discs (1 bits) are on a bitboard
HD int count_discs(uint64_t b) {
#ifdef __CUDA_ARCH__                 // compiling the GPU version of this function
    return __popcll(b);              // GPU instruction
#else                                // compiling the CPU version of this function
    return __builtin_popcountll(b);  // CPU instruction
#endif                               // end of the CPU / GPU choice
}

// Returns 0 if black won, 1 if white won, -1 if it is a draw
HD int winner(const Board &b) {
    int black = count_discs(b.black);   // black's disc count
    int white = count_discs(b.white);   // white's disc count

    if (black > white) {                // black has more discs
        return 0;                       // black won
    }
    if (white > black) {                // white has more discs
        return 1;                       // white won
    }
    return -1;                          // equal counts: a draw
}
