#pragma once
// othello.cuh
//
// 8 x 8 Othello on bitboards: one 64-bit number per colour, bit sq = row * 8 + col.
// Every function is HD, so the same code compiles for the CPU (g++) and for
// CUDA kernels (nvcc) and gives identical answers in both places.
#include <cstdint>

// HD = callable from host and device under nvcc, a plain inline function under g++.
// HDR is the same without __forceinline__, for recursive functions.
#ifdef __CUDACC__
#define HD  __host__ __device__ __forceinline__
#define HDR __host__ __device__
#else
#define HD  static inline
#define HDR static
#endif

struct Board{
    uint64_t black;
    uint64_t white;
    int side;   // 0 = black to move, 1 = white to move
};

// Masks that stop a shift wrapping from one edge of the board to the other.
#define NOT_COL0 0xfefefefefefefefeULL
#define NOT_COL7 0x7f7f7f7f7f7f7f7fULL

// Move every bit one step in direction d: right, left, down, up, then the four diagonals.
HD uint64_t shift(uint64_t b, int d) {
    switch (d) {
        case 0: return (b << 1) & NOT_COL0;
        case 1: return (b >> 1) & NOT_COL7;
        case 2: return  b << 8;
        case 3: return  b >> 8;
        case 4: return (b << 9) & NOT_COL0;
        case 5: return (b << 7) & NOT_COL7;
        case 6: return (b >> 7) & NOT_COL0;
        default:return (b >> 9) & NOT_COL7;
    }
}

// Opponent discs that flip if 'me' plays on sq: in each of the 8 directions, walk over
// opponent discs and keep the run only if it ends on one of our own discs.
HD uint64_t get_flips(uint64_t me, uint64_t opp, int sq) {
    uint64_t move  = 1ULL << sq;
    uint64_t flips = 0;

    for (int d = 0; d < 8; d++) {
        uint64_t line = 0;
        uint64_t x = shift(move, d);
        while (x & opp) {
            line |= x;
            x = shift(x, d);
        }
        if (x & me) {
            flips |= line;
        }
    }

    return flips;
}

// Assumes the move is legal. sq = -1 means pass. The side to move switches either way.
HD void make_move(Board &b, int sq) {
    if (sq >= 0) {
        uint64_t &me  = (b.side == 0) ? b.black : b.white;
        uint64_t &opp = (b.side == 0) ? b.white : b.black;
        uint64_t flips = get_flips(me, opp, sq);
        me  |= (1ULL << sq) | flips;
        opp &= ~flips;
    }
    b.side ^= 1;
}

// Bitboard of every square 'me' can legally play. Extends runs of opponent discs
// from our own discs in each direction; a run of at most 6 fits between two discs.
HD uint64_t legal_moves(uint64_t me, uint64_t opp) {
    uint64_t empty = ~(me | opp), moves = 0;

    for (int d = 0; d < 8; d++) {
        uint64_t x = shift(me, d) & opp;
        for (int i = 0; i < 5; i++) {
            x |= shift(x, d) & opp;
        }
        moves |= shift(x, d) & empty;
    }

    return moves;
}

HD int count_discs(uint64_t b) {
#ifdef __CUDA_ARCH__
    return __popcll(b);
#else
    return __builtin_popcountll(b);
#endif
}

// 0 if black won, 1 if white won, -1 for a draw.
HD int winner(const Board &b) {
    int black = count_discs(b.black);
    int white = count_discs(b.white);

    if (black > white) {
        return 0;
    }
    if (white > black) {
        return 1;
    }
    return -1;
}
