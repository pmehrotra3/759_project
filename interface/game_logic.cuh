#pragma once // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// game_logic.cuh
//
// Plays ONE full game of Othello with random moves for both sides.
// Every function is HD, so the exact same code runs on the CPU and inside a
// CUDA kernel (one GPU thread = one game). Because the random numbers come
// from a seed, the CPU and GPU produce identical games, which lets us check
// that the GPU is computing the right thing.
// ---------------------------------------------------------------------------
#include "rules.cuh" // start position, legal moves, game over, random numbers

// Result of one finished game
struct GameResult {
    uint64_t black;   // final black discs
    uint64_t white;   // final white discs
    int moves;        // discs placed (passes not counted)
    int winner;       // 0 = black, 1 = white, -1 = draw
};

// Play game number 'game_id' from start to finish with random moves.
HD GameResult play_random_game(uint64_t seed, int game_id) {
    uint64_t rng = seed ^ ((uint64_t)game_id * 0xd1b54a32d192ed03ULL);   // give every game its own random stream
    Board b = start_position();                                          // every game begins from the standard start
    int moves = 0;                                                       // how many discs have been placed so far
    while (!is_game_over(b)) {                                           // keep going until nobody can move
        uint64_t legal = legal_now(b);                                   // squares the player to move can play
        if (legal == 0) {                                                // no move for this player
            b = apply_action(b, PASS_ACTION);                            // so they pass and the other player moves
            continue;                                                    // go round again for the other player
        }
        b = apply_action(b, random_move(legal, &rng));                   // play one of the legal squares at random
        moves++;                                                         // count the disc that was placed
    }
    GameResult r;                 // the summary we hand back
    r.black  = b.black;           // where black's discs ended up
    r.white  = b.white;           // where white's discs ended up
    r.moves  = moves;             // how many discs were placed
    r.winner = winner(b);         // who has more discs
    return r;                     // done
}
