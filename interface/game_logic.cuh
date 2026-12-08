#pragma once
// game_logic.cuh
//
// One full game of Othello with random moves for both sides. HD, so one GPU
// thread can play one game, and since the random numbers come from a seed the
// CPU replays the identical game, which is how the GPU result is checked.
#include "rules.cuh"

struct GameResult {
    uint64_t black;
    uint64_t white;
    int moves;        // discs placed, passes not counted
    int winner;       // 0 = black, 1 = white, -1 = draw
};

HD GameResult play_random_game(uint64_t seed, int game_id) {
    // Every game gets its own random stream derived from the seed.
    uint64_t rng = seed ^ ((uint64_t)game_id * 0xd1b54a32d192ed03ULL);
    Board b = start_position();
    int moves = 0;

    while (!is_game_over(b)) {
        uint64_t legal = legal_now(b);
        if (legal == 0) {
            b = apply_action(b, PASS_ACTION);
            continue;
        }
        b = apply_action(b, random_move(legal, &rng));
        moves++;
    }

    GameResult r;
    r.black  = b.black;
    r.white  = b.white;
    r.moves  = moves;
    r.winner = winner(b);
    return r;
}
