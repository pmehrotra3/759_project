#pragma once             // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// fake_net.cuh
//
// Stands in for the neural net until the real one exists.
// A net takes a board and returns two things:
//   prior[a] : how promising each action looks (sums to 1 over legal actions)
//   value    : who is winning, from -1 to +1, seen by the player TO MOVE
//
// This fake version says "every legal move is equally promising" and gets the
// value by playing random moves to the end of the game. That turns the search
// into classic Monte Carlo tree search, which is strong enough to test with.
// ---------------------------------------------------------------------------
#include "rules_extra.cuh"   // the shared game rules, under the names this file uses

// What a net returns for one position.
struct NetOutput {
    float prior[NUM_ACTIONS];   // P(a): how promising each action looks
    float value;                // who is winning, seen by the player to move
};

// The stand-in net: uniform priors over the legal moves, value from one random playout.
HD void fake_net(const Board &board, uint64_t *rng, NetOutput *out) {
    // ---- prior: uniform over legal moves (or all on "pass") ----
    for (int a = 0; a < NUM_ACTIONS; a++) {          // every action
        out->prior[a] = 0.0f;                        // starts with no weight
    }
    uint64_t legal = legal_now(board);               // the legal squares for the player to move
    if (legal == 0) {                                // no legal square
        out->prior[PASS_ACTION] = 1.0f;              // all the weight goes on pass
    } else {                                         // at least one legal square
        float p = 1.0f / (float)popcount64(legal);   // the same share for each of them
        for (uint64_t m = legal; m; m &= m - 1) {    // every legal square
            out->prior[lowest_square(m)] = p;        // gets that share
        }
    }

    // ---- value: one random playout to the end of the game ----
    Board b = board;                                 // a copy to play on
    while (!is_game_over(b)) {                       // until the game ends
        uint64_t m = legal_now(b);                   // the legal squares now
        if (m) {                                     // there is a legal square
            b = apply_action(b, random_square(m, rng));   // play a random one
        } else {                                     // there is none
            b = apply_action(b, PASS_ACTION);        // pass
        }
    }
    float v = result_for_side_to_move(b);            // seen by the mover in the FINAL board
    if (b.side == board.side) {                      // the same player is to move as in 'board'
        out->value = v;                              // so the sign is already right
    } else {                                         // the other player is to move
        out->value = -v;                             // so flip it to the mover in 'board'
    }
}
