// ---------------------------------------------------------------------------
// test_mcts.cpp
//
// Build and run from this folder:
//     g++ -O2 -std=c++17 -Wall test_mcts.cpp -o test_mcts && ./test_mcts
//
// The checks run in order and stop at the first failure, so fix them one at a
// time. Each check names the functions in mcts.cuh it is testing.
// ---------------------------------------------------------------------------
#include <cstdio>     // printf
#include <cstdlib>    // exit
#include <memory>     // std::make_unique
#include "mcts.cuh"   // the search being tested

// Print one check and stop the program at the first failure.
static void check(bool ok, const char *what) {
    if (ok) {                                        // the check passed
        printf("  ok    %s\n", what);                // say so
        return;                                      // and carry on
    }
    printf("  FAIL  %s\n", what);                    // the check failed: say which one
    exit(1);                                         // stop with an error code
}

// One game: the search plays 'mcts_side' (0 black, 1 white), random plays the other.
// Returns the result seen by the search: +1 win, 0 draw, -1 loss.
static float play_game(Tree &tree, int mcts_side, int sims, uint64_t seed) {
    uint64_t rng = seed;                             // this game's random numbers
    Board b = start_board();                         // the start position

    while (!is_game_over(b)) {                       // until the game ends
        uint64_t legal = legal_now(b);               // the legal squares for the player to move
        int action;                                  // the action that player takes
        if (legal == 0) {                            // no legal square
            action = PASS_ACTION;                    // the only option is to pass
        } else if (b.side == mcts_side) {            // the search is to move
            tree_init(tree, b, &rng);                // a fresh tree from this position
            for (int s = 0; s < sims; s++) {         // the simulations
                run_simulation(tree, &rng);          // one at a time
            }
            action = best_action(tree);              // the most-visited move
            if (action < 0 || action > 63 || !((legal >> action) & 1)) {   // not a legal square
                printf("  FAIL  best_action returned %d, which is not a legal move\n", action);   // say so
                exit(1);                             // and stop
            }
        } else {                                     // the random player is to move
            action = random_square(legal, &rng);     // any legal square
        }
        b = apply_action(b, action);                 // play it
    }

    float r = result_for_side_to_move(b);            // the result, seen by the final mover
    if (b.side == mcts_side) {                       // the search is the final mover
        return r;                                    // so the sign is already right
    } else {                                         // the random player is
        return -r;                                   // so flip it
    }
}

int main() {
    auto holder = std::make_unique<Tree>();          // a Tree is big, so keep it off the stack
    Tree &tree = *holder;                            // a short name for it
    uint64_t rng = 12345;                            // the random numbers for the checks

    printf("Check 0: the helper rules\n");           // heading
    check(popcount64(legal_now(start_board())) == 4, "start position has 4 legal moves");   // the rules work

    printf("Check 1: add_node\n");                   // heading
    tree_init(tree, start_board(), &rng);            // a tree from the start position
    const Node &root = tree.nodes[0];                // its root
    check(tree.count == 1, "tree has exactly one node after tree_init");   // only the root
    check(root.legal == legal_now(start_board()), "root.legal is the legal-move mask");   // its legal squares
    check(root.terminal == 0 && root.total_visits == 0, "root is not terminal and has 0 visits");   // fresh
    bool clean = true;                               // becomes false if any action is not fresh
    for (int a = 0; a < NUM_ACTIONS; a++) {          // every action
        if (root.child[a] != -1 || root.visits[a] != 0 || root.value_sum[a] != 0.0f) {   // something is set
            clean = false;                           // so the root is not clean
        }
    }
    check(clean, "every child is -1 and every count is 0");   // nothing set yet

    printf("Check 2: expand\n");                     // heading
    float psum = 0;                                  // the sum of the root's priors
    for (int a = 0; a < NUM_ACTIONS; a++) {          // every action
        psum += root.prior[a];                       // add its prior
    }
    check(psum > 0.999f && psum < 1.001f, "root priors sum to 1");   // a probability distribution

    printf("Check 3: one simulation (puct_score, select_action, select_leaf)\n");   // heading
    run_simulation(tree, &rng);                      // one simulation
    check(tree.count == 2, "one simulation adds exactly one node");   // the root plus one
    check(root.total_visits == 1, "root has 1 visit after one simulation");   // counted at the root
    int visited = -1;                                // the action the simulation took at the root
    for (int a = 0; a < NUM_ACTIONS; a++) {          // every action
        if (root.visits[a] == 1) {                   // the one that was visited
            visited = a;                             // remember it
        }
    }
    check(visited >= 0 && ((root.legal >> visited) & 1), "the visited action is a legal move");   // legal
    check(root.child[visited] == 1, "that action's child is the new node");   // linked to node 1
    check(tree.nodes[1].board.side == 1, "the child position has white to move");   // the other player

    printf("Check 4: bookkeeping after 200 simulations (select_leaf, backup)\n");   // heading
    for (int s = 1; s < 200; s++) {                  // the remaining 199 simulations
        run_simulation(tree, &rng);                  // one at a time
    }
    check(tree.count == 201, "200 simulations from the start add 200 nodes");   // one node each
    check(root.total_visits == 200, "root has 200 visits");   // one visit each
    bool sums_ok = true, parent_ok = true, range_ok = true;   // become false when a rule is broken
    for (int i = 0; i < tree.count; i++) {           // every node
        const Node &n = tree.nodes[i];               // the node
        int sum = 0;                                 // its visits added up over the actions
        for (int a = 0; a < NUM_ACTIONS; a++) {      // every action
            sum += n.visits[a];                      // add its visits
            if (n.value_sum[a] > n.visits[a] + 1e-3f || n.value_sum[a] < -n.visits[a] - 1e-3f) {   // out of range
                range_ok = false;                    // a value_sum is impossible
            }
            // An edge visited N times: the first visit created the child, the
            // other N-1 visits went on through the child.
            if (n.child[a] >= 0 && !tree.nodes[n.child[a]].terminal &&
                tree.nodes[n.child[a]].total_visits != n.visits[a] - 1) {   // the child's count is off
                parent_ok = false;                   // a link is wrong
            }
        }
        if (sum != n.total_visits) {                 // the actions do not add up to the node
            sums_ok = false;                         // a count is wrong
        }
    }
    check(sums_ok, "in every node, visits[] adds up to total_visits");   // counts agree
    check(parent_ok, "every child has (visits of the edge into it) - 1 visits");   // links agree
    check(range_ok, "every value_sum[a] is between -visits[a] and +visits[a]");   // values are possible

    printf("Check 5: the sign of the values (backup)\n");   // heading
    // Black to move, one move left (the top-left corner), and it wins the game.
    Board w;                                         // the position
    w.black = 0x0000000ffffffffcULL;                 // 34 discs
    w.white = 0xfffffff000000002ULL;                 // 29 discs, square 0 is empty
    w.side  = 0;                                     // black to move
    tree_init(tree, w, &rng);                        // a tree from it
    for (int s = 0; s < 20; s++) {                   // 20 simulations
        run_simulation(tree, &rng);                  // one at a time
    }
    check(tree.nodes[0].visits[0] == 20, "all 20 simulations go to the only move");   // the corner
    check(tree.nodes[0].value_sum[0] == 20.0f, "a winning move has value_sum = +visits (not -visits)");   // sign

    printf("Check 6: playing strength (best_action, and everything together)\n");   // heading
    int games = 100, sims = 100;                     // how many games, and simulations per move
    float points = 0;                                // the search's score
    for (int g = 0; g < games; g++) {                // every game
        float r = play_game(tree, g % 2, sims, 1000 + g);   // the search takes turns playing black and white
        points += (r + 1.0f) / 2.0f;                 // win 1, draw 0.5, loss 0
    }
    printf("        search (%d sims) vs random: %.1f / %d points\n", sims, points, games);   // the score
    check(points >= 85.0f, "search scores at least 85 of 100 against random");   // clearly stronger

    printf("\nALL CHECKS PASSED\n");                 // reached only if nothing failed
    return 0;                                        // success
}
