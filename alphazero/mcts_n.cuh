#pragma once // read this file only once even if it is included multiple times
// ---------------------------------------------------------------------------
// mcts_n.cuh
//
// The same search as mcts.cuh, for S x S boards (S = 6, 8, 10, 12).
// mcts.cuh keeps a board as two 64-bit numbers, which only fits 64 squares;
// here a board is one byte per square (interface/othello_n.cuh) and the
// per-action arrays have S*S + 1 entries. Every step works exactly like the
// matching step in mcts.cuh, so on 8 x 8 both give the same visit counts
// (test_az_n.py checks that).
//
// A tree has room for MAX_NODES_N nodes, so at most MAX_NODES_N - 2
// simulations per search (the 8 x 8 version allows more, but uses smaller nodes).
// ---------------------------------------------------------------------------
#include <cmath>                          // sqrtf
#include "../interface/othello_n.cuh"     // start_cells, is_legal, has_legal, play_cell, result_for, write_outputs_n

#define MAX_NODES_N 160      // room for the root + one new node per simulation
#define C_PUCT_N    1.5f     // how much the search explores (the same value as C_PUCT in mcts.cuh)

// One position in the tree, plus statistics about each action from it.
template <int S>
struct NodeN {
    static const int A = S * S + 1;       // number of actions: every square, plus pass
    uint8_t cells[S * S];                 // the position (0 empty, 1 black, 2 white)
    uint8_t legal[S * S];                 // 1 where the player to move may play
    int     side;                         // who is to move: 0 = black, 1 = white
    int     num_legal;                    // how many legal squares (0 = must pass, or game over)
    int     terminal;                     // 1 if the game is over in this position
    float   terminal_value;               // if terminal: result seen by the player to move here
    int     total_visits;                 // simulations that went through this node and took an action
    int     child[A];                     // node that action a leads to, -1 = not in the tree yet
    int     visits[A];                    // N(a): simulations that took action a
    float   value_sum[A];                 // W(a): sum of their results, seen by the player to move HERE
    float   prior[A];                     // P(a): the network's guess of how promising action a is
};

// The whole tree is one array. Nodes 0 .. count-1 are in use. Node 0 is the root.
template <int S>
struct TreeN {
    int count;                            // how many nodes are in use
    NodeN<S> nodes[MAX_NODES_N];          // the nodes, in the order they were added
};

// The route one simulation took from the root: at node[i] it took action[i].
struct PathN {
    int depth;                            // how many steps are stored
    int node[MAX_NODES_N];                // the node at each step (a path never has more steps than nodes)
    int action[MAX_NODES_N];              // the action taken from it
};

// Add a node for a position; returns its index. (Same as add_node in mcts.cuh.)
template <int S>
HD int add_node_n(TreeN<S> &tree, const uint8_t *cells, int side) {
    int idx = tree.count;                                 // the new node goes in the first free slot
    tree.count++;                                         // and that slot is now in use
    NodeN<S> &n = tree.nodes[idx];                        // write straight into the array
    uint8_t me = (uint8_t)(side + 1);                     // colour of the player to move

    for (int sq = 0; sq < S * S; sq++) {                  // every square
        n.cells[sq] = cells[sq];                          // copy the position
    }
    n.side = side;                                        // who is to move

    n.num_legal = 0;                                      // count the legal squares
    for (int sq = 0; sq < S * S; sq++) {                  // every square
        if (is_legal<S>(cells, sq, me)) {                 // the mover may play here
            n.legal[sq] = 1;                              // mark it legal
        } else {                                          // the mover may not
            n.legal[sq] = 0;                              // mark it illegal
        }
        n.num_legal += n.legal[sq];                       // count it
    }

    if (n.num_legal == 0 && !has_legal<S>(cells, 3 - me)) {   // nobody can move
        n.terminal = 1;                                   // game over
    } else {                                              // somebody can still move
        n.terminal = 0;                                   // the game goes on
    }
    if (n.terminal) {                                     // a finished game...
        n.terminal_value = result_for<S>(cells, me);      // ...has a known result
    } else {                                              // a game still going...
        n.terminal_value = 0.0f;                          // ...has none yet
    }

    n.total_visits = 0;                                   // no simulation has passed through yet
    for (int a = 0; a < NodeN<S>::A; a++) {               // every action
        n.child[a] = -1;                                  // not in the tree yet
        n.visits[a] = 0;                                  // never tried
        n.value_sum[a] = 0.0f;                            // no results
        n.prior[a] = 0.0f;                                // no prior until the node is expanded
    }

    return idx;                                           // the new node's index
}

// PUCT score of action a: average result so far + exploration bonus. (Same as puct_score.)
template <int S>
HD float puct_score_n(const NodeN<S> &n, int a) {
    float q = 0.0f;                                       // average result so far (0 if never tried)
    if (n.visits[a] != 0) {                               // tried at least once
        q = n.value_sum[a] / (float)n.visits[a];          // the average
    }

    // exploration bonus: big for actions the network likes, shrinking as they get tried
    float u = C_PUCT_N * n.prior[a] * sqrtf((float)n.total_visits + 1.0f)
              / (1.0f + (float)n.visits[a]);

    return q + u;                                         // the score
}

// The legal action with the highest score; pass when there is no legal square. (Same as select_action.)
template <int S>
HD int select_action_n(const NodeN<S> &n) {
    if (n.num_legal == 0) {                               // no legal square
        return S * S;                                     // the only action is to pass
    }

    float best = -1e30f;                                  // best score so far
    int idx = -1;                                         // its action
    for (int sq = 0; sq < S * S; sq++) {                  // every square, lowest first
        if (!n.legal[sq]) {                               // an illegal square
            continue;                                     // is skipped
        }
        float score = puct_score_n<S>(n, sq);             // how promising it looks
        if (score > best) {                               // strictly better (a tie keeps the first)
            best = score;                                 // remember the score
            idx = sq;                                     // and the action
        }
    }

    return idx;                                           // the best action
}

// SELECT: walk down from the root, adding one new node at the bottom. (Same as select_leaf.)
template <int S>
HD int select_leaf_n(TreeN<S> &tree, PathN &path) {
    path.depth = 0;                                       // the path starts empty
    int cur = 0;                                          // start at the root

    while (!tree.nodes[cur].terminal) {                   // until we reach a finished game
        int a = select_action_n<S>(tree.nodes[cur]);      // the most promising action here
        path.node[path.depth] = cur;                      // remember the node...
        path.action[path.depth] = a;                      // ...and the action taken from it
        path.depth++;                                     // one step longer
        if (tree.nodes[cur].child[a] == -1) {             // stepping off the tree
            uint8_t next[S * S];                          // the position after action a
            const NodeN<S> &n = tree.nodes[cur];          // the node we are leaving
            for (int sq = 0; sq < S * S; sq++) {          // every square
                next[sq] = n.cells[sq];                   // copy its board
            }
            if (a != S * S) {                             // a real move (a pass changes nothing)
                play_cell<S>(next, a, (uint8_t)(n.side + 1));   // play it
            }
            int child = add_node_n<S>(tree, next, n.side ^ 1);   // add the new position; the other player is to move
            tree.nodes[cur].child[a] = child;             // link it
            return child;                                 // it is the leaf
        }
        cur = tree.nodes[cur].child[a];                   // already in the tree: move down into it
    }

    return cur;                                           // a finished game: the leaf
}

// EXPAND: keep the network's priors for legal actions only, scaled to add up to 1. (Same as expand.)
template <int S>
HD void expand_n(TreeN<S> &tree, int leaf, const float *priors) {
    NodeN<S> &n = tree.nodes[leaf];                       // the node that was just evaluated
    float total = 0.0f;                                   // sum of the legal priors

    for (int a = 0; a < NodeN<S>::A; a++) {               // every action
        bool legal;                                       // may the player to move take action a?
        if (a == S * S) {                                 // the pass action
            legal = (n.num_legal == 0);                   // is legal only when no square is
        } else {                                          // a square
            legal = (n.legal[a] != 0);                    // is legal when it is marked so
        }
        if (legal) {                                      // a legal action
            n.prior[a] = priors[a];                       // keeps the network's prior
        } else {                                          // an illegal one
            n.prior[a] = 0.0f;                            // gets no prior at all
        }
        total += n.prior[a];                              // add it up
    }

    if (total > 0.0f) {                                   // the network gave the legal actions some weight
        for (int a = 0; a < NodeN<S>::A; a++) {           // every action
            n.prior[a] /= total;                          // rescale to add up to 1
        }
    }
}

// BACKUP: send the leaf's value up the path, flipping the sign at every step. (Same as backup.)
template <int S>
HD void backup_n(TreeN<S> &tree, const PathN &path, float leaf_value) {
    float value = leaf_value;                             // seen by the player to move at the leaf
    for (int i = path.depth - 1; i >= 0; i--) {           // from just above the leaf up to the root
        value = -value;                                   // one step up, the other player is to move
        NodeN<S> &n = tree.nodes[path.node[i]];           // the node this step started from
        int a = path.action[i];                           // the action taken there
        n.visits[a] += 1;                                 // one more simulation through this action
        n.value_sum[a] += value;                          // its result, seen by n's mover
        n.total_visits += 1;                              // one more simulation through n
    }
}
