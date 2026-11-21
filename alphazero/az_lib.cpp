// ---------------------------------------------------------------------------
// az_lib.cpp
//
// Batched AlphaZero search for MANY games at once, as a shared library that
// Python calls (through ctypes, see az.py). It uses the single-game search in
// mcts.cuh, with the real network in place of fake_net.
//
// One tree per game lives in normal (CPU) memory. The search for all games
// moves forward together, one simulation at a time:
//
//     az_set_roots    every tree starts again from its game's current position;
//                     the root positions are written out for the network
//     (Python)        the network evaluates all the roots in ONE batch
//     az_expand_roots the roots get their priors
//     repeat S times:
//         az_select   every tree walks down to a leaf (SELECT); the leaf
//                     positions are written out for the network
//         (Python)    the network evaluates all the leaves in ONE batch
//         az_backup   every tree stores the priors at its leaf (EXPAND) and
//                     sends the value back up its path (BACKUP)
//     az_visits       the visit counts at every root = the search's answer
//
// The tree work for different games is independent, so it is shared between
// CPU threads with OpenMP. The network work is batched on the GPU.
//
// Positions are always handled from the point of view of the player to move
// ("my discs", "their discs"), the same way the network sees them, so the
// colours of the real game never matter here.
// ---------------------------------------------------------------------------
#include <vector>                  // std::vector, to hold the trees
#include "mcts.cuh"                // Tree, Node, Path, select_leaf, expand, backup, add_node
#include "../interface/env.cuh"    // env_write_outputs: board -> network input planes + legal mask

// Everything the library keeps between calls.
struct Search {
    int n;                         // how many games (= trees)
    std::vector<Tree> trees;       // one tree per game
    std::vector<Path> paths;       // the path the last SELECT took in each tree
    std::vector<int>  leaves;      // the leaf the last SELECT reached in each tree
};

// Rebuild a board from one row of network input: plane 0 = my discs, plane 1 = their discs.
// "Me" is put in the black slot with black to move; the rules do not care about colours.
static Board board_from_obs(const float *obs) {
    Board b;                                            // the board we are going to fill in
    b.black = 0;                                        // no discs yet
    b.white = 0;                                        // no discs yet
    for (int sq = 0; sq < 64; sq++) {                   // go through all 64 squares
        if (obs[sq] > 0.5f)      b.black |= 1ULL << sq; // plane 0: the mover's disc is here
        if (obs[64 + sq] > 0.5f) b.white |= 1ULL << sq; // plane 1: the other player's disc is here
    }
    b.side = 0;                                         // the mover plays the "black" slot
    return b;                                           // done
}

// Write the network input for one node into row i of obs/mask.
// A finished position has no legal action at all; to keep the network's
// softmax well defined, pass is switched on there. Its output is not used.
static void write_node(const Node &node, float *obs, uint8_t *mask, int i) {
    float   *o = obs  + (size_t)i * OBS_SIZE;           // this game's row of network input
    uint8_t *m = mask + (size_t)i * MASK_SIZE;          // this game's row of the legal mask
    env_write_outputs(node.board, o, m);                // the same planes and mask the environment writes
    if (node.terminal) m[PASS_ACTION] = 1;              // keep at least one action "legal" (see above)
}

extern "C" { // plain C names, so Python can find the functions by name

// Make the trees for n games. Returns a handle that the other functions take.
void *az_create(int n) {
    Search *s = new Search();                           // the library's state
    s->n = n;                                           // number of games
    s->trees.resize(n);                                 // one tree each (about 0.5 MB per tree)
    s->paths.resize(n);                                 // one path each
    s->leaves.assign(n, 0);                             // one leaf index each
    return s;                                           // hand it to Python
}

// Free everything az_create made.
void az_destroy(void *handle) {
    delete (Search *)handle;                            // the vectors free their memory themselves
}

// The largest number of simulations a tree has room for.
int az_max_simulations() {
    return MAX_NODES - 2;                               // the root, plus at most one new node per simulation
}

// Start every tree again from a root position given as network input rows.
//   root_obs : [n, 3, 8, 8] the positions to search from (as the environment writes them)
//   obs, mask: [n, 3, 8, 8] and [n, 65] filled with the ROOT positions, for the network
int az_set_roots(void *handle, const float *root_obs, float *obs, uint8_t *mask) {
    Search *s = (Search *)handle;                       // the library's state
    #pragma omp parallel for schedule(static)           // games are independent: share them between CPU threads
    for (int i = 0; i < s->n; i++) {                    // every game
        Tree &t = s->trees[i];                          // its tree
        t.count = 0;                                    // throw the old tree away
        int root = add_node(t, board_from_obs(root_obs + (size_t)i * OBS_SIZE));   // node 0 = the current position
        write_node(t.nodes[root], obs, mask, i);        // hand the root to the network
    }
    return 0;                                           // no errors
}

// Give every root its priors (the network's policy, possibly with exploration noise mixed in).
//   priors: [n, 65]
int az_expand_roots(void *handle, const float *priors) {
    Search *s = (Search *)handle;                       // the library's state
    #pragma omp parallel for schedule(static)           // share the games between CPU threads
    for (int i = 0; i < s->n; i++) {                    // every game
        NetOutput out;                                  // the shape expand() takes
        for (int a = 0; a < NUM_ACTIONS; a++) out.prior[a] = priors[(size_t)i * NUM_ACTIONS + a];   // copy this game's row
        out.value = 0.0f;                               // the root's value is not used
        if (!s->trees[i].nodes[0].terminal) expand(s->trees[i], 0, out);   // a finished root has nothing to expand
    }
    return 0;                                           // no errors
}

// SELECT in every tree: walk down to a leaf and write the leaf positions for the network.
//   obs, mask: [n, 3, 8, 8] and [n, 65] filled with the LEAF positions
//   terminal : [n] 1 where the leaf is a finished game (its value is known, the network's is ignored)
// Returns 1 if a tree ran out of room (too many simulations), else 0.
int az_select(void *handle, float *obs, uint8_t *mask, uint8_t *terminal) {
    Search *s = (Search *)handle;                       // the library's state
    int full = 0;                                       // becomes 1 if any tree has no room left
    #pragma omp parallel for schedule(static) reduction(|:full)   // share the games; combine the "full" flags
    for (int i = 0; i < s->n; i++) {                    // every game
        Tree &t = s->trees[i];                          // its tree
        if (t.count >= MAX_NODES - 1) { full = 1; continue; }   // no room for another node: report it
        int leaf = select_leaf(t, s->paths[i]);         // walk down, adding one new node at the bottom
        s->leaves[i] = leaf;                            // remember where this simulation ended
        terminal[i] = (uint8_t)t.nodes[leaf].terminal;  // finished game or not
        write_node(t.nodes[leaf], obs, mask, i);        // hand the leaf to the network
    }
    return full;                                        // 0 = fine
}

// EXPAND + BACKUP in every tree, with the network's answer for the leaves.
//   priors: [n, 65] policy at each leaf;  values: [n] value at each leaf, seen by the player to move there
int az_backup(void *handle, const float *priors, const float *values) {
    Search *s = (Search *)handle;                       // the library's state
    #pragma omp parallel for schedule(static)           // share the games between CPU threads
    for (int i = 0; i < s->n; i++) {                    // every game
        Tree &t = s->trees[i];                          // its tree
        int leaf = s->leaves[i];                        // where the last SELECT ended
        float value;                                    // the value to send up the path
        if (t.nodes[leaf].terminal) {                   // a finished game
            value = t.nodes[leaf].terminal_value;       // the real result, no network needed
        } else {                                        // a new position
            NetOutput out;                              // the shape expand() takes
            for (int a = 0; a < NUM_ACTIONS; a++) out.prior[a] = priors[(size_t)i * NUM_ACTIONS + a];   // copy this game's row
            out.value = values[i];                      // the network's value
            expand(t, leaf, out);                       // store the priors in the leaf
            value = values[i];                          // and use the network's value
        }
        backup(t, s->paths[i], value);                  // send it up, flipping the sign at every step
    }
    return 0;                                           // no errors
}

// The visit count of every root action: the search's answer.
//   visits: [n, 65]
int az_visits(void *handle, float *visits) {
    Search *s = (Search *)handle;                       // the library's state
    for (int i = 0; i < s->n; i++)                      // every game
        for (int a = 0; a < NUM_ACTIONS; a++)           // every action
            visits[(size_t)i * NUM_ACTIONS + a] = (float)s->trees[i].nodes[0].visits[a];   // copy the root's counts
    return 0;                                           // no errors
}

} // end of extern "C"
