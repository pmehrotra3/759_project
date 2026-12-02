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
        if (obs[sq] > 0.5f) {                           // plane 0 is set here
            b.black |= 1ULL << sq;                      // the mover's disc is on this square
        }
        if (obs[64 + sq] > 0.5f) {                      // plane 1 is set here
            b.white |= 1ULL << sq;                      // the other player's disc is on this square
        }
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
    if (node.terminal) {                                // a finished game has no legal action
        m[PASS_ACTION] = 1;                             // keep at least one action "legal" (see above)
    }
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
        // node 0 = the current position, rebuilt from this game's row of root_obs
        int root = add_node(t, board_from_obs(root_obs + (size_t)i * OBS_SIZE));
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
        for (int a = 0; a < NUM_ACTIONS; a++) {         // every action
            out.prior[a] = priors[(size_t)i * NUM_ACTIONS + a];   // copy this game's row
        }
        out.value = 0.0f;                               // the root's value is not used
        if (!s->trees[i].nodes[0].terminal) {           // a finished root has nothing to expand
            expand(s->trees[i], 0, out);                // store the priors in the root
        }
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
        if (t.count >= MAX_NODES - 1) {                 // no room for another node
            full = 1;                                   // report it
            continue;                                   // and skip this game
        }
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
            for (int a = 0; a < NUM_ACTIONS; a++) {     // every action
                out.prior[a] = priors[(size_t)i * NUM_ACTIONS + a];   // copy this game's row
            }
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
    for (int i = 0; i < s->n; i++) {                    // every game
        for (int a = 0; a < NUM_ACTIONS; a++) {         // every action
            visits[(size_t)i * NUM_ACTIONS + a] = (float)s->trees[i].nodes[0].visits[a];   // copy the root's counts
        }
    }
    return 0;                                           // no errors
}

} // end of extern "C"

// ===========================================================================
// The same batched search for S x S boards (mcts_n.cuh), S = 6, 8, 10, 12.
// One class per board size behind one common interface, so Python can use a
// single set of functions (azn_*) and pass the size once, to azn_create.
// ===========================================================================
#include "mcts_n.cuh"   // TreeN, PathN, add_node_n, select_leaf_n, expand_n, backup_n

// What every board size can do (Python only ever sees a pointer to this).
struct SearchN {
    virtual ~SearchN() {}                                                       // so delete frees the right class
    virtual void set_roots(const float *root_obs, float *obs, uint8_t *mask) = 0;   // new trees from root positions
    virtual void expand_roots(const float *priors) = 0;                         // priors for the roots
    virtual int  select(float *obs, uint8_t *mask, uint8_t *terminal) = 0;      // SELECT in every tree
    virtual void backup(const float *priors, const float *values) = 0;          // EXPAND + BACKUP in every tree
    virtual void visits(float *out) = 0;                                        // root visit counts
};

// The search for one board size S.
template <int S>
struct SearchSized : SearchN {
    static const int A = S * S + 1;                       // actions per position
    int n;                                                // how many games (= trees)
    std::vector<TreeN<S>> trees;                          // one tree per game
    std::vector<PathN> paths;                             // the path the last SELECT took in each tree
    std::vector<int> leaves;                              // the leaf it reached

    // Allocate everything: one tree, one path and one leaf index per game.
    explicit SearchSized(int games) : n(games), trees(games), paths(games), leaves(games, 0) {}

    // Write one node's network input into row i (pass switched on for finished games, as in write_node).
    void write(const NodeN<S> &node, float *obs, uint8_t *mask, int i) {
        float *o = obs + (size_t)i * 3 * S * S;           // this game's row of network input
        uint8_t *m = mask + (size_t)i * A;                // this game's row of the legal mask
        write_outputs_n<S>(node.cells, (uint8_t)(node.side + 1), o, m);   // planes and mask for the player to move
        if (node.terminal) {                              // a finished game has no legal action
            m[S * S] = 1;                                 // keep one action "legal" so the softmax is defined
        }
    }

    // Start every tree again from the root positions (one row of network input per game).
    void set_roots(const float *root_obs, float *obs, uint8_t *mask) override {
        #pragma omp parallel for schedule(static)         // games are independent
        for (int i = 0; i < n; i++) {                     // every game
            const float *r = root_obs + (size_t)i * 3 * S * S;   // its root position as network input
            uint8_t cells[S * S];                         // rebuilt as a board: the mover plays black
            for (int sq = 0; sq < S * S; sq++) {          // every square
                if (r[sq] > 0.5f) {                       // plane 0 is set here
                    cells[sq] = 1;                        // the mover's disc (black)
                } else if (r[S * S + sq] > 0.5f) {        // plane 1 is set here
                    cells[sq] = 2;                        // the other player's disc (white)
                } else {                                  // neither plane is set
                    cells[sq] = 0;                        // an empty square
                }
            }
            trees[i].count = 0;                           // throw the old tree away
            add_node_n<S>(trees[i], cells, 0);            // node 0 = the current position, the mover to play
            write(trees[i].nodes[0], obs, mask, i);       // hand the root to the network
        }
    }

    // Give every root its priors.
    void expand_roots(const float *priors) override {
        #pragma omp parallel for schedule(static)         // games are independent
        for (int i = 0; i < n; i++) {                     // every game
            if (!trees[i].nodes[0].terminal) {            // a finished root has nothing to expand
                expand_n<S>(trees[i], 0, priors + (size_t)i * A);   // store this game's row of priors
            }
        }
    }

    // SELECT in every tree; returns 1 if a tree ran out of room.
    int select(float *obs, uint8_t *mask, uint8_t *terminal) override {
        int full = 0;                                     // becomes 1 if a tree has no room left
        #pragma omp parallel for schedule(static) reduction(|:full)   // games are independent
        for (int i = 0; i < n; i++) {                     // every game
            if (trees[i].count >= MAX_NODES_N - 1) {      // no room for another node
                full = 1;                                 // report it
                continue;                                 // and skip this game
            }
            int leaf = select_leaf_n<S>(trees[i], paths[i]);   // walk down, adding one node
            leaves[i] = leaf;                             // remember where it ended
            terminal[i] = (uint8_t)trees[i].nodes[leaf].terminal;   // finished game or not
            write(trees[i].nodes[leaf], obs, mask, i);    // hand the leaf to the network
        }
        return full;                                      // 0 = fine
    }

    // EXPAND + BACKUP in every tree, with the network's answer for the leaves.
    void backup(const float *priors, const float *values) override {
        #pragma omp parallel for schedule(static)         // games are independent
        for (int i = 0; i < n; i++) {                     // every game
            const NodeN<S> &leaf = trees[i].nodes[leaves[i]];   // where the last SELECT ended
            float value = leaf.terminal_value;            // a finished game: the real result
            if (!leaf.terminal) {                         // a new position:
                expand_n<S>(trees[i], leaves[i], priors + (size_t)i * A);   // store the network's priors
                value = values[i];                        // and use the network's value
            }
            backup_n<S>(trees[i], paths[i], value);       // send it up, flipping the sign at every step
        }
    }

    // The visit count of every root action.
    void visits(float *out) override {
        for (int i = 0; i < n; i++) {                     // every game
            for (int a = 0; a < A; a++) {                 // every action
                out[(size_t)i * A + a] = (float)trees[i].nodes[0].visits[a];   // the root's counts
            }
        }
    }
};

extern "C" { // plain C names, so Python can find the functions by name

// Make the trees for n games on an S x S board. Returns a handle, or null for an unsupported size.
void *azn_create(int size, int n) {
    switch (size) {                                       // one class per board size
        case 6:  return (SearchN *)new SearchSized<6>(n);   // 6 x 6
        case 8:  return (SearchN *)new SearchSized<8>(n);   // 8 x 8 (the same game as az_create, one byte per square)
        case 10: return (SearchN *)new SearchSized<10>(n);  // 10 x 10
        case 12: return (SearchN *)new SearchSized<12>(n);  // 12 x 12
        default: return nullptr;                          // not supported
    }
}

// Free everything azn_create made.
void azn_destroy(void *h) {
    delete (SearchN *)h;                                  // the virtual destructor frees the right class
}

// The largest number of simulations a tree has room for.
int azn_max_simulations() {
    return MAX_NODES_N - 2;                               // the root, plus at most one new node per simulation
}

// New trees from the root positions.
int azn_set_roots(void *h, const float *r, float *o, uint8_t *m) {
    ((SearchN *)h)->set_roots(r, o, m);                   // hand it to the class for this board size
    return 0;                                             // no errors
}

// Priors for the roots.
int azn_expand_roots(void *h, const float *p) {
    ((SearchN *)h)->expand_roots(p);                      // hand it to the class for this board size
    return 0;                                             // no errors
}

// SELECT in every tree; returns 1 if a tree ran out of room.
int azn_select(void *h, float *o, uint8_t *m, uint8_t *t) {
    return ((SearchN *)h)->select(o, m, t);               // hand it to the class for this board size
}

// EXPAND + BACKUP in every tree.
int azn_backup(void *h, const float *p, const float *v) {
    ((SearchN *)h)->backup(p, v);                         // hand it to the class for this board size
    return 0;                                             // no errors
}

// The answer: the visit count of every root action.
int azn_visits(void *h, float *out) {
    ((SearchN *)h)->visits(out);                          // hand it to the class for this board size
    return 0;                                             // no errors
}

} // end of extern "C"
