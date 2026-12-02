// ---------------------------------------------------------------------------
// az_gpu.cu
//
// The batched AlphaZero search with the TREES ON THE GPU.
//
// This is the GPU twin of az_lib.cpp. That file keeps one search tree per game
// in CPU memory and walks all the trees with OpenMP threads, so every
// simulation has to copy the leaf positions to the GPU for the network and
// copy the network's answers back. Here the trees live in GPU memory and
// every step of the search is a CUDA kernel with ONE THREAD PER GAME, so the
// positions and the network's answers never leave the GPU.
//
// The search moves forward in the same five steps as az_lib.cpp:
//
//     azg_set_roots    every tree starts again from its game's current position;
//                      the root positions are written out for the network
//     (Python)         the network evaluates all the roots in ONE batch
//     azg_expand_roots the roots get their priors
//     repeat S times:
//         azg_select   every tree walks down to a leaf (SELECT); the leaf
//                      positions are written out for the network
//         (Python)     the network evaluates all the leaves in ONE batch
//         azg_backup   every tree stores the priors at its leaf (EXPAND) and
//                      sends the value back up its path (BACKUP)
//     azg_visits       the visit counts at every root = the search's answer
//
// HOW THE CODE IS ORGANISED
//   1. "step_*" functions: what ONE game does in each step. They are marked HD,
//      so the same function is compiled for the CPU and for the GPU. They call
//      the single-game search in mcts.cuh (add_node, select_leaf, expand,
//      backup), exactly as az_lib.cpp does.
//   2. "k_*" kernels: each one runs step_* with thread i doing game i. This is
//      the GPU version of az_lib.cpp's "#pragma omp parallel for" loops.
//   3. "azg_*" functions: what Python calls (through ctypes, see az_gpu.py).
//      Each one either launches its kernel (GPU memory) or runs a plain loop
//      over the games (CPU memory). The CPU path exists so the code can be
//      tested on any machine; on Euler the GPU path is the one that matters.
//
// WHO OWNS THE MEMORY
//   This library never allocates anything. Python creates PyTorch tensors for
//   the trees, the paths, the network input and the answers, and passes their
//   ADDRESSES in. The kernels read and write that memory directly, and they
//   are queued on PyTorch's current CUDA stream, so they run in order with the
//   network's work without any extra synchronisation. This is the same
//   pattern as interface/env_lib.cu.
//
// Built two ways from this one file (see alphazero/Makefile):
//   make libaz_gpu.so       with nvcc: the GPU path and the CPU path (Euler)
//   make libaz_gpu_cpu.so   with g++ : the CPU path only (any machine)
//
// Every azg_* step function returns 0 when it worked, or an error number.
// ---------------------------------------------------------------------------
#include "mcts.cuh"                // Tree, Node, Path, add_node, select_leaf, expand, backup (Jeffrey's search)
#include "../interface/env.cuh"    // env_write_outputs: board -> network input planes + legal mask

#define AZG_ERR_NO_CUDA -1         // returned when the GPU path is asked for but this build has none
#define AZG_THREADS     128        // threads per block for every kernel (any multiple of 32 works)

// The arrays that belong to the search itself, packed together so a kernel
// can take them as ONE argument. All of them are owned by PyTorch tensors.
struct SearchArrays {
    int      n;        // how many games (= trees)
    Tree    *trees;    // [n] one search tree per game (about 0.5 MB each)
    Path    *paths;    // [n] the path the last SELECT took in each tree (BACKUP walks it back up)
    int32_t *leaves;   // [n] the leaf the last SELECT reached in each tree (-1 = none)
};

// Turn the raw addresses Python passes in into the struct above.
static SearchArrays pack(int n, void *trees, void *paths, void *leaves) {
    SearchArrays s;                    // the struct the step functions use
    s.n      = n;                      // number of games
    s.trees  = (Tree *)trees;          // the trees
    s.paths  = (Path *)paths;          // the paths
    s.leaves = (int32_t *)leaves;      // the leaf indices
    return s;                          // ready to use
}

// ===========================================================================
// 1. What ONE game does in each step (compiled for both CPU and GPU)
// ===========================================================================

// Rebuild a board from one row of network input: plane 0 = my discs, plane 1 = their discs.
// "Me" is put in the black slot with black to move; the rules do not care about colours.
// (Same as board_from_obs in az_lib.cpp, but marked HD so the GPU can run it too.)
HD Board azg_board_from_obs(const float *obs) {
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
// (Same as write_node in az_lib.cpp.)
HD void azg_write_node(const Node &node, float *obs, uint8_t *mask, int i) {
    float   *o = obs  + (size_t)i * OBS_SIZE;           // this game's row of network input
    uint8_t *m = mask + (size_t)i * MASK_SIZE;          // this game's row of the legal mask
    env_write_outputs(node.board, o, m);                // the same planes and mask the environment writes
    if (node.terminal) m[PASS_ACTION] = 1;              // keep at least one action "legal" (see above)
}

// Game i: throw the old tree away, make node 0 = the position in root_obs row i,
// and write that position out for the network.
HD void step_set_root(SearchArrays s, int i, const float *root_obs, float *obs, uint8_t *mask) {
    Tree &t = s.trees[i];                                                    // this game's tree
    t.count = 0;                                                             // empty it (old nodes are simply overwritten later)
    int root = add_node(t, azg_board_from_obs(root_obs + (size_t)i * OBS_SIZE));   // node 0 = the current position
    azg_write_node(t.nodes[root], obs, mask, i);                             // hand the root to the network
    s.leaves[i] = -1;                                                        // no SELECT has happened yet
}

// Game i: give the root its priors (row i of priors, possibly with noise already mixed in by Python).
HD void step_expand_root(SearchArrays s, int i, const float *priors) {
    Tree &t = s.trees[i];                                                    // this game's tree
    if (t.nodes[0].terminal) return;                                         // a finished root has nothing to expand
    NetOutput out;                                                           // the shape expand() takes
    for (int a = 0; a < NUM_ACTIONS; a++) out.prior[a] = priors[(size_t)i * NUM_ACTIONS + a];   // copy this game's row
    out.value = 0.0f;                                                        // the root's value is not used
    expand(t, 0, out);                                                       // store the priors (illegal ones become 0)
}

// Game i: SELECT. Walk down the tree to a leaf (adding one new node at the
// bottom) and write the leaf position out for the network.
HD void step_select(SearchArrays s, int i, float *obs, uint8_t *mask, uint8_t *terminal, int32_t *overflow) {
    Tree &t = s.trees[i];                                                    // this game's tree
    if (t.count >= MAX_NODES - 1) {                                          // no room for another node
        *overflow = 1;                                                       // tell Python (every thread that gets here writes the same 1)
        s.leaves[i] = -1;                                                    // and make BACKUP skip this game
        terminal[i] = 1;                                                     // (so nobody trusts this row)
        return;                                                              // nothing else to do
    }
    int leaf = select_leaf(t, s.paths[i]);                                   // walk down, adding one new node at the bottom
    s.leaves[i] = leaf;                                                      // remember where this simulation ended
    terminal[i] = (uint8_t)t.nodes[leaf].terminal;                           // finished game or not
    azg_write_node(t.nodes[leaf], obs, mask, i);                             // hand the leaf to the network
}

// Game i: EXPAND the leaf with the network's priors, then BACKUP the value along the path.
HD void step_backup(SearchArrays s, int i, const float *priors, const float *values) {
    int leaf = s.leaves[i];                                                  // where the last SELECT ended
    if (leaf < 0) return;                                                    // SELECT ran out of room: nothing to back up
    Tree &t = s.trees[i];                                                    // this game's tree
    float value;                                                             // the value to send up the path
    if (t.nodes[leaf].terminal) {                                            // a finished game
        value = t.nodes[leaf].terminal_value;                                // the real result, no network needed
    } else {                                                                 // a new position
        NetOutput out;                                                       // the shape expand() takes
        for (int a = 0; a < NUM_ACTIONS; a++) out.prior[a] = priors[(size_t)i * NUM_ACTIONS + a];   // copy this game's row
        out.value = values[i];                                               // the network's value
        expand(t, leaf, out);                                                // store the priors in the leaf
        value = values[i];                                                   // and use the network's value
    }
    backup(t, s.paths[i], value);                                            // send it up, flipping the sign at every step
}

// Game i: copy the root's visit counts into row i of visits (the search's answer).
HD void step_visits(SearchArrays s, int i, float *visits) {
    const Node &root = s.trees[i].nodes[0];                                  // the real position
    for (int a = 0; a < NUM_ACTIONS; a++)                                    // every action
        visits[(size_t)i * NUM_ACTIONS + a] = (float)root.visits[a];         // how often the search tried it
}

// ===========================================================================
// 2. The kernels: thread i does game i
// ===========================================================================
#ifdef __CUDACC__  // kernels only exist when nvcc compiles this file

// Every kernel starts the same way: work out which game this thread owns, and
// stop if that is past the last game (the last block is usually not full).
#define GAME_INDEX_OR_RETURN(s)                                       \
    int i = blockIdx.x * blockDim.x + threadIdx.x; /* this thread's game */ \
    if (i >= (s).n) return;                        /* a spare thread in the last block */

__global__ void k_set_roots(SearchArrays s, const float *root_obs, float *obs, uint8_t *mask) {
    GAME_INDEX_OR_RETURN(s)
    step_set_root(s, i, root_obs, obs, mask);
}

__global__ void k_expand_roots(SearchArrays s, const float *priors) {
    GAME_INDEX_OR_RETURN(s)
    step_expand_root(s, i, priors);
}

__global__ void k_select(SearchArrays s, float *obs, uint8_t *mask, uint8_t *terminal, int32_t *overflow) {
    GAME_INDEX_OR_RETURN(s)
    step_select(s, i, obs, mask, terminal, overflow);
}

__global__ void k_backup(SearchArrays s, const float *priors, const float *values) {
    GAME_INDEX_OR_RETURN(s)
    step_backup(s, i, priors, values);
}

__global__ void k_visits(SearchArrays s, float *visits) {
    GAME_INDEX_OR_RETURN(s)
    step_visits(s, i, visits);
}

// How many blocks of AZG_THREADS threads cover n games (rounded up).
static int blocks_for(int n) { return (n + AZG_THREADS - 1) / AZG_THREADS; }

// Switches to the GPU that owns the memory for as long as it exists, then
// switches back, so the caller's choice of "current GPU" is not disturbed.
// (The same steps interface/env_lib.cu writes out by hand in every function.)
struct DeviceGuard {
    int before = 0;                    // the GPU that was current when we were called
    cudaError_t err;                   // cudaSuccess, or what went wrong
    explicit DeviceGuard(int device) {
        err = cudaGetDevice(&before);                  // remember the caller's GPU
        if (err == cudaSuccess) err = cudaSetDevice(device);   // launch on the GPU that owns the memory
    }
    ~DeviceGuard() { cudaSetDevice(before); }          // put the caller's GPU back
};

#endif  // __CUDACC__

// ===========================================================================
// 3. What Python calls
// ===========================================================================
// Every step function takes the same last three arguments:
//   on_gpu : 1 = the addresses are GPU memory (launch the kernel), 0 = CPU memory (plain loop)
//   device : which GPU the memory is on (ignored for CPU memory)
//   stream : PyTorch's current CUDA stream, so our kernel is queued in order with
//            the network's work (ignored for CPU memory)
//
// LAUNCH(kernel, args...) is the GPU half of every function below: switch to the
// right GPU, queue the kernel on PyTorch's stream, and report whether the launch
// was accepted. Without CUDA it reports that this build has no GPU path.
#ifdef __CUDACC__
#define LAUNCH(kernel, ...)                                                        \
    {                                                                              \
        DeviceGuard guard(device);                    /* use the right GPU */       \
        if (guard.err != cudaSuccess) return (int)guard.err;   /* bad device */     \
        kernel<<<blocks_for(n), AZG_THREADS, 0, (cudaStream_t)stream>>>(__VA_ARGS__); \
        return (int)cudaGetLastError();               /* 0 if the launch was accepted */ \
    }
#else
#define LAUNCH(kernel, ...)                                                        \
    {                                                                              \
        (void)device; (void)stream;                   /* unused in this build */    \
        return AZG_ERR_NO_CUDA;                       /* no GPU path here */        \
    }
#endif

extern "C" { // plain C names, so Python can find the functions by name

// Does this build contain the GPU path? 1 = yes (built with nvcc), 0 = no.
int azg_has_cuda() {
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}

// Sizes Python needs to allocate the tensors and to check they agree with net.py.
long long azg_tree_bytes()   { return (long long)sizeof(Tree); }   // bytes of one search tree
long long azg_path_bytes()   { return (long long)sizeof(Path); }   // bytes of one path
int azg_obs_size()           { return OBS_SIZE; }                  // numbers per game in obs (3 planes x 64)
int azg_mask_size()          { return MASK_SIZE; }                 // numbers per game in mask (65 actions)
int azg_max_simulations()    { return MAX_NODES - 2; }             // the root, plus at most one new node per simulation

// Start every tree again from a root position given as network input rows.
//   root_obs : [n, 3, 8, 8] the positions to search from
//   obs, mask: [n, 3, 8, 8] and [n, 65] filled with the ROOT positions, for the network
int azg_set_roots(int n, void *trees, void *paths, void *leaves,
                  const void *root_obs, void *obs, void *mask,
                  int on_gpu, int device, void *stream) {
    if (n <= 0) return 0;                                            // nothing to do (and a 0-block launch is an error)
    SearchArrays s = pack(n, trees, paths, leaves);                  // wrap the addresses
    const float *r = (const float *)root_obs;                        // typed views of the other arrays
    float *o = (float *)obs;
    uint8_t *m = (uint8_t *)mask;
    if (!on_gpu) {                                                   // CPU memory: the plain loop
        for (int i = 0; i < n; i++) step_set_root(s, i, r, o, m);
        return 0;
    }
    LAUNCH(k_set_roots, s, r, o, m)                                  // GPU memory: one thread per game
}

// Give every root its priors.
//   priors: [n, 65]
int azg_expand_roots(int n, void *trees, void *paths, void *leaves,
                     const void *priors, int on_gpu, int device, void *stream) {
    if (n <= 0) return 0;
    SearchArrays s = pack(n, trees, paths, leaves);
    const float *p = (const float *)priors;
    if (!on_gpu) {
        for (int i = 0; i < n; i++) step_expand_root(s, i, p);
        return 0;
    }
    LAUNCH(k_expand_roots, s, p)
}

// SELECT in every tree: walk down to a leaf and write the leaf positions for the network.
//   obs, mask: [n, 3, 8, 8] and [n, 65] filled with the LEAF positions
//   terminal : [n] 1 where the leaf is a finished game (its value is known, the network's is ignored)
//   overflow : [1] set to 1 if any tree ran out of room (Python checks it once per search)
int azg_select(int n, void *trees, void *paths, void *leaves,
               void *obs, void *mask, void *terminal, void *overflow,
               int on_gpu, int device, void *stream) {
    if (n <= 0) return 0;
    SearchArrays s = pack(n, trees, paths, leaves);
    float *o = (float *)obs;
    uint8_t *m = (uint8_t *)mask;
    uint8_t *term = (uint8_t *)terminal;
    int32_t *full = (int32_t *)overflow;
    if (!on_gpu) {
        for (int i = 0; i < n; i++) step_select(s, i, o, m, term, full);
        return 0;
    }
    LAUNCH(k_select, s, o, m, term, full)
}

// EXPAND + BACKUP in every tree, with the network's answer for the leaves.
//   priors: [n, 65] policy at each leaf;  values: [n] value at each leaf, seen by the player to move there
int azg_backup(int n, void *trees, void *paths, void *leaves,
               const void *priors, const void *values,
               int on_gpu, int device, void *stream) {
    if (n <= 0) return 0;
    SearchArrays s = pack(n, trees, paths, leaves);
    const float *p = (const float *)priors;
    const float *v = (const float *)values;
    if (!on_gpu) {
        for (int i = 0; i < n; i++) step_backup(s, i, p, v);
        return 0;
    }
    LAUNCH(k_backup, s, p, v)
}

// The visit count of every root action: the search's answer.
//   visits: [n, 65]
int azg_visits(int n, void *trees, void *paths, void *leaves,
               void *visits, int on_gpu, int device, void *stream) {
    if (n <= 0) return 0;
    SearchArrays s = pack(n, trees, paths, leaves);
    float *v = (float *)visits;
    if (!on_gpu) {
        for (int i = 0; i < n; i++) step_visits(s, i, v);
        return 0;
    }
    LAUNCH(k_visits, s, v)
}

} // end of extern "C"
