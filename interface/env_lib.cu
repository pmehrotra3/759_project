// ---------------------------------------------------------------------------
// env_lib.cu
//
// Turns the game environment in env.cuh into a shared library that Python can
// call (through ctypes, see env.py). This is the bridge between our CUDA code
// and PyTorch.
//
// The important idea: this library never allocates the game arrays itself.
// Python hands it the ADDRESSES of memory that PyTorch tensors already own.
//   - on_gpu = 1: the addresses are GPU memory, and our kernels read and write
//     the tensors' memory directly. Nothing is copied through the CPU.
//   - on_gpu = 0: the addresses are normal memory and the plain CPU loop runs.
//
// Built two ways from this one file:
//   make libothello_env.so       with nvcc: has both the GPU and the CPU path (Euler)
//   make libothello_env_cpu.so   with g++ : CPU path only (any machine)
//
// Every function returns 0 when it worked, or an error number when it did not.
// ---------------------------------------------------------------------------
#include "env.cuh"        // the environment itself: env_reset_*, env_step_*
#include "othello_n.cuh"  // the same for S x S boards: envn_reset_*, envn_step_*

#define ENV_ERR_NO_CUDA -1 // returned when the GPU path is asked for but this build has none

// Pack the separate addresses that Python passes in into the EnvArrays struct.
static EnvArrays pack_arrays(int n, void *black, void *white, void *side, void *obs,
                             void *mask, void *reward, void *status) {
    EnvArrays e;                       // the struct env.cuh works with
    e.n      = n;                      // number of games
    e.black  = (uint64_t *)black;      // black's discs (PyTorch stores these as int64, same 64 bits)
    e.white  = (uint64_t *)white;      // white's discs
    e.side   = (int32_t *)side;        // who is to move
    e.obs    = (float *)obs;           // network input planes
    e.mask   = (uint8_t *)mask;        // legal-action mask
    e.reward = (float *)reward;        // results of finished games
    e.status = (uint8_t *)status;      // step flags
    return e;                          // ready to use
}

extern "C" { // plain C names, so Python can find the functions by name

// Does this build contain the GPU path? 1 = yes (built with nvcc), 0 = no.
int env_has_cuda() {
#ifdef __CUDACC__  // built with nvcc
    return 1;      // the GPU path exists
#else              // built with a normal compiler
    return 0;      // CPU only
#endif             // end of the choice
}

// The sizes this library was built with, so Python can check they match net.py.
int env_obs_size() {
    return OBS_SIZE;                   // numbers per game in obs (3 planes x 64)
}
int env_mask_size() {
    return MASK_SIZE;                  // numbers per game in mask (65 actions)
}

// Restart every game.
//   device: which GPU the memory is on (ignored for CPU memory)
//   stream: the CUDA stream to queue the kernel on (PyTorch's current stream), or null
int env_reset(int n, void *black, void *white, void *side, void *obs, void *mask,
              void *reward, void *status, int on_gpu, int device, void *stream) {
    EnvArrays e = pack_arrays(n, black, white, side, obs, mask, reward, status);   // wrap the addresses
    if (!on_gpu) {                     // the memory is normal CPU memory
        env_reset_cpu(e);              // run the plain loop
        return 0;                      // done
    }

#ifdef __CUDACC__                      // the GPU path only exists when built with nvcc
    int before = 0;                                   // the GPU that was current when we were called
    cudaError_t err = cudaGetDevice(&before);         // remember it, so the caller's choice is not disturbed
    if (err != cudaSuccess) {                         // could not read it
        return (int)err;                              // report a problem
    }
    err = cudaSetDevice(device);                      // make sure we launch on the GPU that owns the memory
    if (err != cudaSuccess) {                         // no such GPU
        return (int)err;                              // report a bad device number
    }
    // Queue the kernel on PyTorch's stream, so it runs in order
    env_reset_gpu(e, (cudaStream_t)stream);
    err = cudaGetLastError();                         // 0 if the launch was accepted
    cudaSetDevice(before);                            // put the caller's GPU back as the current one
    return (int)err;                                  // report how the launch went
#else                                  // built without CUDA
    (void)device;                      // unused in this build
    (void)stream;                      // unused in this build
    return ENV_ERR_NO_CUDA;            // the caller asked for something this build cannot do
#endif                                 // end of the choice
}

// Move every game forward by one action. 'actions' holds one int32 per game and
// must live in the same kind of memory (CPU or GPU) as the other arrays.
int env_step(int n, void *black, void *white, void *side, void *obs, void *mask,
             void *reward, void *status, const void *actions,
             int on_gpu, int device, void *stream) {
    EnvArrays e = pack_arrays(n, black, white, side, obs, mask, reward, status);   // wrap the addresses
    if (!on_gpu) {                                    // the memory is normal CPU memory
        env_step_cpu(e, (const int32_t *)actions);    // run the plain loop
        return 0;                                     // done
    }

#ifdef __CUDACC__                                     // the GPU path only exists when built with nvcc
    int before = 0;                                   // the GPU that was current when we were called
    cudaError_t err = cudaGetDevice(&before);         // remember it, so the caller's choice is not disturbed
    if (err != cudaSuccess) {                         // could not read it
        return (int)err;                              // report a problem
    }
    err = cudaSetDevice(device);                      // make sure we launch on the GPU that owns the memory
    if (err != cudaSuccess) {                         // no such GPU
        return (int)err;                              // report a bad device number
    }
    env_step_gpu(e, (const int32_t *)actions, (cudaStream_t)stream);   // queue the kernel on PyTorch's stream
    err = cudaGetLastError();                         // 0 if the launch was accepted
    cudaSetDevice(before);                            // put the caller's GPU back as the current one
    return (int)err;                                  // report how the launch went
#else                                                 // built without CUDA
    (void)device;                                     // unused in this build
    (void)stream;                                     // unused in this build
    return ENV_ERR_NO_CUDA;                           // the caller asked for something this build cannot do
#endif                                                // end of the choice
}

// ---------------------------------------------------------------------------
// The same two calls for S x S boards (othello_n.cuh), S = 6, 8, 10 or 12.
// The board is one byte per square ('cells') instead of two 64-bit numbers.
// Returns ENV_ERR_BAD_SIZE for any other S.
// ---------------------------------------------------------------------------
#define ENV_ERR_BAD_SIZE -2 // returned when the board size is not one this library was built for

// Run fn<S>() for the S given at run time (each S is compiled separately, so the loops know their length).
#define DISPATCH_SIZE(size, CALL) \
    switch (size) {                                                    \
        case 6:  { constexpr int S = 6;  CALL; } break;               \
        case 8:  { constexpr int S = 8;  CALL; } break;               \
        case 10: { constexpr int S = 10; CALL; } break;               \
        case 12: { constexpr int S = 12; CALL; } break;               \
        default: return ENV_ERR_BAD_SIZE;                              \
    }

// Pack the addresses Python passes in.
static EnvNArrays pack_n(int n, void *cells, void *side, void *obs, void *mask, void *reward, void *status) {
    EnvNArrays e;                      // the struct othello_n.cuh works with
    e.n = n;                           // number of games
    e.cells = (uint8_t *)cells;        // the boards
    e.side = (int32_t *)side;          // who is to move
    e.obs = (float *)obs;              // network input
    e.mask = (uint8_t *)mask;          // legal actions
    e.reward = (float *)reward;        // results
    e.status = (uint8_t *)status;      // step flags
    return e;                          // ready to use
}

// Restart every S x S game.
int envn_reset(int size, int n, void *cells, void *side, void *obs, void *mask, void *reward, void *status,
               int on_gpu, int device, void *stream) {
    EnvNArrays e = pack_n(n, cells, side, obs, mask, reward, status);   // wrap the addresses
    if (!on_gpu) {                                                    // CPU memory
        DISPATCH_SIZE(size, envn_reset_cpu<S>(e));                    // the plain loop for this board size
        return 0;                                                     // done
    }

// The GPU path only exists when built with nvcc
#ifdef __CUDACC__
    int before = 0;                                                   // the caller's current GPU
    cudaError_t err = cudaGetDevice(&before);                         // remember it
    if (err != cudaSuccess) {                                         // could not read it
        return (int)err;                                              // report a problem
    }
    // Launch on the GPU that owns the memory
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {                                         // no such GPU
        return (int)err;                                              // report a bad device number
    }
    DISPATCH_SIZE(size, envn_reset_gpu<S>(e, (cudaStream_t)stream));  // queue the kernel on PyTorch's stream
    err = cudaGetLastError();                                         // 0 if the launch was accepted
    cudaSetDevice(before);                                            // put the caller's GPU back
    return (int)err;                                                  // report how the launch went
#else                                                                 // built without CUDA
    (void)device;                                                     // unused in this build
    (void)stream;                                                     // unused in this build
    return ENV_ERR_NO_CUDA;                                           // cannot do GPU work
#endif                                                                // end of the choice
}

// Move every S x S game forward by one action.
int envn_step(int size, int n, void *cells, void *side, void *obs, void *mask, void *reward, void *status,
              const void *actions, int on_gpu, int device, void *stream) {
    EnvNArrays e = pack_n(n, cells, side, obs, mask, reward, status);   // wrap the addresses
    const int32_t *a = (const int32_t *)actions;                      // one action per game
    if (!on_gpu) {                                                    // CPU memory
        DISPATCH_SIZE(size, envn_step_cpu<S>(e, a));                  // the plain loop for this board size
        return 0;                                                     // done
    }

// The GPU path only exists when built with nvcc
#ifdef __CUDACC__
    int before = 0;                                                   // the caller's current GPU
    cudaError_t err = cudaGetDevice(&before);                         // remember it
    if (err != cudaSuccess) {                                         // could not read it
        return (int)err;                                              // report a problem
    }
    // Launch on the GPU that owns the memory
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {                                         // no such GPU
        return (int)err;                                              // report a bad device number
    }
    // Queue the kernel on PyTorch's stream
    DISPATCH_SIZE(size, envn_step_gpu<S>(e, a, (cudaStream_t)stream));
    err = cudaGetLastError();                                         // 0 if the launch was accepted
    cudaSetDevice(before);                                            // put the caller's GPU back
    return (int)err;                                                  // report how the launch went
#else                                                                 // built without CUDA
    (void)device;                                                     // unused in this build
    (void)stream;                                                     // unused in this build
    (void)a;                                                          // unused in this build
    return ENV_ERR_NO_CUDA;                                           // cannot do GPU work
#endif                                                                // end of the choice
}

// Build k child positions (see child_one in othello_n.cuh) for one-move lookahead.
//   parents: [p, 3, S, S] network input of the parent positions
//   parent, action: [k] which parent each child comes from, and the move played
//   obs, mask, term, is_term: [k, ...] outputs for the children
int envn_children(int size, int k, const void *parents, const void *parent, const void *action,
                  void *obs, void *mask, void *term, void *is_term, int on_gpu, int device, void *stream) {
    const float *pp = (const float *)parents;                         // the parents' input planes
    const int32_t *pi = (const int32_t *)parent;                      // which parent each child comes from
    const int32_t *ai = (const int32_t *)action;                      // which move was played
    float *o = (float *)obs;                                          // child inputs
    float *t = (float *)term;                                         // finished-game results
    uint8_t *m = (uint8_t *)mask;                                     // child masks
    uint8_t *it = (uint8_t *)is_term;                                 // finished-game flags
    if (k == 0) {                                                     // no children
        return 0;                                                     // nothing to do
    }
    if (!on_gpu) {                                                    // CPU memory
        // The plain loop for this board size
        DISPATCH_SIZE(size, children_cpu<S>(k, pp, pi, ai, o, m, t, it));
        return 0;                                                     // done
    }

// The GPU path only exists when built with nvcc
#ifdef __CUDACC__
    int before = 0;                                                   // the caller's current GPU
    cudaError_t err = cudaGetDevice(&before);                         // remember it
    if (err != cudaSuccess) {                                         // could not read it
        return (int)err;                                              // report a problem
    }
    // Launch on the GPU that owns the memory
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {                                         // no such GPU
        return (int)err;                                              // report a bad device number
    }
    // One thread per child, on PyTorch's stream
    DISPATCH_SIZE(size, children_gpu<S>(k, pp, pi, ai, o, m, t, it, (cudaStream_t)stream));
    err = cudaGetLastError();                                         // 0 if the launch was accepted
    cudaSetDevice(before);                                            // put the caller's GPU back
    return (int)err;                                                  // report how the launch went
#else                                                                 // built without CUDA
    (void)device;                                                     // unused in this build
    (void)stream;                                                     // unused in this build
    return ENV_ERR_NO_CUDA;                                           // cannot do GPU work
#endif                                                                // end of the choice
}

} // end of extern "C"
