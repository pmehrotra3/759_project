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
#include "env.cuh" // the environment itself: env_reset_*, env_step_*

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
int env_obs_size()  { return OBS_SIZE; }    // numbers per game in obs (3 planes x 64)
int env_mask_size() { return MASK_SIZE; }   // numbers per game in mask (65 actions)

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
    if (err != cudaSuccess) return (int)err;          // report a problem
    err = cudaSetDevice(device);                      // make sure we launch on the GPU that owns the memory
    if (err != cudaSuccess) return (int)err;          // report a bad device number
    env_reset_gpu(e, (cudaStream_t)stream);           // queue the kernel on PyTorch's stream, so it runs in order
    err = cudaGetLastError();                         // 0 if the launch was accepted
    cudaSetDevice(before);                            // put the caller's GPU back as the current one
    return (int)err;                                  // report how the launch went
#else                                  // built without CUDA
    (void)device; (void)stream;        // these are unused in this build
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
    if (err != cudaSuccess) return (int)err;          // report a problem
    err = cudaSetDevice(device);                      // make sure we launch on the GPU that owns the memory
    if (err != cudaSuccess) return (int)err;          // report a bad device number
    env_step_gpu(e, (const int32_t *)actions, (cudaStream_t)stream);   // queue the kernel on PyTorch's stream
    err = cudaGetLastError();                         // 0 if the launch was accepted
    cudaSetDevice(before);                            // put the caller's GPU back as the current one
    return (int)err;                                  // report how the launch went
#else                                                 // built without CUDA
    (void)device; (void)stream;                       // these are unused in this build
    return ENV_ERR_NO_CUDA;                           // the caller asked for something this build cannot do
#endif                                                // end of the choice
}

} // end of extern "C"
