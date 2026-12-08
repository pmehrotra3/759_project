// env_lib.cu
//
// The environment as a shared library for Python (ctypes, see env.py). It never
// allocates: Python passes the addresses of PyTorch-owned tensors, and with
// on_gpu = 1 the kernels write into that GPU memory directly on the stream
// PyTorch is using. Built with nvcc it has both paths; built with g++ only the
// CPU path. Every function returns 0 on success or an error number.
#include "env.cuh"
#include "othello_n.cuh"

#define ENV_ERR_NO_CUDA -1

// PyTorch stores the boards as int64; same 64 bits.
static EnvArrays pack_arrays(int n, void *black, void *white, void *side, void *obs,
                             void *mask, void *reward, void *status) {
    EnvArrays e;
    e.n      = n;
    e.black  = (uint64_t *)black;
    e.white  = (uint64_t *)white;
    e.side   = (int32_t *)side;
    e.obs    = (float *)obs;
    e.mask   = (uint8_t *)mask;
    e.reward = (float *)reward;
    e.status = (uint8_t *)status;
    return e;
}

// Plain C names so ctypes can find them.
extern "C" {

int env_has_cuda() {
#ifdef __CUDACC__
    return 1;
#else
    return 0;
#endif
}

// Row sizes this build uses, so Python can check them against its tensors.
int env_obs_size() {
    return OBS_SIZE;
}
int env_mask_size() {
    return MASK_SIZE;
}

// device: which GPU owns the memory (ignored for CPU). stream: PyTorch's current
// CUDA stream, or null. The caller's current device is restored before returning.
int env_reset(int n, void *black, void *white, void *side, void *obs, void *mask,
              void *reward, void *status, int on_gpu, int device, void *stream) {
    EnvArrays e = pack_arrays(n, black, white, side, obs, mask, reward, status);
    if (!on_gpu) {
        env_reset_cpu(e);
        return 0;
    }

#ifdef __CUDACC__
    int before = 0;
    cudaError_t err = cudaGetDevice(&before);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        return (int)err;
    }
    env_reset_gpu(e, (cudaStream_t)stream);
    err = cudaGetLastError();
    cudaSetDevice(before);
    return (int)err;
#else
    (void)device;
    (void)stream;
    return ENV_ERR_NO_CUDA;
#endif
}

// 'actions' is one int32 per game, in the same kind of memory as the other arrays.
int env_step(int n, void *black, void *white, void *side, void *obs, void *mask,
             void *reward, void *status, const void *actions,
             int on_gpu, int device, void *stream) {
    EnvArrays e = pack_arrays(n, black, white, side, obs, mask, reward, status);
    if (!on_gpu) {
        env_step_cpu(e, (const int32_t *)actions);
        return 0;
    }

#ifdef __CUDACC__
    int before = 0;
    cudaError_t err = cudaGetDevice(&before);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        return (int)err;
    }
    env_step_gpu(e, (const int32_t *)actions, (cudaStream_t)stream);
    err = cudaGetLastError();
    cudaSetDevice(before);
    return (int)err;
#else
    (void)device;
    (void)stream;
    return ENV_ERR_NO_CUDA;
#endif
}

// The same calls for S x S boards (othello_n.cuh), S = 6, 8, 10 or 12, with a
// one-byte-per-square 'cells' array instead of two bitboards.
#define ENV_ERR_BAD_SIZE -2

// Each S is compiled separately so the loops know their length at compile time.
#define DISPATCH_SIZE(size, CALL) \
    switch (size) {                                                    \
        case 6:  { constexpr int S = 6;  CALL; } break;               \
        case 8:  { constexpr int S = 8;  CALL; } break;               \
        case 10: { constexpr int S = 10; CALL; } break;               \
        case 12: { constexpr int S = 12; CALL; } break;               \
        default: return ENV_ERR_BAD_SIZE;                              \
    }

static EnvNArrays pack_n(int n, void *cells, void *side, void *obs, void *mask, void *reward, void *status) {
    EnvNArrays e;
    e.n = n;
    e.cells = (uint8_t *)cells;
    e.side = (int32_t *)side;
    e.obs = (float *)obs;
    e.mask = (uint8_t *)mask;
    e.reward = (float *)reward;
    e.status = (uint8_t *)status;
    return e;
}

int envn_reset(int size, int n, void *cells, void *side, void *obs, void *mask, void *reward, void *status,
               int on_gpu, int device, void *stream) {
    EnvNArrays e = pack_n(n, cells, side, obs, mask, reward, status);
    if (!on_gpu) {
        DISPATCH_SIZE(size, envn_reset_cpu<S>(e));
        return 0;
    }

#ifdef __CUDACC__
    int before = 0;
    cudaError_t err = cudaGetDevice(&before);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        return (int)err;
    }
    DISPATCH_SIZE(size, envn_reset_gpu<S>(e, (cudaStream_t)stream));
    err = cudaGetLastError();
    cudaSetDevice(before);
    return (int)err;
#else
    (void)device;
    (void)stream;
    return ENV_ERR_NO_CUDA;
#endif
}

int envn_step(int size, int n, void *cells, void *side, void *obs, void *mask, void *reward, void *status,
              const void *actions, int on_gpu, int device, void *stream) {
    EnvNArrays e = pack_n(n, cells, side, obs, mask, reward, status);
    const int32_t *a = (const int32_t *)actions;
    if (!on_gpu) {
        DISPATCH_SIZE(size, envn_step_cpu<S>(e, a));
        return 0;
    }

#ifdef __CUDACC__
    int before = 0;
    cudaError_t err = cudaGetDevice(&before);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        return (int)err;
    }
    DISPATCH_SIZE(size, envn_step_gpu<S>(e, a, (cudaStream_t)stream));
    err = cudaGetLastError();
    cudaSetDevice(before);
    return (int)err;
#else
    (void)device;
    (void)stream;
    (void)a;
    return ENV_ERR_NO_CUDA;
#endif
}

// k child positions for one-move lookahead (see child_one in othello_n.cuh).
//   parents: [p, 3, S, S] network input of the parent positions
//   parent, action: [k] which parent each child comes from, and the move played
//   obs, mask, term, is_term: [k, ...] outputs for the children
int envn_children(int size, int k, const void *parents, const void *parent, const void *action,
                  void *obs, void *mask, void *term, void *is_term, int on_gpu, int device, void *stream) {
    const float *pp = (const float *)parents;
    const int32_t *pi = (const int32_t *)parent;
    const int32_t *ai = (const int32_t *)action;
    float *o = (float *)obs;
    float *t = (float *)term;
    uint8_t *m = (uint8_t *)mask;
    uint8_t *it = (uint8_t *)is_term;
    if (k == 0) {
        return 0;
    }
    if (!on_gpu) {
        DISPATCH_SIZE(size, children_cpu<S>(k, pp, pi, ai, o, m, t, it));
        return 0;
    }

#ifdef __CUDACC__
    int before = 0;
    cudaError_t err = cudaGetDevice(&before);
    if (err != cudaSuccess) {
        return (int)err;
    }
    err = cudaSetDevice(device);
    if (err != cudaSuccess) {
        return (int)err;
    }
    DISPATCH_SIZE(size, children_gpu<S>(k, pp, pi, ai, o, m, t, it, (cudaStream_t)stream));
    err = cudaGetLastError();
    cudaSetDevice(before);
    return (int)err;
#else
    (void)device;
    (void)stream;
    return ENV_ERR_NO_CUDA;
#endif
}

}
