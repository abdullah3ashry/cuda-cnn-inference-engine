#include "gpu_layers.cuh"
#include "cuda_utils.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace cnn {

namespace {

// ============================================================================
// BASELINE CUDA KERNELS (Task 1 & Task 2)
// ============================================================================

__global__ void conv2d_baseline_kernel(const float* __restrict__ input,
                                       const float* __restrict__ weight,
                                       const float* __restrict__ bias,
                                       float* __restrict__ output,
                                       int n_batch,
                                       int c_in,
                                       int h_in,
                                       int w_in,
                                       int c_out,
                                       int k_h,
                                       int k_w,
                                       int h_out,
                                       int w_out,
                                       int stride,
                                       int padding) {
    const int ow = blockIdx.x * blockDim.x + threadIdx.x;
    const int oh = blockIdx.y * blockDim.y + threadIdx.y;
    const int nc = blockIdx.z;
    if (ow >= w_out || oh >= h_out || nc >= n_batch * c_out) {
        return;
    }

    const int n = nc / c_out;
    const int oc = nc % c_out;

    float sum = bias[oc];
    const int in_n_offset = n * c_in * h_in * w_in;
    const int w_oc_offset = oc * c_in * k_h * k_w;

    for (int ic = 0; ic < c_in; ++ic) {
        const int in_ic_offset = in_n_offset + ic * h_in * w_in;
        const int w_ic_offset = w_oc_offset + ic * k_h * k_w;
        for (int kh = 0; kh < k_h; ++kh) {
            const int ih = oh * stride - padding + kh;
            if (ih >= 0 && ih < h_in) {
                for (int kw = 0; kw < k_w; ++kw) {
                    const int iw = ow * stride - padding + kw;
                    if (iw >= 0 && iw < w_in) {
                        sum += input[in_ic_offset + ih * w_in + iw] *
                               weight[w_ic_offset + kh * k_w + kw];
                    }
                }
            }
        }
    }

    output[(nc * h_out + oh) * w_out + ow] = sum;
}

__global__ void relu_baseline_kernel(const float* __restrict__ input,
                                     float* __restrict__ output,
                                     int total) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const float v = input[idx];
        output[idx] = (v > 0.0f) ? v : 0.0f;
    }
}

__global__ void maxpool2d_baseline_kernel(const float* __restrict__ input,
                                          float* __restrict__ output,
                                          int n_batch,
                                          int channels,
                                          int h_in,
                                          int w_in,
                                          int h_out,
                                          int w_out,
                                          int kernel_size,
                                          int stride) {
    const int ow = blockIdx.x * blockDim.x + threadIdx.x;
    const int oh = blockIdx.y * blockDim.y + threadIdx.y;
    const int nc = blockIdx.z;
    if (ow >= w_out || oh >= h_out || nc >= n_batch * channels) {
        return;
    }

    const int ih0 = oh * stride;
    const int iw0 = ow * stride;
    const float* in_plane = input + static_cast<size_t>(nc) * h_in * w_in;

    float max_val = -INFINITY;
    for (int kh = 0; kh < kernel_size; ++kh) {
        const float* in_row = in_plane + (ih0 + kh) * w_in;
        for (int kw = 0; kw < kernel_size; ++kw) {
            max_val = fmaxf(max_val, in_row[iw0 + kw]);
        }
    }
    output[(static_cast<size_t>(nc) * h_out + oh) * w_out + ow] = max_val;
}

__global__ void linear_baseline_kernel(const float* __restrict__ input,
                                       const float* __restrict__ weight,
                                       const float* __restrict__ bias,
                                       float* __restrict__ output,
                                       int n_batch,
                                       int in_features,
                                       int out_features) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = blockIdx.y * blockDim.y + threadIdx.y;
    if (n >= n_batch || o >= out_features) {
        return;
    }

    const float* in_row = input + static_cast<size_t>(n) * in_features;
    const float* w_row = weight + static_cast<size_t>(o) * in_features;
    float sum = bias[o];
    for (int i = 0; i < in_features; ++i) {
        sum += in_row[i] * w_row[i];
    }
    output[static_cast<size_t>(n) * out_features + o] = sum;
}

__global__ void argmax_baseline_kernel(const float* __restrict__ logits,
                                       int32_t* __restrict__ preds,
                                       int n_batch,
                                       int num_classes) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n_batch) {
        return;
    }

    const float* row = logits + static_cast<size_t>(n) * num_classes;
    float best_val = row[0];
    int best_cls = 0;
    for (int c = 1; c < num_classes; ++c) {
        const float v = row[c];
        if (v > best_val) {
            best_val = v;
            best_cls = c;
        }
    }
    preds[n] = best_cls;
}

// ============================================================================
// OPTIMIZATION 1: SHARED-MEMORY TILED KERNELS (opt_tiled)
// ============================================================================

// Tiles input channels in chunks of IC_TILE=8 along with spatial halo into
// shared memory for 16x16 output spatial tiles (compile-time K_FIXED eliminates
// runtime integer divisions and enables full inner-loop unrolling).
template <int K_FIXED>
__global__ void conv2d_tiled_16x16_kernel(const float* __restrict__ input,
                                          const float* __restrict__ weight,
                                          const float* __restrict__ bias,
                                          float* __restrict__ output,
                                          int n_batch,
                                          int c_in,
                                          int h_in,
                                          int w_in,
                                          int c_out,
                                          int h_out,
                                          int w_out,
                                          int padding) {
    constexpr int BW = 16;
    constexpr int BH = 16;
    constexpr int IC_TILE = 8;
    constexpr int TILE_H = BH + K_FIXED - 1;
    constexpr int TILE_W = BW + K_FIXED - 1;
    constexpr int K_ELEMS = K_FIXED * K_FIXED;

    __shared__ float s_in[IC_TILE][TILE_H][TILE_W];
    __shared__ float s_w[IC_TILE][K_ELEMS];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * BW + tx;

    const int ow = blockIdx.x * BW + tx;
    const int oh = blockIdx.y * BH + ty;
    const int nc = blockIdx.z;
    const int n = nc / c_out;
    const int oc = nc % c_out;

    const int tile_ih0 = static_cast<int>(blockIdx.y) * BH - padding;
    const int tile_iw0 = static_cast<int>(blockIdx.x) * BW - padding;
    const int active_h = min(TILE_H, max(0, h_out - static_cast<int>(blockIdx.y) * BH) + K_FIXED - 1);
    const int active_w = min(TILE_W, max(0, w_out - static_cast<int>(blockIdx.x) * BW) + K_FIXED - 1);

    const float* in_n = input + static_cast<size_t>(n) * c_in * h_in * w_in;
    const float* w_oc = weight + static_cast<size_t>(oc) * c_in * K_ELEMS;

    float sum = bias[oc];

    for (int ic_base = 0; ic_base < c_in; ic_base += IC_TILE) {
        const int ic_count = min(IC_TILE, c_in - ic_base);

        // Cooperatively load filter weights (compile-time K_ELEMS -> zero runtime division)
        constexpr int TOTAL_W = IC_TILE * K_ELEMS;
        for (int idx = tid; idx < TOTAL_W; idx += BW * BH) {
            const int ic_l = idx / K_ELEMS;
            const int kk = idx % K_ELEMS;
            s_w[ic_l][kk] = (ic_l < ic_count) ? w_oc[(ic_base + ic_l) * K_ELEMS + kk] : 0.0f;
        }

        // Cooperatively load spatial input planes + halo with 2D loops (zero integer divisions)
        for (int ic_l = 0; ic_l < ic_count; ++ic_l) {
            const float* in_plane = in_n + static_cast<size_t>(ic_base + ic_l) * h_in * w_in;
            for (int sh = ty; sh < active_h; sh += BH) {
                const int ih = tile_ih0 + sh;
                for (int sw = tx; sw < active_w; sw += BW) {
                    const int iw = tile_iw0 + sw;
                    s_in[ic_l][sh][sw] = (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in)
                                             ? in_plane[ih * w_in + iw]
                                             : 0.0f;
                }
            }
        }

        __syncthreads();

        if (oh < h_out && ow < w_out) {
            for (int ic_l = 0; ic_l < ic_count; ++ic_l) {
#pragma unroll
                for (int kh = 0; kh < K_FIXED; ++kh) {
#pragma unroll
                    for (int kw = 0; kw < K_FIXED; ++kw) {
                        sum += s_in[ic_l][ty + kh][tx + kw] * s_w[ic_l][kh * K_FIXED + kw];
                    }
                }
            }
        }

        __syncthreads();
    }

    if (oh < h_out && ow < w_out) {
        output[(static_cast<size_t>(nc) * h_out + oh) * w_out + ow] = sum;
    }
}

// 16x16 shared-memory tiled GEMM with +1 padding on Bs to avoid 32-way bank conflicts.
__global__ void linear_tiled_16x16_kernel(const float* __restrict__ input,
                                          const float* __restrict__ weight,
                                          const float* __restrict__ bias,
                                          float* __restrict__ output,
                                          int n_batch,
                                          int in_features,
                                          int out_features) {
    constexpr int TILE = 16;
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;  // batch index n
    const int col = blockIdx.x * TILE + tx;  // output neuron o

    float sum = (col < out_features) ? bias[col] : 0.0f;

    const int num_tiles = (in_features + TILE - 1) / TILE;
    for (int t = 0; t < num_tiles; ++t) {
        const int k_col = t * TILE + tx;
        As[ty][tx] = (row < n_batch && k_col < in_features)
                         ? input[static_cast<size_t>(row) * in_features + k_col]
                         : 0.0f;

        const int w_row = blockIdx.x * TILE + ty;
        Bs[ty][tx] = (w_row < out_features && k_col < in_features)
                         ? weight[static_cast<size_t>(w_row) * in_features + k_col]
                         : 0.0f;

        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[tx][k];
        }

        __syncthreads();
    }

    if (row < n_batch && col < out_features) {
        output[static_cast<size_t>(row) * out_features + col] = sum;
    }
}

// ============================================================================
// OPTIMIZATION 2: THREAD-BLOCK & GRID TUNING + FUSED RELU (opt_tuned / opt_full)
// ============================================================================

// Adaptive 3D spatial-channel shared-memory tiled Conv2D with compile-time
// kernel size unrolling and fused ReLU epilogue:
//   - TX=8, TY=8, TZ=4  for H_out, W_out >= 8 (e.g., 32x32, 28x28, 16x16, 10x10, 8x8)
//   - TX=4, TY=4, TZ=16 for H_out < 8 || W_out < 8 (e.g., VGG-11 Stage 5 4x4)
// Eliminates idle edge threads and reuses each s_in tile across TZ output channels!
template <int TX, int TY, int TZ, int IC_TILE, int K_FIXED, bool FUSE_RELU>
__global__ void conv2d_tuned_3d_kernel(const float* __restrict__ input,
                                       const float* __restrict__ weight,
                                       const float* __restrict__ bias,
                                       float* __restrict__ output,
                                       int n_batch,
                                       int c_in,
                                       int h_in,
                                       int w_in,
                                       int c_out,
                                       int h_out,
                                       int w_out,
                                       int padding) {
    constexpr int BLOCK_THREADS = TX * TY * TZ;
    constexpr int TILE_H = TY + K_FIXED - 1;
    constexpr int TILE_W = TX + K_FIXED - 1;
    constexpr int K_ELEMS = K_FIXED * K_FIXED;
    constexpr int PLANE_ELEMS = TILE_H * TILE_W;

    __shared__ float s_in[IC_TILE][TILE_H][TILE_W];
    __shared__ float s_w[TZ][IC_TILE][K_ELEMS];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tz = threadIdx.z;
    const int tid = (tz * TY + ty) * TX + tx;

    const int oc_blocks = (c_out + TZ - 1) / TZ;
    const int n = blockIdx.z / oc_blocks;
    const int oc_base = (blockIdx.z % oc_blocks) * TZ;
    const int oc = oc_base + tz;

    const int oh = blockIdx.y * TY + ty;
    const int ow = blockIdx.x * TX + tx;

    const int tile_ih0 = blockIdx.y * TY - padding;
    const int tile_iw0 = blockIdx.x * TX - padding;

    const float* in_n = input + static_cast<size_t>(n) * c_in * h_in * w_in;

    float sum = (oc < c_out) ? bias[oc] : 0.0f;

    for (int ic_base = 0; ic_base < c_in; ic_base += IC_TILE) {
        const int ic_count = min(IC_TILE, c_in - ic_base);

        // Load weights for all TZ output channels using compile-time strides (zero runtime division)
        constexpr int W_STRIDE_IC = IC_TILE * K_ELEMS;
        constexpr int TOTAL_W = TZ * W_STRIDE_IC;
        for (int idx = tid; idx < TOTAL_W; idx += BLOCK_THREADS) {
            const int tz_l = idx / W_STRIDE_IC;
            const int rem = idx % W_STRIDE_IC;
            const int ic_l = rem / K_ELEMS;
            const int kk = rem % K_ELEMS;
            const int g_oc = oc_base + tz_l;
            s_w[tz_l][ic_l][kk] =
                (g_oc < c_out && ic_l < ic_count)
                    ? weight[(static_cast<size_t>(g_oc) * c_in + (ic_base + ic_l)) * K_ELEMS + kk]
                    : 0.0f;
        }

        // Load shared input plane once for all TZ output channels (compile-time strides)
        constexpr int TOTAL_IN = IC_TILE * PLANE_ELEMS;
        for (int idx = tid; idx < TOTAL_IN; idx += BLOCK_THREADS) {
            const int ic_l = idx / PLANE_ELEMS;
            const int rem = idx % PLANE_ELEMS;
            const int sh = rem / TILE_W;
            const int sw = rem % TILE_W;
            const int ih = tile_ih0 + sh;
            const int iw = tile_iw0 + sw;
            float val = 0.0f;
            if (ic_l < ic_count && ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
                val = in_n[((ic_base + ic_l) * h_in + ih) * w_in + iw];
            }
            s_in[ic_l][sh][sw] = val;
        }

        __syncthreads();

        if (oh < h_out && ow < w_out && oc < c_out) {
            for (int ic_l = 0; ic_l < ic_count; ++ic_l) {
#pragma unroll
                for (int kh = 0; kh < K_FIXED; ++kh) {
#pragma unroll
                    for (int kw = 0; kw < K_FIXED; ++kw) {
                        sum += s_in[ic_l][ty + kh][tx + kw] * s_w[tz][ic_l][kh * K_FIXED + kw];
                    }
                }
            }
        }

        __syncthreads();
    }

    if (oh < h_out && ow < w_out && oc < c_out) {
        if constexpr (FUSE_RELU) {
            sum = (sum > 0.0f) ? sum : 0.0f;
        }
        output[((static_cast<size_t>(n) * c_out + oc) * h_out + oh) * w_out + ow] = sum;
    }
}

// 1D coalesced MaxPool2D eliminating 75%-97% wasted threads on small spatial grids.
__global__ void maxpool2d_tuned_1d_kernel(const float* __restrict__ input,
                                          float* __restrict__ output,
                                          int total_outputs,
                                          int h_in,
                                          int w_in,
                                          int h_out,
                                          int w_out,
                                          int kernel_size,
                                          int stride) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_outputs) {
        return;
    }

    const int ow = idx % w_out;
    const int tmp = idx / w_out;
    const int oh = tmp % h_out;
    const int nc = tmp / h_out;

    const int ih0 = oh * stride;
    const int iw0 = ow * stride;
    const float* in_plane = input + static_cast<size_t>(nc) * h_in * w_in;

    float max_val = -INFINITY;
    if (kernel_size == 2 && stride == 2) {
        const float* r0 = in_plane + ih0 * w_in + iw0;
        const float* r1 = r0 + w_in;
        max_val = fmaxf(fmaxf(r0[0], r0[1]), fmaxf(r1[0], r1[1]));
    } else {
        for (int kh = 0; kh < kernel_size; ++kh) {
            const float* row = in_plane + (ih0 + kh) * w_in;
            for (int kw = 0; kw < kernel_size; ++kw) {
                max_val = fmaxf(max_val, row[iw0 + kw]);
            }
        }
    }
    output[idx] = max_val;
}

// Small-batch (N <= 8) Linear kernel: 1 warp (32 threads) per (n, o) with
// coalesced stride-32 reads + warp-shuffle reduction.
template <bool FUSE_RELU>
__global__ void linear_warp_vec_kernel(const float* __restrict__ input,
                                       const float* __restrict__ weight,
                                       const float* __restrict__ bias,
                                       float* __restrict__ output,
                                       int n_batch,
                                       int in_features,
                                       int out_features) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int o = blockIdx.x * 4 + warp_id;
    const int n = blockIdx.y;

    if (n >= n_batch || o >= out_features) {
        return;
    }

    const float* in_row = input + static_cast<size_t>(n) * in_features;
    const float* w_row = weight + static_cast<size_t>(o) * in_features;

    float sum = 0.0f;
    for (int i = lane; i < in_features; i += 32) {
        sum += in_row[i] * w_row[i];
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffU, sum, offset);
    }

    if (lane == 0) {
        sum += bias[o];
        if constexpr (FUSE_RELU) {
            sum = (sum > 0.0f) ? sum : 0.0f;
        }
        output[static_cast<size_t>(n) * out_features + o] = sum;
    }
}

// Larger-batch (N > 8) 2x2 register-tiled shared-memory GEMM:
// 16x16 threads compute a 32x32 output tile per block (2x arithmetic intensity per smem load).
template <bool FUSE_RELU>
__global__ void linear_tuned_reg2x2_kernel(const float* __restrict__ input,
                                           const float* __restrict__ weight,
                                           const float* __restrict__ bias,
                                           float* __restrict__ output,
                                           int n_batch,
                                           int in_features,
                                           int out_features) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    constexpr int BK = 16;

    __shared__ float As[BM][BK];
    __shared__ float Bs[BN][BK + 1];

    const int tx = threadIdx.x;  // 0..15
    const int ty = threadIdx.y;  // 0..15

    const int row0 = blockIdx.y * BM + ty;
    const int row1 = row0 + 16;
    const int col0 = blockIdx.x * BN + tx;
    const int col1 = col0 + 16;

    float acc00 = (col0 < out_features) ? bias[col0] : 0.0f;
    float acc01 = (col1 < out_features) ? bias[col1] : 0.0f;
    float acc10 = acc00;
    float acc11 = acc01;

    const int num_tiles = (in_features + BK - 1) / BK;
    for (int t = 0; t < num_tiles; ++t) {
        const int k_col = t * BK + tx;

        As[ty][tx] = (row0 < n_batch && k_col < in_features)
                         ? input[static_cast<size_t>(row0) * in_features + k_col]
                         : 0.0f;
        As[ty + 16][tx] = (row1 < n_batch && k_col < in_features)
                              ? input[static_cast<size_t>(row1) * in_features + k_col]
                              : 0.0f;

        const int w_row0 = blockIdx.x * BN + ty;
        const int w_row1 = w_row0 + 16;
        Bs[ty][tx] = (w_row0 < out_features && k_col < in_features)
                         ? weight[static_cast<size_t>(w_row0) * in_features + k_col]
                         : 0.0f;
        Bs[ty + 16][tx] = (w_row1 < out_features && k_col < in_features)
                              ? weight[static_cast<size_t>(w_row1) * in_features + k_col]
                              : 0.0f;

        __syncthreads();

#pragma unroll
        for (int k = 0; k < BK; ++k) {
            const float a0 = As[ty][k];
            const float a1 = As[ty + 16][k];
            const float b0 = Bs[tx][k];
            const float b1 = Bs[tx + 16][k];
            acc00 += a0 * b0;
            acc01 += a0 * b1;
            acc10 += a1 * b0;
            acc11 += a1 * b1;
        }

        __syncthreads();
    }

    if constexpr (FUSE_RELU) {
        acc00 = (acc00 > 0.0f) ? acc00 : 0.0f;
        acc01 = (acc01 > 0.0f) ? acc01 : 0.0f;
        acc10 = (acc10 > 0.0f) ? acc10 : 0.0f;
        acc11 = (acc11 > 0.0f) ? acc11 : 0.0f;
    }

    if (row0 < n_batch) {
        if (col0 < out_features) output[static_cast<size_t>(row0) * out_features + col0] = acc00;
        if (col1 < out_features) output[static_cast<size_t>(row0) * out_features + col1] = acc01;
    }
    if (row1 < n_batch) {
        if (col0 < out_features) output[static_cast<size_t>(row1) * out_features + col0] = acc10;
        if (col1 < out_features) output[static_cast<size_t>(row1) * out_features + col1] = acc11;
    }
}

__global__ void argmax_tuned_kernel(const float* __restrict__ logits,
                                    int32_t* __restrict__ preds,
                                    int n_batch,
                                    int num_classes) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= n_batch) {
        return;
    }
    const float* row = logits + static_cast<size_t>(n) * num_classes;
    float best_val = row[0];
    int best_cls = 0;
#pragma unroll
    for (int c = 1; c < 10; ++c) {
        if (c < num_classes) {
            const float v = row[c];
            if (v > best_val) {
                best_val = v;
                best_cls = c;
            }
        }
    }
    preds[n] = best_cls;
}

// ============================================================================
// LAUNCH WRAPPERS & DEVICE WORKSPACE MANAGEMENT
// ============================================================================

void launch_conv2d(GpuMode mode,
                   bool fuse_relu,
                   const float* d_in,
                   const DeviceWeightBuffer& w,
                   const DeviceWeightBuffer& b,
                   float* d_out,
                   int n_batch,
                   int c_in,
                   int h_in,
                   int w_in,
                   int c_out,
                   int k_size,
                   int stride,
                   int padding,
                   cudaStream_t stream) {
    const int h_out = (h_in + 2 * padding - k_size) / stride + 1;
    const int w_out = (w_in + 2 * padding - k_size) / stride + 1;

    if (mode == GpuMode::Baseline) {
        dim3 block(16, 16, 1);
        dim3 grid((w_out + 15) / 16, (h_out + 15) / 16, n_batch * c_out);
        conv2d_baseline_kernel<<<grid, block, 0, stream>>>(
            d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in,
            c_out, k_size, k_size, h_out, w_out, stride, padding);
        return;
    }

    if (mode == GpuMode::OptTiled) {
        dim3 block(16, 16, 1);
        dim3 grid((w_out + 15) / 16, (h_out + 15) / 16, n_batch * c_out);
        if (stride == 1 && k_size == 3) {
            conv2d_tiled_16x16_kernel<3><<<grid, block, 0, stream>>>(
                d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in,
                c_out, h_out, w_out, padding);
        } else if (stride == 1 && k_size == 5) {
            conv2d_tiled_16x16_kernel<5><<<grid, block, 0, stream>>>(
                d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in,
                c_out, h_out, w_out, padding);
        } else {
            conv2d_baseline_kernel<<<grid, block, 0, stream>>>(
                d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in,
                c_out, k_size, k_size, h_out, w_out, stride, padding);
        }
        return;
    }

    // OptTuned / OptFull
    if (stride == 1 && k_size == 3) {
        if (h_out >= 8 && w_out >= 8) {
            dim3 block(8, 8, 4);
            const int oc_blocks = (c_out + 3) / 4;
            dim3 grid((w_out + 7) / 8, (h_out + 7) / 8, n_batch * oc_blocks);
            if (fuse_relu) {
                conv2d_tuned_3d_kernel<8, 8, 4, 8, 3, true><<<grid, block, 0, stream>>>(
                    d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in, c_out, h_out, w_out, padding);
            } else {
                conv2d_tuned_3d_kernel<8, 8, 4, 8, 3, false><<<grid, block, 0, stream>>>(
                    d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in, c_out, h_out, w_out, padding);
            }
        } else {
            dim3 block(4, 4, 16);
            const int oc_blocks = (c_out + 15) / 16;
            dim3 grid((w_out + 3) / 4, (h_out + 3) / 4, n_batch * oc_blocks);
            if (fuse_relu) {
                conv2d_tuned_3d_kernel<4, 4, 16, 8, 3, true><<<grid, block, 0, stream>>>(
                    d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in, c_out, h_out, w_out, padding);
            } else {
                conv2d_tuned_3d_kernel<4, 4, 16, 8, 3, false><<<grid, block, 0, stream>>>(
                    d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in, c_out, h_out, w_out, padding);
            }
        }
        return;
    }

    if (stride == 1 && k_size == 5) {
        if (c_out % 4 != 0) {
            dim3 block(16, 8, 2);
            const int oc_blocks = (c_out + 1) / 2;
            dim3 grid((w_out + 15) / 16, (h_out + 7) / 8, n_batch * oc_blocks);
            if (fuse_relu) {
                conv2d_tuned_3d_kernel<16, 8, 2, 8, 5, true><<<grid, block, 0, stream>>>(
                    d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in, c_out, h_out, w_out, padding);
            } else {
                conv2d_tuned_3d_kernel<16, 8, 2, 8, 5, false><<<grid, block, 0, stream>>>(
                    d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in, c_out, h_out, w_out, padding);
            }
        } else {
            dim3 block(8, 8, 4);
            const int oc_blocks = (c_out + 3) / 4;
            dim3 grid((w_out + 7) / 8, (h_out + 7) / 8, n_batch * oc_blocks);
            if (fuse_relu) {
                conv2d_tuned_3d_kernel<8, 8, 4, 8, 5, true><<<grid, block, 0, stream>>>(
                    d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in, c_out, h_out, w_out, padding);
            } else {
                conv2d_tuned_3d_kernel<8, 8, 4, 8, 5, false><<<grid, block, 0, stream>>>(
                    d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in, c_out, h_out, w_out, padding);
            }
        }
        return;
    }

    dim3 block(16, 16, 1);
    dim3 grid((w_out + 15) / 16, (h_out + 15) / 16, n_batch * c_out);
    conv2d_baseline_kernel<<<grid, block, 0, stream>>>(
        d_in, w.d_ptr, b.d_ptr, d_out, n_batch, c_in, h_in, w_in,
        c_out, k_size, k_size, h_out, w_out, stride, padding);
}

void launch_relu(const float* d_in, float* d_out, int total, cudaStream_t stream) {
    const int threads = 256;
    const int blocks = (total + threads - 1) / threads;
    relu_baseline_kernel<<<blocks, threads, 0, stream>>>(d_in, d_out, total);
}

void launch_maxpool2d(GpuMode mode,
                      const float* d_in,
                      float* d_out,
                      int n_batch,
                      int channels,
                      int h_in,
                      int w_in,
                      int k_size,
                      int stride,
                      cudaStream_t stream) {
    const int h_out = (h_in - k_size) / stride + 1;
    const int w_out = (w_in - k_size) / stride + 1;

    if (mode == GpuMode::Baseline || mode == GpuMode::OptTiled) {
        dim3 block(16, 16, 1);
        dim3 grid((w_out + 15) / 16, (h_out + 15) / 16, n_batch * channels);
        maxpool2d_baseline_kernel<<<grid, block, 0, stream>>>(
            d_in, d_out, n_batch, channels, h_in, w_in, h_out, w_out, k_size, stride);
    } else {
        const int total_out = n_batch * channels * h_out * w_out;
        const int threads = 256;
        const int blocks = (total_out + threads - 1) / threads;
        maxpool2d_tuned_1d_kernel<<<blocks, threads, 0, stream>>>(
            d_in, d_out, total_out, h_in, w_in, h_out, w_out, k_size, stride);
    }
}

void launch_linear(GpuMode mode,
                   bool fuse_relu,
                   const float* d_in,
                   const DeviceWeightBuffer& w,
                   const DeviceWeightBuffer& b,
                   float* d_out,
                   int n_batch,
                   int in_features,
                   int out_features,
                   cudaStream_t stream) {
    if (mode == GpuMode::Baseline) {
        dim3 block(16, 16, 1);
        dim3 grid((out_features + 15) / 16, (n_batch + 15) / 16, 1);
        linear_baseline_kernel<<<grid, block, 0, stream>>>(
            d_in, w.d_ptr, b.d_ptr, d_out, n_batch, in_features, out_features);
        return;
    }

    if (mode == GpuMode::OptTiled) {
        dim3 block(16, 16, 1);
        dim3 grid((out_features + 15) / 16, (n_batch + 15) / 16, 1);
        linear_tiled_16x16_kernel<<<grid, block, 0, stream>>>(
            d_in, w.d_ptr, b.d_ptr, d_out, n_batch, in_features, out_features);
        return;
    }

    // OptTuned / OptFull: batch-adaptive block/grid tuning + fused ReLU
    if (n_batch <= 8) {
        const int threads = 128;  // 4 warps/block
        dim3 block(threads, 1, 1);
        dim3 grid((out_features + 3) / 4, n_batch, 1);
        if (fuse_relu) {
            linear_warp_vec_kernel<true><<<grid, block, 0, stream>>>(
                d_in, w.d_ptr, b.d_ptr, d_out, n_batch, in_features, out_features);
        } else {
            linear_warp_vec_kernel<false><<<grid, block, 0, stream>>>(
                d_in, w.d_ptr, b.d_ptr, d_out, n_batch, in_features, out_features);
        }
    } else {
        dim3 block(16, 16, 1);
        dim3 grid((out_features + 31) / 32, (n_batch + 31) / 32, 1);
        if (fuse_relu) {
            linear_tuned_reg2x2_kernel<true><<<grid, block, 0, stream>>>(
                d_in, w.d_ptr, b.d_ptr, d_out, n_batch, in_features, out_features);
        } else {
            linear_tuned_reg2x2_kernel<false><<<grid, block, 0, stream>>>(
                d_in, w.d_ptr, b.d_ptr, d_out, n_batch, in_features, out_features);
        }
    }
}

void launch_argmax(GpuMode mode,
                   const float* d_logits,
                   int32_t* d_preds,
                   int n_batch,
                   int num_classes,
                   cudaStream_t stream) {
    if (mode == GpuMode::Baseline || mode == GpuMode::OptTiled) {
        const int threads = 64;
        const int blocks = (n_batch + threads - 1) / threads;
        argmax_baseline_kernel<<<blocks, threads, 0, stream>>>(d_logits, d_preds, n_batch, num_classes);
    } else {
        const int threads = 128;
        const int blocks = (n_batch + threads - 1) / threads;
        argmax_tuned_kernel<<<blocks, threads, 0, stream>>>(d_logits, d_preds, n_batch, num_classes);
    }
}

struct DeviceWorkspace {
    float* d_in = nullptr;
    float* d_buf_a = nullptr;
    float* d_buf_b = nullptr;
    float* d_logits = nullptr;
    int32_t* d_preds = nullptr;
    size_t max_in_floats = 0;
    size_t max_act_floats = 0;
    int max_batch = 0;

    void allocate(ArchType arch, int batch_cap) {
        release();
        max_batch = batch_cap;
        const size_t img_floats = (arch == ArchType::LeNet5) ? (1ULL * 28 * 28) : (3ULL * 32 * 32);
        // Peak activation map per sample:
        //   LeNet-5: conv1_out = 6 * 28 * 28 = 4,704 floats
        //   VGG-11:  conv2_out = 32 * 32 * 32 = 32,768 floats
        const size_t peak_act_per_sample = (arch == ArchType::LeNet5) ? 4704ULL : 32768ULL;
        max_in_floats = static_cast<size_t>(batch_cap) * img_floats;
        max_act_floats = static_cast<size_t>(batch_cap) * peak_act_per_sample;

        CUDA_CHECK(cudaMalloc(&d_in, max_in_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_buf_a, max_act_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_buf_b, max_act_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(batch_cap) * 10ULL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_preds, static_cast<size_t>(batch_cap) * sizeof(int32_t)));
    }

    void release() {
        if (d_in) cudaFree(d_in);
        if (d_buf_a) cudaFree(d_buf_a);
        if (d_buf_b) cudaFree(d_buf_b);
        if (d_logits) cudaFree(d_logits);
        if (d_preds) cudaFree(d_preds);
        d_in = d_buf_a = d_buf_b = d_logits = nullptr;
        d_preds = nullptr;
    }

    ~DeviceWorkspace() { release(); }
};

void dispatch_network_forward(const DeviceModelWeights& weights,
                              DeviceWorkspace& ws,
                              int cur_batch,
                              GpuMode mode,
                              cudaStream_t stream) {
    const bool fused = (mode == GpuMode::OptTuned || mode == GpuMode::OptFull);
    const auto& w = weights.tensors;

    if (weights.arch == ArchType::LeNet5) {
        if (fused) {
            // Conv1 (1->6, 28x28) + fused ReLU -> Pool1 (14x14)
            launch_conv2d(mode, true, ws.d_in, w[0], w[1], ws.d_buf_a, cur_batch, 1, 28, 28, 6, 5, 1, 2, stream);
            launch_maxpool2d(mode, ws.d_buf_a, ws.d_buf_b, cur_batch, 6, 28, 28, 2, 2, stream);
            // Conv2 (6->16, 14x14->10x10) + fused ReLU -> Pool2 (5x5 -> flat 400)
            launch_conv2d(mode, true, ws.d_buf_b, w[2], w[3], ws.d_buf_a, cur_batch, 6, 14, 14, 16, 5, 1, 0, stream);
            launch_maxpool2d(mode, ws.d_buf_a, ws.d_buf_b, cur_batch, 16, 10, 10, 2, 2, stream);
            // FC1 (400->120) + fused ReLU -> FC2 (120->84) + fused ReLU -> FC3 (84->10)
            launch_linear(mode, true, ws.d_buf_b, w[4], w[5], ws.d_buf_a, cur_batch, 400, 120, stream);
            launch_linear(mode, true, ws.d_buf_a, w[6], w[7], ws.d_buf_b, cur_batch, 120, 84, stream);
            launch_linear(mode, false, ws.d_buf_b, w[8], w[9], ws.d_logits, cur_batch, 84, 10, stream);
        } else {
            launch_conv2d(mode, false, ws.d_in, w[0], w[1], ws.d_buf_a, cur_batch, 1, 28, 28, 6, 5, 1, 2, stream);
            launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 6 * 28 * 28, stream);
            launch_maxpool2d(mode, ws.d_buf_b, ws.d_buf_a, cur_batch, 6, 28, 28, 2, 2, stream);

            launch_conv2d(mode, false, ws.d_buf_a, w[2], w[3], ws.d_buf_b, cur_batch, 6, 14, 14, 16, 5, 1, 0, stream);
            launch_relu(ws.d_buf_b, ws.d_buf_a, cur_batch * 16 * 10 * 10, stream);
            launch_maxpool2d(mode, ws.d_buf_a, ws.d_buf_b, cur_batch, 16, 10, 10, 2, 2, stream);

            launch_linear(mode, false, ws.d_buf_b, w[4], w[5], ws.d_buf_a, cur_batch, 400, 120, stream);
            launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 120, stream);
            launch_linear(mode, false, ws.d_buf_b, w[6], w[7], ws.d_buf_a, cur_batch, 120, 84, stream);
            launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 84, stream);
            launch_linear(mode, false, ws.d_buf_b, w[8], w[9], ws.d_logits, cur_batch, 84, 10, stream);
        }
        launch_argmax(mode, ws.d_logits, ws.d_preds, cur_batch, 10, stream);
        return;
    }

    // Simplified VGG-11 (CIFAR-10, 3x32x32)
    if (fused) {
        // Stage 1: conv1 (3->16, 32x32) + ReLU -> buf_a
        launch_conv2d(mode, true, ws.d_in, w[0], w[1], ws.d_buf_a, cur_batch, 3, 32, 32, 16, 3, 1, 1, stream);
        // Stage 2: conv2 (16->32, 32x32) + ReLU -> buf_b -> pool(16x16) -> buf_a
        launch_conv2d(mode, true, ws.d_buf_a, w[2], w[3], ws.d_buf_b, cur_batch, 16, 32, 32, 32, 3, 1, 1, stream);
        launch_maxpool2d(mode, ws.d_buf_b, ws.d_buf_a, cur_batch, 32, 32, 32, 2, 2, stream);
        // Stage 3: conv3 (32->64, 16x16) + ReLU -> buf_b -> conv4 (64->64, 16x16) + ReLU -> buf_a -> pool(8x8) -> buf_b
        launch_conv2d(mode, true, ws.d_buf_a, w[4], w[5], ws.d_buf_b, cur_batch, 32, 16, 16, 64, 3, 1, 1, stream);
        launch_conv2d(mode, true, ws.d_buf_b, w[6], w[7], ws.d_buf_a, cur_batch, 64, 16, 16, 64, 3, 1, 1, stream);
        launch_maxpool2d(mode, ws.d_buf_a, ws.d_buf_b, cur_batch, 64, 16, 16, 2, 2, stream);
        // Stage 4: conv5 (64->128, 8x8) + ReLU -> buf_a -> conv6 (128->128, 8x8) + ReLU -> buf_b -> pool(4x4) -> buf_a
        launch_conv2d(mode, true, ws.d_buf_b, w[8], w[9], ws.d_buf_a, cur_batch, 64, 8, 8, 128, 3, 1, 1, stream);
        launch_conv2d(mode, true, ws.d_buf_a, w[10], w[11], ws.d_buf_b, cur_batch, 128, 8, 8, 128, 3, 1, 1, stream);
        launch_maxpool2d(mode, ws.d_buf_b, ws.d_buf_a, cur_batch, 128, 8, 8, 2, 2, stream);
        // Stage 5: conv7 (128->128, 4x4) + ReLU -> buf_b -> conv8 (128->128, 4x4) + ReLU -> buf_a -> pool(2x2) -> buf_b
        launch_conv2d(mode, true, ws.d_buf_a, w[12], w[13], ws.d_buf_b, cur_batch, 128, 4, 4, 128, 3, 1, 1, stream);
        launch_conv2d(mode, true, ws.d_buf_b, w[14], w[15], ws.d_buf_a, cur_batch, 128, 4, 4, 128, 3, 1, 1, stream);
        launch_maxpool2d(mode, ws.d_buf_a, ws.d_buf_b, cur_batch, 128, 4, 4, 2, 2, stream);
        // Classifier: fc1 (512->256) + ReLU -> fc2 (256->128) + ReLU -> fc3 (128->10)
        launch_linear(mode, true, ws.d_buf_b, w[16], w[17], ws.d_buf_a, cur_batch, 512, 256, stream);
        launch_linear(mode, true, ws.d_buf_a, w[18], w[19], ws.d_buf_b, cur_batch, 256, 128, stream);
        launch_linear(mode, false, ws.d_buf_b, w[20], w[21], ws.d_logits, cur_batch, 128, 10, stream);
    } else {
        // Unfused standalone kernels (Baseline & OptTiled)
        launch_conv2d(mode, false, ws.d_in, w[0], w[1], ws.d_buf_a, cur_batch, 3, 32, 32, 16, 3, 1, 1, stream);
        launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 16 * 32 * 32, stream);

        launch_conv2d(mode, false, ws.d_buf_b, w[2], w[3], ws.d_buf_a, cur_batch, 16, 32, 32, 32, 3, 1, 1, stream);
        launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 32 * 32 * 32, stream);
        launch_maxpool2d(mode, ws.d_buf_b, ws.d_buf_a, cur_batch, 32, 32, 32, 2, 2, stream);

        launch_conv2d(mode, false, ws.d_buf_a, w[4], w[5], ws.d_buf_b, cur_batch, 32, 16, 16, 64, 3, 1, 1, stream);
        launch_relu(ws.d_buf_b, ws.d_buf_a, cur_batch * 64 * 16 * 16, stream);
        launch_conv2d(mode, false, ws.d_buf_a, w[6], w[7], ws.d_buf_b, cur_batch, 64, 16, 16, 64, 3, 1, 1, stream);
        launch_relu(ws.d_buf_b, ws.d_buf_a, cur_batch * 64 * 16 * 16, stream);
        launch_maxpool2d(mode, ws.d_buf_a, ws.d_buf_b, cur_batch, 64, 16, 16, 2, 2, stream);

        launch_conv2d(mode, false, ws.d_buf_b, w[8], w[9], ws.d_buf_a, cur_batch, 64, 8, 8, 128, 3, 1, 1, stream);
        launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 128 * 8 * 8, stream);
        launch_conv2d(mode, false, ws.d_buf_b, w[10], w[11], ws.d_buf_a, cur_batch, 128, 8, 8, 128, 3, 1, 1, stream);
        launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 128 * 8 * 8, stream);
        launch_maxpool2d(mode, ws.d_buf_b, ws.d_buf_a, cur_batch, 128, 8, 8, 2, 2, stream);

        launch_conv2d(mode, false, ws.d_buf_a, w[12], w[13], ws.d_buf_b, cur_batch, 128, 4, 4, 128, 3, 1, 1, stream);
        launch_relu(ws.d_buf_b, ws.d_buf_a, cur_batch * 128 * 4 * 4, stream);
        launch_conv2d(mode, false, ws.d_buf_a, w[14], w[15], ws.d_buf_b, cur_batch, 128, 4, 4, 128, 3, 1, 1, stream);
        launch_relu(ws.d_buf_b, ws.d_buf_a, cur_batch * 128 * 4 * 4, stream);
        launch_maxpool2d(mode, ws.d_buf_a, ws.d_buf_b, cur_batch, 128, 4, 4, 2, 2, stream);

        launch_linear(mode, false, ws.d_buf_b, w[16], w[17], ws.d_buf_a, cur_batch, 512, 256, stream);
        launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 256, stream);
        launch_linear(mode, false, ws.d_buf_b, w[18], w[19], ws.d_buf_a, cur_batch, 256, 128, stream);
        launch_relu(ws.d_buf_a, ws.d_buf_b, cur_batch * 128, stream);
        launch_linear(mode, false, ws.d_buf_b, w[20], w[21], ws.d_logits, cur_batch, 128, 10, stream);
    }
    launch_argmax(mode, ws.d_logits, ws.d_preds, cur_batch, 10, stream);
}

template <typename KernelFunc>
KernelOccupancyRecord inspect_kernel(const std::string& name, KernelFunc func, int block_threads, const cudaDeviceProp& prop) {
    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, func));
    int active_blocks = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, func, block_threads, 0));
    const int warp_size = prop.warpSize;
    const int warps_per_block = (block_threads + warp_size - 1) / warp_size;
    const int active_warps = active_blocks * warps_per_block;
    const int max_warps = prop.maxThreadsPerMultiProcessor / warp_size;

    KernelOccupancyRecord rec;
    rec.kernel_name = name;
    rec.block_threads = block_threads;
    rec.regs_per_thread = attr.numRegs;
    rec.static_smem_bytes = attr.sharedSizeBytes;
    rec.dynamic_smem_bytes = 0;
    rec.active_blocks_per_sm = active_blocks;
    rec.active_warps_per_sm = active_warps;
    rec.max_warps_per_sm = max_warps;
    rec.theoretical_occupancy_pct = 100.0 * static_cast<double>(active_warps) / static_cast<double>(max_warps);
    return rec;
}

}  // namespace

// ============================================================================
// DeviceModelWeights
// ============================================================================

DeviceModelWeights::~DeviceModelWeights() {
    release();
}

void DeviceModelWeights::upload(ArchType arch_type, const std::vector<Tensor>& host_weights) {
    release();
    arch = arch_type;
    const size_t expected = (arch == ArchType::LeNet5) ? 10 : 22;
    if (host_weights.size() != expected) {
        throw std::invalid_argument("DeviceModelWeights::upload weight tensor count mismatch");
    }

    tensors.resize(host_weights.size());
    for (size_t i = 0; i < host_weights.size(); ++i) {
        tensors[i].shape = host_weights[i].shape;
        tensors[i].numel = host_weights[i].numel();
        const size_t bytes = tensors[i].numel * sizeof(float);
        CUDA_CHECK(cudaMalloc(&tensors[i].d_ptr, bytes));
        CUDA_CHECK(cudaMemcpy(tensors[i].d_ptr, host_weights[i].data.data(), bytes, cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

void DeviceModelWeights::release() {
    for (auto& t : tensors) {
        if (t.d_ptr) {
            cudaFree(t.d_ptr);
            t.d_ptr = nullptr;
        }
    }
    tensors.clear();
}

// ============================================================================
// Public GPU Execution Entry Points
// ============================================================================

GpuRunResult run_gpu_single_batch(const DeviceModelWeights& weights,
                                  const Tensor& input_batch,
                                  GpuMode mode,
                                  bool return_logits) {
    if (input_batch.ndim() != 4 || input_batch.dim(0) <= 0) {
        throw std::invalid_argument("run_gpu_single_batch expects a non-empty 4D NCHW tensor");
    }
    const int n_batch = input_batch.dim(0);
    const size_t in_bytes = input_batch.numel() * sizeof(float);

    GpuRunResult res;
    const auto t_setup0 = std::chrono::high_resolution_clock::now();
    DeviceWorkspace ws;
    ws.allocate(weights.arch, n_batch);
    CudaEventTimer k_timer;
    const auto t_setup1 = std::chrono::high_resolution_clock::now();
    res.setup_ms = std::chrono::duration<double, std::milli>(t_setup1 - t_setup0).count();

    const auto t_e2e0 = std::chrono::high_resolution_clock::now();
    CUDA_CHECK(cudaMemcpy(ws.d_in, input_batch.data.data(), in_bytes, cudaMemcpyHostToDevice));

    k_timer.start(0);
    dispatch_network_forward(weights, ws, n_batch, mode, 0);
    CUDA_CHECK(cudaGetLastError());
    res.kernel_only_ms = static_cast<double>(k_timer.stop_ms(0));

    std::vector<int32_t> h_preds(static_cast<size_t>(n_batch));
    CUDA_CHECK(cudaMemcpy(h_preds.data(), ws.d_preds, static_cast<size_t>(n_batch) * sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (return_logits) {
        res.logits = Tensor({n_batch, 10});
        CUDA_CHECK(cudaMemcpy(res.logits.data.data(), ws.d_logits, static_cast<size_t>(n_batch) * 10ULL * sizeof(float), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t_e2e1 = std::chrono::high_resolution_clock::now();
    res.e2e_with_transfers_ms = std::chrono::duration<double, std::milli>(t_e2e1 - t_e2e0).count();

    res.predictions.resize(static_cast<size_t>(n_batch));
    for (int i = 0; i < n_batch; ++i) {
        res.predictions[static_cast<size_t>(i)] = static_cast<int>(h_preds[static_cast<size_t>(i)]);
    }
    return res;
}

GpuRunResult run_gpu_dataset(const DeviceModelWeights& weights,
                             const Dataset& ds,
                             int eval_count,
                             int batch_size,
                             GpuMode mode) {
    if (eval_count <= 0 || batch_size <= 0 || eval_count > ds.num_images) {
        throw std::invalid_argument("Invalid eval_count or batch_size in run_gpu_dataset");
    }

    const size_t floats_per_img = static_cast<size_t>(ds.channels) * ds.height * ds.width;
    GpuRunResult res;
    res.predictions.resize(static_cast<size_t>(eval_count), 0);

    if (mode != GpuMode::OptFull) {
        // Baseline / OptTiled / OptTuned:
        //   - Pageable host source buffer (ds.images.data)
        //   - Single default stream (0), synchronous H2D and D2H per batch
        //   - Copies BOTH logits (40 * B bytes) and predictions (4 * B bytes) back to host
        const auto t_setup0 = std::chrono::high_resolution_clock::now();
        DeviceWorkspace ws;
        ws.allocate(weights.arch, batch_size);
        const int num_batches = (eval_count + batch_size - 1) / batch_size;
        std::vector<cudaEvent_t> ev_k_start(static_cast<size_t>(num_batches));
        std::vector<cudaEvent_t> ev_k_stop(static_cast<size_t>(num_batches));
        for (int i = 0; i < num_batches; ++i) {
            CUDA_CHECK(cudaEventCreate(&ev_k_start[static_cast<size_t>(i)]));
            CUDA_CHECK(cudaEventCreate(&ev_k_stop[static_cast<size_t>(i)]));
        }
        std::vector<float> h_logits_scratch(static_cast<size_t>(batch_size) * 10ULL);
        std::vector<int32_t> h_preds_scratch(static_cast<size_t>(batch_size));
        const auto t_setup1 = std::chrono::high_resolution_clock::now();
        res.setup_ms = std::chrono::duration<double, std::milli>(t_setup1 - t_setup0).count();

        const auto t_e2e0 = std::chrono::high_resolution_clock::now();

        for (int b_idx = 0; b_idx < num_batches; ++b_idx) {
            const int start = b_idx * batch_size;
            const int cur_batch = std::min(batch_size, eval_count - start);
            const float* h_in_ptr = ds.images.data.data() + static_cast<size_t>(start) * floats_per_img;
            const size_t in_bytes = static_cast<size_t>(cur_batch) * floats_per_img * sizeof(float);

            CUDA_CHECK(cudaMemcpy(ws.d_in, h_in_ptr, in_bytes, cudaMemcpyHostToDevice));

            CUDA_CHECK(cudaEventRecord(ev_k_start[static_cast<size_t>(b_idx)], 0));
            dispatch_network_forward(weights, ws, cur_batch, mode, 0);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev_k_stop[static_cast<size_t>(b_idx)], 0));

            CUDA_CHECK(cudaMemcpy(h_logits_scratch.data(), ws.d_logits,
                                  static_cast<size_t>(cur_batch) * 10ULL * sizeof(float),
                                  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_preds_scratch.data(), ws.d_preds,
                                  static_cast<size_t>(cur_batch) * sizeof(int32_t),
                                  cudaMemcpyDeviceToHost));

            for (int b = 0; b < cur_batch; ++b) {
                res.predictions[static_cast<size_t>(start + b)] =
                    static_cast<int>(h_preds_scratch[static_cast<size_t>(b)]);
            }
        }

        CUDA_CHECK(cudaDeviceSynchronize());
        const auto t_e2e1 = std::chrono::high_resolution_clock::now();
        res.e2e_with_transfers_ms = std::chrono::duration<double, std::milli>(t_e2e1 - t_e2e0).count();

        double kernel_ms_accum = 0.0;
        for (int i = 0; i < num_batches; ++i) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_k_start[static_cast<size_t>(i)], ev_k_stop[static_cast<size_t>(i)]));
            kernel_ms_accum += static_cast<double>(ms);
            cudaEventDestroy(ev_k_start[static_cast<size_t>(i)]);
            cudaEventDestroy(ev_k_stop[static_cast<size_t>(i)]);
        }
        res.kernel_only_ms = kernel_ms_accum;
        return res;
    }

    // OptFull (Task 3 Optimization 3):
    //   1. Pinned host memory (cudaMallocHost) for zero-copy DMA PCIe transfers
    //   2. Reduced D2H payload (int32 class predictions only: 4 bytes/img vs 44 bytes/img)
    //   3. Dual-stream ping-pong pipelining (overlaps H2D/D2H DMA with SM compute)
    const auto t_setup0 = std::chrono::high_resolution_clock::now();
    const size_t total_img_bytes = static_cast<size_t>(eval_count) * floats_per_img * sizeof(float);
    const size_t total_pred_bytes = static_cast<size_t>(eval_count) * sizeof(int32_t);

    float* h_pinned_in = nullptr;
    int32_t* h_pinned_preds = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned_in, total_img_bytes));
    CUDA_CHECK(cudaMallocHost(&h_pinned_preds, total_pred_bytes));
    std::copy_n(ds.images.data.data(), static_cast<size_t>(eval_count) * floats_per_img, h_pinned_in);

    cudaStream_t streams[2]{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&streams[0], cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&streams[1], cudaStreamNonBlocking));

    DeviceWorkspace ws[2];
    ws[0].allocate(weights.arch, batch_size);
    ws[1].allocate(weights.arch, batch_size);

    const int num_batches = (eval_count + batch_size - 1) / batch_size;
    std::vector<cudaEvent_t> ev_k_start(static_cast<size_t>(num_batches));
    std::vector<cudaEvent_t> ev_k_stop(static_cast<size_t>(num_batches));
    for (int i = 0; i < num_batches; ++i) {
        CUDA_CHECK(cudaEventCreate(&ev_k_start[static_cast<size_t>(i)]));
        CUDA_CHECK(cudaEventCreate(&ev_k_stop[static_cast<size_t>(i)]));
    }
    const auto t_setup1 = std::chrono::high_resolution_clock::now();
    res.setup_ms = std::chrono::duration<double, std::milli>(t_setup1 - t_setup0).count();

    const auto t_e2e0 = std::chrono::high_resolution_clock::now();
    for (int b_idx = 0; b_idx < num_batches; ++b_idx) {
        const int s = b_idx & 1;
        const int start = b_idx * batch_size;
        const int cur_batch = std::min(batch_size, eval_count - start);

        const float* src_ptr = h_pinned_in + static_cast<size_t>(start) * floats_per_img;
        int32_t* dst_ptr = h_pinned_preds + start;

        CUDA_CHECK(cudaMemcpyAsync(
            ws[s].d_in, src_ptr,
            static_cast<size_t>(cur_batch) * floats_per_img * sizeof(float),
            cudaMemcpyHostToDevice, streams[s]));

        CUDA_CHECK(cudaEventRecord(ev_k_start[static_cast<size_t>(b_idx)], streams[s]));
        dispatch_network_forward(weights, ws[s], cur_batch, GpuMode::OptFull, streams[s]);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(ev_k_stop[static_cast<size_t>(b_idx)], streams[s]));

        CUDA_CHECK(cudaMemcpyAsync(
            dst_ptr, ws[s].d_preds,
            static_cast<size_t>(cur_batch) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, streams[s]));
    }

    CUDA_CHECK(cudaStreamSynchronize(streams[0]));
    CUDA_CHECK(cudaStreamSynchronize(streams[1]));
    const auto t_e2e1 = std::chrono::high_resolution_clock::now();
    res.e2e_with_transfers_ms = std::chrono::duration<double, std::milli>(t_e2e1 - t_e2e0).count();

    double kernel_ms_accum = 0.0;
    for (int i = 0; i < num_batches; ++i) {
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_k_start[static_cast<size_t>(i)], ev_k_stop[static_cast<size_t>(i)]));
        kernel_ms_accum += static_cast<double>(ms);
        cudaEventDestroy(ev_k_start[static_cast<size_t>(i)]);
        cudaEventDestroy(ev_k_stop[static_cast<size_t>(i)]);
    }
    res.kernel_only_ms = kernel_ms_accum;

    for (int i = 0; i < eval_count; ++i) {
        res.predictions[static_cast<size_t>(i)] = static_cast<int>(h_pinned_preds[i]);
    }

    cudaStreamDestroy(streams[0]);
    cudaStreamDestroy(streams[1]);
    cudaFreeHost(h_pinned_in);
    cudaFreeHost(h_pinned_preds);
    return res;
}

std::vector<KernelOccupancyRecord> collect_kernel_occupancy(int device_id) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));

    std::vector<KernelOccupancyRecord> recs;
    recs.push_back(inspect_kernel("conv2d_baseline_kernel", conv2d_baseline_kernel, 256, prop));
    recs.push_back(inspect_kernel("relu_baseline_kernel", relu_baseline_kernel, 256, prop));
    recs.push_back(inspect_kernel("maxpool2d_baseline_kernel", maxpool2d_baseline_kernel, 256, prop));
    recs.push_back(inspect_kernel("linear_baseline_kernel", linear_baseline_kernel, 256, prop));
    recs.push_back(inspect_kernel("argmax_baseline_kernel", argmax_baseline_kernel, 64, prop));

    recs.push_back(inspect_kernel("conv2d_tiled_16x16_k3", conv2d_tiled_16x16_kernel<3>, 256, prop));
    recs.push_back(inspect_kernel("conv2d_tiled_16x16_k5", conv2d_tiled_16x16_kernel<5>, 256, prop));
    recs.push_back(inspect_kernel("linear_tiled_16x16_kernel", linear_tiled_16x16_kernel, 256, prop));

    recs.push_back(inspect_kernel("conv2d_tuned_3d_8x8x4_k3_relu", conv2d_tuned_3d_kernel<8, 8, 4, 8, 3, true>, 256, prop));
    recs.push_back(inspect_kernel("conv2d_tuned_3d_4x4x16_k3_relu", conv2d_tuned_3d_kernel<4, 4, 16, 8, 3, true>, 256, prop));
    recs.push_back(inspect_kernel("conv2d_tuned_3d_8x8x4_k5_relu", conv2d_tuned_3d_kernel<8, 8, 4, 8, 5, true>, 256, prop));
    recs.push_back(inspect_kernel("conv2d_tuned_3d_16x8x2_k5_relu", conv2d_tuned_3d_kernel<16, 8, 2, 8, 5, true>, 256, prop));
    recs.push_back(inspect_kernel("maxpool2d_tuned_1d_kernel", maxpool2d_tuned_1d_kernel, 256, prop));
    recs.push_back(inspect_kernel("linear_warp_vec_kernel_relu", linear_warp_vec_kernel<true>, 128, prop));
    recs.push_back(inspect_kernel("linear_tuned_reg2x2_kernel_relu", linear_tuned_reg2x2_kernel<true>, 256, prop));
    recs.push_back(inspect_kernel("argmax_tuned_kernel", argmax_tuned_kernel, 128, prop));
    return recs;
}

}  // namespace cnn
