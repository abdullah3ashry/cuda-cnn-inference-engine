#pragma once

#include "binary_io.hpp"
#include "tensor.hpp"

#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include <vector>

namespace cnn {

enum class ArchType {
    LeNet5,
    VGG11
};

enum class GpuMode {
    Baseline,   // Task 1 & 2: naive global-memory kernels, pageable sync transfers, logits+preds D2H
    OptTiled,   // Task 3 Opt 1: shared-memory tiled Conv2D & bank-conflict-free tiled Linear
    OptTuned,   // Task 3 Opt 2: adaptive 3D (TX,TY,TZ) Conv2D, 1D MaxPool, warp/2x2 Linear, fused ReLU
    OptFull     // Task 3 Opt 3: OptTuned + pinned host memory + dual-stream overlap + int32-only D2H
};

inline const char* arch_to_string(ArchType a) {
    return (a == ArchType::LeNet5) ? "lenet5" : "vgg11";
}

inline const char* mode_to_string(GpuMode m) {
    switch (m) {
        case GpuMode::Baseline: return "baseline";
        case GpuMode::OptTiled: return "opt_tiled";
        case GpuMode::OptTuned: return "opt_tuned";
        case GpuMode::OptFull:  return "opt_full";
    }
    return "unknown";
}

struct DeviceWeightBuffer {
    float* d_ptr = nullptr;
    std::vector<int> shape;
    size_t numel = 0;
};

struct DeviceModelWeights {
    ArchType arch = ArchType::LeNet5;
    std::vector<DeviceWeightBuffer> tensors;

    DeviceModelWeights() = default;
    ~DeviceModelWeights();

    DeviceModelWeights(const DeviceModelWeights&) = delete;
    DeviceModelWeights& operator=(const DeviceModelWeights&) = delete;

    void upload(ArchType arch_type, const std::vector<Tensor>& host_weights);
    void release();
};

struct GpuRunResult {
    std::vector<int> predictions;
    Tensor logits;          // populated when return_logits == true
    double setup_ms = 0.0;  // buffer/stream/pinned allocation time
    double kernel_only_ms = 0.0;
    double e2e_with_transfers_ms = 0.0;
};

struct KernelOccupancyRecord {
    std::string kernel_name;
    int block_threads = 0;
    int regs_per_thread = 0;
    size_t static_smem_bytes = 0;
    size_t dynamic_smem_bytes = 0;
    int active_blocks_per_sm = 0;
    int active_warps_per_sm = 0;
    int max_warps_per_sm = 0;
    double theoretical_occupancy_pct = 0.0;
};

// Runs a single batch on GPU (used for --verify-golden and --verify-cpu logit comparisons).
GpuRunResult run_gpu_single_batch(const DeviceModelWeights& weights,
                                  const Tensor& input_batch,
                                  GpuMode mode,
                                  bool return_logits = true);

// Runs dataset [0, eval_count) in batches of `batch_size` using the chosen GPU mode.
// For Baseline / OptTiled / OptTuned: pageable slice_batch -> H2D -> kernels -> D2H.
// For OptFull: pinned host staging + 2-stream ping-pong async H2D/compute/D2H + int32-only D2H.
GpuRunResult run_gpu_dataset(const DeviceModelWeights& weights,
                             const Dataset& ds,
                             int eval_count,
                             int batch_size,
                             GpuMode mode);

// Queries CUDA runtime occupancy & register/shared-memory usage for all assignment kernels.
std::vector<KernelOccupancyRecord> collect_kernel_occupancy(int device_id = 0);

}  // namespace cnn
