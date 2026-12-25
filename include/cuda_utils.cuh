#pragma once

#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(expr)                                                               \
    do {                                                                               \
        cudaError_t err__ = (expr);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::ostringstream oss__;                                                  \
            oss__ << "CUDA error at " << __FILE__ << ":" << __LINE__ << " ("           \
                  << #expr << "): " << cudaGetErrorString(err__);                      \
            throw std::runtime_error(oss__.str());                                     \
        }                                                                              \
    } while (0)

namespace cnn {

struct CudaEventTimer {
    cudaEvent_t start_ev = nullptr;
    cudaEvent_t stop_ev = nullptr;

    CudaEventTimer() {
        CUDA_CHECK(cudaEventCreate(&start_ev));
        CUDA_CHECK(cudaEventCreate(&stop_ev));
    }

    ~CudaEventTimer() {
        if (stop_ev) cudaEventDestroy(stop_ev);
        if (start_ev) cudaEventDestroy(start_ev);
    }

    CudaEventTimer(const CudaEventTimer&) = delete;
    CudaEventTimer& operator=(const CudaEventTimer&) = delete;

    void start(cudaStream_t stream = 0) const {
        CUDA_CHECK(cudaEventRecord(start_ev, stream));
    }

    float stop_ms(cudaStream_t stream = 0) const {
        CUDA_CHECK(cudaEventRecord(stop_ev, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_ev));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_ev, stop_ev));
        return ms;
    }
};

struct GpuDeviceInfo {
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    int max_threads_per_sm = 0;
    int max_blocks_per_sm = 0;
    int max_threads_per_block = 0;
    int regs_per_sm = 0;
    int regs_per_block = 0;
    size_t shared_mem_per_sm = 0;
    size_t shared_mem_per_block = 0;
    size_t total_global_mem = 0;
    int l2_cache_size = 0;
    int memory_bus_width = 0;
};

inline GpuDeviceInfo query_device_info(int device_id = 0) {
    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, device_id));
    GpuDeviceInfo info;
    info.name = p.name;
    info.major = p.major;
    info.minor = p.minor;
    info.sm_count = p.multiProcessorCount;
    info.max_threads_per_sm = p.maxThreadsPerMultiProcessor;
    info.max_blocks_per_sm = p.maxBlocksPerMultiProcessor;
    info.max_threads_per_block = p.maxThreadsPerBlock;
    info.regs_per_sm = p.regsPerMultiprocessor;
    info.regs_per_block = p.regsPerBlock;
    info.shared_mem_per_sm = p.sharedMemPerMultiprocessor;
    info.shared_mem_per_block = p.sharedMemPerBlock;
    info.total_global_mem = p.totalGlobalMem;
    info.l2_cache_size = p.l2CacheSize;
    info.memory_bus_width = p.memoryBusWidth;
    return info;
}

}  // namespace cnn
