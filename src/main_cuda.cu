#include "binary_io.hpp"
#include "cuda_utils.cuh"
#include "gpu_layers.cuh"
#include "models_cpu.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

double compute_median(std::vector<double> vals) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    const size_t n = vals.size();
    if (n % 2 == 1) return vals[n / 2];
    return 0.5 * (vals[n / 2 - 1] + vals[n / 2]);
}

bool verify_golden_image0(const cnn::DeviceModelWeights& d_weights,
                          const std::vector<cnn::Tensor>& golden,
                          cnn::GpuMode mode) {
    const cnn::Tensor& input0 = golden.at(0);
    const cnn::Tensor& expected_logits = golden.back();
    const cnn::GpuRunResult gpu_res = cnn::run_gpu_single_batch(d_weights, input0, mode, true);

    float max_diff = 0.0f;
    for (size_t i = 0; i < expected_logits.numel(); ++i) {
        max_diff = std::max(max_diff, std::fabs(gpu_res.logits.data[i] - expected_logits.data[i]));
    }
    const int exp_cls = cnn::argmax_cpu(expected_logits)[0];
    const int got_cls = gpu_res.predictions[0];
    const bool ok = (max_diff < 1e-4f) && (got_cls == exp_cls);

    std::cout << (ok ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(10) << cnn::mode_to_string(mode)
              << " | golden image #0 | max_abs_diff=" << std::scientific << std::setprecision(2)
              << max_diff << std::defaultfloat
              << " | pred=" << got_cls << " (expected=" << exp_cls << ")\n";
    return ok;
}

struct CpuGpuValidation {
    double max_abs_diff = 0.0;
    double mean_abs_diff = 0.0;
    double pred_agreement_pct = 0.0;
    double cpu_acc_pct = 0.0;
    double gpu_acc_pct = 0.0;
};

struct CpuRefCache {
    int count = 0;
    int batch_size = 0;
    std::vector<cnn::Tensor> batches;
    std::vector<cnn::Tensor> cpu_logits;
    std::vector<std::vector<int>> cpu_preds;
    double cpu_acc_pct = 0.0;
};

CpuRefCache build_cpu_ref_cache(cnn::ArchType arch,
                                const std::vector<cnn::Tensor>& host_weights,
                                const cnn::Dataset& ds,
                                int check_count,
                                int batch_size) {
    CpuRefCache cache;
    cache.count = std::min(check_count, ds.num_images);
    cache.batch_size = batch_size;
    int cpu_correct = 0;

    for (int start = 0; start < cache.count; start += batch_size) {
        const int cur_batch = std::min(batch_size, cache.count - start);
        cnn::Tensor batch = cnn::slice_batch(ds, start, cur_batch);
        cnn::Tensor logits = (arch == cnn::ArchType::LeNet5)
                                 ? cnn::lenet5_forward_cpu(batch, host_weights)
                                 : cnn::vgg11_forward_cpu(batch, host_weights);
        std::vector<int> preds = cnn::argmax_cpu(logits);
        for (int b = 0; b < cur_batch; ++b) {
            if (preds[static_cast<size_t>(b)] == ds.labels[static_cast<size_t>(start + b)]) {
                ++cpu_correct;
            }
        }
        cache.batches.push_back(std::move(batch));
        cache.cpu_logits.push_back(std::move(logits));
        cache.cpu_preds.push_back(std::move(preds));
    }
    cache.cpu_acc_pct = 100.0 * static_cast<double>(cpu_correct) / static_cast<double>(cache.count);
    return cache;
}

CpuGpuValidation validate_against_cpu_cache(const cnn::DeviceModelWeights& d_weights,
                                            const cnn::Dataset& ds,
                                            const CpuRefCache& cache,
                                            cnn::GpuMode mode) {
    double max_diff = 0.0;
    double sum_diff = 0.0;
    size_t total_elems = 0;
    int agree = 0;
    int gpu_correct = 0;

    int offset = 0;
    for (size_t bi = 0; bi < cache.batches.size(); ++bi) {
        const cnn::Tensor& batch = cache.batches[bi];
        const cnn::Tensor& cpu_logits = cache.cpu_logits[bi];
        const std::vector<int>& cpu_preds = cache.cpu_preds[bi];
        const int cur_batch = batch.dim(0);

        const cnn::GpuRunResult gpu_res = cnn::run_gpu_single_batch(d_weights, batch, mode, true);
        for (size_t i = 0; i < cpu_logits.numel(); ++i) {
            const double d = std::fabs(static_cast<double>(gpu_res.logits.data[i]) -
                                       static_cast<double>(cpu_logits.data[i]));
            max_diff = std::max(max_diff, d);
            sum_diff += d;
            ++total_elems;
        }
        for (int b = 0; b < cur_batch; ++b) {
            const int lbl = ds.labels[static_cast<size_t>(offset + b)];
            if (cpu_preds[static_cast<size_t>(b)] == gpu_res.predictions[static_cast<size_t>(b)]) ++agree;
            if (gpu_res.predictions[static_cast<size_t>(b)] == lbl) ++gpu_correct;
        }
        offset += cur_batch;
    }

    CpuGpuValidation out;
    out.max_abs_diff = max_diff;
    out.mean_abs_diff = (total_elems > 0) ? (sum_diff / static_cast<double>(total_elems)) : 0.0;
    out.pred_agreement_pct = 100.0 * static_cast<double>(agree) / static_cast<double>(cache.count);
    out.cpu_acc_pct = cache.cpu_acc_pct;
    out.gpu_acc_pct = 100.0 * static_cast<double>(gpu_correct) / static_cast<double>(cache.count);
    return out;
}

void write_occupancy_csv(const std::string& path,
                         const cnn::GpuDeviceInfo& dev,
                         const std::vector<cnn::KernelOccupancyRecord>& recs) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Failed to open occupancy CSV: " + path);
    }
    out << "device,sm_count,kernel_name,block_threads,regs_per_thread,static_smem_bytes,"
           "active_blocks_per_sm,active_warps_per_sm,max_warps_per_sm,theoretical_occupancy_pct\n";
    for (const auto& r : recs) {
        out << "\"" << dev.name << "\"," << dev.sm_count << "," << r.kernel_name << ","
            << r.block_threads << "," << r.regs_per_thread << "," << r.static_smem_bytes << ","
            << r.active_blocks_per_sm << "," << r.active_warps_per_sm << ","
            << r.max_warps_per_sm << "," << std::fixed << std::setprecision(2)
            << r.theoretical_occupancy_pct << "\n";
    }
}

void append_benchmark_csv(const std::string& path,
                          const std::string& arch,
                          const std::string& mode,
                          int batch_size,
                          int num_images,
                          double setup_ms,
                          double kernel_only_ms,
                          double e2e_ms,
                          double accuracy_pct,
                          double max_abs_diff,
                          double pred_agreement_pct) {
    const std::filesystem::path p(path);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    bool write_header = false;
    {
        std::ifstream check(path);
        write_header = !check.good() || check.peek() == std::ifstream::traits_type::eof();
    }
    std::ofstream out(path, std::ios::app);
    if (!out) {
        throw std::runtime_error("Failed to open benchmark CSV: " + path);
    }
    if (write_header) {
        out << "arch,mode,batch_size,num_images,setup_ms,kernel_only_ms,"
               "e2e_with_transfers_ms,ms_per_img_e2e,throughput_img_per_s,"
               "accuracy_pct,max_abs_diff_vs_cpu,pred_agreement_pct\n";
    }
    const double ms_per_img = e2e_ms / static_cast<double>(num_images);
    const double throughput = 1000.0 * static_cast<double>(num_images) / e2e_ms;
    out << arch << "," << mode << "," << batch_size << "," << num_images << ","
        << std::fixed << std::setprecision(4) << setup_ms << ","
        << kernel_only_ms << "," << e2e_ms << "," << ms_per_img << ","
        << std::setprecision(2) << throughput << "," << accuracy_pct << ","
        << std::scientific << std::setprecision(6) << max_abs_diff << ","
        << std::fixed << std::setprecision(2) << pred_agreement_pct << "\n";
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --arch <lenet5|vgg11>                 Model architecture (default: lenet5)\n"
              << "  --mode <baseline|opt_tiled|opt_tuned|opt_full|all>  GPU mode (default: all)\n"
              << "  --batch-size <B>                      Inference batch size (default: 64)\n"
              << "  --num-images <N>                      Number of test images (default: 10000)\n"
              << "  --warmup <W>                          Warmup runs before timing (default: 2)\n"
              << "  --repeats <R>                         Timed runs for median timing (default: 3)\n"
              << "  --verify-golden                       Verify image #0 logits vs PyTorch golden\n"
              << "  --verify-cpu <N>                      Compare GPU vs CPU logits on N images\n"
              << "  --dump-occupancy <csv_path>           Query & save CUDA kernel occupancy metrics\n"
              << "  --csv <csv_path>                      Append benchmark summary rows to CSV\n"
              << "  --weights <path>                      Override weights binary path\n"
              << "  --data <path>                         Override dataset binary path\n"
              << "  --golden <path>                       Override golden binary path\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string arch_str = "lenet5";
        std::string mode_str = "all";
        int batch_size = 64;
        int num_images = 10000;
        int warmup = 2;
        int repeats = 3;
        bool verify_golden = false;
        int verify_cpu_count = 0;
        std::string occupancy_csv;
        std::string benchmark_csv;
        std::string weights_path;
        std::string data_path;
        std::string golden_path;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--arch" && i + 1 < argc) {
                arch_str = argv[++i];
            } else if (arg == "--mode" && i + 1 < argc) {
                mode_str = argv[++i];
            } else if (arg == "--batch-size" && i + 1 < argc) {
                batch_size = std::stoi(argv[++i]);
            } else if (arg == "--num-images" && i + 1 < argc) {
                num_images = std::stoi(argv[++i]);
            } else if (arg == "--warmup" && i + 1 < argc) {
                warmup = std::stoi(argv[++i]);
            } else if (arg == "--repeats" && i + 1 < argc) {
                repeats = std::stoi(argv[++i]);
            } else if (arg == "--verify-golden") {
                verify_golden = true;
            } else if (arg == "--verify-cpu" && i + 1 < argc) {
                verify_cpu_count = std::stoi(argv[++i]);
            } else if (arg == "--dump-occupancy" && i + 1 < argc) {
                occupancy_csv = argv[++i];
            } else if (arg == "--csv" && i + 1 < argc) {
                benchmark_csv = argv[++i];
            } else if (arg == "--weights" && i + 1 < argc) {
                weights_path = argv[++i];
            } else if (arg == "--data" && i + 1 < argc) {
                data_path = argv[++i];
            } else if (arg == "--golden" && i + 1 < argc) {
                golden_path = argv[++i];
            } else if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }

        const cnn::GpuDeviceInfo dev = cnn::query_device_info(0);
        std::cout << "GPU: " << dev.name << " (CC " << dev.major << "." << dev.minor
                  << ", SMs=" << dev.sm_count
                  << ", MaxThreads/SM=" << dev.max_threads_per_sm
                  << ", SharedMem/SM=" << dev.shared_mem_per_sm << " B"
                  << ", L2=" << (dev.l2_cache_size / (1024 * 1024)) << " MiB)\n";

        if (!occupancy_csv.empty()) {
            const auto recs = cnn::collect_kernel_occupancy(0);
            write_occupancy_csv(occupancy_csv, dev, recs);
            std::cout << "\n=== CUDA Kernel Occupancy Summary ===\n";
            for (const auto& r : recs) {
                std::cout << std::left << std::setw(34) << r.kernel_name
                          << " | blk=" << std::setw(3) << r.block_threads
                          << " | regs=" << std::setw(2) << r.regs_per_thread
                          << " | smem=" << std::setw(5) << r.static_smem_bytes << " B"
                          << " | act_blks/SM=" << std::setw(2) << r.active_blocks_per_sm
                          << " | occ=" << std::fixed << std::setprecision(1)
                          << r.theoretical_occupancy_pct << "%\n";
            }
            std::cout << "Saved occupancy CSV -> " << occupancy_csv << "\n";
            if (mode_str == "all" && !verify_golden && verify_cpu_count == 0 && benchmark_csv.empty()) {
                return 0;
            }
        }

        cnn::ArchType arch = cnn::ArchType::LeNet5;
        if (arch_str == "lenet5") {
            arch = cnn::ArchType::LeNet5;
        } else if (arch_str == "vgg11") {
            arch = cnn::ArchType::VGG11;
        } else {
            throw std::invalid_argument("Unsupported --arch: " + arch_str);
        }

        std::vector<cnn::GpuMode> modes;
        if (mode_str == "all") {
            modes = {cnn::GpuMode::Baseline, cnn::GpuMode::OptTiled, cnn::GpuMode::OptTuned, cnn::GpuMode::OptFull};
        } else if (mode_str == "baseline") {
            modes = {cnn::GpuMode::Baseline};
        } else if (mode_str == "opt_tiled") {
            modes = {cnn::GpuMode::OptTiled};
        } else if (mode_str == "opt_tuned") {
            modes = {cnn::GpuMode::OptTuned};
        } else if (mode_str == "opt_full") {
            modes = {cnn::GpuMode::OptFull};
        } else {
            throw std::invalid_argument("Unsupported --mode: " + mode_str);
        }

        if (weights_path.empty()) {
            weights_path = (arch == cnn::ArchType::LeNet5) ? "weights/lenet5.bin" : "weights/vgg11_cifar10.bin";
        }
        if (data_path.empty()) {
            data_path = (arch == cnn::ArchType::LeNet5) ? "data/mnist_test.bin" : "data/cifar10_test.bin";
        }
        if (golden_path.empty()) {
            golden_path = (arch == cnn::ArchType::LeNet5) ? "data/lenet5_golden.bin" : "data/vgg11_golden.bin";
        }

        const std::vector<cnn::Tensor> host_weights = cnn::load_tensor_list(weights_path);
        const std::vector<cnn::Tensor> golden = cnn::load_tensor_list(golden_path);
        const uint32_t expected_magic = (arch == cnn::ArchType::LeNet5) ? cnn::MAGIC_MNST : cnn::MAGIC_CF10;
        const cnn::Dataset ds = cnn::load_dataset(data_path, expected_magic);

        const int eval_count = std::min(num_images, ds.num_images);
        if (eval_count <= 0 || batch_size <= 0 || repeats <= 0) {
            throw std::invalid_argument("--num-images, --batch-size, and --repeats must be positive");
        }

        cnn::DeviceModelWeights d_weights;
        d_weights.upload(arch, host_weights);

        bool all_ok = true;
        if (verify_golden) {
            std::cout << "\n=== PyTorch Golden Image #0 Verification (" << arch_str << ") ===\n";
            for (cnn::GpuMode m : modes) {
                all_ok &= verify_golden_image0(d_weights, golden, m);
            }
            if (!all_ok) {
                return 1;
            }
        }

        std::cout << "\n=== CUDA Inference Benchmark (" << arch_str
                  << ", N=" << eval_count << ", B=" << batch_size
                  << ", warmup=" << warmup << ", repeats=" << repeats << ") ===\n";

        CpuRefCache cpu_cache;
        if (verify_cpu_count > 0) {
            cpu_cache = build_cpu_ref_cache(arch, host_weights, ds, verify_cpu_count, batch_size);
        }

        double baseline_e2e_ms = 0.0;
        for (cnn::GpuMode m : modes) {
            double max_diff = -1.0;
            double mean_diff = 0.0;
            double pred_agree = 100.0;

            if (verify_cpu_count > 0) {
                const CpuGpuValidation val = validate_against_cpu_cache(d_weights, ds, cpu_cache, m);
                max_diff = val.max_abs_diff;
                mean_diff = val.mean_abs_diff;
                pred_agree = val.pred_agreement_pct;
                std::cout << "[CPU/GPU] " << std::left << std::setw(10) << cnn::mode_to_string(m)
                          << " | N_chk=" << std::min(verify_cpu_count, ds.num_images)
                          << " | max_diff=" << std::scientific << std::setprecision(2) << max_diff
                          << " | mean_diff=" << mean_diff << std::defaultfloat
                          << " | agree=" << std::fixed << std::setprecision(2) << pred_agree << "%"
                          << " (CPU " << val.cpu_acc_pct << "% vs GPU " << val.gpu_acc_pct << "%)\n";
                if (max_diff > 1e-3) {
                    all_ok = false;
                }
            }

            for (int w = 0; w < warmup; ++w) {
                (void)cnn::run_gpu_dataset(d_weights, ds, eval_count, batch_size, m);
            }

            std::vector<double> setup_samples;
            std::vector<double> kernel_samples;
            std::vector<double> e2e_samples;
            std::vector<int> last_preds;

            for (int r = 0; r < repeats; ++r) {
                cnn::GpuRunResult res = cnn::run_gpu_dataset(d_weights, ds, eval_count, batch_size, m);
                setup_samples.push_back(res.setup_ms);
                kernel_samples.push_back(res.kernel_only_ms);
                e2e_samples.push_back(res.e2e_with_transfers_ms);
                if (r == repeats - 1) {
                    last_preds = std::move(res.predictions);
                }
            }

            int correct = 0;
            for (int i = 0; i < eval_count; ++i) {
                if (last_preds[static_cast<size_t>(i)] == ds.labels[static_cast<size_t>(i)]) {
                    ++correct;
                }
            }

            const double acc = 100.0 * static_cast<double>(correct) / static_cast<double>(eval_count);
            const double setup_ms = compute_median(setup_samples);
            const double kernel_ms = compute_median(kernel_samples);
            const double e2e_ms = compute_median(e2e_samples);
            const double throughput = 1000.0 * static_cast<double>(eval_count) / e2e_ms;

            if (m == cnn::GpuMode::Baseline) {
                baseline_e2e_ms = e2e_ms;
            }
            const double speedup = (baseline_e2e_ms > 0.0) ? (baseline_e2e_ms / e2e_ms) : 1.0;

            std::cout << std::left << std::setw(10) << cnn::mode_to_string(m)
                      << " | setup=" << std::fixed << std::setprecision(2) << std::setw(6) << setup_ms << " ms"
                      << " | kernel=" << std::setw(7) << kernel_ms << " ms"
                      << " | e2e=" << std::setw(7) << e2e_ms << " ms"
                      << " | " << std::setw(9) << std::setprecision(1) << throughput << " img/s"
                      << " | acc=" << std::setprecision(2) << acc << "%"
                      << " | speedup=" << std::setprecision(2) << speedup << "x\n";

            if (!benchmark_csv.empty()) {
                append_benchmark_csv(
                    benchmark_csv, arch_str, cnn::mode_to_string(m), batch_size, eval_count,
                    setup_ms, kernel_ms, e2e_ms, acc, max_diff, pred_agree);
            }
        }

        return all_ok ? 0 : 1;
    } catch (const std::exception& ex) {
        std::cerr << "[Error] " << ex.what() << "\n";
        return 1;
    }
}
