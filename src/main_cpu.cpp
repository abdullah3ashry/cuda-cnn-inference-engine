#include "binary_io.hpp"
#include "cpu_layers.hpp"
#include "models_cpu.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct CheckResult {
    bool passed = false;
    float max_abs_diff = 0.0f;
};

CheckResult compare_tensors(const std::string& name,
                            const cnn::Tensor& got,
                            const cnn::Tensor& expected,
                            float tol) {
    if (got.shape != expected.shape) {
        std::cout << "[FAIL] " << std::left << std::setw(28) << name
                  << " | shape mismatch: got " << got.shape_str()
                  << ", expected " << expected.shape_str() << "\n";
        return {false, -1.0f};
    }

    float max_diff = 0.0f;
    size_t first_bad_idx = 0;
    bool found_bad = false;

    for (size_t i = 0; i < got.numel(); ++i) {
        const float diff = std::fabs(got.data[i] - expected.data[i]);
        if (diff > max_diff) {
            max_diff = diff;
        }
        if (!found_bad && diff > tol) {
            found_bad = true;
            first_bad_idx = i;
        }
    }

    if (!found_bad) {
        std::cout << "[PASS] " << std::left << std::setw(28) << name
                  << " | shape=" << std::setw(16) << got.shape_str()
                  << " | max_abs_diff=" << std::scientific << std::setprecision(2)
                  << max_diff << std::defaultfloat << "\n";
        return {true, max_diff};
    }

    std::cout << "[FAIL] " << std::left << std::setw(28) << name
              << " | max_abs_diff=" << std::scientific << std::setprecision(2)
              << max_diff << " (tol=" << tol << ")" << std::defaultfloat
              << " | first diff at idx " << first_bad_idx
              << ": got " << got.data[first_bad_idx]
              << ", expected " << expected.data[first_bad_idx] << "\n";
    return {false, max_diff};
}

bool run_lenet5_golden_verification(const std::vector<cnn::Tensor>& weights,
                                     const std::vector<cnn::Tensor>& golden) {
    if (weights.size() != 10 || golden.size() != 10) {
        throw std::runtime_error("Expected 10 weight tensors and 10 golden tensors for LeNet-5");
    }

    std::cout << "=== Part 1: Isolated Layer Unit Tests (LeNet-5 image #0 golden inputs) ===\n";
    bool all_passed = true;

    {
        cnn::Tensor flat_expected({1, 400});
        flat_expected.data = golden[6].data;
        all_passed &= compare_tensors(
            "flatten_cpu",
            cnn::flatten_cpu(golden[6]),
            flat_expected,
            1e-6f).passed;
    }

    all_passed &= compare_tensors(
        "relu_cpu",
        cnn::relu_cpu(golden[1]),
        golden[2],
        1e-5f).passed;

    {
        const std::vector<int> preds = cnn::argmax_cpu(golden[9]);
        const int expected_cls = cnn::argmax_cpu(golden[9])[0];
        const bool ok = (preds.size() == 1 && preds[0] == 7);
        std::cout << (ok ? "[PASS] " : "[FAIL] ")
                  << std::left << std::setw(28) << "argmax_cpu"
                  << " | got=" << (preds.empty() ? -1 : preds[0])
                  << ", expected=" << expected_cls << "\n";
        all_passed &= ok;
    }

    all_passed &= compare_tensors(
        "linear_cpu (fc3)",
        cnn::linear_cpu(golden[8], weights[8], weights[9]),
        golden[9],
        1e-4f).passed;

    all_passed &= compare_tensors(
        "maxpool2d_cpu (p1)",
        cnn::maxpool2d_cpu(golden[2], 2, 2),
        golden[3],
        1e-5f).passed;

    all_passed &= compare_tensors(
        "maxpool2d_cpu (p2)",
        cnn::maxpool2d_cpu(golden[5], 2, 2),
        golden[6],
        1e-5f).passed;

    all_passed &= compare_tensors(
        "conv2d_cpu (pad=2)",
        cnn::conv2d_cpu(golden[0], weights[0], weights[1], 1, 2),
        golden[1],
        1e-4f).passed;

    all_passed &= compare_tensors(
        "conv2d_cpu (6->16)",
        cnn::conv2d_cpu(golden[3], weights[2], weights[3], 1, 0),
        golden[4],
        1e-4f).passed;

    std::cout << "\n=== Part 2: Chained End-to-End LeNet-5 Pass (image #0) ===\n";
    const cnn::Tensor logits = cnn::lenet5_forward_cpu(golden[0], weights);
    const bool e2e_logits_ok =
        compare_tensors("End-to-End logits", logits, golden[9], 1e-4f).passed;
    const std::vector<int> e2e_pred = cnn::argmax_cpu(logits);
    const bool e2e_pred_ok = (e2e_pred.size() == 1 && e2e_pred[0] == 7);
    std::cout << (e2e_pred_ok ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(28) << "End-to-End prediction"
              << " | got=" << (e2e_pred.empty() ? -1 : e2e_pred[0])
              << ", expected=7\n";

    all_passed &= e2e_logits_ok && e2e_pred_ok;
    return all_passed;
}

bool run_vgg11_golden_verification(const std::vector<cnn::Tensor>& weights,
                                    const std::vector<cnn::Tensor>& golden) {
    if (weights.size() != 22 || golden.size() < 2) {
        throw std::runtime_error("Expected 22 weight tensors and >=2 golden tensors for VGG-11");
    }

    std::cout << "=== End-to-End Simplified VGG-11 CPU Pass (CIFAR-10 image #0) ===\n";
    const cnn::Tensor logits = cnn::vgg11_forward_cpu(golden[0], weights);
    const cnn::Tensor& expected_logits = golden.back();
    const bool logits_ok =
        compare_tensors("VGG-11 End-to-End logits", logits, expected_logits, 1e-4f).passed;

    const int got_pred = cnn::argmax_cpu(logits)[0];
    const int exp_pred = cnn::argmax_cpu(expected_logits)[0];
    const bool pred_ok = (got_pred == exp_pred);
    std::cout << (pred_ok ? "[PASS] " : "[FAIL] ")
              << std::left << std::setw(28) << "VGG-11 End-to-End pred"
              << " | got=" << got_pred << ", expected=" << exp_pred << "\n";

    return logits_ok && pred_ok;
}

void append_csv_row(const std::string& csv_path,
                    const std::string& arch,
                    int batch_size,
                    int eval_count,
                    double total_ms,
                    double accuracy) {
    bool write_header = false;
    {
        std::ifstream check(csv_path);
        write_header = !check.good() || check.peek() == std::ifstream::traits_type::eof();
    }
    std::ofstream out(csv_path, std::ios::app);
    if (!out) {
        throw std::runtime_error("Failed to open CSV output: " + csv_path);
    }
    if (write_header) {
        out << "arch,mode,batch_size,num_images,setup_ms,kernel_only_ms,"
               "e2e_with_transfers_ms,ms_per_img_e2e,throughput_img_per_s,"
               "accuracy_pct,max_abs_diff_vs_cpu,pred_agreement_pct\n";
    }
    const double ms_per_img = total_ms / static_cast<double>(eval_count);
    const double throughput = 1000.0 * static_cast<double>(eval_count) / total_ms;
    out << arch << ",cpu," << batch_size << "," << eval_count << ",0.0000,"
        << std::fixed << std::setprecision(4) << total_ms << "," << total_ms << ","
        << ms_per_img << "," << std::setprecision(2) << throughput << ","
        << accuracy << ",0.000000e+00,100.00\n";
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --arch <lenet5|vgg11>  Model architecture (default: lenet5)\n"
              << "  --verify-golden        Run only image #0 layer & end-to-end verification\n"
              << "  --num-images <N>       Number of test images to evaluate (default: 10000)\n"
              << "  --batch-size <B>       Batch size for CPU inference (default: 1)\n"
              << "  --weights <path>       Path to weights binary\n"
              << "  --data <path>          Path to dataset binary\n"
              << "  --golden <path>        Path to golden binary\n"
              << "  --csv <path>           Append benchmark row to CSV file\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string arch = "lenet5";
        bool verify_only = false;
        int num_images = 10000;
        int batch_size = 1;
        std::string weights_path;
        std::string data_path;
        std::string golden_path;
        std::string csv_path;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--arch" && i + 1 < argc) {
                arch = argv[++i];
            } else if (arg == "--verify-golden") {
                verify_only = true;
            } else if (arg == "--num-images" && i + 1 < argc) {
                num_images = std::stoi(argv[++i]);
            } else if (arg == "--batch-size" && i + 1 < argc) {
                batch_size = std::stoi(argv[++i]);
            } else if (arg == "--weights" && i + 1 < argc) {
                weights_path = argv[++i];
            } else if (arg == "--data" && i + 1 < argc) {
                data_path = argv[++i];
            } else if (arg == "--golden" && i + 1 < argc) {
                golden_path = argv[++i];
            } else if (arg == "--csv" && i + 1 < argc) {
                csv_path = argv[++i];
            } else if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }

        if (arch != "lenet5" && arch != "vgg11") {
            throw std::invalid_argument("Unsupported --arch: " + arch + " (use lenet5 or vgg11)");
        }

        if (weights_path.empty()) {
            weights_path = (arch == "lenet5") ? "weights/lenet5.bin" : "weights/vgg11_cifar10.bin";
        }
        if (data_path.empty()) {
            data_path = (arch == "lenet5") ? "data/mnist_test.bin" : "data/cifar10_test.bin";
        }
        if (golden_path.empty()) {
            golden_path = (arch == "lenet5") ? "data/lenet5_golden.bin" : "data/vgg11_golden.bin";
        }

        const std::vector<cnn::Tensor> weights = cnn::load_tensor_list(weights_path);
        const std::vector<cnn::Tensor> golden = cnn::load_tensor_list(golden_path);

        const bool golden_ok = (arch == "lenet5")
                                   ? run_lenet5_golden_verification(weights, golden)
                                   : run_vgg11_golden_verification(weights, golden);

        if (verify_only) {
            std::cout << "\nSummary: "
                      << (golden_ok ? "All golden checks PASSED!" : "Golden verification FAILED.")
                      << "\n";
            return golden_ok ? 0 : 1;
        }

        if (!golden_ok) {
            std::cout << "\n[Info] Skipping full benchmark until golden checks pass.\n";
            return 1;
        }

        std::cout << "\n=== CPU Reference Benchmark (" << arch << ") ===\n";
        const uint32_t expected_magic = (arch == "lenet5") ? cnn::MAGIC_MNST : cnn::MAGIC_CF10;
        const cnn::Dataset ds = cnn::load_dataset(data_path, expected_magic);
        const int eval_count = std::min(num_images, ds.num_images);
        if (eval_count <= 0 || batch_size <= 0) {
            throw std::invalid_argument("--num-images and --batch-size must be positive");
        }

        int correct = 0;
        const auto t_start = std::chrono::high_resolution_clock::now();

        for (int start = 0; start < eval_count; start += batch_size) {
            const int cur_batch = std::min(batch_size, eval_count - start);
            const cnn::Tensor batch = cnn::slice_batch(ds, start, cur_batch);
            const cnn::Tensor logits = (arch == "lenet5")
                                           ? cnn::lenet5_forward_cpu(batch, weights)
                                           : cnn::vgg11_forward_cpu(batch, weights);
            const std::vector<int> preds = cnn::argmax_cpu(logits);

            for (int b = 0; b < cur_batch; ++b) {
                if (preds[static_cast<size_t>(b)] == ds.labels[static_cast<size_t>(start + b)]) {
                    ++correct;
                }
            }
        }

        const auto t_end = std::chrono::high_resolution_clock::now();
        const double total_ms =
            std::chrono::duration<double, std::milli>(t_end - t_start).count();
        const double accuracy =
            100.0 * static_cast<double>(correct) / static_cast<double>(eval_count);

        std::cout << "Architecture     : " << arch << "\n"
                  << "Images evaluated : " << eval_count << "\n"
                  << "Batch size       : " << batch_size << "\n"
                  << "Correct          : " << correct << " / " << eval_count << "\n"
                  << "Accuracy         : " << std::fixed << std::setprecision(2)
                  << accuracy << "%\n"
                  << "Total CPU time   : " << std::setprecision(2) << total_ms << " ms\n"
                  << "Avg per image    : " << std::setprecision(4)
                  << (total_ms / static_cast<double>(eval_count)) << " ms/img\n";

        if (!csv_path.empty()) {
            append_csv_row(csv_path, arch, batch_size, eval_count, total_ms, accuracy);
        }

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[Error] " << ex.what() << "\n";
        return 1;
    }
}
