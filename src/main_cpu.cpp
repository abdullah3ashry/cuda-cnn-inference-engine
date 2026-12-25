#include "binary_io.hpp"
#include "cpu_layers.hpp"
#include "tensor.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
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
        std::cout << "[TODO/FAIL] " << std::left << std::setw(28) << name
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
        std::cout << "[PASS]      " << std::left << std::setw(28) << name
                  << " | shape=" << std::setw(16) << got.shape_str()
                  << " | max_abs_diff=" << std::scientific << std::setprecision(2)
                  << max_diff << std::defaultfloat << "\n";
        return {true, max_diff};
    }

    std::cout << "[TODO/FAIL] " << std::left << std::setw(28) << name
              << " | max_abs_diff=" << std::scientific << std::setprecision(2)
              << max_diff << " (tol=" << tol << ")" << std::defaultfloat
              << " | first diff at idx " << first_bad_idx
              << ": got " << got.data[first_bad_idx]
              << ", expected " << expected.data[first_bad_idx] << "\n";
    return {false, max_diff};
}

cnn::Tensor lenet5_forward_cpu(const cnn::Tensor& input,
                               const std::vector<cnn::Tensor>& w) {
    // weights order from scripts/train_lenet5.py:
    //   0: conv1.weight, 1: conv1.bias
    //   2: conv2.weight, 3: conv2.bias
    //   4: fc1.weight,   5: fc1.bias
    //   6: fc2.weight,   7: fc2.bias
    //   8: fc3.weight,   9: fc3.bias
    cnn::Tensor x = cnn::conv2d_cpu(input, w[0], w[1], /*stride=*/1, /*padding=*/2);
    x = cnn::relu_cpu(x);
    x = cnn::maxpool2d_cpu(x, /*kernel_size=*/2, /*stride=*/2);

    x = cnn::conv2d_cpu(x, w[2], w[3], /*stride=*/1, /*padding=*/0);
    x = cnn::relu_cpu(x);
    x = cnn::maxpool2d_cpu(x, /*kernel_size=*/2, /*stride=*/2);

    x = cnn::flatten_cpu(x);
    x = cnn::relu_cpu(cnn::linear_cpu(x, w[4], w[5]));
    x = cnn::relu_cpu(cnn::linear_cpu(x, w[6], w[7]));
    x = cnn::linear_cpu(x, w[8], w[9]);
    return x;
}

bool run_golden_verification(const std::vector<cnn::Tensor>& weights,
                             const std::vector<cnn::Tensor>& golden) {
    if (weights.size() != 10 || golden.size() != 10) {
        throw std::runtime_error("Expected 10 weight tensors and 10 golden tensors");
    }

    // golden order:
    //   0: input (1,1,28,28), 1: conv1_out, 2: relu1_out, 3: pool1_out,
    //   4: conv2_out,         5: relu2_out, 6: pool2_out,
    //   7: fc1_relu_out,      8: fc2_relu_out, 9: fc3_logits
    std::cout << "=== Part 1: Isolated Layer Unit Tests (image #0 golden inputs) ===\n";
    bool all_passed = true;

    {
        cnn::Tensor flat_expected({1, 400});
        flat_expected.data = golden[6].data;
        all_passed &= compare_tensors(
            "Worked ex: flatten_cpu",
            cnn::flatten_cpu(golden[6]),
            flat_expected,
            1e-6f).passed;
    }

    all_passed &= compare_tensors(
        "TODO 1: relu_cpu",
        cnn::relu_cpu(golden[1]),
        golden[2],
        1e-5f).passed;

    {
        const std::vector<int> preds = cnn::argmax_cpu(golden[9]);
        const bool ok = (preds.size() == 1 && preds[0] == 7);
        std::cout << (ok ? "[PASS]      " : "[TODO/FAIL] ")
                  << std::left << std::setw(28) << "TODO 2: argmax_cpu"
                  << " | got=" << (preds.empty() ? -1 : preds[0])
                  << ", expected=7\n";
        all_passed &= ok;
    }

    all_passed &= compare_tensors(
        "TODO 3: linear_cpu (fc3)",
        cnn::linear_cpu(golden[8], weights[8], weights[9]),
        golden[9],
        1e-4f).passed;

    all_passed &= compare_tensors(
        "TODO 4a: maxpool2d_cpu (p1)",
        cnn::maxpool2d_cpu(golden[2], 2, 2),
        golden[3],
        1e-5f).passed;

    all_passed &= compare_tensors(
        "TODO 4b: maxpool2d_cpu (p2)",
        cnn::maxpool2d_cpu(golden[5], 2, 2),
        golden[6],
        1e-5f).passed;

    all_passed &= compare_tensors(
        "TODO 5a: conv2d_cpu (pad=2)",
        cnn::conv2d_cpu(golden[0], weights[0], weights[1], 1, 2),
        golden[1],
        1e-4f).passed;

    all_passed &= compare_tensors(
        "TODO 5b: conv2d_cpu (6->16)",
        cnn::conv2d_cpu(golden[3], weights[2], weights[3], 1, 0),
        golden[4],
        1e-4f).passed;

    std::cout << "\n=== Part 2: Chained End-to-End LeNet-5 Pass (image #0) ===\n";
    const cnn::Tensor logits = lenet5_forward_cpu(golden[0], weights);
    const bool e2e_logits_ok =
        compare_tensors("End-to-End logits", logits, golden[9], 1e-4f).passed;
    const std::vector<int> e2e_pred = cnn::argmax_cpu(logits);
    const bool e2e_pred_ok = (e2e_pred.size() == 1 && e2e_pred[0] == 7);
    std::cout << (e2e_pred_ok ? "[PASS]      " : "[TODO/FAIL] ")
              << std::left << std::setw(28) << "End-to-End prediction"
              << " | got=" << (e2e_pred.empty() ? -1 : e2e_pred[0])
              << ", expected=7\n";

    all_passed &= e2e_logits_ok && e2e_pred_ok;
    return all_passed;
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "  --verify-golden        Run only image #0 layer & end-to-end verification\n"
              << "  --num-images <N>       Number of MNIST test images to evaluate (default: 10000)\n"
              << "  --batch-size <B>       Batch size for CPU inference (default: 1)\n"
              << "  --weights <path>       Path to weights binary (default: weights/lenet5.bin)\n"
              << "  --data <path>          Path to MNIST binary (default: data/mnist_test.bin)\n"
              << "  --golden <path>        Path to golden binary (default: data/lenet5_golden.bin)\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        bool verify_only = false;
        int num_images = 10000;
        int batch_size = 1;
        std::string weights_path = "weights/lenet5.bin";
        std::string data_path = "data/mnist_test.bin";
        std::string golden_path = "data/lenet5_golden.bin";

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--verify-golden") {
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
            } else if (arg == "--help" || arg == "-h") {
                print_usage(argv[0]);
                return 0;
            } else {
                std::cerr << "Unknown or incomplete argument: " << arg << "\n";
                print_usage(argv[0]);
                return 1;
            }
        }

        const std::vector<cnn::Tensor> weights = cnn::load_tensor_list(weights_path);
        const std::vector<cnn::Tensor> golden = cnn::load_tensor_list(golden_path);

        const bool golden_ok = run_golden_verification(weights, golden);

        if (verify_only) {
            std::cout << "\nSummary: "
                      << (golden_ok ? "All golden checks PASSED!"
                                    : "Some TODO layers are not yet implemented.")
                      << "\n";
            return golden_ok ? 0 : 1;
        }

        if (!golden_ok) {
            std::cout << "\n[Info] Skipping full MNIST benchmark until all golden checks pass.\n"
                      << "       Finish the TODOs in src/cpu_layers.cpp and re-run!\n";
            return 1;
        }

        std::cout << "\n=== Part 3: Full MNIST CPU Reference Benchmark ===\n";
        const cnn::Dataset ds = cnn::load_dataset(data_path);
        const int eval_count = std::min(num_images, ds.num_images);
        if (eval_count <= 0 || batch_size <= 0) {
            throw std::invalid_argument("--num-images and --batch-size must be positive");
        }

        int correct = 0;
        const auto t_start = std::chrono::high_resolution_clock::now();

        for (int start = 0; start < eval_count; start += batch_size) {
            const int cur_batch = std::min(batch_size, eval_count - start);
            const cnn::Tensor batch = cnn::slice_batch(ds, start, cur_batch);
            const cnn::Tensor logits = lenet5_forward_cpu(batch, weights);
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
        const double accuracy = 100.0 * static_cast<double>(correct) / static_cast<double>(eval_count);

        std::cout << "Images evaluated : " << eval_count << "\n"
                  << "Batch size       : " << batch_size << "\n"
                  << "Correct          : " << correct << " / " << eval_count << "\n"
                  << "Accuracy         : " << std::fixed << std::setprecision(2)
                  << accuracy << "%\n"
                  << "Total CPU time   : " << std::setprecision(2) << total_ms << " ms\n"
                  << "Avg per image    : " << std::setprecision(4)
                  << (total_ms / static_cast<double>(eval_count)) << " ms/img\n";

        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[Error] " << ex.what() << "\n";
        return 1;
    }
}
