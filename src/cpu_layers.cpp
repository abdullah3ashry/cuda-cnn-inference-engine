#include "cpu_layers.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cnn {

// ============================================================================
// Worked Example: Flatten (N, C, H, W) -> (N, C * H * W)
// ============================================================================
// In NCHW row-major layout, for a fixed sample n, all C * H * W floats already
// sit contiguously in memory in the exact order PyTorch `x.view(N, -1)` uses.
// So flattening only changes the metadata shape vector—zero data movement!
Tensor flatten_cpu(const Tensor& input) {
    if (input.ndim() != 4) {
        throw std::invalid_argument("flatten_cpu expects a 4D (N, C, H, W) tensor");
    }
    const int n = input.dim(0);
    const int flat_dim = input.dim(1) * input.dim(2) * input.dim(3);

    Tensor output({n, flat_dim});
    output.data = input.data;
    return output;
}

// ============================================================================
// TODO 1: Element-wise ReLU
// ============================================================================
// Math: out[i] = max(0.0f, input[i]) for every element i in 0 .. input.numel()-1.
// C++ tip: Notice `0.0f` (float literal) instead of `0.0` (double literal),
//          because `std::max` requires both arguments to have the exact same type!
//          `Tensor output(input.shape);` allocates a zero-filled tensor of the
//          same shape, and `input.data` is a flat `std::vector<float>`.
Tensor relu_cpu(const Tensor& input) {
    Tensor output(input.shape);

    // TODO 1: Loop over i = 0 .. input.numel() - 1 and write output.data[i].
    (void)input;  // Remove once `input` is used

    return output;
}

// ============================================================================
// TODO 2: Row-wise ArgMax
// ============================================================================
// Input:  logits with shape (N, NumClasses)
// Output: std::vector<int> of length N, where preds[n] = argmax_c logits(n, c)
// C++ tip: For each sample n in 0 .. N-1:
//            float best_val = logits(n, 0);
//            int best_cls = 0;
//          Then loop c = 1 .. num_classes - 1; if (logits(n, c) > best_val), update both.
std::vector<int> argmax_cpu(const Tensor& logits) {
    if (logits.ndim() != 2 || logits.dim(1) <= 0) {
        throw std::invalid_argument("argmax_cpu expects a non-empty 2D (N, NumClasses) tensor");
    }
    const int n_batch = logits.dim(0);
    const int num_classes = logits.dim(1);
    std::vector<int> preds(static_cast<size_t>(n_batch), 0);

    // TODO 2: Compute argmax for each row n in 0 .. n_batch - 1.
    (void)num_classes;  // Remove once `num_classes` is used

    return preds;
}

// ============================================================================
// TODO 3: Fully Connected / Linear Layer
// ============================================================================
// Input:  input  (N, In)
//         weight (Out, In)  <-- PyTorch stores Linear weights transposed as (Out, In)!
//         bias   (Out)
// Output: output (N, Out)
//
// Math: For each batch item n in 0..N-1 and output neuron o in 0..Out-1:
//         sum = bias(o) + sum_{i=0..In-1} input(n, i) * weight(o, i)
//         output(n, o) = sum
// Notice how clean `input(n, i)` and `weight(o, i)` are via Tensor::operator()!
Tensor linear_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias) {
    if (input.ndim() != 2 || weight.ndim() != 2 || bias.ndim() != 1) {
        throw std::invalid_argument("linear_cpu expects input(N,In), weight(Out,In), bias(Out)");
    }
    const int n_batch = input.dim(0);
    const int in_features = input.dim(1);
    const int out_features = weight.dim(0);
    if (weight.dim(1) != in_features || bias.dim(0) != out_features) {
        throw std::invalid_argument("linear_cpu dimension mismatch");
    }

    Tensor output({n_batch, out_features});

    // TODO 3: Implement the matrix-matrix multiply + bias addition.
    (void)in_features;  // Remove once used

    return output;
}

// ============================================================================
// TODO 4: 2D Max Pooling
// ============================================================================
// Input:  (N, C, H_in, W_in)
// Output: (N, C, H_out, W_out) where H_out = (H_in - kernel_size) / stride + 1
//
// Math: For each (n, c, oh, ow):
//         float max_val = -std::numeric_limits<float>::infinity();
//         For kh in 0..kernel_size-1 and kw in 0..kernel_size-1:
//           int ih = oh * stride + kh;
//           int iw = ow * stride + kw;
//           max_val = std::max(max_val, input(n, c, ih, iw));
//         output(n, c, oh, ow) = max_val;
// Pitfall: Never initialize `max_val = 0.0f` — if a window has negative values,
//          0.0f would be wrong! Always start at -infinity.
Tensor maxpool2d_cpu(const Tensor& input, int kernel_size, int stride) {
    if (input.ndim() != 4) {
        throw std::invalid_argument("maxpool2d_cpu expects a 4D (N, C, H, W) tensor");
    }
    const int n_batch = input.dim(0);
    const int channels = input.dim(1);
    const int h_in = input.dim(2);
    const int w_in = input.dim(3);
    const int h_out = (h_in - kernel_size) / stride + 1;
    const int w_out = (w_in - kernel_size) / stride + 1;

    Tensor output({n_batch, channels, h_out, w_out});

    // TODO 4: Implement 2D max pooling over (n, c, oh, ow) and (kh, kw).
    (void)std::numeric_limits<float>::infinity();  // Remove once used

    return output;
}

// ============================================================================
// TODO 5: 2D Multi-Channel Convolution (Cross-Correlation, matching PyTorch)
// ============================================================================
// Input:  input  (N, C_in, H_in, W_in)
//         weight (C_out, C_in, K_h, K_w)
//         bias   (C_out)
// Output: output (N, C_out, H_out, W_out)
//         where H_out = (H_in + 2 * padding - K_h) / stride + 1
//
// Math: For each (n, oc, oh, ow):
//         float sum = bias(oc);
//         For ic in 0..C_in-1:
//           For kh in 0..K_h-1:
//             For kw in 0..K_w-1:
//               int ih = oh * stride - padding + kh;
//               int iw = ow * stride - padding + kw;
//               if (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in) {
//                   sum += input(n, ic, ih, iw) * weight(oc, ic, kh, kw);
//               }
//         output(n, oc, oh, ow) = sum;
// Note: Zero-padding doesn't need an extra padded buffer! Skipping out-of-bounds
//       (ih, iw) coordinates is identical to multiplying by 0.0f.
Tensor conv2d_cpu(const Tensor& input,
                  const Tensor& weight,
                  const Tensor& bias,
                  int stride,
                  int padding) {
    if (input.ndim() != 4 || weight.ndim() != 4 || bias.ndim() != 1) {
        throw std::invalid_argument("conv2d_cpu expects 4D input/weight and 1D bias");
    }
    const int n_batch = input.dim(0);
    const int c_in = input.dim(1);
    const int h_in = input.dim(2);
    const int w_in = input.dim(3);

    const int c_out = weight.dim(0);
    const int k_h = weight.dim(2);
    const int k_w = weight.dim(3);
    if (weight.dim(1) != c_in || bias.dim(0) != c_out) {
        throw std::invalid_argument("conv2d_cpu channel dimension mismatch");
    }

    const int h_out = (h_in + 2 * padding - k_h) / stride + 1;
    const int w_out = (w_in + 2 * padding - k_w) / stride + 1;
    Tensor output({n_batch, c_out, h_out, w_out});

    // TODO 5: Implement multi-channel 2D convolution.
    (void)k_h;  // Remove once used
    (void)k_w;  // Remove once used

    return output;
}

}  // namespace cnn
