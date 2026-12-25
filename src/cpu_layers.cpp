#include "cpu_layers.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace cnn {

// ============================================================================
// Flatten (N, C, H, W) -> (N, C * H * W)
// ============================================================================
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
// Element-wise ReLU: out[i] = max(0.0f, in[i])
// ============================================================================
Tensor relu_cpu(const Tensor& input) {
    Tensor output(input.shape);
    const size_t total = input.numel();
    const float* in_ptr = input.data.data();
    float* out_ptr = output.data.data();

    for (size_t i = 0; i < total; ++i) {
        out_ptr[i] = std::max(0.0f, in_ptr[i]);
    }
    return output;
}

// ============================================================================
// Row-wise ArgMax: (N, NumClasses) -> std::vector<int> of length N
// ============================================================================
std::vector<int> argmax_cpu(const Tensor& logits) {
    if (logits.ndim() != 2 || logits.dim(1) <= 0) {
        throw std::invalid_argument("argmax_cpu expects a non-empty 2D (N, NumClasses) tensor");
    }
    const int n_batch = logits.dim(0);
    const int num_classes = logits.dim(1);
    std::vector<int> preds(static_cast<size_t>(n_batch), 0);

    for (int n = 0; n < n_batch; ++n) {
        float best_val = logits(n, 0);
        int best_cls = 0;
        for (int c = 1; c < num_classes; ++c) {
            const float val = logits(n, c);
            if (val > best_val) {
                best_val = val;
                best_cls = c;
            }
        }
        preds[static_cast<size_t>(n)] = best_cls;
    }
    return preds;
}

// ============================================================================
// Fully Connected / Linear Layer: output(n, o) = bias(o) + dot(in[n], w[o])
// ============================================================================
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
    const float* in_base = input.data.data();
    const float* w_base = weight.data.data();
    const float* b_ptr = bias.data.data();
    float* out_base = output.data.data();

    for (int n = 0; n < n_batch; ++n) {
        const float* in_row = in_base + static_cast<size_t>(n) * static_cast<size_t>(in_features);
        float* out_row = out_base + static_cast<size_t>(n) * static_cast<size_t>(out_features);
        for (int o = 0; o < out_features; ++o) {
            const float* w_row = w_base + static_cast<size_t>(o) * static_cast<size_t>(in_features);
            float sum = b_ptr[o];
            for (int i = 0; i < in_features; ++i) {
                sum += in_row[i] * w_row[i];
            }
            out_row[o] = sum;
        }
    }
    return output;
}

// ============================================================================
// 2D Max Pooling over NCHW tensor
// ============================================================================
Tensor maxpool2d_cpu(const Tensor& input, int kernel_size, int stride) {
    if (input.ndim() != 4) {
        throw std::invalid_argument("maxpool2d_cpu expects a 4D (N, C, H, W) tensor");
    }
    if (kernel_size <= 0 || stride <= 0) {
        throw std::invalid_argument("maxpool2d_cpu expects positive kernel_size and stride");
    }
    const int n_batch = input.dim(0);
    const int channels = input.dim(1);
    const int h_in = input.dim(2);
    const int w_in = input.dim(3);
    const int h_out = (h_in - kernel_size) / stride + 1;
    const int w_out = (w_in - kernel_size) / stride + 1;
    if (h_out <= 0 || w_out <= 0) {
        throw std::invalid_argument("maxpool2d_cpu output spatial dimensions must be positive");
    }

    Tensor output({n_batch, channels, h_out, w_out});
    const float* in_base = input.data.data();
    float* out_base = output.data.data();
    const size_t in_plane = static_cast<size_t>(h_in) * static_cast<size_t>(w_in);
    const size_t out_plane = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);

    for (int n = 0; n < n_batch; ++n) {
        for (int c = 0; c < channels; ++c) {
            const size_t nc_idx =
                static_cast<size_t>(n) * static_cast<size_t>(channels) + static_cast<size_t>(c);
            const float* in_c = in_base + nc_idx * in_plane;
            float* out_c = out_base + nc_idx * out_plane;

            for (int oh = 0; oh < h_out; ++oh) {
                const int ih_start = oh * stride;
                for (int ow = 0; ow < w_out; ++ow) {
                    const int iw_start = ow * stride;
                    float max_val = -std::numeric_limits<float>::infinity();
                    for (int kh = 0; kh < kernel_size; ++kh) {
                        const float* in_row =
                            in_c + static_cast<size_t>(ih_start + kh) * static_cast<size_t>(w_in);
                        for (int kw = 0; kw < kernel_size; ++kw) {
                            max_val = std::max(max_val, in_row[iw_start + kw]);
                        }
                    }
                    out_c[static_cast<size_t>(oh) * static_cast<size_t>(w_out) +
                          static_cast<size_t>(ow)] = max_val;
                }
            }
        }
    }
    return output;
}

// ============================================================================
// 2D Multi-Channel Convolution (Cross-Correlation matching PyTorch nn.Conv2d)
// ============================================================================
Tensor conv2d_cpu(const Tensor& input,
                  const Tensor& weight,
                  const Tensor& bias,
                  int stride,
                  int padding) {
    if (input.ndim() != 4 || weight.ndim() != 4 || bias.ndim() != 1) {
        throw std::invalid_argument("conv2d_cpu expects 4D input/weight and 1D bias");
    }
    if (stride <= 0 || padding < 0) {
        throw std::invalid_argument("conv2d_cpu expects positive stride and non-negative padding");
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
    if (h_out <= 0 || w_out <= 0) {
        throw std::invalid_argument("conv2d_cpu output spatial dimensions must be positive");
    }

    Tensor output({n_batch, c_out, h_out, w_out});
    const float* in_base = input.data.data();
    const float* w_base = weight.data.data();
    const float* b_ptr = bias.data.data();
    float* out_base = output.data.data();

    const size_t in_plane = static_cast<size_t>(h_in) * static_cast<size_t>(w_in);
    const size_t out_plane = static_cast<size_t>(h_out) * static_cast<size_t>(w_out);
    const size_t k_plane = static_cast<size_t>(k_h) * static_cast<size_t>(k_w);

    for (int n = 0; n < n_batch; ++n) {
        const float* in_n =
            in_base + static_cast<size_t>(n) * static_cast<size_t>(c_in) * in_plane;
        float* out_n =
            out_base + static_cast<size_t>(n) * static_cast<size_t>(c_out) * out_plane;

        for (int oc = 0; oc < c_out; ++oc) {
            const float bias_val = b_ptr[oc];
            const float* w_oc =
                w_base + static_cast<size_t>(oc) * static_cast<size_t>(c_in) * k_plane;
            float* out_oc = out_n + static_cast<size_t>(oc) * out_plane;

            for (int oh = 0; oh < h_out; ++oh) {
                const int ih_origin = oh * stride - padding;
                const int kh_min = std::max(0, -ih_origin);
                const int kh_max = std::min(k_h, h_in - ih_origin);

                for (int ow = 0; ow < w_out; ++ow) {
                    const int iw_origin = ow * stride - padding;
                    const int kw_min = std::max(0, -iw_origin);
                    const int kw_max = std::min(k_w, w_in - iw_origin);

                    float sum = bias_val;
                    for (int ic = 0; ic < c_in; ++ic) {
                        const float* in_ic = in_n + static_cast<size_t>(ic) * in_plane;
                        const float* w_ic = w_oc + static_cast<size_t>(ic) * k_plane;

                        for (int kh = kh_min; kh < kh_max; ++kh) {
                            const float* in_row =
                                in_ic + static_cast<size_t>(ih_origin + kh) * static_cast<size_t>(w_in);
                            const float* w_row =
                                w_ic + static_cast<size_t>(kh) * static_cast<size_t>(k_w);
                            for (int kw = kw_min; kw < kw_max; ++kw) {
                                sum += in_row[iw_origin + kw] * w_row[kw];
                            }
                        }
                    }
                    out_oc[static_cast<size_t>(oh) * static_cast<size_t>(w_out) +
                           static_cast<size_t>(ow)] = sum;
                }
            }
        }
    }
    return output;
}

}  // namespace cnn
