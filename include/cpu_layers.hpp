#pragma once

#include "tensor.hpp"

#include <vector>

namespace cnn {

// Worked example (already implemented in src/cpu_layers.cpp):
// Reshapes (N, C, H, W) -> (N, C * H * W) without reordering elements.
Tensor flatten_cpu(const Tensor& input);

// TODO 1: Element-wise ReLU: out[i] = max(0.0f, input[i]) for any tensor shape.
Tensor relu_cpu(const Tensor& input);

// TODO 2: Row-wise ArgMax on 2D logits (N, NumClasses) -> predicted class per sample.
std::vector<int> argmax_cpu(const Tensor& logits);

// TODO 3: Fully Connected / Linear layer:
//   input:  (N, In)
//   weight: (Out, In)  <-- PyTorch nn.Linear weight layout!
//   bias:   (Out)
//   output: (N, Out)
Tensor linear_cpu(const Tensor& input, const Tensor& weight, const Tensor& bias);

// TODO 4: 2D Max Pooling on 4D NCHW tensor:
//   input:  (N, C, H_in, W_in)
//   output: (N, C, H_out, W_out)
Tensor maxpool2d_cpu(const Tensor& input, int kernel_size = 2, int stride = 2);

// TODO 5: 2D Multi-Channel Convolution on 4D NCHW tensor:
//   input:  (N, C_in, H_in, W_in)
//   weight: (C_out, C_in, K_h, K_w)
//   bias:   (C_out)
//   output: (N, C_out, H_out, W_out)
Tensor conv2d_cpu(const Tensor& input,
                  const Tensor& weight,
                  const Tensor& bias,
                  int stride = 1,
                  int padding = 0);

}  // namespace cnn
