#pragma once

#include "cpu_layers.hpp"
#include "tensor.hpp"

#include <stdexcept>
#include <vector>

namespace cnn {

/**
 * LeNet-5 CPU forward pass.
 * Expected weights vector (10 tensors):
 *   0: conv1.weight (6,1,5,5),  1: conv1.bias (6)
 *   2: conv2.weight (16,6,5,5), 3: conv2.bias (16)
 *   4: fc1.weight (120,400),    5: fc1.bias (120)
 *   6: fc2.weight (84,120),     7: fc2.bias (84)
 *   8: fc3.weight (10,84),      9: fc3.bias (10)
 */
inline Tensor lenet5_forward_cpu(const Tensor& input, const std::vector<Tensor>& w) {
    if (w.size() != 10) {
        throw std::invalid_argument("lenet5_forward_cpu expects 10 weight tensors");
    }
    Tensor x = conv2d_cpu(input, w[0], w[1], /*stride=*/1, /*padding=*/2);
    x = relu_cpu(x);
    x = maxpool2d_cpu(x, /*kernel_size=*/2, /*stride=*/2);

    x = conv2d_cpu(x, w[2], w[3], /*stride=*/1, /*padding=*/0);
    x = relu_cpu(x);
    x = maxpool2d_cpu(x, /*kernel_size=*/2, /*stride=*/2);

    x = flatten_cpu(x);
    x = relu_cpu(linear_cpu(x, w[4], w[5]));
    x = relu_cpu(linear_cpu(x, w[6], w[7]));
    x = linear_cpu(x, w[8], w[9]);
    return x;
}

/**
 * Simplified VGG-11 CPU forward pass (CIFAR-10, 3x32x32).
 * Expected weights vector (22 tensors: 8 fused Conv3x3(pad=1) + 3 Linear):
 *   Stage 1 (32x32): conv1 (3->16)   -> ReLU
 *   Stage 2 (32->16): conv2 (16->32) -> ReLU -> MaxPool(2)
 *   Stage 3 (16->8):  conv3 (32->64) -> ReLU -> conv4 (64->64)   -> ReLU -> MaxPool(2)
 *   Stage 4 (8->4):   conv5 (64->128)-> ReLU -> conv6 (128->128) -> ReLU -> MaxPool(2)
 *   Stage 5 (4->2):   conv7 (128->128)->ReLU -> conv8 (128->128) -> ReLU -> MaxPool(2)
 *   Classifier:       flatten(512) -> fc1(512->256)+ReLU -> fc2(256->128)+ReLU -> fc3(128->10)
 */
inline Tensor vgg11_forward_cpu(const Tensor& input, const std::vector<Tensor>& w) {
    if (w.size() != 22) {
        throw std::invalid_argument("vgg11_forward_cpu expects 22 weight tensors");
    }
    // Stage 1
    Tensor x = relu_cpu(conv2d_cpu(input, w[0], w[1], 1, 1));
    // Stage 2
    x = relu_cpu(conv2d_cpu(x, w[2], w[3], 1, 1));
    x = maxpool2d_cpu(x, 2, 2);
    // Stage 3
    x = relu_cpu(conv2d_cpu(x, w[4], w[5], 1, 1));
    x = relu_cpu(conv2d_cpu(x, w[6], w[7], 1, 1));
    x = maxpool2d_cpu(x, 2, 2);
    // Stage 4
    x = relu_cpu(conv2d_cpu(x, w[8], w[9], 1, 1));
    x = relu_cpu(conv2d_cpu(x, w[10], w[11], 1, 1));
    x = maxpool2d_cpu(x, 2, 2);
    // Stage 5
    x = relu_cpu(conv2d_cpu(x, w[12], w[13], 1, 1));
    x = relu_cpu(conv2d_cpu(x, w[14], w[15], 1, 1));
    x = maxpool2d_cpu(x, 2, 2);

    x = flatten_cpu(x);
    x = relu_cpu(linear_cpu(x, w[16], w[17]));
    x = relu_cpu(linear_cpu(x, w[18], w[19]));
    x = linear_cpu(x, w[20], w[21]);
    return x;
}

}  // namespace cnn
