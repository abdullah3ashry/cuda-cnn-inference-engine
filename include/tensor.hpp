#pragma once

#include <cassert>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cnn {

/**
 * Contiguous NCHW row-major float32 tensor.
 *
 * Bridging from Python/PyTorch:
 *   In PyTorch, a 4D activation tensor x has shape (N, C, H, W) and lives
 *   contiguously in memory with the last dimension (W) varying fastest.
 *   Here we store the exact same flat buffer in `std::vector<float> data`
 *   and map multi-dimensional indices to a 1D offset.
 */
struct Tensor {
    std::vector<int> shape;
    std::vector<float> data;

    Tensor() = default;

    explicit Tensor(std::vector<int> s) : shape(std::move(s)) {
        if (shape.empty()) {
            return;
        }
        size_t total = 1;
        for (int d : shape) {
            if (d < 0) {
                throw std::invalid_argument("Tensor dimension cannot be negative");
            }
            total *= static_cast<size_t>(d);
        }
        data.assign(total, 0.0f);
    }

    int ndim() const { return static_cast<int>(shape.size()); }

    int dim(int axis) const { return shape.at(static_cast<size_t>(axis)); }

    size_t numel() const { return data.size(); }

    // --- 1D indexing (e.g. bias[c]) ---
    float& operator()(int d0) {
        assert(ndim() == 1);
        assert(d0 >= 0 && d0 < shape[0]);
        return data[static_cast<size_t>(d0)];
    }

    float operator()(int d0) const {
        assert(ndim() == 1);
        assert(d0 >= 0 && d0 < shape[0]);
        return data[static_cast<size_t>(d0)];
    }

    // --- 2D indexing (e.g. linear activations(n, i) or weight(out, in)) ---
    float& operator()(int d0, int d1) {
        assert(ndim() == 2);
        assert(d0 >= 0 && d0 < shape[0]);
        assert(d1 >= 0 && d1 < shape[1]);
        const size_t idx =
            static_cast<size_t>(d0) * static_cast<size_t>(shape[1]) +
            static_cast<size_t>(d1);
        return data[idx];
    }

    float operator()(int d0, int d1) const {
        assert(ndim() == 2);
        assert(d0 >= 0 && d0 < shape[0]);
        assert(d1 >= 0 && d1 < shape[1]);
        const size_t idx =
            static_cast<size_t>(d0) * static_cast<size_t>(shape[1]) +
            static_cast<size_t>(d1);
        return data[idx];
    }

    // --- 4D NCHW indexing (e.g. feature_map(n, c, h, w) or weight(cout, cin, kh, kw)) ---
    // Flat offset formula: ((d0 * D1 + d1) * D2 + d2) * D3 + d3
    float& operator()(int d0, int d1, int d2, int d3) {
        assert(ndim() == 4);
        assert(d0 >= 0 && d0 < shape[0]);
        assert(d1 >= 0 && d1 < shape[1]);
        assert(d2 >= 0 && d2 < shape[2]);
        assert(d3 >= 0 && d3 < shape[3]);
        const size_t idx =
            ((static_cast<size_t>(d0) * static_cast<size_t>(shape[1]) +
              static_cast<size_t>(d1)) *
                 static_cast<size_t>(shape[2]) +
             static_cast<size_t>(d2)) *
                static_cast<size_t>(shape[3]) +
            static_cast<size_t>(d3);
        return data[idx];
    }

    float operator()(int d0, int d1, int d2, int d3) const {
        assert(ndim() == 4);
        assert(d0 >= 0 && d0 < shape[0]);
        assert(d1 >= 0 && d1 < shape[1]);
        assert(d2 >= 0 && d2 < shape[2]);
        assert(d3 >= 0 && d3 < shape[3]);
        const size_t idx =
            ((static_cast<size_t>(d0) * static_cast<size_t>(shape[1]) +
              static_cast<size_t>(d1)) *
                 static_cast<size_t>(shape[2]) +
             static_cast<size_t>(d2)) *
                static_cast<size_t>(shape[3]) +
            static_cast<size_t>(d3);
        return data[idx];
    }

    std::string shape_str() const {
        std::ostringstream oss;
        oss << "(";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) {
                oss << ", ";
            }
            oss << shape[i];
        }
        oss << ")";
        return oss.str();
    }
};

}  // namespace cnn
