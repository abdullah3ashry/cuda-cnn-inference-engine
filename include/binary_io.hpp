#pragma once

#include "tensor.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cnn {

constexpr uint32_t MAGIC_CNNW = 0x434E4E57U;  // "CNNW"
constexpr uint32_t MAGIC_MNST = 0x4D4E5354U;  // "MNST"
constexpr uint32_t MAGIC_CF10 = 0x43463130U;  // "CF10"

/**
 * Loads a CNNW binary file written by scripts/train_lenet5.py
 * (used for both model weights and golden intermediate activations).
 */
inline std::vector<Tensor> load_tensor_list(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open CNNW file: " + path);
    }

    uint32_t magic = 0;
    uint32_t num_tensors = 0;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    f.read(reinterpret_cast<char*>(&num_tensors), sizeof(num_tensors));
    if (!f || magic != MAGIC_CNNW) {
        throw std::runtime_error("Invalid CNNW header in file: " + path);
    }

    std::vector<Tensor> tensors;
    tensors.reserve(num_tensors);

    for (uint32_t t_idx = 0; t_idx < num_tensors; ++t_idx) {
        uint32_t ndim = 0;
        f.read(reinterpret_cast<char*>(&ndim), sizeof(ndim));
        if (!f || ndim == 0 || ndim > 8) {
            throw std::runtime_error("Invalid tensor ndim in file: " + path);
        }

        std::vector<uint32_t> raw_shape(ndim);
        f.read(reinterpret_cast<char*>(raw_shape.data()),
               static_cast<std::streamsize>(ndim * sizeof(uint32_t)));
        if (!f) {
            throw std::runtime_error("Failed to read tensor shape in file: " + path);
        }

        std::vector<int> shape(ndim);
        for (uint32_t i = 0; i < ndim; ++i) {
            shape[i] = static_cast<int>(raw_shape[i]);
        }

        Tensor tensor(shape);
        const std::streamsize byte_count =
            static_cast<std::streamsize>(tensor.numel() * sizeof(float));
        if (byte_count > 0) {
            f.read(reinterpret_cast<char*>(tensor.data.data()), byte_count);
            if (!f) {
                throw std::runtime_error("Unexpected EOF reading tensor data in: " + path);
            }
        }
        tensors.push_back(std::move(tensor));
    }

    return tensors;
}

struct Dataset {
    Tensor images;               // (num_images, channels, height, width)
    std::vector<int32_t> labels; // length: num_images
    int num_images = 0;
    int channels = 0;
    int height = 0;
    int width = 0;
};

/**
 * Loads an image dataset binary (e.g., data/mnist_test.bin with magic MNST).
 */
inline Dataset load_dataset(const std::string& path, uint32_t expected_magic = MAGIC_MNST) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("Failed to open dataset file: " + path);
    }

    uint32_t magic = 0;
    uint32_t n = 0;
    uint32_t c = 0;
    uint32_t h = 0;
    uint32_t w = 0;
    f.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    f.read(reinterpret_cast<char*>(&n), sizeof(n));
    f.read(reinterpret_cast<char*>(&c), sizeof(c));
    f.read(reinterpret_cast<char*>(&h), sizeof(h));
    f.read(reinterpret_cast<char*>(&w), sizeof(w));
    if (!f || magic != expected_magic) {
        throw std::runtime_error("Invalid dataset header in file: " + path);
    }

    Dataset ds;
    ds.num_images = static_cast<int>(n);
    ds.channels = static_cast<int>(c);
    ds.height = static_cast<int>(h);
    ds.width = static_cast<int>(w);
    ds.images = Tensor({ds.num_images, ds.channels, ds.height, ds.width});
    ds.labels.resize(static_cast<size_t>(ds.num_images));

    const std::streamsize img_bytes =
        static_cast<std::streamsize>(ds.images.numel() * sizeof(float));
    f.read(reinterpret_cast<char*>(ds.images.data.data()), img_bytes);

    const std::streamsize lbl_bytes =
        static_cast<std::streamsize>(ds.labels.size() * sizeof(int32_t));
    f.read(reinterpret_cast<char*>(ds.labels.data()), lbl_bytes);

    if (!f) {
        throw std::runtime_error("Unexpected EOF reading dataset file: " + path);
    }
    return ds;
}

/**
 * Extracts a contiguous batch [start_idx, start_idx + batch_size) from Dataset.
 */
inline Tensor slice_batch(const Dataset& ds, int start_idx, int batch_size) {
    if (start_idx < 0 || batch_size <= 0 || start_idx + batch_size > ds.num_images) {
        throw std::out_of_range("slice_batch indices out of dataset range");
    }

    Tensor batch({batch_size, ds.channels, ds.height, ds.width});
    const size_t floats_per_image = static_cast<size_t>(ds.channels) *
                                    static_cast<size_t>(ds.height) *
                                    static_cast<size_t>(ds.width);
    const size_t src_offset = static_cast<size_t>(start_idx) * floats_per_image;
    const size_t copy_count = static_cast<size_t>(batch_size) * floats_per_image;

    std::copy_n(ds.images.data.begin() + static_cast<std::ptrdiff_t>(src_offset),
                copy_count,
                batch.data.begin());
    return batch;
}

}  // namespace cnn
