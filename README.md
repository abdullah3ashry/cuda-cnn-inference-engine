# cuda-cnn-inference-engine

> **From-Scratch CNN Inference Engine in C++ & CUDA with Nsight Profiling**

An end-to-end convolutional neural network (CNN) inference engine built from scratch in Modern C++ and CUDA C++ without high-level C++ deep learning frameworks. The project progresses step by step from PyTorch weight training/export to a CPU reference implementation, baseline CUDA kernels, shared-memory & transfer-optimized CUDA kernels, and hardware bottleneck profiling with **NVIDIA Nsight Compute** and **NVIDIA Nsight Systems** on an NVIDIA GeForce RTX 5050 (`sm_120`).

---

## Architectures

1. **LeNet-5 (MNIST — `1x28x28`, 61,706 parameters)**
   - `Conv2d(1 -> 6, 5x5, pad=2)` + `ReLU` + `MaxPool2d(2x2)`
   - `Conv2d(6 -> 16, 5x5, pad=0)` + `ReLU` + `MaxPool2d(2x2)`
   - `Linear(400 -> 120)` + `ReLU` -> `Linear(120 -> 84)` + `ReLU` -> `Linear(84 -> 10)`
2. **Simplified VGG-11 (CIFAR-10 — `3x32x32`)**
   - Uniform `3x3` convolutions (`padding=1`) + `ReLU` + `2x2` MaxPool stages + classifier head (designed to cleanly reuse `Conv2D`, `ReLU`, `MaxPool2D`, and `Linear` layers and maximize shared-memory tiling impact).

---

## Project Roadmap

- [x] **Phase 1:** Repository setup, PyTorch LeNet-5 training, and binary tensor/dataset export
- [ ] **Phase 2:** Modern C++ CPU reference implementation & layer-by-layer golden verification
- [ ] **Phase 3:** Baseline CUDA C++ kernels for LeNet-5 & CPU/GPU numerical validation
- [ ] **Phase 4:** Second CNN architecture (Simplified VGG-11 on CIFAR-10) + parameter/FLOPs analysis
- [ ] **Phase 5:** CUDA optimizations (shared-memory tiling, block/grid tuning, reduced/overlapped transfers)
- [ ] **Phase 6:** Nsight Compute / Nsight Systems profiling, benchmark charts, and technical report

---

## Binary Tensor Format Specification

To bridge Python training and C++/CUDA inference with zero external parsing libraries, tensors are stored in simple little-endian binary files containing contiguous `NCHW` `float32` buffers:

### 1. Weight & Golden Files (`CNNW`)
Used by `weights/lenet5.bin` and `data/lenet5_golden.bin`:
- **File header (8 bytes):**
  - `uint32 magic` = `0x434E4E57` (`"CNNW"` in big-endian ASCII, stored little-endian)
  - `uint32 num_tensors`
- **Repeated `num_tensors` times:**
  - `uint32 ndim`
  - `uint32 shape[ndim]`
  - `float32 data[product(shape)]` (contiguous row-major / `NCHW`)

### 2. MNIST Test Dataset File (`MNST`)
Used by `data/mnist_test.bin`:
- **File header (20 bytes):**
  - `uint32 magic` = `0x4D4E5354` (`"MNST"`)
  - `uint32 num_images` (`10000`)
  - `uint32 channels` (`1`)
  - `uint32 height` (`28`)
  - `uint32 width` (`28`)
- **Payload:**
  - `float32 images[num_images * channels * height * width]` (pixel values in `[0.0, 1.0]`)
  - `int32 labels[num_images]`

---

## Phase 1 Quickstart: Dataset & Weight Preparation

Create a Python 3.12 virtual environment, install dependencies, and train + export LeNet-5:

```powershell
& "C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r scripts\requirements.txt
.\.venv\Scripts\python.exe scripts\train_lenet5.py
```

This generates:
- `weights/lenet5.bin` — 10 parameter tensors (61,706 floats total)
- `data/mnist_test.bin` — 10,000 MNIST test images (`[0.0, 1.0]`) and labels
- `data/lenet5_golden.bin` — 10 intermediate layer outputs for test image `#0` to verify every C++ and CUDA layer individually
