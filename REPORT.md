# Technical Report — From-Scratch CNN Inference Engine in C++ & CUDA with Nsight Profiling

**Course:** CIE 452: Advanced Computer Architecture (Fall 2026) — Assignment 1: *CNN Acceleration on NVIDIA GPUs*  
**Target GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (`sm_120`, Blackwell)  
**Repository:** https://github.com/abdullah3ashry/cuda-cnn-inference-engine

---

## 1. System & Hardware Architecture

### 1.1 Hardware & Software Environment

| Component | Specification / Version |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5050 Laptop GPU (8,151 MiB VRAM, WDDM Driver `610.74`) |
| **Compute Capability** | `12.0` (`sm_120`, NVIDIA Blackwell) |
| **Streaming Multiprocessors (SMs)** | `20` SMs (`1,536` max threads/SM = `48` warps/SM, `24` max blocks/SM) |
| **On-Chip SM Resources** | `65,536` 32-bit registers/SM, `102,400` B (`100 KiB`) shared memory/SM (`49,152` B max static/block) |
| **Cache & Memory Bus** | `32 MiB` L2 cache, `128`-bit memory bus |
| **Host CPU** | 16 logical threads (Windows 11 / MSVC `cl.exe` 19.51 `/O2 /std:c++17`) |
| **CUDA Compiler** | `nvcc` 13.4 (`V13.4.92`), `-O3 -std=c++17 -arch=sm_120 -lineinfo` |
| **Profilers** | NVIDIA Nsight Systems `2026.3.2` (`nsys.exe`), Nsight Compute `2026.3.1` (`ncu`) |
| **Training Framework (Offline Only)** | PyTorch `2.16.0` (Python `3.12.10` in `.venv`) |

### 1.2 Zero-Dependency Binary Interchange (`CNNW`, `MNST`, `CF10`)

To keep the C++ and CUDA inference engines free of external deep-learning frameworks or serialization libraries, PyTorch exports contiguous little-endian `NCHW` `float32` tensors:
1. **Model Weights & Golden Activations (`CNNW`, magic `0x434E4E57`):** `[uint32 magic, uint32 num_tensors]` followed per tensor by `[uint32 ndim, uint32 shape[ndim], float32 data[numel]]`.
2. **Test Datasets (`MNST` `0x4D4E5354`, `CF10` `0x43463130`):** `[uint32 magic, uint32 N, uint32 C, uint32 H, uint32 W]` followed by `float32 images[N*C*H*W]` in `[0.0, 1.0]` and `int32 labels[N]`.

---

## 2. CNN Architectures & Computational Workload (Tasks 1 & 2)

### 2.1 Architecture 1 — LeNet-5 (MNIST `1x28x28`)

| Layer | Type | Input Shape | Output Shape | Parameters | MACs | FLOPs (2x MACs) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `conv1` | `Conv2d(1->6, 5x5, s=1, p=2)` + `ReLU` | `(1, 1, 28, 28)` | `(1, 6, 28, 28)` | `156` | `117,600` | `235,200` |
| `pool1` | `MaxPool2d(2x2, s=2)` | `(1, 6, 28, 28)` | `(1, 6, 14, 14)` | `0` | — | — |
| `conv2` | `Conv2d(6->16, 5x5, s=1, p=0)` + `ReLU` | `(1, 6, 14, 14)` | `(1, 16, 10, 10)` | `2,416` | `240,000` | `480,000` |
| `pool2` | `MaxPool2d(2x2, s=2)` | `(1, 16, 10, 10)` | `(1, 16, 5, 5)` | `0` | — | — |
| `fc1` | `Linear(400->120)` + `ReLU` | `(1, 400)` | `(1, 120)` | `48,120` | `48,000` | `96,000` |
| `fc2` | `Linear(120->84)` + `ReLU` | `(1, 120)` | `(1, 84)` | `10,164` | `10,080` | `20,160` |
| `fc3` | `Linear(84->10)` | `(1, 84)` | `(1, 10)` | `850` | `840` | `1,680` |
| **Total** | **5 Weight Layers** | `1x28x28` | `10` classes | **61,706** | **416,520** | **833,040 (`0.83 MFLOPs`)** |

### 2.2 Architecture 2 — Simplified VGG-11 (CIFAR-10 `3x32x32`)

To evaluate GPU acceleration on a genuinely compute- and memory-hierarchy-intensive workload, we implemented a **Simplified VGG-11** for CIFAR-10 (`3x32x32`) in [scripts/train_vgg11_cifar10.py](scripts/train_vgg11_cifar10.py).

| Layer | Type | Input Shape | Output Shape | Fused Params | MACs | FLOPs (2x MACs) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| `conv1` | `Conv2d(3->16, 3x3, s=1, p=1)` + `ReLU` | `(1, 3, 32, 32)` | `(1, 16, 32, 32)` | `448` | `442,368` | `884,736` |
| `conv2` | `Conv2d(16->32, 3x3, s=1, p=1)` + `ReLU` | `(1, 16, 32, 32)` | `(1, 32, 32, 32)` | `4,640` | `4,718,592` | `9,437,184` |
| `pool2` | `MaxPool2d(2x2, s=2)` | `(1, 32, 32, 32)` | `(1, 32, 16, 16)` | `0` | — | — |
| `conv3` | `Conv2d(32->64, 3x3, s=1, p=1)` + `ReLU` | `(1, 32, 16, 16)` | `(1, 64, 16, 16)` | `18,496` | `4,718,592` | `9,437,184` |
| `conv4` | `Conv2d(64->64, 3x3, s=1, p=1)` + `ReLU` | `(1, 64, 16, 16)` | `(1, 64, 16, 16)` | `36,928` | `9,437,184` | `18,874,368` |
| `pool3` | `MaxPool2d(2x2, s=2)` | `(1, 64, 16, 16)` | `(1, 64, 8, 8)` | `0` | — | — |
| `conv5` | `Conv2d(64->128, 3x3, s=1, p=1)` + `ReLU` | `(1, 64, 8, 8)` | `(1, 128, 8, 8)` | `73,856` | `4,718,592` | `9,437,184` |
| `conv6` | `Conv2d(128->128, 3x3, s=1, p=1)` + `ReLU` | `(1, 128, 8, 8)` | `(1, 128, 8, 8)` | `147,584` | `9,437,184` | `18,874,368` |
| `pool4` | `MaxPool2d(2x2, s=2)` | `(1, 128, 8, 8)` | `(1, 128, 4, 4)` | `0` | — | — |
| `conv7` | `Conv2d(128->128, 3x3, s=1, p=1)` + `ReLU` | `(1, 128, 4, 4)` | `(1, 128, 4, 4)` | `147,584` | `2,359,296` | `4,718,592` |
| `conv8` | `Conv2d(128->128, 3x3, s=1, p=1)` + `ReLU` | `(1, 128, 4, 4)` | `(1, 128, 4, 4)` | `147,584` | `2,359,296` | `4,718,592` |
| `pool5` | `MaxPool2d(2x2, s=2)` | `(1, 128, 4, 4)` | `(1, 128, 2, 2)` | `0` | — | — |
| `fc1` | `Linear(512->256)` + `ReLU` | `(1, 512)` | `(1, 256)` | `131,328` | `131,072` | `262,144` |
| `fc2` | `Linear(256->128)` + `ReLU` | `(1, 256)` | `(1, 128)` | `32,896` | `32,768` | `65,536` |
| `fc3` | `Linear(128->10)` | `(1, 128)` | `(1, 10)` | `1,290` | `1,280` | `2,560` |
| **Total** | **11 Weight Layers (8 Conv + 3 FC)** | `3x32x32` | `10` classes | **742,634** | **38,356,224** | **76,712,448 (`76.71 MFLOPs`)** |

**Relative Complexity vs. LeNet-5:** Simplified VGG-11 has **12.04x** more parameters (`742,634` vs `61,706`) and **92.09x** more multiply-accumulate operations (`38.36M` vs `0.417M` MACs per image).

#### Documented Simplifications vs. Canonical ImageNet VGG-11 (`224x224`, 132.9M params)
1. **Quarter Channel Scaling (`[16, 32, 64, 128, 128]` vs `[64, 128, 256, 512, 512]`):** Preserves the exact 5-stage VGG-11 depth (8 `3x3` convolutions + 3 FC layers) while avoiding over-parameterization on `32x32` inputs.
2. **Omitted Pool After Stage 1:** Keeps `32x32` resolution across `conv1` and `conv2`, then applies four `2x2` `MaxPool` stages (`32 -> 16 -> 8 -> 4 -> 2`) so spatial features do not collapse prematurely before Stage 5.
3. **Compact Classifier Head (`512 -> 256 -> 128 -> 10` vs `25088 -> 4096 -> 4096 -> 1000`):** Matches `128 * 2 * 2 = 512` flattened features and 10 CIFAR-10 classes without Dropout at inference.
4. **Analytical Conv+BatchNorm Fusion:** `BatchNorm2d` is used during 8-epoch `AdamW + OneCycleLR` training (`86.50%` test accuracy), then folded analytically into each `Conv2d` before binary export via `fuse_conv_bn_eval`:
   $$W_{\text{fused}}[oc] = \frac{\gamma_{oc}}{\sqrt{\sigma_{oc}^2 + \epsilon}} W[oc], \qquad b_{\text{fused}}[oc] = \beta_{oc} - \frac{\gamma_{oc}\,\mu_{oc}}{\sqrt{\sigma_{oc}^2 + \epsilon}}$$
   Verified fused-vs-unfused max logit difference across 256 CIFAR-10 test images is **`6.68e-06`**.

---

## 3. Baseline CPU & CUDA Architecture and Correctness (Task 1 & Task 4 Metric 6)

### 3.1 CPU Reference (`src/cpu_layers.cpp`, `include/models_cpu.hpp`)
Every layer uses contiguous `NCHW` row-major buffers (`cnn::Tensor`) with clamped convolution loop bounds (`kh_min..kh_max`, `kw_min..kw_max`) to avoid zero-padding buffer allocation and enable MSVC `/O2` auto-vectorization over inner `kw` and `Linear` dot-product loops.

### 3.2 Baseline CUDA Implementation (`src/gpu_layers.cu` — `baseline`)
All core layers are implemented as custom `__global__` CUDA kernels without cuDNN/cuBLAS:
- `conv2d_baseline_kernel`: `dim3 block(16, 16, 1)`, `grid((W_out+15)/16, (H_out+15)/16, N * C_out)`. One thread per `(n, oc, oh, ow)` reading `input`, `weight`, and `bias` directly from global memory.
- `relu_baseline_kernel`: 1D grid (`256` threads/block), element-wise `fmaxf(0.0f, in[idx])`.
- `maxpool2d_baseline_kernel`: `dim3 block(16, 16, 1)`, `grid((W_out+15)/16, (H_out+15)/16, N * C)`, initializing `max_val = -INFINITY`.
- `linear_baseline_kernel`: `dim3 block(16, 16, 1)`, `grid((Out+15)/16, (N+15)/16)`, one thread per `(n, o)`.
- `argmax_baseline_kernel`: 1D grid (`64` threads/block), one thread per sample reducing `10` logits to `int32` class index.
- **Explicit Memory Lifecycle:** Model weights are allocated (`cudaMalloc`) and uploaded (`cudaMemcpyHostToDevice`) once into `DeviceModelWeights`. Per-batch inputs live in pageable host memory, copied synchronously (`cudaMemcpy`) on the default stream (`0`), executed kernel-by-kernel, and **both** logits (`40 B/img`) and `int32` predictions (`4 B/img`) are copied synchronously back to host (`44 B/img` D2H).

### 3.3 Numerical Correctness & Classification Accuracy

| Model | Mode | PyTorch Image #0 Max Diff | CPU vs GPU Max Logit Diff | CPU vs GPU Mean Diff | Pred Agreement | Test Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **LeNet-5 (MNIST)** | `cpu` (`10k`) | `1.91e-06` | — (reference) | — | `100.00%` | **98.78%** (`9878/10000`) |
| **LeNet-5 (MNIST)** | `baseline` | `1.67e-06` | `5.72e-06` (`10k` imgs) | `5.86e-07` | `100.00%` | **98.78%** (`9878/10000`) |
| **LeNet-5 (MNIST)** | `opt_tiled` | `1.67e-06` | `5.72e-06` (`10k` imgs) | `5.86e-07` | `100.00%` | **98.78%** (`9878/10000`) |
| **LeNet-5 (MNIST)** | `opt_tuned` | `1.91e-06` | `5.72e-06` (`10k` imgs) | `5.86e-07` | `100.00%` | **98.78%** (`9878/10000`) |
| **LeNet-5 (MNIST)** | `opt_full` | `1.91e-06` | `5.72e-06` (`10k` imgs) | `5.86e-07` | `100.00%` | **98.78%** (`9878/10000`) |
| **VGG-11 (CIFAR-10)** | `cpu` (`500` imgs) | `2.38e-06` | — (reference) | — | `100.00%` | `87.00%` (`435/500`) |
| **VGG-11 (CIFAR-10)** | `baseline` | `1.91e-06` | `7.63e-06` (`256` imgs) | `8.30e-07` | `100.00%` | **86.50%** (`8650/10000`) |
| **VGG-11 (CIFAR-10)** | `opt_tiled` | `1.91e-06` | `7.63e-06` (`256` imgs) | `8.30e-07` | `100.00%` | **86.50%** (`8650/10000`) |
| **VGG-11 (CIFAR-10)** | `opt_tuned` | `1.91e-06` | `7.63e-06` (`256` imgs) | `8.30e-07` | `100.00%` | **86.50%** (`8650/10000`) |
| **VGG-11 (CIFAR-10)** | `opt_full` | `1.91e-06` | `7.63e-06` (`256` imgs) | `8.30e-07` | `100.00%` | **86.50%** (`8650/10000`) |

All differences (`<= 7.63e-06`) are pure IEEE-754 FMA/accumulation rounding differences across parallel reduction orders, with **100.00%** argmax prediction agreement and identical full-dataset accuracy.

---

## 4. CUDA Optimization Techniques & Rationale (Task 3)

Keeping `baseline` intact as the correctness/speed reference, we implemented three progressive optimization stages in [src/gpu_layers.cu](src/gpu_layers.cu):

### 4.1 Optimization 1 (`opt_tiled`): Shared-Memory Tiling + Bank-Conflict Padding
- **`conv2d_tiled_16x16_kernel<K_FIXED>`:** A `16x16` thread block tiles `IC_TILE = 8` input channels per barrier into on-chip shared memory: `s_in[8][16+K-1][16+K-1]` (spatial patch + padding halo) and `s_w[8][K*K]`. Compile-time `K_FIXED` (`3` or `5`) and 2D strided loads eliminate runtime integer divisions and allow `#pragma unroll` across `kh, kw`.
  - *Expected benefit:* Reduces global memory reads of `input` by up to `K*K = 9x–25x` (halo sharing across neighboring output pixels) and broadcasts `s_w` across all 256 threads in the block.
  - *Measured limitation uncovered by Nsight:* Because a `16x16x1` block only computes **1 output channel**, `s_in` is never reused across multiple `oc` channels, and on small VGG-11 stages (`8x8` and `4x4`), `75%` to `93.75%` of the 256 threads in each block sit idle! Consequently, `opt_tiled` improves VGG-11 at `B=64` by only `1.02x` (`2745.4 ms` vs `2786.8 ms`) while `linear_tiled_16x16_kernel` speeds up FC layers by **5.04x** (`448.5 us` vs `2,260.8 us` in Nsight Systems) using `+1` column padding (`Bs[16][17]`) to eliminate 32-way shared-memory bank conflicts.

### 4.2 Optimization 2 (`opt_tuned`): Adaptive 3D Block/Grid Tuning, Warp/Register Linear & Fused ReLU
- **Adaptive 3D `(TX, TY, TZ)` Conv2D Blocks (`conv2d_tuned_3d_kernel`):**
  - `H_out, W_out >= 8` (VGG Stages 1–4 `32x32, 16x16, 8x8`; LeNet `conv2`): **`dim3(8, 8, 4)`** (`256` threads = `8x8` spatial x `4` output channels). Achieves **100% spatial thread utilization** on `32x32`, `16x16`, and `8x8`, and reuses every shared-memory `s_in` plane across **4 output channels** simultaneously!
  - `H_out < 8 || W_out < 8` (VGG Stage 5 `4x4`): **`dim3(4, 4, 16)`** (`256` threads = `4x4` spatial x `16` output channels). Eliminates **93.75% thread waste** (`16/256 -> 256/256` active threads) and reuses each `6x6` `s_in` plane across **16 output channels** simultaneously!
  - `5x5` conv when `c_out % 4 != 0` (LeNet `conv1`, `c_out = 6`): **`dim3(16, 8, 2)`** (`256` threads), avoiding idle Z-planes (`6` is divisible by `2`).
- **1D Coalesced MaxPool2D (`maxpool2d_tuned_1d_kernel`):** Flattens `N * C * H_out * W_out` across `256`-thread 1D blocks with specialized `2x2` unrolled loads (`6.0x` faster MaxPool on VGG-11: `333.4 us` vs `1,983.0 us`).
- **Batch-Adaptive Linear Kernels:**
  - `n_batch <= 8` (`linear_warp_vec_kernel`): Assigns `1` full warp (`32` threads, `4` warps/`128`-thread block) per `(n, o)` for coalesced stride-32 reads + `__shfl_down_sync` reduction (`1.42x`–`2.78x` faster at `B=1`!).
  - `n_batch > 8` (`linear_tuned_reg2x2_kernel`): `16x16` threads compute a `32x32` output tile (`2x2` register sub-tile per thread), doubling arithmetic intensity per shared-memory load (`5.75x` faster FC than baseline on VGG-11!).
- **Fused ReLU Epilogue (`constexpr bool FUSE_RELU`):** Folds `fmaxf(0.0f, sum)` directly into Conv2D and Linear register writeback, eliminating all `relu_baseline_kernel` launches and global activation round-trips (`160` launches removed on VGG-11, `160` on LeNet-5).
- *Measured impact:* Drops VGG-11 (`B=64`, `10k` images) from `2,786.8 ms` to **`816.7 ms` (`3.41x` speedup over GPU baseline, `248x` over CPU)**!

### 4.3 Optimization 3 (`opt_full`): Reduced D2H Payload, Pinned Memory & Dual-Stream Async Pipelining
- **11x Smaller D2H Transfer:** Keeps `(B, 10)` float32 logits on GPU during inference and transfers back **only** `int32` class predictions (`4 B/img` instead of `44 B/img`).
- **Page-Locked Host Buffers (`cudaMallocHost`):** Eliminates OS/CUDA driver pageable-to-pinned CPU staging copies.
- **Dual-Stream Ping-Pong (`2` `cudaStreamNonBlocking` streams + disjoint device workspaces):** Dispatches `cudaMemcpyAsync(H2D)` $\rightarrow$ `opt_tuned` kernels $\rightarrow$ `cudaMemcpyAsync(D2H)` on alternating streams `b_idx & 1`.

---

## 5. Nsight Profiling & Benchmarking Analysis (Task 4)

### 5.1 Metric 1 — Kernel Execution Time & Dominant Kernels (Nsight Systems `CUPTI_ACTIVITY_KIND_KERNEL`)

![Nsight Systems Kernel Breakdown](results/plots/fig3_nsight_kernel_breakdown.png)

#### Simplified VGG-11 (`N = 1,024`, `B = 64` $\rightarrow$ `16` batches, from `nsys_kernel_summary.csv`)

| Mode | Conv2D Time (ms / % GPU) | Linear Time (ms / % GPU) | MaxPool2D Time (ms) | ReLU Time (ms) | ArgMax Time (ms) | Total GPU Kernel Time (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | `278.53` (`98.12%`) | `2.26` (`0.80%`) | `1.98` | `1.09` | `0.010` | **`283.88 ms`** |
| `opt_tiled` | `270.03` (`98.72%`) | `0.45` (`0.16%`) | `1.96` | `1.07` | `0.010` | **`273.52 ms`** |
| `opt_tuned` | `77.86` (`99.06%`) | `0.39` (`0.50%`) | `0.33` | `0.00` (fused) | `0.009` | **`78.59 ms` (`3.61x` faster)** |
| `opt_full` | `78.03` (`99.05%`) | `0.41` (`0.52%`) | `0.33` | `0.00` (fused) | `0.009` | **`78.78 ms` (`3.60x` faster)** |

- **Dominant Kernels:** On VGG-11, `Conv2D` overwhelmingly dominates execution (**`98.1%–99.1%`** of total GPU kernel time). Specifically, the `8x8x4` `K=3` kernel accounts for `86.1%` (`67.81 ms` across 96 launches for Stages 1–4) and the `4x4x16` `K=3` kernel accounts for `13.0%` (`10.21 ms` across 32 launches for Stage 5).
- **LeNet-5 (`N = 10,000`, `B = 256` $\rightarrow$ `40` batches):** Total CUPTI kernel time is only **`20.77 ms`** (`baseline`: `68.9%` Conv2D, `20.6%` Linear, `7.0%` MaxPool, `3.3%` ReLU) vs **`20.36 ms`** (`opt_full`: Linear drops `4.2x` from `4.28 ms` to `1.02 ms`, MaxPool drops `4.0x` from `1.45 ms` to `0.36 ms`, ReLU eliminated, while tiny `1->6` `conv1` + `6->16` `conv2` spends `18.95 ms` due to low arithmetic reuse when `C_in=1`).

### 5.2 Metric 2 — End-to-End Inference Time (Setup vs. Kernel-Only vs. Full E2E with Transfers)

![Optimization Progression](results/plots/fig1_optimization_speedup.png)
![Batch Size Scaling](results/plots/fig2_batch_size_scaling.png)

*Scope definition:* **Setup** includes per-run workspace `cudaMalloc`, CUDA events/streams, and `cudaMallocHost` staging (weight upload happens once at model load). **Kernel-Only** sums GPU CUDA-event execution intervals. **End-to-End (E2E)** measures wall-clock time from the first batch H2D transfer through final device/stream synchronization including all H2D and D2H transfers.

| Arch | Mode | Batch `B` | `N` | Setup (ms) | Kernel-Only (ms) | E2E w/ Transfers (ms) | E2E Latency (ms/img) | Throughput (img/s) | Speedup vs Baseline | Speedup vs CPU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lenet5` | `cpu` | 64 | 10,000 | `0.00` | `1,769.11` | `1,769.11` | `0.1769` | `5,652.6` | — | `1.00x` |
| `lenet5` | `baseline` | 1 | 10,000 | `5.40` | `1,132.07` | `1,835.14` | `0.1835` | `5,449.2` | `1.00x` | `0.96x` |
| `lenet5` | `opt_tuned` | 1 | 10,000 | `5.54` | `435.13` | `1,359.27` | `0.1359` | `7,356.9` | `1.35x` | `1.30x` |
| `lenet5` | `baseline` | 64 | 10,000 | `0.15` | `33.39` | `50.18` | `0.0050` | `199,293.3` | `1.00x` | `35.3x` |
| `lenet5` | `opt_full` | 64 | 10,000 | `6.66` | `29.49` | `40.87` | `0.0041` | `244,686.6` | `1.23x` | `43.3x` |
| `lenet5` | `baseline` | 256 | 10,000 | `0.12` | `23.69` | `31.30` | `0.0031` | `319,454.1` | `1.00x` | `56.5x` |
| `lenet5` | `opt_full` | 256 | 10,000 | `5.63` | `22.52` | **`27.19`** | **`0.0027`** | **`367,795.8`** | **`1.15x`** | **`65.1x`** |
| `vgg11` | `cpu` | 64 | 500 | `0.00` | `10,115.17` | `10,115.17` | `20.2303` | `49.4` | — | `1.00x` |
| `vgg11` | `baseline` | 1 | 1,024 | `0.35` | `847.33` | `921.21` | `0.8996` | `1,111.6` | `1.00x` | `22.5x` |
| `vgg11` | `opt_tiled` | 1 | 1,024 | `0.33` | `543.90` | `639.90` | `0.6249` | `1,600.2` | `1.44x` | `32.4x` |
| `vgg11` | `opt_tuned` | 1 | 1,024 | `0.33` | `244.24` | **`331.72`** | **`0.3239`** | **`3,087.0`** | **`2.78x`** | **`62.5x`** |
| `vgg11` | `baseline` | 64 | 10,000 | `0.20` | `2,742.78` | `2,786.76` | `0.2787` | `3,588.4` | `1.00x` | `72.6x` |
| `vgg11` | `opt_tiled` | 64 | 10,000 | `0.21` | `2,695.88` | `2,745.45` | `0.2745` | `3,642.4` | `1.02x` | `73.7x` |
| `vgg11` | `opt_tuned` | 64 | 10,000 | `0.17` | `781.71` | `816.69` | `0.0817` | `12,244.6` | `3.41x` | `247.7x` |
| `vgg11` | `opt_full` | 64 | 10,000 | `21.82` | `782.80` | **`805.05`** | **`0.0805`** | **`12,421.6`** | **`3.46x`** | **`251.3x`** |
| `vgg11` | `baseline` | 256 | 10,000 | `0.30` | `2,657.07` | `2,678.63` | `0.2679` | `3,733.3` | `1.00x` | `75.5x` |
| `vgg11` | `opt_full` | 256 | 10,000 | `21.79` | `772.76` | **`784.80`** | **`0.0785`** | **`12,742.1`** | **`3.41x`** | **`257.8x`** |

### 5.3 Metric 3 — Memory Behavior (PCIe Transfers, Bandwidth & Windows WDDM Findings)

![Memory Bandwidth and Stream Timeline](results/plots/fig4_memory_bandwidth_and_stream_overlap.png)

From `results/nsight/nsys_memcpy_summary.csv` and `results/nsight/vgg11_timeline_window.csv`:
1. **D2H Payload Reduction (`11x`):** In `baseline`/`opt_tiled`/`opt_tuned`, D2H copies `440,000 B` for 10,000 LeNet-5 images (`45,056 B` for 1,024 VGG-11 images). In `opt_full`, D2H drops to **`40,000 B`** (`LeNet-5`) and **`4,096 B`** (`VGG-11`).
2. **Pageable vs. Pinned Transfer Behavior Revealed in Timeline (`fig4` bottom):**
   - In `vgg11_opt_tuned` (pageable synchronous `cudaMemcpy`), Nsight shows a **`~750 us` idle GPU gap** after every `H2D` (`35 us`) before `conv1` starts, caused by synchronous host pageable-to-staging copy and WDDM queue round-trip overhead (`3` batches take **`17.3 ms`**).
   - In `vgg11_opt_full` (pinned `cudaMallocHost` + `cudaMemcpyAsync`), `conv1` starts **`~40–100 us`** after `H2D` finishes, compressing those 3 batches to **`15.6 ms`**!
   - *Important WDDM insight:* `nsys_stream_overlap.csv` measures **`0.0 us` hardware overlap** between `CUPTI_ACTIVITY_KIND_MEMCPY` and `CUPTI_ACTIVITY_KIND_KERNEL` because on Windows **WDDM (`Driver-Model: WDDM`)**, the single hardware scheduler serializes async copy/compute submissions across streams in software queue order rather than executing concurrent TCC DMA + SM engines. Furthermore, `H2D (Pinned)` reports `12.52 GB/s` (true full PCIe Gen4 DMA time `62.8 us` per `786 KiB` batch) whereas `H2D (Pageable)` reports `22.44 GB/s` because CUPTI only times the internal driver staging-to-VRAM DMA leg after the CPU already paid the hidden pageable-copy cost!
   - Also note at `B = 1`, `opt_full` is slower than `opt_tuned` (`1,024` tiny `cudaMemcpyAsync` + `cudaEventRecord` calls on two alternating streams add WDDM stream-switching overhead on top of `4–12 KB` transfers), whereas for `B >= 64` `opt_full` wins on both networks (`27.19 ms` LeNet-5, `784.80 ms` VGG-11).

### 5.4 Metric 4 — Occupancy, Utilization & Scheduler Indicators

![Occupancy and Thread Utilization](results/plots/fig5_occupancy_and_thread_efficiency.png)

> **Profiler Note (`ncu` `ERR_NVGPUCTRPERM`):** Nsight Compute `2026.3.1` (`ncu`) failed to read hardware performance counters under non-administrator Windows WDDM default driver permissions (`ERR_NVGPUCTRPERM`). Therefore, all per-kernel register, shared-memory, grid/block, and active-warp occupancy metrics below were directly measured via **Nsight Systems SQLite (`CUPTI_ACTIVITY_KIND_KERNEL`)** combined with the **CUDA Runtime Occupancy API (`cudaFuncGetAttributes` & `cudaOccupancyMaxActiveBlocksPerMultiprocessor`)** on the RTX 5050 (`20` SMs, `48` max warps/SM).

| Kernel (`--dump-occupancy`) | Block | Regs/Thread | Static Smem (B) | Active Blocks/SM | Active Warps/SM | Theoretical Occupancy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `conv2d_baseline_kernel` | `256` | `36` | `0` | `6` | `48 / 48` | **`100.0%`** |
| `conv2d_tiled_16x16_k3` | `256` | `40` | `10,656` | `6` | `48 / 48` | **`100.0%`** |
| `conv2d_tuned_3d_8x8x4_k3_relu` | `256` | `40` | `4,352` | `6` | `48 / 48` | **`100.0%`** |
| `conv2d_tuned_3d_4x4x16_k3_relu` | `256` | `40` | `5,760` | `6` | `48 / 48` | **`100.0%`** |
| `conv2d_tuned_3d_16x8x2_k5_relu` | `256` | `44` | `9,280` | `5` | `40 / 48` | **`83.3%`** |
| `maxpool2d_tuned_1d_kernel` | `256` | `42` | `0` | `5` | `40 / 48` | **`83.3%`** |
| `linear_warp_vec_kernel_relu` | `128` | `33` | `0` | `12` | `48 / 48` | **`100.0%`** |
| `linear_tuned_reg2x2_kernel_relu` | `256` | `40` | `4,224` | `6` | `48 / 48` | **`100.0%`** |

**Key Insight — Theoretical SM Occupancy vs. Effective Thread-Block Utilization:**
- Both `conv2d_baseline_kernel` and `conv2d_tiled_16x16_k3` report **100.0% theoretical SM occupancy** (`48 / 48` warps/SM), yet run **3.6x slower** than `conv2d_tuned_3d`!
- Why? Theoretical occupancy only counts how many warps *reside* on an SM—not whether threads inside each warp do useful work (`active_threads_mask`). In VGG-11 Stage 4 (`8x8`) and Stage 5 (`4x4`), `16x16x1` blocks leave **75%** and **93.75%** of threads masked off (`oh >= h_out || ow >= w_out`), while `conv2d_tuned_3d` (`8x8x4` and `4x4x16`) maintains **100% active spatial threads** AND **4x–16x `s_in` reuse across output channels**!
- Similarly, at `B=1`, `linear_baseline_kernel` (`grid=(16,1)`, `16` blocks total on `20` SMs!) leaves 4+ SMs idle and only `1` warp active per block, whereas `linear_warp_vec_kernel` launches `(256/4 = 64)` 4-warp blocks (`64 > 20` SMs) for **`2.78x`** speedup on `B=1` VGG-11!

### 5.5 Metric 5 — Optimization Impact Summary

| Workload | CPU Ref | GPU Baseline | Opt 1 (`opt_tiled`) | Opt 2 (`opt_tuned`) | Opt 3 (`opt_full`) | Best GPU Speedup | Best Speedup vs CPU |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **LeNet-5 (`B=256`, `10k`)** | `1,769.1 ms` | `31.30 ms` | `28.15 ms` (`1.11x`) | `29.84 ms` (`1.05x`) | **`27.19 ms` (`1.15x`)** | **`1.15x`** | **`65.1x`** |
| **VGG-11 (`B=1`, `1,024`)** | `20,715.8 ms*` | `921.21 ms` | `639.90 ms` (`1.44x`) | **`331.72 ms` (`2.78x`)** | `415.34 ms` (`2.22x`) | **`2.78x`** | **`62.5x`** |
| **VGG-11 (`B=64`, `10k`)** | `202,303 ms*` | `2,786.76 ms` | `2,745.45 ms` (`1.02x`) | `816.69 ms` (`3.41x`) | **`805.05 ms` (`3.46x`)** | **`3.46x`** | **`251.3x`** |
| **VGG-11 (`B=256`, `10k`)** | `202,303 ms*` | `2,678.63 ms` | `2,718.39 ms` (`0.99x`) | `788.54 ms` (`3.40x`) | **`784.80 ms` (`3.41x`)** | **`3.41x`** | **`257.8x`** |

*\*CPU VGG-11 scaled linearly from measured `500`-image benchmark (`10,115.17 ms` = `20.2303 ms/img`).*

---

## 6. Architectural Conclusions & Remaining Bottlenecks

1. **LeNet-5 is launch- and WDDM-overhead-bound:** With only `416.5K` MACs/image (`20.4 ms` total hardware kernel time across 10,000 images at `B=256`), kernel fusion + batching (`B=256`) + pinned async transfers yield **`65.1x`** speedup over CPU (`367,796 img/s`).
2. **Simplified VGG-11 is compute- and memory-hierarchy-bound:** With `92x` more MACs (`99%` inside `3x3` Conv2D), naive `16x16x1` tiling fails on small spatial stages (`8x8`, `4x4`), whereas matching 3D `(TX,TY,TZ)` blocks to spatial geometry + multi-channel `s_in` reuse + Epilogue ReLU fusion achieves **`3.46x`** over GPU baseline and **`257.8x`** over CPU (`12,742 img/s` at `86.50%` CIFAR-10 accuracy).
3. **Remaining Headroom:** Further speedups beyond `785 ms` (`10k` VGG-11 images) would come from `im2col` + FP16/TF32 Tensor Core MMA (`wmma`/`mma.sync`), Winograd `F(2x2, 3x3)` transforms (`2.25x` fewer multiplications per `3x3` conv), and CUDA Graphs (`cudaGraphLaunch`) to collapse WDDM per-kernel launch overhead at `B=1`.
