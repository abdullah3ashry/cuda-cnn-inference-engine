# cuda-cnn-inference-engine

> **From-Scratch CNN Inference Engine in C++ & CUDA with Nsight Profiling**

An end-to-end convolutional neural network (CNN) inference engine built from scratch in Modern C++17 and CUDA C++ (`sm_120`, NVIDIA Blackwell) with **zero high-level C++ deep-learning frameworks** (no cuDNN, cuBLAS, TensorRT, or LibTorch). Includes PyTorch training/Conv+BN fusion/export, a golden-verified CPU reference, baseline and 3x progressively optimized CUDA kernels, NVIDIA Nsight Systems profiling, benchmark plots, and a full technical report ([REPORT.pdf](REPORT.pdf) | [REPORT.docx](REPORT.docx) | [REPORT.md](REPORT.md)).

---

## Architectures & Results Summary

1. **LeNet-5 (MNIST — `1x28x28`, `61,706` params, `416,520` MACs / `0.83` MFLOPs)**
   - `Conv2d(1->6, 5x5, p=2)` + `ReLU` + `MaxPool2d(2)` $\rightarrow$ `Conv2d(6->16, 5x5, p=0)` + `ReLU` + `MaxPool2d(2)` $\rightarrow$ `Linear(400->120)` + `ReLU` $\rightarrow$ `Linear(120->84)` + `ReLU` $\rightarrow$ `Linear(84->10)`
   - **Accuracy:** **98.78%** (`9878 / 10000`) on CPU and all 4 GPU modes (`max_abs_diff = 5.72e-06`, `100.00%` prediction agreement).
   - **Peak Throughput (`B=256`, RTX 5050 Laptop GPU):** **`367,796 img/s`** (`27.19 ms` E2E for 10,000 images — **`65.1x`** over CPU `1,769.11 ms`).

2. **Simplified VGG-11 (CIFAR-10 — `3x32x32`, `742,634` fused params, `38,356,224` MACs / `76.71` MFLOPs)**
   - 8 `Conv2d(3x3, p=1)` + `ReLU` stages (`3->16->32->64->64->128->128->128->128`) with 4 `MaxPool2d(2x2)` stages + `Linear(512->256->128->10)`, trained with `BatchNorm2d` and analytically fused before export (`6.68e-06` fusion diff).
   - **Accuracy:** **86.50%** (`8650 / 10000`) on PyTorch and all 4 GPU modes (`max_abs_diff = 7.63e-06`, `100.00%` agreement vs CPU).
   - **Peak Throughput (`B=256`, RTX 5050 Laptop GPU):** **`12,742 img/s`** (`784.80 ms` E2E for 10,000 images — **`3.41x–3.46x`** over GPU baseline and **`257.8x`** over CPU `20.23 ms/img`).

---

## Project Roadmap

- [x] **Phase 1:** Repository setup, PyTorch LeNet-5 training, and binary tensor/dataset export
- [x] **Phase 2:** Modern C++ CPU reference implementation & layer-by-layer golden verification
- [x] **Phase 3:** Baseline CUDA C++ kernels for LeNet-5 & CPU/GPU numerical validation
- [x] **Phase 4:** Second CNN architecture (Simplified VGG-11 on CIFAR-10) + parameter/FLOPs analysis
- [x] **Phase 5:** CUDA optimizations (shared-memory tiling, 3D block/grid tuning + fused ReLU, pinned/async reduced transfers)
- [x] **Phase 6:** Nsight Systems profiling, benchmark charts, and technical report ([REPORT.md](REPORT.md))

---

## Repository Structure

```text
├── build.bat                              # One-command MSVC + nvcc (sm_120) build script
├── CMakeLists.txt                         # CMake build definition (lenet5_cpu & cnn_cuda)
├── REPORT.md / REPORT.pdf / REPORT.docx   # Full technical report (Tasks 1–4 & Nsight analysis)
├── PROGRESS.md                            # Session log & completed milestones
├── include/
│   ├── tensor.hpp                         # Contiguous NCHW float32 Tensor & 1D/2D/4D indexing
│   ├── binary_io.hpp                      # CNNW, MNST, CF10 binary loaders & batch slicer
│   ├── cpu_layers.hpp / models_cpu.hpp    # CPU layer declarations & LeNet-5 / VGG-11 forward passes
│   ├── cuda_utils.cuh                     # CUDA_CHECK macro, CudaEventTimer, device query
│   └── gpu_layers.cuh                     # Baseline + Opt1/Opt2/Opt3 GPU interface & occupancy query
├── src/
│   ├── cpu_layers.cpp / main_cpu.cpp      # Modern C++ CPU reference & CLI benchmark
│   └── gpu_layers.cu  / main_cuda.cu      # Custom CUDA kernels, multi-stream runner & validation CLI
├── scripts/
│   ├── requirements.txt                   # Python dependencies (torch, torchvision, numpy, matplotlib)
│   ├── train_lenet5.py                    # Train LeNet-5 (MNIST) & export binaries
│   ├── train_vgg11_cifar10.py             # Train VGG-11 (CIFAR-10), fuse Conv+BN & export binaries
│   ├── run_benchmarks_and_profiling.py    # Automated occupancy, benchmark sweep & nsys profiling
│   └── generate_plots.py                  # Generate 5 publication-quality 300 DPI plots
└── results/
    ├── benchmarks/                        # benchmark_summary.csv & occupancy_metrics.csv
    ├── nsight/                            # nsys stats logs, SQLite CSVs & captures/*.nsys-rep
    └── plots/                             # fig1..fig5 PNG figures embedded in REPORT.md
```

---

## Dependencies & Setup

- **Hardware / Drivers:** NVIDIA GPU (configured for RTX 5050 Laptop GPU, `-arch=sm_120`; adjust `sm_XX` in [build.bat](build.bat) / [CMakeLists.txt](CMakeLists.txt) for other GPUs).
- **Compilers:** Visual Studio Build Tools (`cl.exe` x64) + CUDA Toolkit (`nvcc` 13.4).
- **Profilers:** NVIDIA Nsight Systems (`nsys.exe`) and optionally Nsight Compute (`ncu`).
- **Python 3.12 Virtual Environment** (for PyTorch training/export & plot scripts):

```powershell
& "C:\Users\user\AppData\Local\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r scripts\requirements.txt
```

### Dataset & Weight Preparation

Generate `weights/*.bin`, `data/*_test.bin`, and `data/*_golden.bin`:

```powershell
.\.venv\Scripts\python.exe scripts\train_lenet5.py
.\.venv\Scripts\python.exe scripts\train_vgg11_cifar10.py
```

*(If `data/raw/cifar-10-batches-py` is not yet downloaded, run a one-time `datasets.CIFAR10('data/raw', download=True)` download first.)*

---

## Build & Run Instructions

### 1. Build Both Executables

```powershell
.\build.bat
```

Outputs `build\lenet5_cpu.exe` and `build\cnn_cuda.exe` (`-O3 -std=c++17 -arch=sm_120 -lineinfo`).

*(Alternatively with CMake + Ninja from a VS x64 Developer Prompt: `cmake -B build -G Ninja && cmake --build build`.)*

### 2. CPU Reference CLI (`build\lenet5_cpu.exe`)

```text
Usage: lenet5_cpu.exe [options]
  --arch <lenet5|vgg11>  Model architecture (default: lenet5)
  --verify-golden        Run only image #0 layer & end-to-end verification
  --num-images <N>       Number of test images to evaluate (default: 10000)
  --batch-size <B>       Batch size for CPU inference (default: 1)
  --weights <path>       Override weights binary path
  --data <path>          Override dataset binary path
  --golden <path>        Override golden binary path
  --csv <path>           Append benchmark row to CSV file
```

Examples:
```powershell
.\build\lenet5_cpu.exe --verify-golden
.\build\lenet5_cpu.exe --arch lenet5 --batch-size 64
.\build\lenet5_cpu.exe --arch vgg11 --verify-golden
.\build\lenet5_cpu.exe --arch vgg11 --batch-size 64 --num-images 500
```

### 3. CUDA Engine CLI (`build\cnn_cuda.exe`)

```text
Usage: cnn_cuda.exe [options]
  --arch <lenet5|vgg11>                              Model architecture (default: lenet5)
  --mode <baseline|opt_tiled|opt_tuned|opt_full|all> GPU optimization mode (default: all)
  --batch-size <B>                                   Inference batch size (default: 64)
  --num-images <N>                                   Number of test images (default: 10000)
  --warmup <W>                                       Warmup runs before timing (default: 2)
  --repeats <R>                                      Timed runs for median timing (default: 3)
  --verify-golden                                    Verify image #0 logits vs PyTorch golden
  --verify-cpu <N>                                   Compare GPU vs CPU logits on N images
  --dump-occupancy <csv_path>                        Query & save CUDA kernel occupancy metrics
  --csv <csv_path>                                   Append benchmark summary rows to CSV
```

Examples:
```powershell
# Verify all 4 GPU modes against PyTorch golden & CPU reference
.\build\cnn_cuda.exe --arch lenet5 --mode all --verify-golden --verify-cpu 10000 --batch-size 64
.\build\cnn_cuda.exe --arch vgg11  --mode all --verify-golden --verify-cpu 256   --batch-size 64

# Query compiled register/shared-memory/occupancy metrics on your GPU
.\build\cnn_cuda.exe --dump-occupancy results/benchmarks/occupancy_metrics.csv
```

---

## Reproducing Benchmarks, Nsight Profiling & Plots

Run the automated benchmark sweep, Nsight Systems (`nsys`) capture + SQLite extraction, and Matplotlib plot generation:

```powershell
.\.venv\Scripts\python.exe scripts\run_benchmarks_and_profiling.py
.\.venv\Scripts\python.exe scripts\generate_plots.py
```

Manual Nsight Systems & Nsight Compute commands:
```powershell
# Nsight Systems (works without Administrator privileges via --sample=none --trace=cuda)
& "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe" `
  profile --sample=none --trace=cuda --stats=true --force-overwrite=true `
  -o results/nsight/raw/vgg11_opt_full `
  .\build\cnn_cuda.exe --arch vgg11 --mode opt_full --batch-size 64 --num-images 1024 --warmup 0 --repeats 1

# Nsight Compute (requires Administrator / GPU performance counter permissions on Windows)
ncu --set full --target-processes all -o results/nsight/raw/vgg11_opt_full_ncu `
  .\build\cnn_cuda.exe --arch vgg11 --mode opt_full --batch-size 64 --num-images 64 --warmup 0 --repeats 1
```

---

## Binary Tensor Format Specification

- **`CNNW` (`0x434E4E57`)** — weights & golden tensors: `[uint32 magic, uint32 num_tensors]` + per tensor `[uint32 ndim, uint32 shape[ndim], float32 data[product(shape)]]`.
- **`MNST` (`0x4D4E5354`)** & **`CF10` (`0x43463130`)** — test datasets: `[uint32 magic, uint32 N, uint32 C, uint32 H, uint32 W]` + `float32 images[N*C*H*W]` (`[0.0, 1.0]`) + `int32 labels[N]`.
