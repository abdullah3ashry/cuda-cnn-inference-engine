# Project Progress & Session Handoff

> **Quick Resume Prompt for Next Session:**
> ```text
> Read PROGRESS.md and src/cpu_layers.cpp to catch up on our project, co-coding workflow, and where we left off in Phase 2.
> ```

---

## 1. Assignment & Repository Overview

- **Course / Assignment:** Zewail City of Science and Technology — CIE 452: Advanced Computer Architecture (Fall 2026), *Assignment 1: CNN Acceleration on NVIDIA GPUs*
- **GitHub Repository:** https://github.com/abdullah3ashry/cuda-cnn-inference-engine
- **Title / Headline:** `cuda-cnn-inference-engine` — *From-Scratch CNN Inference Engine in C++ & CUDA with Nsight Profiling*

### Assignment Deliverables (Tasks 1–4)
1. **Task 1 — CPU Reference & LeNet-5 (MNIST):**
   - Implement LeNet-5 inference in C++ (correctness baseline) and CUDA C++ using custom kernels for convolution, activation, pooling, fully connected layers, and output classification (no high-level C++ CNN frameworks).
   - Explicitly manage host/device allocations, transfers, kernel launches, and synchronization.
   - Validate GPU vs CPU numerical differences and classification accuracy.
2. **Task 2 — Second, Heavier CNN:**
   - **Chosen Architecture:** **Simplified VGG-11 on CIFAR-10** (`3x32x32`, uniform `3x3` convolutions).
   - Document layer dimensions, parameter count, computational workload (MACs/FLOPs), and simplifications.
3. **Task 3 — CUDA Optimization:**
   - Keep the correct baseline intact and apply at least two optimizations (shared-memory tiling, thread-block/grid tuning, reduced/overlapped H2D/D2H transfers) with rationale.
4. **Task 4 — Nsight Profiling & Benchmarking:**
   - Use NVIDIA Nsight Compute and/or Nsight Systems; include exported reports or readable screenshots, benchmark data, and graphs.
   - Report and discuss: (1) kernel execution time & dominant kernels, (2) end-to-end inference time (stating setup/transfer inclusion), (3) memory bandwidth/throughput & transfer behavior, (4) occupancy/utilization/scheduler indicators, (5) baseline vs optimized speedup, and (6) correctness & classification accuracy.
- **Submission:** Source code, README with build/run/dataset/CLI instructions, Nsight reports/screenshots + graphs, and technical report.

---

## 2. Collaboration & Learning Workflow (Read Before Writing Code)

- **Do NOT rush ahead:** Move strictly one phase at a time so the user understands every concept before advancing.
- **User Background:** Experienced with Python CNNs and has previously written 2D convolution and `RGB2Gray` CUDA kernels; currently migrating from Python to Modern C++ and then to multi-channel CNN CUDA kernels.
- **Co-Coding Mode:**
  - The assistant writes boilerplate (file I/O, CLI, timers, test harnesses, build scripts) and creates clean `TODO` skeletons with hints.
  - The **user** implements the core C++ layers and CUDA kernels; the assistant reviews, helps debug, and runs verification/benchmarks with them.
  - **Important:** Do **not** fill in the user's `TODO`s automatically unless the user asks for help or asks to take over a function.

---

## 3. Local Machine & Toolchain Reference

- **GPU:** NVIDIA GeForce RTX 5050 Laptop GPU (8,151 MiB VRAM, Compute Capability `12.0` / `sm_120`)
- **CUDA Toolkit:** `nvcc` 13.4 (`C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\nvcc.exe`)
- **C++ Compiler & Build Tools:**
  - MSVC `cl.exe` 19.51 (`x64`) via `C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat` (automatically invoked by `build.bat`)
  - Bundled CMake & Ninja inside VS 18 BuildTools
- **NVIDIA Profilers:**
  - Nsight Compute `2026.3.1`: `ncu` (on `PATH`)
  - Nsight Systems `2026.3.2`: `C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe` (not on default `PATH`; invoke by full path)
- **Python Environment:**
  - Virtual environment `.venv` created from **Python 3.12.10** (`.\.venv\Scripts\python.exe`) with `torch 2.16.0`, `torchvision 0.29.2`, `numpy 2.5.5`, `matplotlib 3.11.2`.
  - **Pitfall:** System `python` on `PATH` is Python `3.15.1` without PyTorch wheels—always run Python scripts with `.\.venv\Scripts\python.exe`.

---

## 4. Phase-by-Phase Progress

### Phase 1 — Repository Setup & PyTorch LeNet-5 Weight/Dataset Export (`DONE`)
- Initialized Git on `main`, published to GitHub (`805fd5e`), and configured `.gitignore` (excludes assignment PDF, `.venv/`, build outputs, `.bin` binaries, and raw Nsight captures).
- Implemented [scripts/train_lenet5.py](scripts/train_lenet5.py) (`LeNet5` with `conv1(1->6, 5x5, pad=2)` + `ReLU` + `MaxPool(2)` + `conv2(6->16, 5x5, pad=0)` + `ReLU` + `MaxPool(2)` + `fc1(400->120)` + `ReLU` + `fc2(120->84)` + `ReLU` + `fc3(84->10)`).
- Trained 5 epochs on MNIST (`[0.0, 1.0]` pixels, no mean/std normalization) $\rightarrow$ **98.78% test accuracy**.
- Generated local binary artifacts (gitignored; regenerable via `.\.venv\Scripts\python.exe scripts\train_lenet5.py`):
  - `weights/lenet5.bin` (246,948 bytes, 10 `CNNW` tensors, **61,706 floats**)
  - `data/mnist_test.bin` (31,400,020 bytes, `MNST` format: `10000 x 1 x 28 x 28` float32 + `10000` int32 labels)
  - `data/lenet5_golden.bin` (60,912 bytes, 10 `CNNW` intermediate tensors for test image `#0`, true label `7`, predicted `7`)

### Phase 2 — Modern C++ CPU Reference (`IN PROGRESS — Boilerplate Ready, 5 User TODOs Remaining`)
- **Completed Boilerplate:**
  - `include/tensor.hpp`: Contiguous `NCHW` row-major `cnn::Tensor` with 1D, 2D, and 4D `operator()` indexing.
  - `include/binary_io.hpp`: `load_tensor_list` (`CNNW`), `load_dataset` (`MNST`), and `slice_batch`.
  - `include/cpu_layers.hpp`: Layer function declarations.
  - `src/cpu_layers.cpp`: `flatten_cpu` implemented as a worked example; 5 compilable `TODO` skeletons with math & C++ hints.
  - `src/main_cpu.cpp`: Isolated golden unit tests per layer (`--verify-golden`) + chained image `#0` check + full MNIST benchmark CLI (`--num-images`, `--batch-size`).
  - `build.bat` & `CMakeLists.txt`: Clean MSVC `/std:c++17 /O2 /W4` build (verified 0 warnings, 0 errors; `flatten_cpu` passes with `0.00e+00` max diff).
- **Exact Next Steps (Where We Left Off):**
  1. User implements the 5 `TODO` functions in `src/cpu_layers.cpp` (recommended order):
     - `TODO 1`: `relu_cpu`
     - `TODO 2`: `argmax_cpu`
     - `TODO 3`: `linear_cpu`
     - `TODO 4`: `maxpool2d_cpu`
     - `TODO 5`: `conv2d_cpu`
  2. Build and test after each layer:
     ```powershell
     .\build.bat
     .\build\lenet5_cpu.exe --verify-golden
     ```
  3. Once all golden checks `[PASS]`, run the full 10,000-image CPU benchmark and verify `98.78%` accuracy:
     ```powershell
     .\build\lenet5_cpu.exe
     ```
  4. Commit & push completed Phase 2, then move to Phase 3.

### Upcoming Phases
- **Phase 3:** Baseline CUDA C++ kernels for LeNet-5 (`sm_120`), explicit memory management, CPU vs GPU max abs diff & accuracy check.
- **Phase 4:** Second CNN architecture — Simplified VGG-11 on CIFAR-10 (training/export, layer/parameter/FLOPs analysis, C++ & CUDA implementation).
- **Phase 5:** CUDA optimizations (shared-memory tiling, block/grid tuning, reduced/overlapped H2D/D2H transfers) while keeping baseline intact.
- **Phase 6:** Nsight Compute (`ncu`) & Nsight Systems (`nsys`) profiling, benchmark charts, README finalization, and technical report.
