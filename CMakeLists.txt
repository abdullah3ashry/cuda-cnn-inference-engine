cmake_minimum_required(VERSION 3.24)
project(cuda_cnn_inference_engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120)
endif()

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(lenet5_cpu
    src/cpu_layers.cpp
    src/main_cpu.cpp
)

add_executable(cnn_cuda
    src/cpu_layers.cpp
    src/gpu_layers.cu
    src/main_cuda.cu
)

if(MSVC)
    target_compile_options(lenet5_cpu PRIVATE /O2 /W4 /EHsc)
    target_compile_options(cnn_cuda PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/O2 /W4 /EHsc>)
    target_compile_options(cnn_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo -Xcompiler "/O2 /W4 /EHsc">)
else()
    target_compile_options(lenet5_cpu PRIVATE -O2 -Wall -Wextra)
    target_compile_options(cnn_cuda PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O2 -Wall -Wextra>)
    target_compile_options(cnn_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>)
endif()
