cmake_minimum_required(VERSION 3.20)
project(cuda_cnn_inference_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(lenet5_cpu
    src/cpu_layers.cpp
    src/main_cpu.cpp
)

if(MSVC)
    target_compile_options(lenet5_cpu PRIVATE /O2 /W4 /EHsc)
else()
    target_compile_options(lenet5_cpu PRIVATE -O2 -Wall -Wextra)
endif()
