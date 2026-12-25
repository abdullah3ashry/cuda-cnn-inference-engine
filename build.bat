@echo off
setlocal

if not defined INCLUDE (
    if exist "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
        call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
    ) else (
        for /f "usebackq tokens=*" %%i in (`"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe" -products * -latest -property installationPath`) do (
            if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" (
                call "%%i\VC\Auxiliary\Build\vcvars64.bat" >nul
            )
        )
    )
)

if not exist build mkdir build

cl /nologo /std:c++17 /O2 /EHsc /W4 /Iinclude src\cpu_layers.cpp src\main_cpu.cpp /Fo:build\ /Fe:build\lenet5_cpu.exe
if %ERRORLEVEL% neq 0 (
    echo [ERROR] CPU build failed with exit code %ERRORLEVEL%.
    exit /b %ERRORLEVEL%
)
echo [OK] Built build\lenet5_cpu.exe

nvcc -O3 -std=c++17 -arch=sm_120 -lineinfo -Iinclude -Xcompiler "/O2 /EHsc /W4 /wd4211" src\cpu_layers.cpp src\gpu_layers.cu src\main_cuda.cu -o build\cnn_cuda.exe
if %ERRORLEVEL% neq 0 (
    echo [ERROR] CUDA build failed with exit code %ERRORLEVEL%.
    exit /b %ERRORLEVEL%
)
echo [OK] Built build\cnn_cuda.exe
