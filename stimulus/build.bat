@echo off
rem Builds the in-browser engine with Emscripten (emsdk in %USERPROFILE%\emsdk):
rem   web\engine\emotion-gpu.js/.wasm  (WebGPU)   and   web\engine\emotion-cpu.js/.wasm  (CPU fallback)
rem Usage: build.bat [gpu|cpu]   (default: both)
setlocal
cd /d "%~dp0"
rem emsdk_env.bat misdetects the shell when started from Git Bash, so set its environment directly
set "EMSDK=%USERPROFILE%\emsdk"
if not exist "%EMSDK%\upstream\emscripten\emcmake.exe" (echo emsdk not found in %EMSDK% & exit /b 1)
set "EM_CONFIG=%EMSDK%\.emscripten"
for /d %%d in ("%EMSDK%\node\*") do set "EMSDK_NODE=%%d\bin\node.exe" & set "PATH=%%d\bin;%PATH%"
for /d %%d in ("%EMSDK%\python\*") do set "EMSDK_PYTHON=%%d\python.exe"
set "PATH=%EMSDK%;%EMSDK%\upstream\emscripten;%PATH%"
rem Ninja ships with the VS 2022 Build Tools
set "PATH=%PATH%;C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"

rem llama.cpp is a git submodule (pinned commit) plus the small patches in patches\
if not exist llama.cpp\CMakeLists.txt (git submodule update --init llama.cpp || exit /b 1)
for %%p in ("%~dp0patches\*.patch") do (
    git -C llama.cpp apply --check "%%~fp" 2>nul && (git -C llama.cpp apply "%%~fp" && echo applied %%~nxp)
)

set WHAT=%1
if "%WHAT%"=="" set WHAT=both
if /i "%WHAT%"=="gpu"  call :build build-gpu ON  || exit /b 1
if /i "%WHAT%"=="cpu"  call :build build-cpu OFF || exit /b 1
if /i "%WHAT%"=="both" (call :build build-gpu ON || exit /b 1) & (call :build build-cpu OFF || exit /b 1)
exit /b 0

:build
if not exist %1\build.ninja (
    call emcmake cmake -S . -B %1 -G Ninja -DCMAKE_BUILD_TYPE=Release -DEW_WEBGPU=%2 || exit /b 1
)
cmake --build %1 --target emotion -j %NUMBER_OF_PROCESSORS% || exit /b 1
echo Built %1
exit /b 0
