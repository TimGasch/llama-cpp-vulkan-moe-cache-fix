@echo off
rem usage: build.bat <llama.cpp dir>   (Release build with Vulkan in <dir>\build)
rem set VCVARS to your vcvars64.bat if it is not at the default place of the Build Tools
set VSCMD_SKIP_SENDTELEMETRY=1
set DO_NOT_TRACK=1
if not defined VCVARS set "VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
call "%VCVARS%" >nul || exit /b 1
cmake -S "%~1" -B "%~1\build" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_VULKAN=ON ^
  -DLLAMA_BUILD_UI=OFF ^
  -DLLAMA_USE_PREBUILT_UI=OFF ^
  -DLLAMA_OPENSSL=OFF ^
  -DLLAMA_BUILD_APP=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF ^
  -DLLAMA_BUILD_TESTS=ON ^
  -DLLAMA_BUILD_TOOLS=ON ^
  -DLLAMA_BUILD_SERVER=ON || exit /b 1
cmake --build "%~1\build" -j 10 || exit /b 1
