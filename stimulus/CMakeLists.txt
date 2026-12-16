# Builds the in-browser engine (llama.cpp + emotion steering) with Emscripten. Two variants, each in
# its own build directory (see build.bat):
#   EW_WEBGPU=OFF -> web/engine/emotion-cpu.{js,wasm}  CPU, WebAssembly threads + SIMD (needs COOP/COEP)
#   EW_WEBGPU=ON  -> web/engine/emotion-gpu.{js,wasm}  WebGPU, single-threaded, JSPI to await the GPU
cmake_minimum_required(VERSION 3.20)
project(emotion_web CXX C)

if(NOT EMSCRIPTEN)
    message(FATAL_ERROR "configure with emcmake (see build.bat)")
endif()

option(EW_WEBGPU "build the WebGPU variant" OFF)

# Every object must agree on threads / SIMD / exception model.
if(EW_WEBGPU)
    set(EW_FLAGS -msimd128 -fwasm-exceptions)
    set(EW_NAME emotion-gpu)
else()
    set(EW_FLAGS -pthread -msimd128 -fwasm-exceptions)
    set(EW_NAME emotion-cpu)
endif()
add_compile_options(${EW_FLAGS})
add_link_options(${EW_FLAGS})

set(LLAMA_BUILD_HTML      OFF CACHE BOOL "" FORCE)
set(LLAMA_WASM_MEM64      OFF CACHE BOOL "" FORCE)   # wasm32: faster, works in Safari; 4 GB is enough
set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL            OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE           OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP           OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)
if(EW_WEBGPU)
    set(GGML_WEBGPU       ON  CACHE BOOL "" FORCE)
    set(GGML_WEBGPU_JSPI  ON  CACHE BOOL "" FORCE)
endif()
add_subdirectory(llama.cpp)

add_executable(emotion src/emotion_wasm.cpp)
target_link_libraries(emotion PRIVATE llama llama-common)
target_include_directories(emotion PRIVATE llama.cpp/vendor)
set_target_properties(emotion PROPERTIES OUTPUT_NAME ${EW_NAME} SUFFIX ".js"
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/web/engine)

target_link_options(emotion PRIVATE
    -O3
    -sMODULARIZE=1
    -sEXPORT_NAME=createEmotionModule
    -sENVIRONMENT=web,worker
    -sALLOW_MEMORY_GROWTH=1
    -sINITIAL_MEMORY=256MB
    -sMAXIMUM_MEMORY=4GB
    -sSTACK_SIZE=8MB
    -sFORCE_FILESYSTEM=1
    -lworkerfs.js
    "-sEXPORTED_RUNTIME_METHODS=['ccall','cwrap','FS','WORKERFS','UTF8ToString']"
    "-sEXPORTED_FUNCTIONS=['_malloc','_free']"
)
if(EW_WEBGPU)
    target_compile_definitions(emotion PRIVATE EW_WEBGPU=1)
    # every export that may reach the GPU can suspend while WebGPU work completes
    target_link_options(emotion PRIVATE
        "-sJSPI_EXPORTS=['ew_load','ew_load_vectors','ew_set_steering','ew_start','ew_step','ew_count_tokens','ew_reset_cache']")
else()
    target_link_options(emotion PRIVATE
        -sDEFAULT_PTHREAD_STACK_SIZE=2MB
        -sPTHREAD_POOL_SIZE=8)   # n_threads in the page is capped at 8
endif()
