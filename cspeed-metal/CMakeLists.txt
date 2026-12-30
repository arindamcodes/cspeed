cmake_minimum_required(VERSION 3.24)
project(cspeed_metal LANGUAGES CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)

add_compile_options(-O3 -mcpu=apple-m4 -ffast-math -Wall -Wextra)

# Core C++20 library (Modular MAX PagedKVCacheManager + Multi-Family CascadePlanner)
add_library(cspeed_core STATIC
    src/paged_kv_manager.cpp
    src/cascade_planner.cpp
)
target_include_directories(cspeed_core PUBLIC include)

# Native Apple Silicon Metal 4 / Objective-C++ Runtime
add_library(cspeed_metal_rt STATIC
    src/metal_runtime.mm
    src/inkling2_engine.mm
)
target_include_directories(cspeed_metal_rt PUBLIC include)
target_compile_options(cspeed_metal_rt PRIVATE -fobjc-arc)
target_link_libraries(cspeed_metal_rt PUBLIC
    cspeed_core
    "-framework Metal"
    "-framework Foundation"
)

# Standalone Pure Metal 4 C++20 Inkling-2-Mini CLI Engine
add_executable(cspeed_metal_cli src/cspeed_cli.cpp)
target_link_libraries(cspeed_metal_cli PRIVATE cspeed_metal_rt)

# Standalone C++20 10K-step Paged-KV Fuzz & Cascade Unit Test
add_executable(test_paged_kv_fuzz tests/test_paged_kv_fuzz.cpp)
target_link_libraries(test_paged_kv_fuzz PRIVATE cspeed_core)

# Native Python Extension (`_cspeed_metal`)
find_package(Python3 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -m pybind11 --cmakedir
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_cspeed_metal src/pybind_module.cpp)
target_link_libraries(_cspeed_metal PRIVATE cspeed_metal_rt)
target_include_directories(_cspeed_metal PRIVATE include)
set_target_properties(_cspeed_metal PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/cspeed_metal"
)
