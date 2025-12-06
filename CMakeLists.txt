cmake_minimum_required(VERSION 3.18)

project(CUDATest LANGUAGES CXX CUDA)

find_package(CUDAToolkit REQUIRED)

# Исправьте синтаксис add_executable
add_executable(${PROJECT_NAME}
    main.cpp
    testKernel.cu
)

# Исправьте синтаксис target_link_libraries
target_link_libraries(${PROJECT_NAME} PRIVATE CUDA::cudart)