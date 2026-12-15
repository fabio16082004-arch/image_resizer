cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

project(img_resizer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenCV REQUIRED)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 75)

add_executable(img_resizer main.cpp
        src/img_resizer_sequential.cpp
        bench/experiments.cpp
        bench/experiments.h
        include/img_resizer.h
        bench/benchmark.cpp
        bench/benchmark.h
        src/img_resizer_parallel.cu
)

target_include_directories(img_resizer PRIVATE ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(img_resizer PRIVATE ${OpenCV_LIBS})