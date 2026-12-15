cmake_minimum_required(VERSION 3.20)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

project(img_resizer LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)

find_package(OpenCV REQUIRED)

add_executable(img_resizer
        main.cpp
        src/img_resizer_sequential.cpp
        src/img_resizer_parallel.cu
        bench/experiments.cpp
        bench/benchmark.cpp)

target_include_directories(img_resizer PRIVATE
        ${CMAKE_SOURCE_DIR}
        ${CMAKE_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS})
target_link_libraries(img_resizer PRIVATE ${OpenCV_LIBS})