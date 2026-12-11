cmake_minimum_required(VERSION 4.4)
project(img_resizer)

set(CMAKE_CXX_STANDARD 20)

find_package(OpenCV REQUIRED)

add_executable(img_resizer main.cpp
        src/img_resizer_sequential.cpp
        bench/experiments.cpp
        bench/experiments.h
        include/img_resizer.h)

target_include_directories(img_resizer PRIVATE ${CMAKE_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(img_resizer PRIVATE ${OpenCV_LIBS})