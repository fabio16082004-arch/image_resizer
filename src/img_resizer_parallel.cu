//
// Created by fbi168 on 13/12/26.
//
#include "img_resizer.h"

#include <stdexcept>
#include <string>

static void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}

__device__ unsigned char to_u8(float v) {
    v = rintf(v);
    return (unsigned char)fminf(fmaxf(v, 0.f), 255.f);
}

__global__ void reduce_width_parallel_naive(const unsigned char* __restrict__ src,
                                            float* __restrict__ tmp,
                                            int rows, int cols_in, int cols_out) {
    const int j = threadIdx.x + blockIdx.x * blockDim.x;
    const int i = threadIdx.y + blockIdx.y * blockDim.y;
    if (i >= rows || j >= cols_out) return;

    const int start = j * cols_in / cols_out;
    const int end = ((j + 1) * cols_in + cols_out - 1) / cols_out;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (int k = start; k < end; k++) {
        const float w = weight(j, k, cols_in, cols_out);
        const unsigned char* p = src + ((size_t)i * cols_in + k) * 3;
        acc0 += w * p[0];
        acc1 += w * p[1];
        acc2 += w * p[2];
    }
    float* out = tmp + ((size_t)i * cols_out + j) * 3;
    out[0] = acc0; out[1] = acc1; out[2] = acc2;
}

__global__ void reduce_height_parallel_naive(const float* __restrict__ tmp,
                                             unsigned char* __restrict__ dst,
                                             int rows_in, int rows_out, int cols) {
    const int j = threadIdx.x + blockIdx.x * blockDim.x;
    const int i = threadIdx.y + blockIdx.y * blockDim.y;
    if (i >= rows_out || j >= cols) return;

    const int start = i * rows_in / rows_out;
    const int end = ((i + 1) * rows_in + rows_out - 1) / rows_out;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
    for (int k = start; k < end; k++) {
        const float w = weight(i, k, rows_in, rows_out);
        const float* p = tmp + ((size_t)k * cols + j) * 3;
        acc0 += w * p[0];
        acc1 += w * p[1];
        acc2 += w * p[2];
    }
    unsigned char* out = dst + ((size_t)i * cols + j) * 3;
    out[0] = to_u8(acc0); out[1] = to_u8(acc1); out[2] = to_u8(acc2);
}

cv::Mat reduce_image_parallel_naive(const cv::Mat& img, int w_target, int h_target) {
    const int rows = img.rows, cols_in = img.cols;
    const int cols_out = w_target, rows_out = h_target;

    const size_t src_bytes = (size_t)rows * cols_in * 3;
    const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;

    unsigned char *d_src = nullptr, *d_dst = nullptr;
    float *d_tmp = nullptr;
    cv::Mat dst(rows_out, cols_out, CV_8UC3);

    try {
        cuda_check(cudaMalloc(&d_src, src_bytes), "cudaMalloc src");
        cuda_check(cudaMalloc(&d_tmp, tmp_bytes), "cudaMalloc tmp");
        cuda_check(cudaMalloc(&d_dst, dst_bytes), "cudaMalloc dst");

        cuda_check(cudaMemcpy(d_src, img.data, src_bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

        const dim3 block(32, 8);
        const dim3 grid_h((cols_out + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
        const dim3 grid_v((cols_out + block.x - 1) / block.x, (rows_out + block.y - 1) / block.y);

        reduce_width_parallel_naive<<<grid_h, block>>>(d_src, d_tmp, rows, cols_in, cols_out);
        cuda_check(cudaGetLastError(), "reduce_width_parallel_naive launch");

        reduce_height_parallel_naive<<<grid_v, block>>>(d_tmp, d_dst, rows, rows_out, cols_out);
        cuda_check(cudaGetLastError(), "reduce_height_parallel_naive launch");

        cuda_check(cudaDeviceSynchronize(), "kernel execution");

        cuda_check(cudaMemcpy(dst.data, d_dst, dst_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    } catch (const std::runtime_error& e) {
        cudaFree(d_src); cudaFree(d_tmp); cudaFree(d_dst);
        std::cerr << "CUDA error: " << e.what() << std::endl;
        throw;
    }

    cudaFree(d_src); cudaFree(d_tmp); cudaFree(d_dst);
    return dst;
}



