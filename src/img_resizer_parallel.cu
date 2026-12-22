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

__global__ void reduce_width_parallel_tiled(const unsigned char* __restrict__ src,
                                      float* __restrict__ tmp,
                                      int rows, int cols_in, int cols_out) {
    extern __shared__ unsigned char sh[];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int row = blockIdx.y * blockDim.y + ty;
    const int col = blockIdx.x * blockDim.x + tx;

    const int first_out = blockIdx.x * blockDim.x;
    const int block_end = (blockIdx.x + 1) * blockDim.x;
    const int last_out = (block_end > cols_out ? cols_out : block_end) - 1;

    const int base = first_out * cols_in / cols_out;
    const int span_end = ((last_out + 1) * cols_in + cols_out - 1) / cols_out;
    const int len = (span_end - base) * 3;

    if (row < rows) {
        for (int t = tx; t < len; t += blockDim.x)
            sh[ty * len + t] = src[((size_t)row * cols_in + base) * 3 + t];
    }
    __syncthreads();

    if (row < rows && col < cols_out) {
        const int start = col * cols_in / cols_out;
        const int end = ((col + 1) * cols_in + cols_out - 1) / cols_out;

        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
        for (int k = start; k < end; k++) {
            const float w = weight(col, k, cols_in, cols_out);
            const unsigned char* p = sh + ty * len + (k - base) * 3;
            acc0 += w * p[0];
            acc1 += w * p[1];
            acc2 += w * p[2];
        }
        float* out = tmp + ((size_t)row * cols_out + col) * 3;
        out[0] = acc0; out[1] = acc1; out[2] = acc2;
    }
}

__global__ void reduce_height_parallel_tiled(const float* __restrict__ tmp,
                                             unsigned char* __restrict__ dst,
                                             int rows_in, int rows_out, int cols) {
    extern __shared__ float sh_tmp[];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int col = blockIdx.x * blockDim.x + tx;
    const int row = blockIdx.y * blockDim.y + ty;

    // Columns covered by the block (the last block may be narrower).
    const int col0 = blockIdx.x * blockDim.x;
    const int bw = min((int)blockDim.x, cols - col0);

    const int first_out = blockIdx.y * blockDim.y;
    const int block_end = (blockIdx.y + 1) * blockDim.y;
    const int last_out = (block_end > rows_out ? rows_out : block_end) - 1;

    const int base = first_out * rows_in / rows_out;
    const int span_end = ((last_out + 1) * rows_in + rows_out - 1) / rows_out;
    const int span_rows = span_end - base;


    const int row_floats = bw * 3;                  // floats per row of the rectangle
    const int stride = blockDim.x * 3;              // fixed row stride in shared memory
    const int n_threads = blockDim.x * blockDim.y;
    const int tid = ty * blockDim.x + tx;

    for (int e = tid; e < span_rows * row_floats; e += n_threads) {
        const int r = e / row_floats;
        const int f = e % row_floats;
        sh_tmp[r * stride + f] = tmp[((size_t)(base + r) * cols + col0) * 3 + f];
    }
    __syncthreads();

    if (row < rows_out && col < cols) {
        const int start = row * rows_in / rows_out;
        const int end = ((row + 1) * rows_in + rows_out - 1) / rows_out;

        float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f;
        for (int k = start; k < end; k++) {
            const float w = weight(row, k, rows_in, rows_out);
            const float* p = sh_tmp + (k - base) * stride + tx * 3;
            acc0 += w * p[0];
            acc1 += w * p[1];
            acc2 += w * p[2];
        }

        unsigned char* out = dst + ((size_t)row * cols + col) * 3;
        acc0 = rintf(acc0); acc1 = rintf(acc1); acc2 = rintf(acc2);
        out[0] = (unsigned char)fminf(fmaxf(acc0, 0.f), 255.f);
        out[1] = (unsigned char)fminf(fmaxf(acc1, 0.f), 255.f);
        out[2] = (unsigned char)fminf(fmaxf(acc2, 0.f), 255.f);
    }
}

cv::Mat reduce_image_width_tiled(const cv::Mat& img, const int& w_target, const int& h_target,
                                 const int& TILE_WIDTH, const int& TILE_HEIGHT) {
    const cv::Mat src = img.isContinuous() ? img : img.clone();
    const int rows = src.rows, cols_in = src.cols;
    const int cols_out = w_target, rows_out = h_target;

    const size_t src_bytes = (size_t)rows * cols_in * 3;
    const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;

    // Shared memory per block: input span of the block (max over all blocks).
    const int max_span_col = (TILE_WIDTH * cols_in + cols_out - 1) / cols_out + 1;
    const size_t sh_bytes_h = (size_t)max_span_col * 3 * TILE_HEIGHT;

    const size_t sh_limit = 48 * 1024;
    if (sh_bytes_h > sh_limit)
        throw std::runtime_error("Shared memory per block exceeds 48 KB: use smaller tiles");

    unsigned char *d_src = nullptr, *d_dst = nullptr;
    float *d_tmp = nullptr;
    cv::Mat dst(rows_out, cols_out, CV_8UC3);

    try {
        cuda_check(cudaMalloc(&d_src, src_bytes), "cudaMalloc src");
        cuda_check(cudaMalloc(&d_tmp, tmp_bytes), "cudaMalloc tmp");
        cuda_check(cudaMalloc(&d_dst, dst_bytes), "cudaMalloc dst");

        cuda_check(cudaMemcpy(d_src, src.data, src_bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

        const dim3 block(TILE_WIDTH, TILE_HEIGHT);
        const dim3 grid_h((cols_out + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
        const dim3 grid_v((cols_out + block.x - 1) / block.x, (rows_out + block.y - 1) / block.y);

        reduce_width_parallel_tiled<<<grid_h, block, sh_bytes_h>>>(d_src, d_tmp, rows, cols_in, cols_out);
        cuda_check(cudaGetLastError(), "reduce_width_parallel_tiled launch");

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

cv::Mat reduce_image_fully_tiled(const cv::Mat& img, const int& w_target, const int& h_target,
                                 const int& TILE_WIDTH, const int& TILE_HEIGHT) {
    const cv::Mat src = img.isContinuous() ? img : img.clone();
    const int rows = src.rows, cols_in = src.cols;
    const int cols_out = w_target, rows_out = h_target;

    const size_t src_bytes = (size_t)rows * cols_in * 3;
    const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;

    // Shared memory per block: input span of the block (max over all blocks).
    const int max_span_col = (TILE_WIDTH * cols_in + cols_out - 1) / cols_out + 1;
    const int max_span_row = (TILE_HEIGHT * rows + rows_out - 1) / rows_out + 1;
    const size_t sh_bytes_h = (size_t)max_span_col * 3 * TILE_HEIGHT;
    const size_t sh_bytes_v = (size_t)max_span_row * TILE_WIDTH * 3 * sizeof(float);

    const size_t sh_limit = 48 * 1024;
    if (sh_bytes_h > sh_limit || sh_bytes_v > sh_limit)
        throw std::runtime_error("Shared memory per block exceeds 48 KB: use smaller tiles");

    unsigned char *d_src = nullptr, *d_dst = nullptr;
    float *d_tmp = nullptr;
    cv::Mat dst(rows_out, cols_out, CV_8UC3);

    try {
        cuda_check(cudaMalloc(&d_src, src_bytes), "cudaMalloc src");
        cuda_check(cudaMalloc(&d_tmp, tmp_bytes), "cudaMalloc tmp");
        cuda_check(cudaMalloc(&d_dst, dst_bytes), "cudaMalloc dst");

        cuda_check(cudaMemcpy(d_src, src.data, src_bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

        const dim3 block(TILE_WIDTH, TILE_HEIGHT);
        const dim3 grid_h((cols_out + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
        const dim3 grid_v((cols_out + block.x - 1) / block.x, (rows_out + block.y - 1) / block.y);

        reduce_width_parallel_tiled<<<grid_h, block, sh_bytes_h>>>(d_src, d_tmp, rows, cols_in, cols_out);
        cuda_check(cudaGetLastError(), "reduce_width_parallel_tiled launch");

        reduce_height_parallel_tiled<<<grid_v, block, sh_bytes_v>>>(d_tmp, d_dst, rows, rows_out, cols_out);
        cuda_check(cudaGetLastError(), "reduce_height_parallel_tiled launch");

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


std::vector<double> get_kernel_times(const cv::Mat& img, int w_target, int h_target,
                                     int variant, int tile_w, int tile_h) {
    const int rows = img.rows, cols_in = img.cols;
    const int cols_out = w_target, rows_out = h_target;

    const size_t src_bytes = (size_t)rows * cols_in * 3;
    const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;

    const dim3 block_naive(32, 8);
    const dim3 block_tiled(tile_w, tile_h);
    const dim3 block_h = (variant == 0) ? block_naive : block_tiled;
    const dim3 block_v = (variant == 2) ? block_tiled : block_naive;

    const dim3 grid_h((cols_out + block_h.x - 1) / block_h.x, (rows + block_h.y - 1) / block_h.y);
    const dim3 grid_v((cols_out + block_v.x - 1) / block_v.x, (rows_out + block_v.y - 1) / block_v.y);

    const int max_span_col = (tile_w * cols_in + cols_out - 1) / cols_out + 1;
    const int max_span_row = (tile_h * rows + rows_out - 1) / rows_out + 1;
    const size_t sh_bytes_h = (size_t)max_span_col * 3 * tile_h;
    const size_t sh_bytes_v = (size_t)max_span_row * tile_w * 3 * sizeof(float);
    if ((variant >= 1 && sh_bytes_h > 48 * 1024) || (variant == 2 && sh_bytes_v > 48 * 1024))
        throw std::runtime_error("Shared memory per block exceeds 48 KB: use smaller tiles");

    unsigned char *d_src = nullptr, *d_dst = nullptr;
    float *d_tmp = nullptr;
    cudaEvent_t ev[5];
    for (int e = 0; e < 5; e++) ev[e] = nullptr;
    cv::Mat dst(rows_out, cols_out, CV_8UC3);
    std::vector<double> times;

    try {
        cuda_check(cudaMalloc(&d_src, src_bytes), "cudaMalloc src");
        cuda_check(cudaMalloc(&d_tmp, tmp_bytes), "cudaMalloc tmp");
        cuda_check(cudaMalloc(&d_dst, dst_bytes), "cudaMalloc dst");
        for (int e = 0; e < 5; e++)
            cuda_check(cudaEventCreate(&ev[e]), "cudaEventCreate");

        cuda_check(cudaEventRecord(ev[0]), "cudaEventRecord");
        cuda_check(cudaMemcpy(d_src, img.data, src_bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
        cuda_check(cudaEventRecord(ev[1]), "cudaEventRecord");

        if (variant == 0)
            reduce_width_parallel_naive<<<grid_h, block_h>>>(d_src, d_tmp, rows, cols_in, cols_out);
        else
            reduce_width_parallel_tiled<<<grid_h, block_h, sh_bytes_h>>>(d_src, d_tmp, rows, cols_in, cols_out);
        cuda_check(cudaGetLastError(), "horizontal kernel launch");
        cuda_check(cudaEventRecord(ev[2]), "cudaEventRecord");

        if (variant == 2)
            reduce_height_parallel_tiled<<<grid_v, block_v, sh_bytes_v>>>(d_tmp, d_dst, rows, rows_out, cols_out);
        else
            reduce_height_parallel_naive<<<grid_v, block_v>>>(d_tmp, d_dst, rows, rows_out, cols_out);
        cuda_check(cudaGetLastError(), "vertical kernel launch");
        cuda_check(cudaEventRecord(ev[3]), "cudaEventRecord");

        cuda_check(cudaMemcpy(dst.data, d_dst, dst_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        cuda_check(cudaEventRecord(ev[4]), "cudaEventRecord");
        cuda_check(cudaEventSynchronize(ev[4]), "cudaEventSynchronize");

        for (int e = 0; e < 4; e++) {
            float ms = 0.f;
            cuda_check(cudaEventElapsedTime(&ms, ev[e], ev[e + 1]), "cudaEventElapsedTime");
            times.push_back(ms);
        }
    } catch (const std::runtime_error& e) {
        for (int k = 0; k < 5; k++) if (ev[k]) cudaEventDestroy(ev[k]);
        cudaFree(d_src); cudaFree(d_tmp); cudaFree(d_dst);
        std::cerr << "CUDA error: " << e.what() << std::endl;
        throw;
    }

    for (int e = 0; e < 5; e++) cudaEventDestroy(ev[e]);
    cudaFree(d_src); cudaFree(d_tmp); cudaFree(d_dst);
    return times;
}

PinnedBuffers create_pinned_buffers(int max_rows, int max_cols, int w_target, int h_target) {
    PinnedBuffers buf;
    buf.src_cap = (size_t)max_rows * max_cols * 3;
    buf.tmp_cap = (size_t)max_rows * w_target * 3 * sizeof(float);
    buf.dst_cap = (size_t)h_target * w_target * 3;

    try {
        cuda_check(cudaMallocHost(&buf.h_src, buf.src_cap), "cudaMallocHost h_src");
        cuda_check(cudaMallocHost(&buf.h_dst, buf.dst_cap), "cudaMallocHost h_dst");
        cuda_check(cudaMalloc(&buf.d_src, buf.src_cap), "cudaMalloc d_src");
        cuda_check(cudaMalloc(&buf.d_tmp, buf.tmp_cap), "cudaMalloc d_tmp");
        cuda_check(cudaMalloc(&buf.d_dst, buf.dst_cap), "cudaMalloc d_dst");
    } catch (const std::runtime_error& e) {
        free_pinned_buffers(buf);
        std::cerr << "CUDA error: " << e.what() << std::endl;
        throw;
    }
    return buf;
}

void free_pinned_buffers(PinnedBuffers& buf) {
    cudaFreeHost(buf.h_src); cudaFreeHost(buf.h_dst);
    cudaFree(buf.d_src); cudaFree(buf.d_tmp); cudaFree(buf.d_dst);
    buf = PinnedBuffers();
}

cv::Mat reduce_image_pinned(const cv::Mat& img, int w_target, int h_target, PinnedBuffers& buf) {
    const int rows = img.rows, cols_in = img.cols;
    const int cols_out = w_target, rows_out = h_target;

    const size_t src_bytes = (size_t)rows * cols_in * 3;
    const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;

    if (src_bytes > buf.src_cap || tmp_bytes > buf.tmp_cap || dst_bytes > buf.dst_cap)
        throw std::runtime_error("reduce_image_pinned: image larger than preallocated buffers");

    try {
        // Copy the image into the pinned buffer (copyTo also handles non-continuous Mats)
        cv::Mat h_src_mat(rows, cols_in, CV_8UC3, buf.h_src);
        img.copyTo(h_src_mat);

        cuda_check(cudaMemcpy(buf.d_src, buf.h_src, src_bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

        const dim3 block(32, 8);
        const dim3 grid_h((cols_out + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
        const dim3 grid_v((cols_out + block.x - 1) / block.x, (rows_out + block.y - 1) / block.y);

        reduce_width_parallel_naive<<<grid_h, block>>>(buf.d_src, buf.d_tmp, rows, cols_in, cols_out);
        cuda_check(cudaGetLastError(), "reduce_width_parallel_naive launch");

        reduce_height_parallel_naive<<<grid_v, block>>>(buf.d_tmp, buf.d_dst, rows, rows_out, cols_out);
        cuda_check(cudaGetLastError(), "reduce_height_parallel_naive launch");

        cuda_check(cudaDeviceSynchronize(), "kernel execution");

        cuda_check(cudaMemcpy(buf.h_dst, buf.d_dst, dst_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    } catch (const std::runtime_error& e) {
        std::cerr << "CUDA error: " << e.what() << std::endl;
        throw;
    }

    return cv::Mat(rows_out, cols_out, CV_8UC3, buf.h_dst).clone();
}

std::vector<double> get_pinned_times(const cv::Mat& img, int w_target, int h_target, PinnedBuffers& buf) {
    const int rows = img.rows, cols_in = img.cols;
    const int cols_out = w_target, rows_out = h_target;

    const size_t src_bytes = (size_t)rows * cols_in * 3;
    const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;
    if (src_bytes > buf.src_cap || tmp_bytes > buf.tmp_cap || dst_bytes > buf.dst_cap)
        throw std::runtime_error("get_pinned_times: image larger than preallocated buffers");

    const dim3 block(32, 8);
    const dim3 grid_h((cols_out + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    const dim3 grid_v((cols_out + block.x - 1) / block.x, (rows_out + block.y - 1) / block.y);

    cudaEvent_t ev[5];
    for (int e = 0; e < 5; e++) ev[e] = nullptr;
    std::vector<double> times;

    try {
        for (int e = 0; e < 5; e++)
            cuda_check(cudaEventCreate(&ev[e]), "cudaEventCreate");

        auto t0 = std::chrono::steady_clock::now();
        cv::Mat h_src_mat(rows, cols_in, CV_8UC3, buf.h_src);
        img.copyTo(h_src_mat);
        auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        cuda_check(cudaEventRecord(ev[0]), "cudaEventRecord");
        cuda_check(cudaMemcpy(buf.d_src, buf.h_src, src_bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");
        cuda_check(cudaEventRecord(ev[1]), "cudaEventRecord");

        reduce_width_parallel_naive<<<grid_h, block>>>(buf.d_src, buf.d_tmp, rows, cols_in, cols_out);
        cuda_check(cudaGetLastError(), "reduce_width_parallel_naive launch");
        cuda_check(cudaEventRecord(ev[2]), "cudaEventRecord");

        reduce_height_parallel_naive<<<grid_v, block>>>(buf.d_tmp, buf.d_dst, rows, rows_out, cols_out);
        cuda_check(cudaGetLastError(), "reduce_height_parallel_naive launch");
        cuda_check(cudaEventRecord(ev[3]), "cudaEventRecord");

        cuda_check(cudaMemcpy(buf.h_dst, buf.d_dst, dst_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
        cuda_check(cudaEventRecord(ev[4]), "cudaEventRecord");
        cuda_check(cudaEventSynchronize(ev[4]), "cudaEventSynchronize");

        for (int e = 0; e < 4; e++) {
            float ms = 0.f;
            cuda_check(cudaEventElapsedTime(&ms, ev[e], ev[e + 1]), "cudaEventElapsedTime");
            times.push_back(ms);
        }

        auto t2 = std::chrono::steady_clock::now();
        cv::Mat dst = cv::Mat(rows_out, cols_out, CV_8UC3, buf.h_dst).clone();
        auto t3 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::milli>(t3 - t2).count());
    } catch (const std::runtime_error& e) {
        for (int k = 0; k < 5; k++) if (ev[k]) cudaEventDestroy(ev[k]);
        std::cerr << "CUDA error: " << e.what() << std::endl;
        throw;
    }

    for (int e = 0; e < 5; e++) cudaEventDestroy(ev[e]);
    return times;
}

cv::Mat reduce_image_reused(const cv::Mat& img, int w_target, int h_target, PinnedBuffers& buf) {
    const cv::Mat src = img.isContinuous() ? img : img.clone();
    const int rows = src.rows, cols_in = src.cols;
    const int cols_out = w_target, rows_out = h_target;

    const size_t src_bytes = (size_t)rows * cols_in * 3;
    const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;

    if (src_bytes > buf.src_cap || tmp_bytes > buf.tmp_cap || dst_bytes > buf.dst_cap)
        throw std::runtime_error("reduce_image_reused: image larger than preallocated buffers");

    cv::Mat dst(rows_out, cols_out, CV_8UC3);

    try {
        cuda_check(cudaMemcpy(buf.d_src, src.data, src_bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

        const dim3 block(32, 8);
        const dim3 grid_h((cols_out + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
        const dim3 grid_v((cols_out + block.x - 1) / block.x, (rows_out + block.y - 1) / block.y);

        reduce_width_parallel_naive<<<grid_h, block>>>(buf.d_src, buf.d_tmp, rows, cols_in, cols_out);
        cuda_check(cudaGetLastError(), "reduce_width_parallel_naive launch");

        reduce_height_parallel_naive<<<grid_v, block>>>(buf.d_tmp, buf.d_dst, rows, rows_out, cols_out);
        cuda_check(cudaGetLastError(), "reduce_height_parallel_naive launch");

        cuda_check(cudaDeviceSynchronize(), "kernel execution");

        cuda_check(cudaMemcpy(dst.data, buf.d_dst, dst_bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    } catch (const std::runtime_error& e) {
        std::cerr << "CUDA error: " << e.what() << std::endl;
        throw;
    }

    return dst;
}

std::vector<double> get_naive_kernel_times(const cv::Mat& img, int w_target, int h_target,
                                           int block_w, int block_h) {
    if (block_w * block_h > 1024)
        throw std::runtime_error("Block with more than 1024 threads");

    const cv::Mat src = img.isContinuous() ? img : img.clone();
    const int rows = src.rows, cols_in = src.cols;
    const int cols_out = w_target, rows_out = h_target;

    const size_t src_bytes = (size_t)rows * cols_in * 3;
    const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;

    const dim3 block(block_w, block_h);
    const dim3 grid_h((cols_out + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
    const dim3 grid_v((cols_out + block.x - 1) / block.x, (rows_out + block.y - 1) / block.y);

    unsigned char *d_src = nullptr, *d_dst = nullptr;
    float *d_tmp = nullptr;
    cudaEvent_t ev[3];
    for (int e = 0; e < 3; e++) ev[e] = nullptr;
    std::vector<double> times;

    try {
        cuda_check(cudaMalloc(&d_src, src_bytes), "cudaMalloc src");
        cuda_check(cudaMalloc(&d_tmp, tmp_bytes), "cudaMalloc tmp");
        cuda_check(cudaMalloc(&d_dst, dst_bytes), "cudaMalloc dst");
        for (int e = 0; e < 3; e++)
            cuda_check(cudaEventCreate(&ev[e]), "cudaEventCreate");

        cuda_check(cudaMemcpy(d_src, src.data, src_bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D");

        cuda_check(cudaEventRecord(ev[0]), "cudaEventRecord");
        reduce_width_parallel_naive<<<grid_h, block>>>(d_src, d_tmp, rows, cols_in, cols_out);
        cuda_check(cudaGetLastError(), "reduce_width_parallel_naive launch");
        cuda_check(cudaEventRecord(ev[1]), "cudaEventRecord");

        reduce_height_parallel_naive<<<grid_v, block>>>(d_tmp, d_dst, rows, rows_out, cols_out);
        cuda_check(cudaGetLastError(), "reduce_height_parallel_naive launch");
        cuda_check(cudaEventRecord(ev[2]), "cudaEventRecord");
        cuda_check(cudaEventSynchronize(ev[2]), "cudaEventSynchronize");

        for (int e = 0; e < 2; e++) {
            float ms = 0.f;
            cuda_check(cudaEventElapsedTime(&ms, ev[e], ev[e + 1]), "cudaEventElapsedTime");
            times.push_back(ms);
        }
    } catch (const std::runtime_error& e) {
        for (int k = 0; k < 3; k++) if (ev[k]) cudaEventDestroy(ev[k]);
        cudaFree(d_src); cudaFree(d_tmp); cudaFree(d_dst);
        std::cerr << "CUDA error: " << e.what() << std::endl;
        throw;
    }

    for (int e = 0; e < 3; e++) cudaEventDestroy(ev[e]);
    cudaFree(d_src); cudaFree(d_tmp); cudaFree(d_dst);
    return times;
}

std::vector<cv::Mat> reduce_batch_streams(const std::vector<cv::Mat>& images, int w_target, int h_target,
                                          std::vector<PinnedBuffers>& bufs,
                                          double* copy_ms, double* wait_ms) {
    const int n_streams = (int)bufs.size();
    const int n_images = (int)images.size();
    const int cols_out = w_target, rows_out = h_target;
    const size_t dst_bytes = (size_t)rows_out * cols_out * 3;
    const dim3 block(32, 8);

    std::vector<cudaStream_t> streams(n_streams, nullptr);
    std::vector<int> slot_image(n_streams, -1);   // image currently in flight on each stream
    std::vector<cv::Mat> results(n_images);
    double copy_acc = 0.0, wait_acc = 0.0;        // CPU time in copyTo and in cudaStreamSynchronize, ms

    try {
        for (int s = 0; s < n_streams; s++)
            cuda_check(cudaStreamCreate(&streams[s]), "cudaStreamCreate");

        for (int i = 0; i < n_images; i++) {
            const int s = i % n_streams;
            PinnedBuffers& b = bufs[s];

            auto w0 = std::chrono::steady_clock::now();
            cuda_check(cudaStreamSynchronize(streams[s]), "cudaStreamSynchronize");
            auto w1 = std::chrono::steady_clock::now();
            wait_acc += std::chrono::duration<double, std::milli>(w1 - w0).count();
            if (slot_image[s] >= 0)
                results[slot_image[s]] = cv::Mat(rows_out, cols_out, CV_8UC3, b.h_dst).clone();

            const cv::Mat& img = images[i];
            const int rows = img.rows, cols_in = img.cols;
            const size_t src_bytes = (size_t)rows * cols_in * 3;
            const size_t tmp_bytes = (size_t)rows * cols_out * 3 * sizeof(float);
            if (src_bytes > b.src_cap || tmp_bytes > b.tmp_cap || dst_bytes > b.dst_cap)
                throw std::runtime_error("reduce_batch_streams: image larger than preallocated buffers");

            cv::Mat h_src_mat(rows, cols_in, CV_8UC3, b.h_src);
            auto c0 = std::chrono::steady_clock::now();
            img.copyTo(h_src_mat);
            auto c1 = std::chrono::steady_clock::now();
            copy_acc += std::chrono::duration<double, std::milli>(c1 - c0).count();

            const dim3 grid_h((cols_out + block.x - 1) / block.x, (rows + block.y - 1) / block.y);
            const dim3 grid_v((cols_out + block.x - 1) / block.x, (rows_out + block.y - 1) / block.y);

            cuda_check(cudaMemcpyAsync(b.d_src, b.h_src, src_bytes, cudaMemcpyHostToDevice, streams[s]),
                       "cudaMemcpyAsync H2D");
            reduce_width_parallel_naive<<<grid_h, block, 0, streams[s]>>>(b.d_src, b.d_tmp, rows, cols_in, cols_out);
            cuda_check(cudaGetLastError(), "reduce_width_parallel_naive launch");
            reduce_height_parallel_naive<<<grid_v, block, 0, streams[s]>>>(b.d_tmp, b.d_dst, rows, rows_out, cols_out);
            cuda_check(cudaGetLastError(), "reduce_height_parallel_naive launch");
            cuda_check(cudaMemcpyAsync(b.h_dst, b.d_dst, dst_bytes, cudaMemcpyDeviceToHost, streams[s]),
                       "cudaMemcpyAsync D2H");

            slot_image[s] = i;
        }

        for (int s = 0; s < n_streams; s++) {
            auto w0 = std::chrono::steady_clock::now();
            cuda_check(cudaStreamSynchronize(streams[s]), "cudaStreamSynchronize");
            auto w1 = std::chrono::steady_clock::now();
            wait_acc += std::chrono::duration<double, std::milli>(w1 - w0).count();
            if (slot_image[s] >= 0)
                results[slot_image[s]] = cv::Mat(rows_out, cols_out, CV_8UC3, bufs[s].h_dst).clone();
        }
    } catch (const std::runtime_error& e) {
        for (int s = 0; s < n_streams; s++) if (streams[s]) cudaStreamDestroy(streams[s]);
        std::cerr << "CUDA error: " << e.what() << std::endl;
        throw;
    }

    for (int s = 0; s < n_streams; s++) cudaStreamDestroy(streams[s]);
    if (copy_ms) *copy_ms = copy_acc;
    if (wait_ms) *wait_ms = wait_acc;
    return results;
}