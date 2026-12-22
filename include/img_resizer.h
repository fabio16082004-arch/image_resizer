//
// Created by fbi168 on 09/12/26.
//

#ifndef IMG_RESIZER_IMG_RESIZER_H
#define IMG_RESIZER_IMG_RESIZER_H

#include <opencv2/opencv.hpp>
#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

HD inline float weight(int i, int j, int n_in, int n_out) {
    int overlap = ((j + 1) * n_out < (i + 1) * n_in ? (j + 1) * n_out : (i + 1) * n_in)
        - (j * n_out > i * n_in ? j * n_out : i * n_in);
    return (float)overlap / n_in;
}

struct PinnedBuffers {
    unsigned char* h_src = nullptr;
    unsigned char* h_dst = nullptr;
    unsigned char* d_src = nullptr;
    float* d_tmp = nullptr;
    unsigned char* d_dst = nullptr;
    size_t src_cap = 0, tmp_cap = 0, dst_cap = 0;
};

/* SEQUENTIAL VERSION */
cv::Mat reduce_width(const cv::Mat& img, int w_target);
cv::Mat reduce_height(const cv::Mat& tmp, int h_target);
cv::Mat reduce_image(const cv::Mat& img, int w_target, int h_target);

/* NAIVE PARALLEL VERSION */
cv::Mat reduce_image_parallel_naive(const cv::Mat& img, int w_target, int h_target);

/* WIDTH TILED PARALLEL VERSION */
cv::Mat reduce_image_width_tiled(const cv::Mat& img, const int& w_target, const int& h_target,
                                 const int& TILE_WIDTH, const int& TILE_HEIGHT);


/* FULLY TILE PARALLEL VERSION */
cv::Mat reduce_image_fully_tiled(const cv::Mat& img, const int& w_target, const int& h_target,
                                 const int& TILE_WIDTH, const int& TILE_HEIGHT);

std::vector<double> get_kernel_times(const cv::Mat& img, int w_target, int h_target,
                                     int variant, int tile_w, int tile_h);

/* PINNED MEMORY EXPERIMENT */
PinnedBuffers create_pinned_buffers(int max_rows, int max_cols, int w_target, int h_target);
void free_pinned_buffers(PinnedBuffers& buf);
cv::Mat reduce_image_pinned(const cv::Mat& img, int w_target, int h_target, PinnedBuffers& buf);

std::vector<double> get_pinned_times(const cv::Mat& img, int w_target, int h_target, PinnedBuffers& buf);
cv::Mat reduce_image_reused(const cv::Mat& img, int w_target, int h_target, PinnedBuffers& buf);
std::vector<double> get_naive_kernel_times(const cv::Mat& img, int w_target, int h_target,
                                           int block_w, int block_h);
std::vector<cv::Mat> reduce_batch_streams(const std::vector<cv::Mat>& images, int w_target, int h_target,
                                          std::vector<PinnedBuffers>& bufs,
                                          double* copy_ms = nullptr, double* wait_ms = nullptr);
#endif // IMG_RESIZER_IMG_RESIZER_H