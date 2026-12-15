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

/* SEQUENTIAL VERSION */
cv::Mat reduce_width(const cv::Mat& img, int w_target);
cv::Mat reduce_height(const cv::Mat& tmp, int h_target);
cv::Mat reduce_image(const cv::Mat& img, int w_target, int h_target);

/* PARALLEL VERSION */
cv::Mat reduce_image_parallel_naive(const cv::Mat& img, int w_target, int h_target);

#endif // IMG_RESIZER_IMG_RESIZER_H