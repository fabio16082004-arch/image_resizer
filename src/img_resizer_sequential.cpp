//
// Created by fbi168 on 09/12/26.
//
#include "img_resizer.h"

cv::Mat reduce_width(const cv::Mat& img, int w_target) {
    const int n_in = img.cols, n_out = w_target;
    cv::Mat tmp(img.rows, n_out, CV_32FC3);

    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < n_out; j++) {
            const int start = j * n_in / n_out;
            const int end = ((j + 1) * n_in + n_out - 1) / n_out;

            cv::Vec3f acc(0.f, 0.f, 0.f);
            for (int k = start; k < end; k++) {
                const float w = weight(j, k, n_in, n_out);
                const cv::Vec3b& p = img.at<cv::Vec3b>(i, k);
                acc[0] += w * p[0];
                acc[1] += w * p[1];
                acc[2] += w * p[2];
            }
            tmp.at<cv::Vec3f>(i, j) = acc;
        }
    }
    return tmp;
}

cv::Mat reduce_height(const cv::Mat& tmp, int h_target) {
    const int n_in = tmp.rows, n_out = h_target;
    cv::Mat dst(n_out, tmp.cols, CV_8UC3);

    for (int i = 0; i < n_out; i++) {
        const int start = i * n_in / n_out;
        const int end = ((i + 1) * n_in + n_out - 1) / n_out;

        for (int c = 0; c < tmp.cols; c++) {
            cv::Vec3f acc(0.f, 0.f, 0.f);
            for (int k = start; k < end; k++) {
                const float w = weight(i, k, n_in, n_out);
                acc += w * tmp.at<cv::Vec3f>(k, c);
            }
            dst.at<cv::Vec3b>(i, c) = cv::Vec3b(cv::saturate_cast<uchar>(acc[0]),
                                                cv::saturate_cast<uchar>(acc[1]),
                                                cv::saturate_cast<uchar>(acc[2]));
        }
    }
    return dst;
}

cv::Mat reduce_image(const cv::Mat& img, int w_target, int h_target) {
    cv::Mat tmp = reduce_width(img, w_target);
    return reduce_height(tmp, h_target);
}