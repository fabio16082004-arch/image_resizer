#include <vector>
#include <cmath>
//
// Created by fbi168 on 09/12/26.
//
#include "img_resizer.h"
AxisTable create_table(int n_in, int n_out) {
    AxisTable table;

    for (int i = 0; i < n_out; i++) {
        int start = i * n_in / n_out;
        int end = ((i + 1) * n_in + n_out - 1) / n_out;
        table.start.push_back(start);
        table.count.push_back(end - start);
        table.offset.push_back((int)table.w.size());

        for (int j = start; j < end; j++) {
            double overlap = std::min((j + 1) * n_out, (i+1) * n_in) - std::max(j * n_out, i * n_in);
            table.w.push_back(overlap / n_in);
        }
    }
    return table;
}

cv::Mat reduce_width(const cv::Mat& img, const AxisTable& t) {
    int n_out = (int)t.start.size();
    cv::Mat tmp(img.rows, n_out, CV_32FC3);
    for (int i = 0; i < img.rows; i++) {
        for (int j = 0; j < n_out; j++) {
            for (int c = 0; c < 3; c++) {
                float acc = 0.f;
                for (int k = 0; k < t.count[j]; k++)
                        acc += t.w[t.offset[j] + k] * img.at<cv::Vec3b>(i, t.start[j] + k)[c];
                tmp.at<cv::Vec3f>(i, j)[c] = acc;
            }
        }
    }
    return tmp;
}

cv::Mat get_reduced_image(const cv::Mat& tmp, const AxisTable& t) {
    int m_out = (int)t.start.size();
    cv::Mat dst(m_out, tmp.cols, CV_8UC3);
    for (int i = 0; i < m_out; i++) {
        for (int j = 0; j < tmp.cols; j++) {
            for (int c = 0; c < 3; c++) {
                float acc = 0.f;
                for (int k = 0; k < t.count[i]; k++)
                    acc += t.w[t.offset[i] + k] * tmp.at<cv::Vec3f>(t.start[i] + k, j)[c];
                dst.at<cv::Vec3b>(i, j)[c] = cv::saturate_cast<uchar>(acc);
            }
        }
    }
    return dst;
}

cv::Mat reduce_image(const cv::Mat& img, int w_target, int h_target) {
    AxisTable R = create_table(img.cols, w_target);
    AxisTable L = create_table(img.rows, h_target);

    cv::Mat tmp = reduce_width(img, R);
    cv::Mat dst = get_reduced_image(tmp, L);
    return dst;
}