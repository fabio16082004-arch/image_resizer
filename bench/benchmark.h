//
// Created by fbi168 on 11/12/26.
//

#ifndef IMG_RESIZER_BENCHMARK_H
#define IMG_RESIZER_BENCHMARK_H

#endif //IMG_RESIZER_BENCHMARK_H

#pragma once

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

struct Stats {
    double min = 0.0;
    double max = 0.0;
    double median = 0.0;
    double mean = 0.0;
    double std = 0.0;
};

Stats compute_stats(std::vector<double> v);
std::string mean_std(const Stats& s);

std::vector<double> get_time_sequential_separated(const cv::Mat& img, const int& w_target, const int& h_target);
double get_time_sequential(const cv::Mat& img, const int& w_target, const int& h_target);
double get_time_parallel_naive(const cv::Mat& img, const int& w_target, const int& h_target);
double get_time_parallel_width_tiled(const cv::Mat& img, const int& w_target, const int& h_target,
    const int &TILE_WIDTH, const int &TILE_HEIGHT);
double get_time_parallel_fully_tiled(const cv::Mat& img, const int& w_target, const int& h_target,
    const int &TILE_WIDTH, const int &TILE_HEIGHT);
double get_time_parallel_pinned(const cv::Mat& img, const int& w_target, const int& h_target,
                                PinnedBuffers& buf);
double get_time_parallel_reused(const cv::Mat& img, const int& w_target, const int& h_target,
                                PinnedBuffers& buf);

double get_time_batch_sequential(const std::vector<cv::Mat>& images, const int& w_target, const int& h_target);
double get_time_batch_reused(const std::vector<cv::Mat>& images, const int& w_target, const int& h_target, PinnedBuffers& buf);
double get_time_batch_streams(const std::vector<cv::Mat>& images, const int& w_target, const int& h_target,
                              std::vector<PinnedBuffers>& bufs);

