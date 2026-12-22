//
// Timing functions and statistics used by the experiments.
//

#include <cmath>
#include <algorithm>
#include <numeric>
#include <chrono>
#include <sstream>
#include <iomanip>
#include "img_resizer.h"
#include "benchmark.h"

Stats compute_stats(std::vector<double> v) {
    Stats s;
    if (v.empty()) return s;

    std::sort(v.begin(), v.end());
    s.min = v.front();
    s.max = v.back();
    s.median = v[v.size() / 2];
    s.mean = std::accumulate(v.begin(), v.end(), 0.0) / v.size();

    double sq = 0.0;
    for (double x : v) sq += (x - s.mean) * (x - s.mean);
    s.std = (v.size() > 1) ? std::sqrt(sq / (v.size() - 1)) : 0.0;
    return s;
}

std::string mean_std(const Stats& s) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2) << s.mean << " ± " << s.std;
    return os.str();
}

// Times of the three phases: [0] weight tables, [1] horizontal pass, [2] vertical pass.
std::vector<double> get_time_sequential_separated(const cv::Mat& img, const int& w_target, const int& h_target) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat tmp = reduce_width(img, w_target);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    cv::Mat dst = reduce_height(tmp, h_target);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_sequential(const cv::Mat& img, const int& w_target, const int& h_target) {
    auto t0 = std::chrono::steady_clock::now();
    cv::Mat dst = reduce_image(img, w_target, h_target);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

std::vector<double> get_time_sequential_parallel_naive(const cv::Mat& img, const int& w_target, const int& h_target) {
    std::vector<double> times;

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat tmp = reduce_width(img, w_target);
    auto t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    t0 = std::chrono::steady_clock::now();
    cv::Mat dst = reduce_height(tmp, h_target);
    t1 = std::chrono::steady_clock::now();
    times.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

    return times;
}

double get_time_parallel_naive(const cv::Mat& img, const int& w_target, const int& h_target) {
    auto t0 = std::chrono::steady_clock::now();
    cv::Mat dst = reduce_image_parallel_naive(img, w_target, h_target);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double get_time_parallel_width_tiled(const cv::Mat& img, const int& w_target, const int& h_target,
    const int &TILE_WIDTH, const int &TILE_HEIGHT) {

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat dst = reduce_image_width_tiled(img, w_target, h_target, TILE_WIDTH, TILE_HEIGHT);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double get_time_parallel_fully_tiled(const cv::Mat& img, const int& w_target, const int& h_target,
    const int &TILE_WIDTH, const int &TILE_HEIGHT) {

    auto t0 = std::chrono::steady_clock::now();
    cv::Mat dst = reduce_image_fully_tiled(img, w_target, h_target, TILE_WIDTH, TILE_HEIGHT);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double get_time_parallel_pinned(const cv::Mat& img, const int& w_target, const int& h_target,
                                PinnedBuffers& buf) {
    auto t0 = std::chrono::steady_clock::now();
    cv::Mat dst = reduce_image_pinned(img, w_target, h_target, buf);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double get_time_parallel_reused(const cv::Mat& img, const int& w_target, const int& h_target,
                                PinnedBuffers& buf) {
    auto t0 = std::chrono::steady_clock::now();
    cv::Mat dst = reduce_image_reused(img, w_target, h_target, buf);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

// Total time to resize the whole batch, in ms.
double get_time_batch_sequential(const std::vector<cv::Mat>& images, const int& w_target, const int& h_target) {
    auto t0 = std::chrono::steady_clock::now();
    for (const cv::Mat& img : images) {
        cv::Mat dst = reduce_image(img, w_target, h_target);
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double get_time_batch_reused(const std::vector<cv::Mat>& images, const int& w_target, const int& h_target,
                             PinnedBuffers& buf) {
    auto t0 = std::chrono::steady_clock::now();
    for (const cv::Mat& img : images) {
        cv::Mat dst = reduce_image_reused(img, w_target, h_target, buf);
    }
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

double get_time_batch_streams(const std::vector<cv::Mat>& images, const int& w_target, const int& h_target,
                              std::vector<PinnedBuffers>& bufs) {
    auto t0 = std::chrono::steady_clock::now();
    std::vector<cv::Mat> dst = reduce_batch_streams(images, w_target, h_target, bufs);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}