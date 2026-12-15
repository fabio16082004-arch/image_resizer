//
// Created by fbi168 on 09/12/26.
//
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "experiments.h"
#include "benchmark.h"
static const int N_PROFILE_IMAGES = 100;
static const int WARMUP_RUNS = 2;
static const int TIMED_RUNS = 10;
static const int PROFILE_W = 224, PROFILE_H = 224;
namespace fs = std::filesystem;
static const std::string DIV2K_DIR = "archive_div2k/DIV2K_valid_HR";
static const std::string RESULTS_DIR = "results";

static std::vector<std::string> list_images(const std::string& dir, int n) {
    std::vector<std::string> files;
    for (const auto& entry : fs::directory_iterator(dir)) {
        std::string ext = entry.path().extension().string();
        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg")
            files.push_back(entry.path().string());
    }
    std::sort(files.begin(), files.end());
    if ((int)files.size() > n) files.resize(n);
    return files;
}

void run_profile_phases() {
    std::vector<std::string> files = list_images(DIV2K_DIR, N_PROFILE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    // One vector per phase, collecting all timed runs on all images.
    std::vector<double> tables, width, height, total;

    for (const std::string& file : files) {
        cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
        if (img.empty())
            throw std::runtime_error("Cannot read image " + file);

        // Warm-up runs, not measured.
        for (int r = 0; r < WARMUP_RUNS; r++)
            get_time_sequential_separated(img, PROFILE_W, PROFILE_H);

        for (int r = 0; r < TIMED_RUNS; r++) {
            std::vector<double> t = get_time_sequential_separated(img, PROFILE_W, PROFILE_H);
            tables.push_back(t[0]);
            width.push_back(t[1]);
            height.push_back(t[2]);
            total.push_back(t[0] + t[1] + t[2]);
        }
    }

    Stats s_tables = compute_stats(tables);
    Stats s_width = compute_stats(width);
    Stats s_height = compute_stats(height);
    Stats s_total = compute_stats(total);

    std::cout << "Sequential phases on " << files.size() << " DIV2K images -> "
              << PROFILE_W << "x" << PROFILE_H << " (" << TIMED_RUNS << " runs each, ms)\n"
              << std::fixed << std::setprecision(1)
              << "  tables:          " << mean_std(s_tables)
              << "  (" << 100.0 * s_tables.mean / s_total.mean << "%)\n"
              << "  horizontal pass: " << mean_std(s_width)
              << "  (" << 100.0 * s_width.mean / s_total.mean << "%)\n"
              << "  vertical pass:   " << mean_std(s_height)
              << "  (" << 100.0 * s_height.mean / s_total.mean << "%)\n"
              << "  total:           " << mean_std(s_total)
              << "  median: " << s_total.median << std::defaultfloat << std::endl;
}

void run_speedup_naive() {
    std::vector<std::string> files = list_images(DIV2K_DIR, N_PROFILE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    std::vector<double> seq_times, par_times;
    double max_diff = 0.0;

    for (const std::string& file : files) {
        cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
        if (img.empty())
            throw std::runtime_error("Cannot read image " + file);

        // Correctness: the CUDA output must match the sequential one (max diff <= 1).
        cv::Mat seq = reduce_image(img, PROFILE_W, PROFILE_H);
        cv::Mat par = reduce_image_parallel_naive(img, PROFILE_W, PROFILE_H);
        max_diff = std::max(max_diff, cv::norm(seq, par, cv::NORM_INF));

        // Warm-up runs, not measured (the first CUDA call also initializes the context).
        for (int r = 0; r < WARMUP_RUNS; r++) {
            get_time_sequential(img, PROFILE_W, PROFILE_H);
            get_time_parallel_naive(img, PROFILE_W, PROFILE_H);
        }

        for (int r = 0; r < TIMED_RUNS; r++) {
            seq_times.push_back(get_time_sequential(img, PROFILE_W, PROFILE_H));
            par_times.push_back(get_time_parallel_naive(img, PROFILE_W, PROFILE_H));
        }
    }

    Stats s_seq = compute_stats(seq_times);
    Stats s_par = compute_stats(par_times);

    std::cout << "Sequential vs CUDA naive on " << files.size() << " DIV2K images -> "
              << PROFILE_W << "x" << PROFILE_H << " (" << TIMED_RUNS << " runs each, ms)\n"
              << std::fixed << std::setprecision(2)
              << "  sequential: " << mean_std(s_seq) << "  median: " << s_seq.median << "\n"
              << "  CUDA naive: " << mean_std(s_par) << "  median: " << s_par.median << "\n"
              << "  speedup (mean):   " << s_seq.mean / s_par.mean << "x\n"
              << "  speedup (median): " << s_seq.median / s_par.median << "x\n"
              << "  max diff vs sequential: " << max_diff << std::defaultfloat << std::endl;

    if (max_diff > 1.0)
        throw std::runtime_error("CUDA output differs from sequential (max diff > 1)");
}