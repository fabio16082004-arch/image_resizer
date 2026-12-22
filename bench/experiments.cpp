//
// Created by fbi168 on 09/12/26.
//
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <fstream>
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
static const std::string DIV2K_DIR = "data/DIV2K_valid_HR";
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

static void check_axis_robustness(int n_in, int n_out, const std::string& axis) {
    std::vector<double> total(n_in, 0.0);
    const double eps = 1e-6;
    const double expected = (double)n_out / n_in;

    for (int i = 0; i < n_out; i++) {
        const int start = i * n_in / n_out;
        const int end = ((i + 1) * n_in + n_out - 1) / n_out;
        for (int k = start; k < end; k++)
            total[k] += weight(i, k, n_in, n_out);
    }

    for (int u = 0; u < n_in; u++) {
        if (total[u] == 0.0)
            throw std::runtime_error(axis + ": input pixel " + std::to_string(u) +
                                     " not covered: total weight equal to 0");

        if (std::abs(total[u] - expected) > eps)
            throw std::runtime_error(axis + ": input pixel " + std::to_string(u) +
                                     " has total weight " + std::to_string(total[u]) +
                                     ", expected " + std::to_string(expected));
    }
}

static void check_robustness(int w, int h, int w_target, int h_target) {
    check_axis_robustness(w, w_target, "Width");
    check_axis_robustness(h, h_target, "Height");
}

void run_robustness() {
    // Full grid on one axis: every pair n_in -> n_out with 1 <= n_out <= n_in <= 500.
    // Automatically covers integer, non-integer, odd, near-1 and large ratios.
    for (int n_in = 1; n_in <= 500; n_in++)
        for (int n_out = 1; n_out <= n_in; n_out++)
            check_axis_robustness(n_in, n_out, "Grid");

    // Even integer ratio (beta = 4): simple case, no fractional weights.
    check_robustness(2040, 1356, 510, 339);

    // Odd integer ratio (beta = 3): the case where OpenCV's bilinear degrades to nearest.
    check_robustness(2040, 1356, 680, 452);

    // Realistic non-integer ratio: CNN pre-processing.
    check_robustness(2040, 1356, 224, 224);

    // Different ratio per axis: checks that width and height are handled independently.
    check_robustness(2040, 1356, 300, 100);

    // Ratio just above 1: almost every input pixel straddles two outputs.
    check_robustness(1000, 1000, 999, 999);

    // Ratio = 1: no reduction, every weight must be 1.
    check_robustness(500, 500, 500, 500);

    // Single-pixel output: one window covering the whole axis.
    check_robustness(2040, 1356, 1, 1);

    std::cout << "Robustness properties verified on all cases" << std::endl;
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

static const int TILE_W = 128, TILE_H = 2;

void run_speedup_versions() {
    std::vector<std::string> files = list_images(DIV2K_DIR, N_PROFILE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    std::vector<cv::Mat> images;
    for (const std::string& file : files) {
        cv::Mat im = cv::imread(file, cv::IMREAD_COLOR);
        if (im.empty())
            throw std::runtime_error("Cannot read image " + file);
        images.push_back(im);
    }

    int max_rows = 0, max_cols = 0;
    for (const cv::Mat& im : images) {
        max_rows = std::max(max_rows, im.rows);
        max_cols = std::max(max_cols, im.cols);
    }
    PinnedBuffers buf = create_pinned_buffers(max_rows, max_cols, PROFILE_W, PROFILE_H);

    std::vector<double> seq_t, naive_t, width_t, fully_t, pinned_t, reused_t;
    double diff_naive = 0.0, diff_width = 0.0, diff_fully = 0.0, diff_pinned = 0.0, diff_reused = 0.0;

    for (const cv::Mat& img : images) {
        cv::Mat ref = reduce_image(img, PROFILE_W, PROFILE_H);
        cv::Mat out_naive = reduce_image_parallel_naive(img, PROFILE_W, PROFILE_H);
        cv::Mat out_width = reduce_image_width_tiled(img, PROFILE_W, PROFILE_H, TILE_W, TILE_H);
        cv::Mat out_fully = reduce_image_fully_tiled(img, PROFILE_W, PROFILE_H, TILE_W, TILE_H);
        cv::Mat out_pinned = reduce_image_pinned(img, PROFILE_W, PROFILE_H, buf);
        cv::Mat out_reused = reduce_image_reused(img, PROFILE_W, PROFILE_H, buf);
        diff_reused = std::max(diff_reused, cv::norm(ref, out_reused, cv::NORM_INF));
        diff_naive = std::max(diff_naive, cv::norm(ref, out_naive, cv::NORM_INF));
        diff_width = std::max(diff_width, cv::norm(ref, out_width, cv::NORM_INF));
        diff_fully = std::max(diff_fully, cv::norm(ref, out_fully, cv::NORM_INF));
        diff_pinned = std::max(diff_pinned, cv::norm(ref, out_pinned, cv::NORM_INF));

        for (int r = 0; r < WARMUP_RUNS; r++) {
            get_time_sequential(img, PROFILE_W, PROFILE_H);
            get_time_parallel_naive(img, PROFILE_W, PROFILE_H);
            get_time_parallel_width_tiled(img, PROFILE_W, PROFILE_H, TILE_W, TILE_H);
            get_time_parallel_fully_tiled(img, PROFILE_W, PROFILE_H, TILE_W, TILE_H);
            get_time_parallel_pinned(img, PROFILE_W, PROFILE_H, buf);
            get_time_parallel_reused(img, PROFILE_W, PROFILE_H, buf);
        }

        for (int r = 0; r < TIMED_RUNS; r++) {
            seq_t.push_back(get_time_sequential(img, PROFILE_W, PROFILE_H));
            fully_t.push_back(get_time_parallel_fully_tiled(img, PROFILE_W, PROFILE_H, TILE_W, TILE_H));
            width_t.push_back(get_time_parallel_width_tiled(img, PROFILE_W, PROFILE_H, TILE_W, TILE_H));
            naive_t.push_back(get_time_parallel_naive(img, PROFILE_W, PROFILE_H));
            pinned_t.push_back(get_time_parallel_pinned(img, PROFILE_W, PROFILE_H, buf));
            reused_t.push_back(get_time_parallel_reused(img, PROFILE_W, PROFILE_H, buf));
        }
    }

    free_pinned_buffers(buf);

    Stats s_seq = compute_stats(seq_t);
    Stats s_naive = compute_stats(naive_t);
    Stats s_width = compute_stats(width_t);
    Stats s_fully = compute_stats(fully_t);
    Stats s_pinned = compute_stats(pinned_t);
    Stats s_reused = compute_stats(reused_t);

       std::cout << "Versions on " << files.size() << " DIV2K images -> " << PROFILE_W << "x" << PROFILE_H
              << " (tile " << TILE_W << "x" << TILE_H << ", " << TIMED_RUNS << " runs each, ms)\n"
              << std::fixed << std::setprecision(2)
              << "  sequential:       " << mean_std(s_seq) << "  median: " << s_seq.median << "\n"
              << "  CUDA naive:       " << mean_std(s_naive) << "  median: " << s_naive.median
              << "  speedup: " << s_seq.mean / s_naive.mean << "x (mean), "
              << s_seq.median / s_naive.median << "x (median)  max diff: " << diff_naive << "\n"
              << "  CUDA width tiled: " << mean_std(s_width) << "  median: " << s_width.median
              << "  speedup: " << s_seq.mean / s_width.mean << "x (mean), "
              << s_seq.median / s_width.median << "x (median)  max diff: " << diff_width << "\n"
              << "  CUDA fully tiled: " << mean_std(s_fully) << "  median: " << s_fully.median
              << "  speedup: " << s_seq.mean / s_fully.mean << "x (mean), "
              << s_seq.median / s_fully.median << "x (median)  max diff: " << diff_fully << "\n"
              << "  CUDA pinned:      " << mean_std(s_pinned) << "  median: " << s_pinned.median
              << "  speedup: " << s_seq.mean / s_pinned.mean << "x (mean), "
              << s_seq.median / s_pinned.median << "x (median)  max diff: " << diff_pinned << "\n"
              << "  CUDA reused:      " << mean_std(s_reused) << "  median: " << s_reused.median
              << "  speedup: " << s_seq.mean / s_reused.mean << "x (mean), "
              << s_seq.median / s_reused.median << "x (median)  max diff: " << diff_reused << "\n"
              << std::defaultfloat;

    fs::create_directories(RESULTS_DIR);
    std::ofstream csv(RESULTS_DIR + "/speedup_versions.csv");
    csv << "version,mean_ms,std_ms,median_ms,speedup_mean,speedup_median,max_diff\n";
    csv << "sequential," << s_seq.mean << "," << s_seq.std << "," << s_seq.median << ",1,1,0\n";
    csv << "naive," << s_naive.mean << "," << s_naive.std << "," << s_naive.median << ","
        << s_seq.mean / s_naive.mean << "," << s_seq.median / s_naive.median << "," << diff_naive << "\n";
    csv << "width_tiled," << s_width.mean << "," << s_width.std << "," << s_width.median << ","
        << s_seq.mean / s_width.mean << "," << s_seq.median / s_width.median << "," << diff_width << "\n";
    csv << "fully_tiled," << s_fully.mean << "," << s_fully.std << "," << s_fully.median << ","
        << s_seq.mean / s_fully.mean << "," << s_seq.median / s_fully.median << "," << diff_fully << "\n";
    csv << "pinned," << s_pinned.mean << "," << s_pinned.std << "," << s_pinned.median << ","
        << s_seq.mean / s_pinned.mean << "," << s_seq.median / s_pinned.median << "," << diff_pinned << "\n";
    csv << "reused," << s_reused.mean << "," << s_reused.std << "," << s_reused.median << ","
        << s_seq.mean / s_reused.mean << "," << s_seq.median / s_reused.median << "," << diff_reused << "\n";

    if (diff_naive > 1.0 || diff_width > 1.0 || diff_fully > 1.0 || diff_pinned > 1.0 || diff_reused > 1.0)
        throw std::runtime_error("A CUDA version differs from sequential (max diff > 1)");
}

void run_tile_shapes(const std::vector<int>& tile_w, const std::vector<int>& tile_h) {
    if (tile_w.size() != tile_h.size() || tile_w.empty())
        throw std::runtime_error("tile_w and tile_h must have the same, non-zero size");

    std::vector<std::string> files = list_images(DIV2K_DIR, N_PROFILE_IMAGES);

    // Load the images once and measure the sequential reference on them.
    std::vector<cv::Mat> imgs;
    std::vector<double> seq_t;
    for (const std::string& file : files) {
        cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
        if (img.empty())
            throw std::runtime_error("Cannot read image " + file);
        for (int r = 0; r < WARMUP_RUNS; r++)
            get_time_sequential(img, PROFILE_W, PROFILE_H);
        for (int r = 0; r < TIMED_RUNS; r++)
            seq_t.push_back(get_time_sequential(img, PROFILE_W, PROFILE_H));
        imgs.push_back(img);
    }
    const double seq_median = compute_stats(seq_t).median;

    fs::create_directories(RESULTS_DIR);
    std::ofstream csv(RESULTS_DIR + "/tile_shapes.csv");
    csv << "tile_w,tile_h,version,median_ms,speedup_median\n";

    std::cout << "Tile shapes on " << files.size() << " DIV2K images -> " << PROFILE_W << "x" << PROFILE_H
              << " (sequential median: " << std::fixed << std::setprecision(2) << seq_median << " ms)\n";

    for (size_t s = 0; s < tile_w.size(); s++) {
        const int tw = tile_w[s], th = tile_h[s];
        std::vector<double> width_t, fully_t;

        for (const cv::Mat& img : imgs) {
            for (int r = 0; r < WARMUP_RUNS; r++) {
                get_time_parallel_width_tiled(img, PROFILE_W, PROFILE_H, tw, th);
                get_time_parallel_fully_tiled(img, PROFILE_W, PROFILE_H, tw, th);
            }
            for (int r = 0; r < TIMED_RUNS; r++) {
                width_t.push_back(get_time_parallel_width_tiled(img, PROFILE_W, PROFILE_H, tw, th));
                fully_t.push_back(get_time_parallel_fully_tiled(img, PROFILE_W, PROFILE_H, tw, th));
            }
        }

        const double w_med = compute_stats(width_t).median;
        const double f_med = compute_stats(fully_t).median;

        std::cout << "  " << tw << "x" << th
                  << "  width tiled: " << w_med << " ms (" << seq_median / w_med << "x)"
                  << "  fully tiled: " << f_med << " ms (" << seq_median / f_med << "x)\n";
        csv << tw << "," << th << ",width_tiled," << w_med << "," << seq_median / w_med << "\n";
        csv << tw << "," << th << ",fully_tiled," << f_med << "," << seq_median / f_med << "\n";
    }
    std::cout << std::defaultfloat;
}

void run_kernel_times(int tile_w, int tile_h) {
    const int N_VARIANTS = 3;
    const std::string names[N_VARIANTS] = {"naive", "width tiled", "fully tiled"};

    std::vector<std::string> files = list_images(DIV2K_DIR, N_PROFILE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    std::vector<cv::Mat> imgs;
    for (const std::string& file : files) {
        cv::Mat img = cv::imread(file, cv::IMREAD_COLOR);
        if (img.empty())
            throw std::runtime_error("Cannot read image " + file);
        imgs.push_back(img);
    }

    fs::create_directories(RESULTS_DIR);
    std::ofstream csv(RESULTS_DIR + "/kernel_times.csv");
    csv << "variant,h2d_ms,kernel_h_us,kernel_v_us,d2h_ms,bw_h_GBs,bw_v_GBs\n";

    std::cout << "Kernel times on " << files.size() << " DIV2K images -> " << PROFILE_W << "x" << PROFILE_H
              << " (tile " << tile_w << "x" << tile_h << ", " << TIMED_RUNS << " runs each, median)\n"
              << std::fixed << std::setprecision(2);

    for (int v = 0; v < N_VARIANTS; v++) {
        std::vector<double> h2d, k_h, k_v, d2h, bw_h, bw_v;

        for (const cv::Mat& img : imgs) {
            const double rows = img.rows, cols_in = img.cols;
            const double bytes_h = rows * cols_in * 3 + rows * PROFILE_W * 3 * sizeof(float);
            const double bytes_v = rows * PROFILE_W * 3 * sizeof(float) + (double)PROFILE_H * PROFILE_W * 3;

            for (int r = 0; r < WARMUP_RUNS; r++)
                get_kernel_times(img, PROFILE_W, PROFILE_H, v, tile_w, tile_h);

            for (int r = 0; r < TIMED_RUNS; r++) {
                std::vector<double> t = get_kernel_times(img, PROFILE_W, PROFILE_H, v, tile_w, tile_h);
                h2d.push_back(t[0]);
                k_h.push_back(t[1]);
                k_v.push_back(t[2]);
                d2h.push_back(t[3]);
                bw_h.push_back(bytes_h / (t[1] * 1e6));
                bw_v.push_back(bytes_v / (t[2] * 1e6));
            }
        }

        const double m_h2d = compute_stats(h2d).median, m_d2h = compute_stats(d2h).median;
        const double m_kh = compute_stats(k_h).median, m_kv = compute_stats(k_v).median;
        const double m_bwh = compute_stats(bw_h).median, m_bwv = compute_stats(bw_v).median;
        const double total = m_h2d + m_kh + m_kv + m_d2h;

        std::cout << "  " << std::left << std::setw(12) << names[v] << std::right
                  << "  H2D: " << m_h2d << " ms"
                  << "  kernel H: " << m_kh * 1000 << " us (" << m_bwh << " GB/s)"
                  << "  kernel V: " << m_kv * 1000 << " us (" << m_bwv << " GB/s)"
                  << "  D2H: " << m_d2h << " ms"
                  << "  kernels: " << 100.0 * (m_kh + m_kv) / total << "% of total\n";

        csv << names[v] << "," << m_h2d << "," << m_kh * 1000 << "," << m_kv * 1000 << ","
            << m_d2h << "," << m_bwh << "," << m_bwv << "\n";
    }
    std::cout << std::defaultfloat;
}

void run_pinned_times() {
    std::vector<std::string> files = list_images(DIV2K_DIR, N_PROFILE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    std::vector<cv::Mat> images;
    for (const std::string& file : files) {
        cv::Mat im = cv::imread(file, cv::IMREAD_COLOR);
        if (im.empty())
            throw std::runtime_error("Cannot read image " + file);
        images.push_back(im);
    }

    int max_rows = 0, max_cols = 0;
    for (const cv::Mat& im : images) {
        max_rows = std::max(max_rows, im.rows);
        max_cols = std::max(max_cols, im.cols);
    }
    PinnedBuffers buf = create_pinned_buffers(max_rows, max_cols, PROFILE_W, PROFILE_H);

    std::vector<double> copy_t, h2d_t, kh_t, kv_t, d2h_t, clone_t;
    std::vector<double> total_t, pipeline_t, h2d_bw;
    std::vector<double> pageable_h2d_t, pageable_bw, seq_t;

    for (const cv::Mat& img : images) {
        const double src_bytes = (double)img.rows * img.cols * 3;

        // Warm-up runs, not measured.
        for (int r = 0; r < WARMUP_RUNS; r++) {
            get_pinned_times(img, PROFILE_W, PROFILE_H, buf);
            get_kernel_times(img, PROFILE_W, PROFILE_H, 0, TILE_W, TILE_H);
            get_time_sequential(img, PROFILE_W, PROFILE_H);
        }

        // Timed runs.
        for (int r = 0; r < TIMED_RUNS; r++) {
            std::vector<double> p = get_pinned_times(img, PROFILE_W, PROFILE_H, buf);
            copy_t.push_back(p[0]);
            h2d_t.push_back(p[1]);
            kh_t.push_back(p[2]);
            kv_t.push_back(p[3]);
            d2h_t.push_back(p[4]);
            clone_t.push_back(p[5]);
            total_t.push_back(p[0] + p[1] + p[2] + p[3] + p[4] + p[5]);
            pipeline_t.push_back(p[1] + p[2] + p[3] + p[4]);      // image already in pinned memory
            h2d_bw.push_back(src_bytes / (p[1] * 1e6));           // GB/s

            std::vector<double> q = get_kernel_times(img, PROFILE_W, PROFILE_H, 0, TILE_W, TILE_H);
            pageable_h2d_t.push_back(q[0]);
            pageable_bw.push_back(src_bytes / (q[0] * 1e6));

            seq_t.push_back(get_time_sequential(img, PROFILE_W, PROFILE_H));
        }
    }

    free_pinned_buffers(buf);

    const double m_copy = compute_stats(copy_t).median;
    const double m_h2d = compute_stats(h2d_t).median;
    const double m_kh = compute_stats(kh_t).median;
    const double m_kv = compute_stats(kv_t).median;
    const double m_d2h = compute_stats(d2h_t).median;
    const double m_clone = compute_stats(clone_t).median;
    const double m_total = compute_stats(total_t).median;
    const double m_pipe = compute_stats(pipeline_t).median;
    const double m_bw = compute_stats(h2d_bw).median;
    const double m_pg_h2d = compute_stats(pageable_h2d_t).median;
    const double m_pg_bw = compute_stats(pageable_bw).median;
    const double m_seq = compute_stats(seq_t).median;

    std::cout << "Pinned version phases on " << files.size() << " DIV2K images -> "
              << PROFILE_W << "x" << PROFILE_H << " (" << TIMED_RUNS << " runs each, median)\n"
              << std::fixed << std::setprecision(3)
              << "  copyTo (host):   " << m_copy << " ms (" << 100.0 * m_copy / m_total << "%)\n"
              << "  H2D pinned:      " << m_h2d << " ms (" << 100.0 * m_h2d / m_total << "%)  "
              << std::setprecision(2) << m_bw << " GB/s\n" << std::setprecision(3)
              << "  kernel H:        " << m_kh * 1000.0 << " us\n"
              << "  kernel V:        " << m_kv * 1000.0 << " us\n"
              << "  D2H pinned:      " << m_d2h << " ms\n"
              << "  clone (host):    " << m_clone << " ms\n"
              << "  total:           " << m_total << " ms\n"
              << "  H2D pageable:    " << m_pg_h2d << " ms  "
              << std::setprecision(2) << m_pg_bw << " GB/s\n"
              << "  sequential:      " << m_seq << " ms\n"
              << "  speedup end-to-end (with copyTo):    " << m_seq / m_total << "x\n"
              << "  speedup pipeline (image in pinned):  " << m_seq / m_pipe << "x\n"
              << std::defaultfloat;

    fs::create_directories(RESULTS_DIR);
    std::ofstream csv(RESULTS_DIR + "/pinned_times.csv");
    csv << "phase,median_ms\n";
    csv << "copyTo," << m_copy << "\n";
    csv << "h2d_pinned," << m_h2d << "\n";
    csv << "kernel_h," << m_kh << "\n";
    csv << "kernel_v," << m_kv << "\n";
    csv << "d2h_pinned," << m_d2h << "\n";
    csv << "clone," << m_clone << "\n";
    csv << "total," << m_total << "\n";
    csv << "pipeline," << m_pipe << "\n";
    csv << "h2d_pageable," << m_pg_h2d << "\n";
    csv << "sequential," << m_seq << "\n";
    csv << "h2d_pinned_gbps," << m_bw << "\n";
    csv << "h2d_pageable_gbps," << m_pg_bw << "\n";
}

cv::Mat make_square(const cv::Mat& img, int n) {
    const int side = std::min(img.rows, img.cols);
    const cv::Rect roi((img.cols - side) / 2, (img.rows - side) / 2, side, side);
    cv::Mat out;
    const int interp = (n < side) ? cv::INTER_AREA : cv::INTER_LINEAR;
    cv::resize(img(roi), out, cv::Size(n, n), 0, 0, interp);
    return out;
}

int N_SIZE_IMAGES = 20;

static double median_or_nan(const std::vector<double>& v) {
    return v.empty() ? NAN : compute_stats(v).median;
}

void run_diff_img_sizes(const std::vector<int>& sizes) {
    std::vector<std::string> files = list_images(DIV2K_DIR, N_SIZE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    std::vector<cv::Mat> images;
    for (const std::string& file : files) {
        cv::Mat im = cv::imread(file, cv::IMREAD_COLOR);
        if (im.empty())
            throw std::runtime_error("Cannot read image " + file);
        images.push_back(im);
    }

    fs::create_directories(RESULTS_DIR);
    std::ofstream csv(RESULTS_DIR + "/size_scaling.csv");
    csv << "size,megapixels,seq_ms,width_ms,fully_ms,reused_ms,"
           "speedup_width,speedup_fully,speedup_reused,"
           "kernel_naive_us,kernel_width_us,kernel_fully_us,"
           "speedup_kernel_naive,speedup_kernel_width,speedup_kernel_fully\n";

    std::cout << "Size scaling on " << images.size() << " DIV2K images -> " << PROFILE_W << "x" << PROFILE_H
              << " (tile " << TILE_W << "x" << TILE_H << ", " << TIMED_RUNS << " runs each, median)\n";

    const size_t sh_limit = 48 * 1024;

    for (int n : sizes) {
        const int max_span_col = (TILE_W * n + PROFILE_W - 1) / PROFILE_W + 1;
        const int max_span_row = (TILE_H * n + PROFILE_H - 1) / PROFILE_H + 1;
        const size_t sh_h = (size_t)max_span_col * 3 * TILE_H;
        const size_t sh_v = (size_t)max_span_row * TILE_W * 3 * sizeof(float);
        const bool width_ok = sh_h <= sh_limit;
        const bool fully_ok = width_ok && sh_v <= sh_limit;

        std::vector<cv::Mat> squares;
        for (const cv::Mat& img : images)
            squares.push_back(make_square(img, n));

        PinnedBuffers buf = create_pinned_buffers(n, n, PROFILE_W, PROFILE_H);

        std::vector<double> seq_t, width_t, fully_t, reused_t;
        std::vector<double> kn_t, kw_t, kf_t;   // kernel H + kernel V, in ms

        for (const cv::Mat& sq : squares) {

            for (int r = 0; r < WARMUP_RUNS; r++) {
                get_time_sequential(sq, PROFILE_W, PROFILE_H);
                if (width_ok) get_time_parallel_width_tiled(sq, PROFILE_W, PROFILE_H, TILE_W, TILE_H);
                if (fully_ok) get_time_parallel_fully_tiled(sq, PROFILE_W, PROFILE_H, TILE_W, TILE_H);
                get_time_parallel_reused(sq, PROFILE_W, PROFILE_H, buf);
            }

            for (int r = 0; r < TIMED_RUNS; r++) {
                seq_t.push_back(get_time_sequential(sq, PROFILE_W, PROFILE_H));

                // End-to-end: the order of the CUDA versions rotates at every run.
                for (int v = 0; v < 3; v++) {
                    const int version = (v + r) % 3;
                    if (version == 0 && width_ok)
                        width_t.push_back(get_time_parallel_width_tiled(sq, PROFILE_W, PROFILE_H, TILE_W, TILE_H));
                    else if (version == 1 && fully_ok)
                        fully_t.push_back(get_time_parallel_fully_tiled(sq, PROFILE_W, PROFILE_H, TILE_W, TILE_H));
                    else if (version == 2)
                        reused_t.push_back(get_time_parallel_reused(sq, PROFILE_W, PROFILE_H, buf));
                }

                // Kernels only: [H2D, kernel H, kernel V, D2H]
                std::vector<double> q = get_kernel_times(sq, PROFILE_W, PROFILE_H, 0, TILE_W, TILE_H);
                kn_t.push_back(q[1] + q[2]);
                if (width_ok) {
                    q = get_kernel_times(sq, PROFILE_W, PROFILE_H, 1, TILE_W, TILE_H);
                    kw_t.push_back(q[1] + q[2]);
                }
                if (fully_ok) {
                    q = get_kernel_times(sq, PROFILE_W, PROFILE_H, 2, TILE_W, TILE_H);
                    kf_t.push_back(q[1] + q[2]);
                }
            }
        }

        free_pinned_buffers(buf);

        const double m_seq = median_or_nan(seq_t);
        const double m_width = median_or_nan(width_t);
        const double m_fully = median_or_nan(fully_t);
        const double m_reused = median_or_nan(reused_t);
        const double m_kn = median_or_nan(kn_t);   // ms
        const double m_kw = median_or_nan(kw_t);
        const double m_kf = median_or_nan(kf_t);
        const double mpix = (double)n * n / 1e6;

        std::cout << std::fixed << std::setprecision(2)
                  << "  " << n << "x" << n << " (" << mpix << " MP)  sequential: " << m_seq << " ms\n"
                  << "    end-to-end  width tiled: " << m_width << " ms (" << m_seq / m_width << "x)"
                  << "  fully tiled: " << m_fully << " ms (" << m_seq / m_fully << "x)"
                  << "  reused: " << m_reused << " ms (" << m_seq / m_reused << "x)\n"
                  << "    kernels     naive: " << m_kn * 1000.0 << " us (" << m_seq / m_kn << "x)"
                  << "  width tiled: " << m_kw * 1000.0 << " us (" << m_seq / m_kw << "x)"
                  << "  fully tiled: " << m_kf * 1000.0 << " us (" << m_seq / m_kf << "x)"
                  << (fully_ok ? "" : "  [fully tiled skipped: shared memory > 48 KB]") << "\n"
                  << std::defaultfloat;

        csv << n << "," << mpix << "," << m_seq << "," << m_width << "," << m_fully << ","
            << m_reused << "," << m_seq / m_width << "," << m_seq / m_fully << ","
            << m_seq / m_reused << ","
            << m_kn * 1000.0 << "," << m_kw * 1000.0 << "," << m_kf * 1000.0 << ","
            << m_seq / m_kn << "," << m_seq / m_kw << "," << m_seq / m_kf << "\n";
    }
}

void run_block_sizes(const std::vector<int>& block_w, const std::vector<int>& block_h) {
    if (block_w.size() != block_h.size())
        throw std::runtime_error("block_w and block_h must have the same size");

    std::vector<std::string> files = list_images(DIV2K_DIR, N_PROFILE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    std::vector<cv::Mat> images;
    for (const std::string& file : files) {
        cv::Mat im = cv::imread(file, cv::IMREAD_COLOR);
        if (im.empty())
            throw std::runtime_error("Cannot read image " + file);
        images.push_back(im);
    }

    fs::create_directories(RESULTS_DIR);
    std::ofstream csv(RESULTS_DIR + "/block_sizes.csv");
    csv << "block_w,block_h,threads,kernel_h_us,kernel_v_us,kernels_us\n";

    std::cout << "Naive kernels with different block shapes on " << images.size() << " DIV2K images -> "
              << PROFILE_W << "x" << PROFILE_H << " (" << TIMED_RUNS << " runs each, median)\n";

    for (size_t s = 0; s < block_w.size(); s++) {
        const int bw = block_w[s], bh = block_h[s];
        std::vector<double> kh_t, kv_t;

        for (const cv::Mat& img : images) {
            for (int r = 0; r < WARMUP_RUNS; r++)
                get_naive_kernel_times(img, PROFILE_W, PROFILE_H, bw, bh);

            for (int r = 0; r < TIMED_RUNS; r++) {
                std::vector<double> q = get_naive_kernel_times(img, PROFILE_W, PROFILE_H, bw, bh);
                kh_t.push_back(q[0]);
                kv_t.push_back(q[1]);
            }
        }

        const double m_kh = compute_stats(kh_t).median * 1000.0;   // us
        const double m_kv = compute_stats(kv_t).median * 1000.0;

        std::cout << std::fixed << std::setprecision(2)
                  << "  " << std::setw(3) << bw << "x" << std::setw(2) << bh
                  << " (" << std::setw(4) << bw * bh << " threads)"
                  << "  kernel H: " << m_kh << " us"
                  << "  kernel V: " << m_kv << " us"
                  << "  total: " << m_kh + m_kv << " us\n"
                  << std::defaultfloat;

        csv << bw << "," << bh << "," << bw * bh << ","
            << m_kh << "," << m_kv << "," << m_kh + m_kv << "\n";
    }
}

void run_reduction_factor(int n, const std::vector<int>& outputs) {
    std::vector<std::string> files = list_images(DIV2K_DIR, N_SIZE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    std::vector<cv::Mat> squares;
    for (const std::string& file : files) {
        cv::Mat im = cv::imread(file, cv::IMREAD_COLOR);
        if (im.empty())
            throw std::runtime_error("Cannot read image " + file);
        squares.push_back(make_square(im, n));
    }

    // Tile candidates for the tiled horizontal kernel, from the largest to the smallest.
    const std::vector<int> cand_w = {128, 128, 64, 32};
    const std::vector<int> cand_h = {2, 1, 1, 1};
    const size_t sh_limit = 48 * 1024;

    fs::create_directories(RESULTS_DIR);
    std::ofstream csv(RESULTS_DIR + "/reduction_factor.csv");
    csv << "input,output,factor,tile_w,tile_h,"
           "naive_h_us,tiled_h_us,naive_v_us,tiled_v_us,ratio_h,max_diff\n";

    std::cout << "Reduction factor on " << squares.size() << " images " << n << "x" << n
              << " (" << TIMED_RUNS << " runs each, median)\n";

    for (int out : outputs) {
        // Largest tile whose shared memory fits in 48 KB (same formula as the host functions).
        int tw = 0, th = 0;
        for (size_t c = 0; c < cand_w.size(); c++) {
            const int max_span_col = (cand_w[c] * n + out - 1) / out + 1;
            const size_t sh_h = (size_t)max_span_col * 3 * cand_h[c];
            if (sh_h <= sh_limit) {
                tw = cand_w[c];
                th = cand_h[c];
                break;
            }
        }
        if (tw == 0) {
            std::cout << "  output " << out << ": no tile fits in 48 KB, skipped\n";
            continue;
        }

        std::vector<double> nh_t, nv_t, th_t, tv_t;

        for (const cv::Mat& sq : squares) {

            // Warm-up runs, not measured.
            for (int r = 0; r < WARMUP_RUNS; r++) {
                get_kernel_times(sq, out, out, 0, tw, th);
                get_kernel_times(sq, out, out, 1, tw, th);
            }

            // Timed runs: [H2D, kernel H, kernel V, D2H]
            for (int r = 0; r < TIMED_RUNS; r++) {
                std::vector<double> q = get_kernel_times(sq, out, out, 0, tw, th);
                nh_t.push_back(q[1]);
                nv_t.push_back(q[2]);
                q = get_kernel_times(sq, out, out, 1, tw, th);
                th_t.push_back(q[1]);
                tv_t.push_back(q[2]);
            }
        }

        const double m_nh = compute_stats(nh_t).median * 1000.0;   // us
        const double m_nv = compute_stats(nv_t).median * 1000.0;
        const double m_th = compute_stats(th_t).median * 1000.0;
        const double m_tv = compute_stats(tv_t).median * 1000.0;
        const double factor = (double)n / out;

        std::cout << std::fixed << std::setprecision(2)
                  << "  " << n << " -> " << out << " (factor " << factor << ", tile " << tw << "x" << th << ")"
                  << "  kernel H naive: " << m_nh << " us  tiled: " << m_th << " us"
                  << "  (naive/tiled: " << m_nh / m_th << "x)"
                  << "  kernel V: " << m_nv << " / " << m_tv << " us"
                  << "\n"
                  << std::defaultfloat;

        csv << n << "," << out << "," << factor << "," << tw << "," << th << ","
            << m_nh << "," << m_th << "," << m_nv << "," << m_tv << ","
            << m_nh / m_th << "\n";
    }
}

void run_streams(const std::vector<int>& n_streams) {
    std::vector<std::string> files = list_images(DIV2K_DIR, N_PROFILE_IMAGES);
    if (files.empty())
        throw std::runtime_error("No images found in " + DIV2K_DIR);

    std::vector<cv::Mat> images;
    for (const std::string& file : files) {
        cv::Mat im = cv::imread(file, cv::IMREAD_COLOR);
        if (im.empty())
            throw std::runtime_error("Cannot read image " + file);
        images.push_back(im);
    }

    int max_rows = 0, max_cols = 0;
    for (const cv::Mat& im : images) {
        max_rows = std::max(max_rows, im.rows);
        max_cols = std::max(max_cols, im.cols);
    }
    const double n_img = (double)images.size();

    // Buffers allocated once, outside the measurements: one set for reused,
    // and one set per stream for every stream count.
    PinnedBuffers buf_reused = create_pinned_buffers(max_rows, max_cols, PROFILE_W, PROFILE_H);
    std::vector<std::vector<PinnedBuffers>> bufs(n_streams.size());
    for (size_t k = 0; k < n_streams.size(); k++)
        for (int s = 0; s < n_streams[k]; s++)
            bufs[k].push_back(create_pinned_buffers(max_rows, max_cols, PROFILE_W, PROFILE_H));

    for (int r = 0; r < WARMUP_RUNS; r++) {
        get_time_batch_sequential(images, PROFILE_W, PROFILE_H);
        get_time_batch_reused(images, PROFILE_W, PROFILE_H, buf_reused);
        for (size_t k = 0; k < n_streams.size(); k++)
            get_time_batch_streams(images, PROFILE_W, PROFILE_H, bufs[k]);
    }

    std::vector<double> seq_t, reused_t;
    std::vector<std::vector<double>> streams_t(n_streams.size());
    for (int r = 0; r < TIMED_RUNS; r++) {
        seq_t.push_back(get_time_batch_sequential(images, PROFILE_W, PROFILE_H));
        reused_t.push_back(get_time_batch_reused(images, PROFILE_W, PROFILE_H, buf_reused));
        for (size_t k = 0; k < n_streams.size(); k++)
            streams_t[k].push_back(get_time_batch_streams(images, PROFILE_W, PROFILE_H, bufs[k]));
    }

    std::vector<double> copy_med(n_streams.size()), wait_med(n_streams.size());
    for (size_t k = 0; k < n_streams.size(); k++) {
        std::vector<double> c_t, w_t;
        for (int r = 0; r < TIMED_RUNS; r++) {
            double c = 0.0, w = 0.0;
            reduce_batch_streams(images, PROFILE_W, PROFILE_H, bufs[k], &c, &w);
            c_t.push_back(c / n_img);
            w_t.push_back(w / n_img);
        }
        copy_med[k] = compute_stats(c_t).median;
        wait_med[k] = compute_stats(w_t).median;
    }

    free_pinned_buffers(buf_reused);
    for (size_t k = 0; k < bufs.size(); k++)
        for (size_t s = 0; s < bufs[k].size(); s++)
            free_pinned_buffers(bufs[k][s]);

    const double m_seq = compute_stats(seq_t).median;
    const double m_reused = compute_stats(reused_t).median;

    fs::create_directories(RESULTS_DIR);
    std::ofstream csv(RESULTS_DIR + "/streams.csv");
    csv << "version,n_streams,batch_ms,per_image_ms,images_per_s,speedup_vs_seq,speedup_vs_reused,"
           "copy_ms_per_image,wait_ms_per_image,max_diff\n";

    std::cout << "Batch of " << images.size() << " DIV2K images -> " << PROFILE_W << "x" << PROFILE_H
              << " (" << TIMED_RUNS << " runs, median of the batch time)\n"
              << std::fixed << std::setprecision(3)
              << "  sequential:   " << m_seq / n_img << " ms/image  ("
              << std::setprecision(1) << 1000.0 * n_img / m_seq << " images/s)\n"
              << std::setprecision(3)
              << "  CUDA reused:  " << m_reused / n_img << " ms/image  ("
              << std::setprecision(1) << 1000.0 * n_img / m_reused << " images/s)  speedup vs seq: "
              << std::setprecision(2) << m_seq / m_reused << "x\n";

    csv << "sequential,0," << m_seq << "," << m_seq / n_img << "," << 1000.0 * n_img / m_seq << ",1,"
        << m_reused / m_seq << ",,,0\n";
    csv << "reused,0," << m_reused << "," << m_reused / n_img << "," << 1000.0 * n_img / m_reused << ","
        << m_seq / m_reused << ",1,,,1\n";

    for (size_t k = 0; k < n_streams.size(); k++) {
        const double m = compute_stats(streams_t[k]).median;
        std::cout << std::setprecision(3)
                  << "  " << std::setw(2) << n_streams[k] << " stream(s): " << m / n_img << " ms/image  ("
                  << std::setprecision(1) << 1000.0 * n_img / m << " images/s)  speedup vs seq: "
                  << std::setprecision(2) << m_seq / m << "x  vs reused: " << m_reused / m << "x"
                  << std::setprecision(3) << "  copyTo: " << copy_med[k] << " ms  wait: " << wait_med[k] << " ms"
                  << std::setprecision(2) << "\n";

        csv << "streams," << n_streams[k] << "," << m << "," << m / n_img << "," << 1000.0 * n_img / m << ","
            << m_seq / m << "," << m_reused / m << "," << copy_med[k] << "," << wait_med[k] << "\n";
    }
    std::cout << std::defaultfloat;
}