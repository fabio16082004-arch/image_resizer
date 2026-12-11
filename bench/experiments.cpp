//
// Created by fbi168 on 09/12/26.
//
#include "experiments.h"
#include <opencv2/opencv.hpp>
//ROBUSTNESS
static void check_axis_robustness(const AxisTable& t, int n_in, const std::string& axis) {
    std::vector<double> total(n_in);
    const double eps = 1e-9;
    const double expected = (double)t.start.size() / n_in;

    for (int i = 0; i < (int)t.start.size(); i++) {
        for (int j = 0; j < t.count[i]; j++) {
            total[t.start[i] + j] += t.w[t.offset[i] + j];
        }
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
    AxisTable R = create_table(w, w_target);
    AxisTable L = create_table(h, h_target);

    check_axis_robustness(R, w, "Width");
    check_axis_robustness(L, h, "Height");
}

void run_robustness() {
    for (int n_in = 1; n_in <= 500; n_in++)
        for (int n_out = 1; n_out <= n_in; n_out++)
            check_axis_robustness(create_table(n_in, n_out), n_in, "Grid");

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

//ATTACKS

