#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "bench/experiments.h"

const std::vector<std::string> EXPERIMENTS = {
    "all", "run_robustness", "speedup_naive", "profile_phases",
    "speedup_versions", "tile_shapes", "kernel_times", "pinned_times",
    "diff_img_sizes", "block_sizes", "reduction_factor", "streams"
};

bool is_valid(const std::string& name) {
    if (name == "all") return true;
    for (const std::string& e : EXPERIMENTS)
        if (e == name) return true;
    return false;
}

void print_usage(const char* program) {
    std::cerr << "Usage: " << program << " <experiment> [<experiment> ...]\n"
              << "Experiments: all";
    for (const std::string& e : EXPERIMENTS) std::cerr << ", " << e;
    std::cerr << "\n";
}

void run_experiment(const std::string& name) {
    if (name == "run_robustness") {
        run_robustness();
    }else if (name == "profile_phases") {
        run_profile_phases();
    }else if (name == "speedup_naive") {
        run_speedup_naive();
    }else if (name == "speedup_versions") {
        run_speedup_versions();
    } else if (name == "tile_shapes") {
        const std::vector<int> tile_w = {256, 128, 64, 32, 16};
        const std::vector<int> tile_h = {1, 2, 4, 8, 16};
        run_tile_shapes(tile_w, tile_h);
    } else if (name == "kernel_times") {
        run_kernel_times(128, 2);
    } else if (name == "pinned_times") {
        run_pinned_times();
    } else if (name == "diff_img_sizes") {
        run_diff_img_sizes({256, 512, 1024, 2048, 4096, 8192});
    } else if (name == "block_sizes") {
        const std::vector<int> bw = {32, 32, 32, 32, 64, 128, 256, 16, 8};
        const std::vector<int> bh = { 4, 8, 16, 32, 4, 2, 1, 16, 32};
        run_block_sizes(bw, bh);
    } else if (name == "reduction_factor") {
        run_reduction_factor(8192, {448, 224, 112, 56});
    } else if (name == "streams") {
        run_streams({1, 2, 3, 4, 8});
    } else {
        std::cerr << "Experiment not implemented: " << name << "\n";
    }
}

int main(int argc, char* argv[]) {

    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    std::vector<std::string> requested;
    for (int i = 1; i < argc; i++) {
        std::string name = argv[i];
        if (!is_valid(name)) {
            std::cerr << "Unknown experiment: " << name << "\n";
            print_usage(argv[0]);
            return 1;
        }
        if (name == "all") requested.insert(requested.end(), EXPERIMENTS.begin(), EXPERIMENTS.end());
        else requested.push_back(name);
    }

    for (const std::string& name : requested) {
        try {
            run_experiment(name);
        } catch (const std::exception& e) {
            std::cerr << "[" << name << "] FAILED: " << e.what() << "\n";
            return 1;
        }
    }

    return 0;

}