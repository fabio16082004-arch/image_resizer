#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "bench/experiments.h"

const std::vector<std::string> EXPERIMENTS = {
    "speedup_naive", "profile_phases"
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
    if (name == "profile_phases") {
        run_profile_phases();
    }else if (name == "speedup_naive") {
        run_speedup_naive();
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