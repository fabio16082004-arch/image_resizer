//
// Created by fbi168 on 09/12/26.
//

#ifndef IMG_RESIZER_EXPERIMENTS_H
#define IMG_RESIZER_EXPERIMENTS_H

#endif //
#include "img_resizer.h"

void run_robustness();
void run_profile_phases();
void run_speedup_naive();
void run_speedup_versions();
void run_tile_shapes(const std::vector<int>& tile_w, const std::vector<int>& tile_h);
void run_kernel_times(int tile_w, int tile_h);
void run_pinned_times();
void run_diff_img_sizes(const std::vector<int>& sizes);
void run_block_sizes(const std::vector<int>& block_w, const std::vector<int>& block_h);
void run_reduction_factor(int n, const std::vector<int>& outputs);
void run_streams(const std::vector<int>& n_streams);