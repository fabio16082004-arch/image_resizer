//
// Created by fbi168 on 09/12/26.
//

#ifndef IMG_RESIZER_EXPERIMENTS_H
#define IMG_RESIZER_EXPERIMENTS_H

#endif //
#include "img_resizer.h"

//ROBUSTNESS
static void check_axis_robustness(const AxisTable& t, int n_in, const std::string& axis);
static void check_robustness(int w, int h, int w_target, int h_target);
void run_robustness();