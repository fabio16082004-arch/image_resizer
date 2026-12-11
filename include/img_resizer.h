//
// Created by fbi168 on 09/12/26.
//

#ifndef IMG_RESIZER_IMG_RESIZER_H
#define IMG_RESIZER_IMG_RESIZER_H

#endif //IMG_RESIZER_IMG_RESIZER_H

#include <vector>
#include <opencv2/opencv.hpp>

struct AxisTable {
    std::vector<int> start, count, offset;
    std::vector<double> w;
};

/*SEQUENTIAL VERSION*/
AxisTable create_table(int n_in, int n_out);
cv::Mat reduce_width(const cv::Mat& img, const AxisTable& t);
cv::Mat get_reduced_image(const cv::Mat& tmp, const AxisTable& t);
cv::Mat reduce_image(const cv::Mat& img, int w_target, int h_target);

/*PARALLEL VERSION*/



