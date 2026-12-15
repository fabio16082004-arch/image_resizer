//
// Created by fbi168 on 13/12/26.
//
#include "img_resizer.h"

AxisTable create_table(int n_in, int n_out) {
    AxisTable table;

    for (int i = 0; i < n_out; i++) {
        int start = i * n_in / n_out;
        int end = ((i + 1) * n_in + n_out - 1) / n_out;
        table.start.push_back(start);
        table.count.push_back(end - start);
        table.offset.push_back((int)table.w.size());

        for (int j = start; j < end; j++) {
            double overlap = std::min((j + 1) * n_out, (i+1) * n_in) - std::max(j * n_out, i * n_in);
            table.w.push_back(overlap / n_in);
        }
    }
    return table;
}

