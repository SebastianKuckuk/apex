#pragma once

#include "../../util.h"


template <typename tpe>
inline void initIncrease(tpe *__restrict__ data, size_t nx) {
    for (size_t i0 = 0; i0 < nx; ++i0) {
        data[i0] = (tpe)i0;
    }
}

template <typename tpe>
inline void checkSolutionIncrease(const tpe *__restrict__ data, size_t nx, size_t nIt) {
    for (size_t i0 = 0; i0 < nx; ++i0) {
        if ((tpe)(i0 + nIt) != data[i0]) {
            std::cerr << "Increase check failed for element " << i0 << " (expected " << i0 + nIt << " but got " << data[i0] << ")" << std::endl;
            return;
        }
    }
}
