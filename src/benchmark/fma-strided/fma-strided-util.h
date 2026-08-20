#pragma once

#include "../../util.h"


template <typename tpe>
inline void initFmaStrided(tpe *__restrict__ data, size_t nx, size_t stride, int nRep) {
    for (size_t i0 = 0; i0 < nx * stride; ++i0) {
        data[i0] = (tpe)1;
    }
}

template <typename tpe>
inline void checkSolutionFmaStrided(const tpe *__restrict__ data, size_t nx, size_t nIt, size_t stride, int nRep) {
    for (size_t i0 = 0; i0 < nx * stride; ++i0) {
        if ((tpe)((tpe)1) != data[i0]) {
            std::cerr << "FmaStrided check failed for element " << i0 << " (expected " << (tpe)1 << " but got " << data[i0] << ")" << std::endl;
            return;
        }
    }
}
