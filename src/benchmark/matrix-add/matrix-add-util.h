#pragma once

#include "../../util.h"


template <typename tpe>
inline void initMatrixAdd(tpe *__restrict__ a, tpe *__restrict__ b, tpe *__restrict__ c, size_t nx, size_t ny) {
    for (size_t i1 = 0; i1 < ny; ++i1) {
        for (size_t i0 = 0; i0 < nx; ++i0) {
            a[i0 + i1 * nx] = (tpe)1;
            b[i0 + i1 * nx] = (tpe)2;
            c[i0 + i1 * nx] = (tpe)0;
        }
    }
}

template <typename tpe>
inline void checkSolutionMatrixAdd(const tpe *__restrict__ a, const tpe *__restrict__ b, const tpe *__restrict__ c, size_t nx, size_t ny, size_t nIt) {
    for (size_t i1 = 0; i1 < ny; ++i1) {
        for (size_t i0 = 0; i0 < nx; ++i0) {
            if ((tpe)(2 * nIt + 1) != a[i0 + i1 * nx]) {
                std::cerr << "MatrixAdd check failed for element " << i0 << ", " << i1 << " (expected " << 2 * nIt + 1 << " but got " << a[i0 + i1 * nx] << ")" << std::endl;
                return;
            }
        }
    }
}
