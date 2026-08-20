#pragma once

#include "../../util.h"


void printStats(const std::chrono::duration<double> elapsedSeconds, size_t nIt, size_t nCells) {
    std::cout << "  #cells / #it:  " << nCells << " / " << nIt << "\n";
    std::cout << "  elapsed time:  " << 1e3 * elapsedSeconds.count() << " ms\n";
    std::cout << "  per iteration: " << 1e3 * elapsedSeconds.count() / nIt << " ms\n";
}
