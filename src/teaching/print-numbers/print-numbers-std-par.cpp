#include <algorithm>
#include <execution>


#include "print-numbers-util.h"


inline void printNumbers(size_t nx) {
    int* ptr = 0;
    std::for_each(std::execution::par_unseq, ptr, ptr + nx,
                  [=](const auto &p) {
                        size_t i0 = &p - ptr;
                        printf("%ld\n", i0);
                  });
}


int main(int argc, char *argv[]) {
    const CLA cla(argc, argv);

    size_t nx = cla.get<size_t>("nx", 10);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 0);
    size_t nIt = cla.get<size_t>("nIt", 1);
    cla.warnUnreadParameters();

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        printNumbers(nx);
    }

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        printNumbers(nx);
    }

    auto end = std::chrono::steady_clock::now();

    printStats(end - start, nIt, nx);

    return 0;
}
