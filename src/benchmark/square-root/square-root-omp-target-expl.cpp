#include "square-root-util.h"


template <typename tpe>
inline void squareRoot(const tpe *__restrict__ src, tpe *__restrict__ dest, size_t nx, int nRep) {
#pragma omp target teams distribute parallel for
    for (size_t i0 = 0; i0 < nx; ++i0) {
        tpe acc = src[i0];

        for (int r = 0; r < nRep; ++r)
            acc = sqrt(acc);

        dest[i0] = acc;
    }
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 64);
    int nRep = cla.get<int>("nRep", 64 * 1024);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 1);
    size_t nIt = cla.get<size_t>("nIt", 2);
    cla.warnUnreadParameters();

    tpe *dest;
    dest = new tpe[nx];
    tpe *src;
    src = new tpe[nx];

    // init
    initSquareRoot<tpe>(dest, src, nx, nRep);

#pragma omp target enter data map(to : dest[0 : nx])
#pragma omp target enter data map(to : src[0 : nx])

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        squareRoot(src, dest, nx, nRep);
        std::swap(src, dest);
    }

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        squareRoot(src, dest, nx, nRep);
        std::swap(src, dest);
    }

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), nRep);

#pragma omp target exit data map(from : dest[0 : nx])
#pragma omp target exit data map(from : src[0 : nx])

    // check solution
    checkSolutionSquareRoot<tpe>(dest, src, nx, nIt + nItWarmUp, nRep);

    delete[] dest;
    delete[] src;

    return 0;
}


int main(int argc, char *argv[]) {
    const CLA cla(argc, argv);
    const std::string tpeName = cla.get<std::string>("type", "double");

    if ("int" == tpeName)
        return realMain<int>(cla);
    if ("long" == tpeName)
        return realMain<long>(cla);
    if ("float" == tpeName)
        return realMain<float>(cla);
    if ("double" == tpeName)
        return realMain<double>(cla);

    std::cout << "Invalid type specification (" << tpeName << "); supported types are" << std::endl;
    std::cout << "  int, long, float, double" << std::endl;
    return -1;
}
