#include "matrix-add-util.h"


template <typename tpe>
inline void matrixAdd(const tpe *__restrict__ a, const tpe *__restrict__ b, tpe *__restrict__ c, size_t nx, size_t ny) {
#pragma omp target teams distribute parallel for collapse(2)
    for (size_t i1 = 0; i1 < ny; ++i1) {
        for (size_t i0 = 0; i0 < nx; ++i0) {
            c[i0 + i1 * nx] = a[i0 + i1 * nx] + b[i0 + i1 * nx];
        }
    }
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 4096);
    size_t ny = cla.get<size_t>("ny", 4096);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 2);
    size_t nIt = cla.get<size_t>("nIt", 10);
    cla.warnUnreadParameters();

    tpe *a;
    a = new tpe[nx * ny];
    tpe *b;
    b = new tpe[nx * ny];
    tpe *c;
    c = new tpe[nx * ny];

    // init
    initMatrixAdd<tpe>(a, b, c, nx, ny);

#pragma omp target enter data map(to : a[0 : nx * ny])
#pragma omp target enter data map(to : b[0 : nx * ny])
#pragma omp target enter data map(to : c[0 : nx * ny])

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        matrixAdd(a, b, c, nx, ny);
        std::swap(c, a);
    }

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        matrixAdd(a, b, c, nx, ny);
        std::swap(c, a);
    }

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx * ny, tpeName, sizeof(tpe) + sizeof(tpe) + sizeof(tpe), 1);

#pragma omp target exit data map(from : a[0 : nx * ny])
#pragma omp target exit data map(from : b[0 : nx * ny])
#pragma omp target exit data map(from : c[0 : nx * ny])

    // check solution
    checkSolutionMatrixAdd<tpe>(a, b, c, nx, ny, nIt + nItWarmUp);

    delete[] a;
    delete[] b;
    delete[] c;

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
