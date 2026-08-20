#include <algorithm>
#include <execution>

#include "stencil-3d-util.h"


template <typename tpe>
inline void stencil3D(const tpe *__restrict__ u, tpe *__restrict__ uNew, size_t nx, size_t ny, size_t nz) {
    std::for_each(std::execution::par_unseq, u, u + nx * ny * nz, //
                  [=](const tpe &u_item) {                        //
                      const size_t idx = &u_item - u;
                      const size_t i0 = idx % (nx);
                      const size_t i1 = (idx % (nx * ny)) / (nx);
                      const size_t i2 = (idx) / (nx * ny);
                      if (i0 >= 1 && i0 < nx - 1 && i1 >= 1 && i1 < ny - 1 && i2 >= 1 && i2 < nz - 1) {
                          uNew[i0 + i1 * nx + i2 * nx * ny] = 0.166666666666667 * u[i0 + i1 * nx + i2 * nx * ny + 1] + 0.166666666666667 * u[i0 + i1 * nx + i2 * nx * ny - 1] + 0.166666666666667 * u[i0 + i1 * nx + nx * ny * (i2 + 1)] + 0.166666666666667 * u[i0 + i1 * nx + nx * ny * (i2 - 1)] + 0.166666666666667 * u[i0 + i2 * nx * ny + nx * (i1 + 1)] + 0.166666666666667 * u[i0 + i2 * nx * ny + nx * (i1 - 1)];
                      }
                  });
}

template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 256);
    size_t ny = cla.get<size_t>("ny", 256);
    size_t nz = cla.get<size_t>("nz", 256);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 2);
    size_t nIt = cla.get<size_t>("nIt", 10);
    cla.warnUnreadParameters();

    tpe *u;
    u = new tpe[nx * ny * nz];
    tpe *uNew;
    uNew = new tpe[nx * ny * nz];

    // init
    initStencil3D<tpe>(u, uNew, nx, ny, nz);

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        stencil3D(u, uNew, nx, ny, nz);
        std::swap(u, uNew);
    }

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        stencil3D(u, uNew, nx, ny, nz);
        std::swap(u, uNew);
    }

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx * ny * nz, tpeName, sizeof(tpe) + sizeof(tpe), 11);

    // check solution
    checkSolutionStencil3D<tpe>(u, uNew, nx, ny, nz, nIt + nItWarmUp);

    delete[] u;
    delete[] uNew;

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
