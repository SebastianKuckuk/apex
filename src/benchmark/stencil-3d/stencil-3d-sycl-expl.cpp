#include "stencil-3d-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void stencil3D(sycl::queue &q, const tpe *__restrict__ u, tpe *__restrict__ uNew, size_t nx, size_t ny, size_t nz) {
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<3>(sycl::range<3>(ceilToMultipleOf(nz - 1, 4), ceilToMultipleOf(ny - 1, 4), ceilToMultipleOf(nx - 1, 16)), sycl::range<3>(4, 4, 16)), [=](sycl::nd_item<3> item) {
            const auto i0 = item.get_global_id(2);
            const auto i1 = item.get_global_id(1);
            const auto i2 = item.get_global_id(0);

            if (i0 >= 1 && i0 < nx - 1 && i1 >= 1 && i1 < ny - 1 && i2 >= 1 && i2 < nz - 1) {
                uNew[i0 + i1 * nx + i2 * nx * ny] = 0.166666666666667 * u[i0 + i1 * nx + i2 * nx * ny + 1] + 0.166666666666667 * u[i0 + i1 * nx + i2 * nx * ny - 1] + 0.166666666666667 * u[i0 + i1 * nx + nx * ny * (i2 + 1)] + 0.166666666666667 * u[i0 + i1 * nx + nx * ny * (i2 - 1)] + 0.166666666666667 * u[i0 + i2 * nx * ny + nx * (i1 + 1)] + 0.166666666666667 * u[i0 + i2 * nx * ny + nx * (i1 - 1)];
            }
        });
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

    sycl::queue q(sycl::property::queue::in_order{}); // in-order queue to remove need for waits after each kernel

    tpe *u;
    u = sycl::malloc_host<tpe>(nx * ny * nz, q);
    tpe *uNew;
    uNew = sycl::malloc_host<tpe>(nx * ny * nz, q);

    tpe *d_u;
    d_u = sycl::malloc_device<tpe>(nx * ny * nz, q);
    tpe *d_uNew;
    d_uNew = sycl::malloc_device<tpe>(nx * ny * nz, q);

    // init
    initStencil3D<tpe>(u, uNew, nx, ny, nz);

    q.memcpy(d_u, u, sizeof(tpe) * nx * ny * nz);
    q.wait();
    q.memcpy(d_uNew, uNew, sizeof(tpe) * nx * ny * nz);
    q.wait();

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        stencil3D(q, d_u, d_uNew, nx, ny, nz);
        std::swap(d_u, d_uNew);
    }
    q.wait();

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        stencil3D(q, d_u, d_uNew, nx, ny, nz);
        std::swap(d_u, d_uNew);
    }
    q.wait();

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx * ny * nz, tpeName, sizeof(tpe) + sizeof(tpe), 11);

    q.memcpy(u, d_u, sizeof(tpe) * nx * ny * nz);
    q.wait();
    q.memcpy(uNew, d_uNew, sizeof(tpe) * nx * ny * nz);
    q.wait();

    // check solution
    checkSolutionStencil3D<tpe>(u, uNew, nx, ny, nz, nIt + nItWarmUp);

    sycl::free(d_u, q);
    sycl::free(d_uNew, q);

    sycl::free(u, q);
    sycl::free(uNew, q);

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
