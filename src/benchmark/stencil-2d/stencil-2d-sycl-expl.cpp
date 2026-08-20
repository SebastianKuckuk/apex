#include "stencil-2d-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void stencil2D(sycl::queue &q, const tpe *__restrict__ u, tpe *__restrict__ uNew, size_t nx, size_t ny) {
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(ceilToMultipleOf(ny - 1, 16), ceilToMultipleOf(nx - 1, 16)), sycl::range<2>(16, 16)), [=](sycl::nd_item<2> item) {
            const auto i0 = item.get_global_id(1);
            const auto i1 = item.get_global_id(0);

            if (i0 >= 1 && i0 < nx - 1 && i1 >= 1 && i1 < ny - 1) {
                uNew[i0 + i1 * nx] = 0.25 * u[i0 + i1 * nx + 1] + 0.25 * u[i0 + i1 * nx - 1] + 0.25 * u[i0 + nx * (i1 + 1)] + 0.25 * u[i0 + nx * (i1 - 1)];
            }
        });
    });
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 4096);
    size_t ny = cla.get<size_t>("ny", 4096);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 2);
    size_t nIt = cla.get<size_t>("nIt", 10);
    cla.warnUnreadParameters();

    sycl::queue q(sycl::property::queue::in_order{}); // in-order queue to remove need for waits after each kernel

    tpe *u;
    u = sycl::malloc_host<tpe>(nx * ny, q);
    tpe *uNew;
    uNew = sycl::malloc_host<tpe>(nx * ny, q);

    tpe *d_u;
    d_u = sycl::malloc_device<tpe>(nx * ny, q);
    tpe *d_uNew;
    d_uNew = sycl::malloc_device<tpe>(nx * ny, q);

    // init
    initStencil2D<tpe>(u, uNew, nx, ny);

    q.memcpy(d_u, u, sizeof(tpe) * nx * ny);
    q.wait();
    q.memcpy(d_uNew, uNew, sizeof(tpe) * nx * ny);
    q.wait();

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        stencil2D(q, d_u, d_uNew, nx, ny);
        std::swap(d_u, d_uNew);
    }
    q.wait();

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        stencil2D(q, d_u, d_uNew, nx, ny);
        std::swap(d_u, d_uNew);
    }
    q.wait();

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx * ny, tpeName, sizeof(tpe) + sizeof(tpe), 7);

    q.memcpy(u, d_u, sizeof(tpe) * nx * ny);
    q.wait();
    q.memcpy(uNew, d_uNew, sizeof(tpe) * nx * ny);
    q.wait();

    // check solution
    checkSolutionStencil2D<tpe>(u, uNew, nx, ny, nIt + nItWarmUp);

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
