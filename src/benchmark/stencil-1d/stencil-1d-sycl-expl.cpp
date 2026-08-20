#include "stencil-1d-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void stencil1D(sycl::queue &q, const tpe *__restrict__ u, tpe *__restrict__ uNew, size_t nx) {
    q.submit([&](sycl::handler &h) {
        h.parallel_for(nx - 1, [=](auto i0) {
            if (i0 >= 1 && i0 < nx - 1) {
                uNew[i0] = 0.5 * u[i0 + 1] + 0.5 * u[i0 - 1];
            }
        });
    });
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 64 * 1024 * 1024);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 2);
    size_t nIt = cla.get<size_t>("nIt", 10);
    cla.warnUnreadParameters();

    sycl::queue q(sycl::property::queue::in_order{}); // in-order queue to remove need for waits after each kernel

    tpe *u;
    u = sycl::malloc_host<tpe>(nx, q);
    tpe *uNew;
    uNew = sycl::malloc_host<tpe>(nx, q);

    tpe *d_u;
    d_u = sycl::malloc_device<tpe>(nx, q);
    tpe *d_uNew;
    d_uNew = sycl::malloc_device<tpe>(nx, q);

    // init
    initStencil1D<tpe>(u, uNew, nx);

    q.memcpy(d_u, u, sizeof(tpe) * nx);
    q.wait();
    q.memcpy(d_uNew, uNew, sizeof(tpe) * nx);
    q.wait();

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        stencil1D(q, d_u, d_uNew, nx);
        std::swap(d_u, d_uNew);
    }
    q.wait();

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        stencil1D(q, d_u, d_uNew, nx);
        std::swap(d_u, d_uNew);
    }
    q.wait();

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), 3);

    q.memcpy(u, d_u, sizeof(tpe) * nx);
    q.wait();
    q.memcpy(uNew, d_uNew, sizeof(tpe) * nx);
    q.wait();

    // check solution
    checkSolutionStencil1D<tpe>(u, uNew, nx, nIt + nItWarmUp);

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
