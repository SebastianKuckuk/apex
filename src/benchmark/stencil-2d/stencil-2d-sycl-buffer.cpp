#include "stencil-2d-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void stencil2D(sycl::queue &q, sycl::buffer<tpe> &b_u, sycl::buffer<tpe> &b_uNew, size_t nx, size_t ny) {
    q.submit([&](sycl::handler &h) {
        auto u = b_u.get_access(h, sycl::read_only);
        auto uNew = b_uNew.get_access(h, sycl::write_only);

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
    u = new tpe[nx * ny];
    tpe *uNew;
    uNew = new tpe[nx * ny];

    // init
    initStencil2D<tpe>(u, uNew, nx, ny);

    {
        sycl::buffer b_u(u, sycl::range(nx * ny));
        sycl::buffer b_uNew(uNew, sycl::range(nx * ny));

        // warm-up
        for (size_t i = 0; i < nItWarmUp; ++i) {
            stencil2D(q, b_u, b_uNew, nx, ny);
            std::swap(b_u, b_uNew);
        }
        q.wait();

        // measurement
        auto start = std::chrono::steady_clock::now();

        for (size_t i = 0; i < nIt; ++i) {
            stencil2D(q, b_u, b_uNew, nx, ny);
            std::swap(b_u, b_uNew);
        }
        q.wait();

        auto end = std::chrono::steady_clock::now();

        printStats<tpe>(end - start, nIt, nx * ny, tpeName, sizeof(tpe) + sizeof(tpe), 7);
    } // implicit D-H copy of destroyed buffers

    // check solution
    checkSolutionStencil2D<tpe>(u, uNew, nx, ny, nIt + nItWarmUp);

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
