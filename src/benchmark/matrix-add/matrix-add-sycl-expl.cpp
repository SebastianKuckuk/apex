#include "matrix-add-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void matrixAdd(sycl::queue &q, const tpe *__restrict__ a, const tpe *__restrict__ b, tpe *__restrict__ c, size_t nx, size_t ny) {
    q.submit([&](sycl::handler &h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(ceilToMultipleOf(ny, 16), ceilToMultipleOf(nx, 16)), sycl::range<2>(16, 16)), [=](sycl::nd_item<2> item) {
            const auto i0 = item.get_global_id(1);
            const auto i1 = item.get_global_id(0);

            if (i0 < nx && i1 < ny) {
                c[i0 + i1 * nx] = a[i0 + i1 * nx] + b[i0 + i1 * nx];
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

    tpe *a;
    a = sycl::malloc_host<tpe>(nx * ny, q);
    tpe *b;
    b = sycl::malloc_host<tpe>(nx * ny, q);
    tpe *c;
    c = sycl::malloc_host<tpe>(nx * ny, q);

    tpe *d_a;
    d_a = sycl::malloc_device<tpe>(nx * ny, q);
    tpe *d_b;
    d_b = sycl::malloc_device<tpe>(nx * ny, q);
    tpe *d_c;
    d_c = sycl::malloc_device<tpe>(nx * ny, q);

    // init
    initMatrixAdd<tpe>(a, b, c, nx, ny);

    q.memcpy(d_a, a, sizeof(tpe) * nx * ny);
    q.wait();
    q.memcpy(d_b, b, sizeof(tpe) * nx * ny);
    q.wait();
    q.memcpy(d_c, c, sizeof(tpe) * nx * ny);
    q.wait();

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        matrixAdd(q, d_a, d_b, d_c, nx, ny);
        std::swap(d_c, d_a);
    }
    q.wait();

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        matrixAdd(q, d_a, d_b, d_c, nx, ny);
        std::swap(d_c, d_a);
    }
    q.wait();

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx * ny, tpeName, sizeof(tpe) + sizeof(tpe) + sizeof(tpe), 1);

    q.memcpy(a, d_a, sizeof(tpe) * nx * ny);
    q.wait();
    q.memcpy(b, d_b, sizeof(tpe) * nx * ny);
    q.wait();
    q.memcpy(c, d_c, sizeof(tpe) * nx * ny);
    q.wait();

    // check solution
    checkSolutionMatrixAdd<tpe>(a, b, c, nx, ny, nIt + nItWarmUp);

    sycl::free(d_a, q);
    sycl::free(d_b, q);
    sycl::free(d_c, q);

    sycl::free(a, q);
    sycl::free(b, q);
    sycl::free(c, q);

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
