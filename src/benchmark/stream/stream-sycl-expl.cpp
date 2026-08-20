#include "stream-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void stream(sycl::queue &q, const tpe *__restrict__ src, tpe *__restrict__ dest, size_t nx) {
    q.submit([&](sycl::handler &h) {
        h.parallel_for(nx, [=](auto i0) {
            if (i0 < nx) {
                dest[i0] = src[i0] + 1;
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

    tpe *dest;
    dest = sycl::malloc_host<tpe>(nx, q);
    tpe *src;
    src = sycl::malloc_host<tpe>(nx, q);

    tpe *d_dest;
    d_dest = sycl::malloc_device<tpe>(nx, q);
    tpe *d_src;
    d_src = sycl::malloc_device<tpe>(nx, q);

    // init
    initStream<tpe>(dest, src, nx);

    q.memcpy(d_dest, dest, sizeof(tpe) * nx);
    q.wait();
    q.memcpy(d_src, src, sizeof(tpe) * nx);
    q.wait();

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        stream(q, d_src, d_dest, nx);
        std::swap(d_src, d_dest);
    }
    q.wait();

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        stream(q, d_src, d_dest, nx);
        std::swap(d_src, d_dest);
    }
    q.wait();

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), 1);

    q.memcpy(dest, d_dest, sizeof(tpe) * nx);
    q.wait();
    q.memcpy(src, d_src, sizeof(tpe) * nx);
    q.wait();

    // check solution
    checkSolutionStream<tpe>(dest, src, nx, nIt + nItWarmUp);

    sycl::free(d_dest, q);
    sycl::free(d_src, q);

    sycl::free(dest, q);
    sycl::free(src, q);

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
