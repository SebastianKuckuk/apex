#include "matrix-add-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void matrixAdd(sycl::queue &q, sycl::buffer<tpe> &b_a, sycl::buffer<tpe> &b_b, sycl::buffer<tpe> &b_c, size_t nx, size_t ny) {
    q.submit([&](sycl::handler &h) {
        auto a = b_a.get_access(h, sycl::read_only);
        auto b = b_b.get_access(h, sycl::read_only);
        auto c = b_c.get_access(h, sycl::write_only);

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
    a = new tpe[nx * ny];
    tpe *b;
    b = new tpe[nx * ny];
    tpe *c;
    c = new tpe[nx * ny];

    // init
    initMatrixAdd<tpe>(a, b, c, nx, ny);

    {
        sycl::buffer b_a(a, sycl::range(nx * ny));
        sycl::buffer b_b(b, sycl::range(nx * ny));
        sycl::buffer b_c(c, sycl::range(nx * ny));

        // warm-up
        for (size_t i = 0; i < nItWarmUp; ++i) {
            matrixAdd(q, b_a, b_b, b_c, nx, ny);
            std::swap(b_c, b_a);
        }
        q.wait();

        // measurement
        auto start = std::chrono::steady_clock::now();

        for (size_t i = 0; i < nIt; ++i) {
            matrixAdd(q, b_a, b_b, b_c, nx, ny);
            std::swap(b_c, b_a);
        }
        q.wait();

        auto end = std::chrono::steady_clock::now();

        printStats<tpe>(end - start, nIt, nx * ny, tpeName, sizeof(tpe) + sizeof(tpe) + sizeof(tpe), 1);
    } // implicit D-H copy of destroyed buffers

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
