#include "square-root-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void squareRoot(sycl::queue &q, sycl::buffer<tpe> &b_src, sycl::buffer<tpe> &b_dest, size_t nx, int nRep) {
    q.submit([&](sycl::handler &h) {
        auto dest = b_dest.get_access(h, sycl::write_only);
        auto src = b_src.get_access(h, sycl::read_only);

        h.parallel_for(nx, [=](auto i0) {
            if (i0 < nx) {
                tpe acc = src[i0];

                for (int r = 0; r < nRep; ++r)
                    acc = sqrt(acc);

                dest[i0] = acc;
            }
        });
    });
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 64);
    int nRep = cla.get<int>("nRep", 64 * 1024);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 1);
    size_t nIt = cla.get<size_t>("nIt", 2);
    cla.warnUnreadParameters();

    sycl::queue q(sycl::property::queue::in_order{}); // in-order queue to remove need for waits after each kernel

    tpe *dest;
    dest = new tpe[nx];
    tpe *src;
    src = new tpe[nx];

    // init
    initSquareRoot<tpe>(dest, src, nx, nRep);

    {
        sycl::buffer b_dest(dest, sycl::range(nx));
        sycl::buffer b_src(src, sycl::range(nx));

        // warm-up
        for (size_t i = 0; i < nItWarmUp; ++i) {
            squareRoot(q, b_src, b_dest, nx, nRep);
            std::swap(b_src, b_dest);
        }
        q.wait();

        // measurement
        auto start = std::chrono::steady_clock::now();

        for (size_t i = 0; i < nIt; ++i) {
            squareRoot(q, b_src, b_dest, nx, nRep);
            std::swap(b_src, b_dest);
        }
        q.wait();

        auto end = std::chrono::steady_clock::now();

        printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), nRep);
    } // implicit D-H copy of destroyed buffers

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
