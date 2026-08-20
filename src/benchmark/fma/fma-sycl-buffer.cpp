#include "fma-util.h"

#include "../../sycl-util.h"


template <typename tpe>
inline void fma(sycl::queue &q, sycl::buffer<tpe> &b_data, size_t nx, int nRep) {
    q.submit([&](sycl::handler &h) {
        auto data = b_data.get_access(h, sycl::write_only);

        h.parallel_for(nx, [=](auto i0) {
            if (i0 < nx) {
                tpe a = (tpe)0.5, b = (tpe)1;
                // dummy op to prevent compiler from solving loop analytically
                if (1 == nx) {
                    auto tmp = b;
                    b = a;
                    a = tmp;
                }

                tpe acc = data[i0];

                for (int r = 0; r < nRep; ++r)
                    acc = a * acc + b;

                // dummy check to prevent compiler from eliminating loop
                if ((tpe)0 == acc)
                    data[i0] = acc;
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

    tpe *data;
    data = new tpe[nx];

    // init
    initFma<tpe>(data, nx, nRep);

    {
        sycl::buffer b_data(data, sycl::range(nx));

        // warm-up
        for (size_t i = 0; i < nItWarmUp; ++i) {
            fma(q, b_data, nx, nRep);
        }
        q.wait();

        // measurement
        auto start = std::chrono::steady_clock::now();

        for (size_t i = 0; i < nIt; ++i) {
            fma(q, b_data, nx, nRep);
        }
        q.wait();

        auto end = std::chrono::steady_clock::now();

        printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe), 2 * nRep);
    } // implicit D-H copy of destroyed buffers

    // check solution
    checkSolutionFma<tpe>(data, nx, nIt + nItWarmUp, nRep);

    delete[] data;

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
