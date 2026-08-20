#include <Kokkos_Core.hpp>

#include "fma-util.h"


template <typename tpe>
inline void fma(Kokkos::View<tpe *> &data, size_t nx, int nRep) {
    Kokkos::parallel_for(                //
        Kokkos::RangePolicy<>(0, nx),    //
        KOKKOS_LAMBDA(const size_t i0) { //
            tpe a = (tpe)0.5, b = (tpe)1;
            // dummy op to prevent compiler from solving loop analytically
            if (1 == nx) {
                auto tmp = b;
                b = a;
                a = tmp;
            }

            tpe acc = data(i0);

            for (int r = 0; r < nRep; ++r)
                acc = a * acc + b;

            // dummy check to prevent compiler from eliminating loop
            if ((tpe)0 == acc)
                data(i0) = acc;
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

    int c = 1;
    Kokkos::initialize(c, cla.argv);
    {
        Kokkos::View<tpe *> data("data", nx);

        auto h_data = Kokkos::create_mirror_view(data);

        // init
        initFma(h_data.data(), nx, nRep);

        Kokkos::deep_copy(data, h_data);

        // warm-up
        for (size_t i = 0; i < nItWarmUp; ++i) {
            fma(data, nx, nRep);
        }
        Kokkos::fence();

        // measurement
        auto start = std::chrono::steady_clock::now();

        for (size_t i = 0; i < nIt; ++i) {
            fma(data, nx, nRep);
        }
        Kokkos::fence();

        auto end = std::chrono::steady_clock::now();

        printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe), 2 * nRep);

        Kokkos::deep_copy(h_data, data);

        // check solution
        checkSolutionFma(h_data.data(), nx, nIt + nItWarmUp, nRep);
    }
    Kokkos::finalize();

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
