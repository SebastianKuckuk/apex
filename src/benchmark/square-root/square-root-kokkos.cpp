#include <Kokkos_Core.hpp>

#include "square-root-util.h"


template <typename tpe>
inline void squareRoot(const Kokkos::View<tpe *> &src, Kokkos::View<tpe *> &dest, size_t nx, int nRep) {
    Kokkos::parallel_for(                //
        Kokkos::RangePolicy<>(0, nx),    //
        KOKKOS_LAMBDA(const size_t i0) { //
            tpe acc = src(i0);

            for (int r = 0; r < nRep; ++r)
                acc = sqrt(acc);

            dest(i0) = acc;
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
        Kokkos::View<tpe *> dest("dest", nx);
        Kokkos::View<tpe *> src("src", nx);

        auto h_dest = Kokkos::create_mirror_view(dest);
        auto h_src = Kokkos::create_mirror_view(src);

        // init
        initSquareRoot(h_dest.data(), h_src.data(), nx, nRep);

        Kokkos::deep_copy(dest, h_dest);
        Kokkos::deep_copy(src, h_src);

        // warm-up
        for (size_t i = 0; i < nItWarmUp; ++i) {
            squareRoot(src, dest, nx, nRep);
            std::swap(src, dest);
        }
        Kokkos::fence();

        // measurement
        auto start = std::chrono::steady_clock::now();

        for (size_t i = 0; i < nIt; ++i) {
            squareRoot(src, dest, nx, nRep);
            std::swap(src, dest);
        }
        Kokkos::fence();

        auto end = std::chrono::steady_clock::now();

        printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), nRep);

        Kokkos::deep_copy(h_dest, dest);
        Kokkos::deep_copy(h_src, src);

        // check solution
        checkSolutionSquareRoot(h_dest.data(), h_src.data(), nx, nIt + nItWarmUp, nRep);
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
