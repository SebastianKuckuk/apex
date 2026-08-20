#include <Kokkos_Core.hpp>

#include "stream-strided-util.h"


template <typename tpe>
inline void streamStrided(const Kokkos::View<tpe *> &src, Kokkos::View<tpe *> &dest, size_t nx, size_t strideRead, size_t strideWrite) {
    Kokkos::parallel_for(                //
        Kokkos::RangePolicy<>(0, nx),    //
        KOKKOS_LAMBDA(const size_t i0) { //
            dest(i0 * strideWrite) = src(i0 * strideRead) + 1;
        });
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 64 * 1024 * 1024);
    size_t strideRead = cla.get<size_t>("strideRead", 1);
    size_t strideWrite = cla.get<size_t>("strideWrite", 1);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 2);
    size_t nIt = cla.get<size_t>("nIt", 10);
    cla.warnUnreadParameters();

    int c = 1;
    Kokkos::initialize(c, cla.argv);
    {
        Kokkos::View<tpe *> dest("dest", nx * std::max(strideRead, strideWrite));
        Kokkos::View<tpe *> src("src", nx * std::max(strideRead, strideWrite));

        auto h_dest = Kokkos::create_mirror_view(dest);
        auto h_src = Kokkos::create_mirror_view(src);

        // init
        initStreamStrided(h_dest.data(), h_src.data(), nx, strideRead, strideWrite);

        Kokkos::deep_copy(dest, h_dest);
        Kokkos::deep_copy(src, h_src);

        // warm-up
        for (size_t i = 0; i < nItWarmUp; ++i) {
            streamStrided(src, dest, nx, strideRead, strideWrite);
            std::swap(src, dest);
        }
        Kokkos::fence();

        // measurement
        auto start = std::chrono::steady_clock::now();

        for (size_t i = 0; i < nIt; ++i) {
            streamStrided(src, dest, nx, strideRead, strideWrite);
            std::swap(src, dest);
        }
        Kokkos::fence();

        auto end = std::chrono::steady_clock::now();

        printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), 1);

        Kokkos::deep_copy(h_dest, dest);
        Kokkos::deep_copy(h_src, src);

        // check solution
        checkSolutionStreamStrided(h_dest.data(), h_src.data(), nx, nIt + nItWarmUp, strideRead, strideWrite);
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
