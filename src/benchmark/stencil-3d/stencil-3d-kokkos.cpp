#include <Kokkos_Core.hpp>

#include "stencil-3d-util.h"


template <typename tpe>
inline void stencil3D(const Kokkos::View<tpe ***> &u, Kokkos::View<tpe ***> &uNew, size_t nx, size_t ny, size_t nz) {
    Kokkos::parallel_for(                                                                                              //
        Kokkos::MDRangePolicy<Kokkos::Rank<3>, Kokkos::Schedule<Kokkos::Static>>({1, 1, 1}, {nx - 1, ny - 1, nz - 1}), //
        KOKKOS_LAMBDA(const size_t i0, const size_t i1, const size_t i2) {                                             //
            uNew(i0, i1, i2) = 0.166666666666667 * u(i0 + 1, i1, i2) + 0.166666666666667 * u(i0 - 1, i1, i2) + 0.166666666666667 * u(i0, i1 + 1, i2) + 0.166666666666667 * u(i0, i1 - 1, i2) + 0.166666666666667 * u(i0, i1, i2 + 1) + 0.166666666666667 * u(i0, i1, i2 - 1);
        });
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 256);
    size_t ny = cla.get<size_t>("ny", 256);
    size_t nz = cla.get<size_t>("nz", 256);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 2);
    size_t nIt = cla.get<size_t>("nIt", 10);
    cla.warnUnreadParameters();

    int c = 1;
    Kokkos::initialize(c, cla.argv);
    {
        Kokkos::View<tpe ***> u("u", nx, ny, nz);
        Kokkos::View<tpe ***> uNew("uNew", nx, ny, nz);

        auto h_u = Kokkos::create_mirror_view(u);
        auto h_uNew = Kokkos::create_mirror_view(uNew);

        // init
        initStencil3D(h_u.data(), h_uNew.data(), nx, ny, nz);

        Kokkos::deep_copy(u, h_u);
        Kokkos::deep_copy(uNew, h_uNew);

        // warm-up
        for (size_t i = 0; i < nItWarmUp; ++i) {
            stencil3D(u, uNew, nx, ny, nz);
            std::swap(u, uNew);
        }
        Kokkos::fence();

        // measurement
        auto start = std::chrono::steady_clock::now();

        for (size_t i = 0; i < nIt; ++i) {
            stencil3D(u, uNew, nx, ny, nz);
            std::swap(u, uNew);
        }
        Kokkos::fence();

        auto end = std::chrono::steady_clock::now();

        printStats<tpe>(end - start, nIt, nx * ny * nz, tpeName, sizeof(tpe) + sizeof(tpe), 11);

        Kokkos::deep_copy(h_u, u);
        Kokkos::deep_copy(h_uNew, uNew);

        // check solution
        checkSolutionStencil3D(h_u.data(), h_uNew.data(), nx, ny, nz, nIt + nItWarmUp);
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
