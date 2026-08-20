#include "dmvp-util.h"


template <typename tpe, int blk = 4>
inline void dmvp(long long nx, const tpe *const __restrict__ mat, const tpe *const __restrict__ src, tpe *const __restrict__ dest) {
    #pragma omp target teams distribute
    for (int row = 0; row < nx; row += blk) {
        tpe acc[blk] = {};
        #pragma omp parallel for reduction(+ : acc[:blk])
        for (int col = 0; col < nx; ++col)
            for (int b = 0; b < blk; ++b)
                if (row + b < nx)
                    acc[b] += mat[(row + b) * nx + col] * src[col];
        for (int b = 0; b < blk; ++b)
            if (row + b < nx)
                dest[row + b] = acc[b];
    }
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    long long nx = cla.get<long long>("nx", 1024);
    int nItWarmUp = cla.get<int>("nItWarmUp", 2);
    int nIt = cla.get<int>("nIt", 10);
    cla.warnUnreadParameters();

    auto mat = new double[nx * nx];
    auto src = new double[nx];
    auto dest = new double[nx];

    // init
    initDMVP(mat, src, nx);

#pragma omp target enter data map(to : mat[0 : nx*nx], src[0 : nx], dest[0 : nx])

    // warm-up
    for (int i = 0; i < nItWarmUp; ++i) {
        dmvp(nx, mat, src, dest);
        std::swap(src, dest);
    }

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < nIt; ++i) {
        dmvp(nx, mat, src, dest);
        std::swap(src, dest);
    }

    auto end = std::chrono::steady_clock::now();

#pragma omp target exit data map(from : src[0 : nx], dest[0 : nx])

    // mem: matrix, dest, src; flops: 1 FMA per matrix entry
    printStatsDMVP<tpe>(end - start, nIt, nx, tpeName, nx * sizeof(tpe) + sizeof(tpe) + sizeof(tpe), 2 * nx);

    // check solution
    checkSolutionDMVP(src, nx, nIt + nItWarmUp);

    delete[] src;
    delete[] dest;

    return 0;
}


int main(int argc, char *argv[]) {
    const CLA cla(argc, argv);
    const std::string tpeName = cla.get<std::string>("type", "double");

    if ("float" == tpeName)
        return realMain<float>(cla);
    if ("double" == tpeName)
        return realMain<double>(cla);

    std::cout << "Invalid type specification (" << tpeName << "); supported types are" << std::endl;
    std::cout << "  float, double" << std::endl;
    return -1;
}
