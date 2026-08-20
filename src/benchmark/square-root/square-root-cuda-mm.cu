#include "square-root-util.h"

#include "../../cuda-util.h"


template <typename tpe>
__global__ void squareRoot(const tpe *__restrict__ src, tpe *__restrict__ dest, size_t nx, int nRep) {
    const size_t i0 = blockIdx.x * blockDim.x + threadIdx.x;

    if (i0 < nx) {
        tpe acc = src[i0];

        for (int r = 0; r < nRep; ++r)
            acc = sqrt(acc);

        dest[i0] = acc;
    }
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 64);
    int nRep = cla.get<int>("nRep", 64 * 1024);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 1);
    size_t nIt = cla.get<size_t>("nIt", 2);
    cla.warnUnreadParameters();

    tpe *dest;
    checkCudaError(cudaMallocManaged((void **)&dest, sizeof(tpe) * nx));
    tpe *src;
    checkCudaError(cudaMallocManaged((void **)&src, sizeof(tpe) * nx));

    // init
    initSquareRoot<tpe>(dest, src, nx, nRep);

    checkCudaError(cudaMemPrefetchAsync(dest, sizeof(tpe) * nx, 0));
    checkCudaError(cudaMemPrefetchAsync(src, sizeof(tpe) * nx, 0));

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        squareRoot<<<ceilingDivide(nx, 256), 256>>>(src, dest, nx, nRep);
        std::swap(src, dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        squareRoot<<<ceilingDivide(nx, 256), 256>>>(src, dest, nx, nRep);
        std::swap(src, dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), nRep);

    checkCudaError(cudaMemPrefetchAsync(dest, sizeof(tpe) * nx, cudaCpuDeviceId));
    checkCudaError(cudaMemPrefetchAsync(src, sizeof(tpe) * nx, cudaCpuDeviceId));

    // check solution
    checkSolutionSquareRoot<tpe>(dest, src, nx, nIt + nItWarmUp, nRep);

    checkCudaError(cudaFree(dest));
    checkCudaError(cudaFree(src));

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
