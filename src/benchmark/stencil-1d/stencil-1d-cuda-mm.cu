#include "stencil-1d-util.h"

#include "../../cuda-util.h"


template <typename tpe>
__global__ void stencil1D(const tpe *__restrict__ u, tpe *__restrict__ uNew, size_t nx) {
    const size_t i0 = blockIdx.x * blockDim.x + threadIdx.x;

    if (i0 >= 1 && i0 < nx - 1) {
        uNew[i0] = 0.5 * u[i0 + 1] + 0.5 * u[i0 - 1];
    }
}


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 64 * 1024 * 1024);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 2);
    size_t nIt = cla.get<size_t>("nIt", 10);
    cla.warnUnreadParameters();

    tpe *u;
    checkCudaError(cudaMallocManaged((void **)&u, sizeof(tpe) * nx));
    tpe *uNew;
    checkCudaError(cudaMallocManaged((void **)&uNew, sizeof(tpe) * nx));

    // init
    initStencil1D<tpe>(u, uNew, nx);

    checkCudaError(cudaMemPrefetchAsync(u, sizeof(tpe) * nx, 0));
    checkCudaError(cudaMemPrefetchAsync(uNew, sizeof(tpe) * nx, 0));

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        stencil1D<<<ceilingDivide(nx - 1, 256), 256>>>(u, uNew, nx);
        std::swap(u, uNew);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        stencil1D<<<ceilingDivide(nx - 1, 256), 256>>>(u, uNew, nx);
        std::swap(u, uNew);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), 3);

    checkCudaError(cudaMemPrefetchAsync(u, sizeof(tpe) * nx, cudaCpuDeviceId));
    checkCudaError(cudaMemPrefetchAsync(uNew, sizeof(tpe) * nx, cudaCpuDeviceId));

    // check solution
    checkSolutionStencil1D<tpe>(u, uNew, nx, nIt + nItWarmUp);

    checkCudaError(cudaFree(u));
    checkCudaError(cudaFree(uNew));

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
