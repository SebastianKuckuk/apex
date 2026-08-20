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
    checkCudaError(cudaMallocHost((void **)&dest, sizeof(tpe) * nx));
    tpe *src;
    checkCudaError(cudaMallocHost((void **)&src, sizeof(tpe) * nx));

    tpe *d_dest;
    checkCudaError(cudaMalloc((void **)&d_dest, sizeof(tpe) * nx));
    tpe *d_src;
    checkCudaError(cudaMalloc((void **)&d_src, sizeof(tpe) * nx));

    // init
    initSquareRoot<tpe>(dest, src, nx, nRep);

    checkCudaError(cudaMemcpy(d_dest, dest, sizeof(tpe) * nx, cudaMemcpyHostToDevice));
    checkCudaError(cudaMemcpy(d_src, src, sizeof(tpe) * nx, cudaMemcpyHostToDevice));

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        squareRoot<<<ceilingDivide(nx, 256), 256>>>(d_src, d_dest, nx, nRep);
        std::swap(d_src, d_dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        squareRoot<<<ceilingDivide(nx, 256), 256>>>(d_src, d_dest, nx, nRep);
        std::swap(d_src, d_dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), nRep);

    checkCudaError(cudaMemcpy(dest, d_dest, sizeof(tpe) * nx, cudaMemcpyDeviceToHost));
    checkCudaError(cudaMemcpy(src, d_src, sizeof(tpe) * nx, cudaMemcpyDeviceToHost));

    // check solution
    checkSolutionSquareRoot<tpe>(dest, src, nx, nIt + nItWarmUp, nRep);

    checkCudaError(cudaFree(d_dest));
    checkCudaError(cudaFree(d_src));

    checkCudaError(cudaFreeHost(dest));
    checkCudaError(cudaFreeHost(src));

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
