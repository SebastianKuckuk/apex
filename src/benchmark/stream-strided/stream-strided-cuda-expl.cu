#include "stream-strided-util.h"

#include "../../cuda-util.h"


template <typename tpe>
__global__ void streamStrided(const tpe *__restrict__ src, tpe *__restrict__ dest, size_t nx, size_t strideRead, size_t strideWrite) {
    const size_t i0 = blockIdx.x * blockDim.x + threadIdx.x;

    if (i0 < nx) {
        dest[i0 * strideWrite] = src[i0 * strideRead] + 1;
    }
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

    tpe *dest;
    checkCudaError(cudaMallocHost((void **)&dest, sizeof(tpe) * nx * std::max(strideRead, strideWrite)));
    tpe *src;
    checkCudaError(cudaMallocHost((void **)&src, sizeof(tpe) * nx * std::max(strideRead, strideWrite)));

    tpe *d_dest;
    checkCudaError(cudaMalloc((void **)&d_dest, sizeof(tpe) * nx * std::max(strideRead, strideWrite)));
    tpe *d_src;
    checkCudaError(cudaMalloc((void **)&d_src, sizeof(tpe) * nx * std::max(strideRead, strideWrite)));

    // init
    initStreamStrided<tpe>(dest, src, nx, strideRead, strideWrite);

    checkCudaError(cudaMemcpy(d_dest, dest, sizeof(tpe) * nx * std::max(strideRead, strideWrite), cudaMemcpyHostToDevice));
    checkCudaError(cudaMemcpy(d_src, src, sizeof(tpe) * nx * std::max(strideRead, strideWrite), cudaMemcpyHostToDevice));

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        streamStrided<<<ceilingDivide(nx, 256), 256>>>(d_src, d_dest, nx, strideRead, strideWrite);
        std::swap(d_src, d_dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        streamStrided<<<ceilingDivide(nx, 256), 256>>>(d_src, d_dest, nx, strideRead, strideWrite);
        std::swap(d_src, d_dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe) + sizeof(tpe), 1);

    checkCudaError(cudaMemcpy(dest, d_dest, sizeof(tpe) * nx * std::max(strideRead, strideWrite), cudaMemcpyDeviceToHost));
    checkCudaError(cudaMemcpy(src, d_src, sizeof(tpe) * nx * std::max(strideRead, strideWrite), cudaMemcpyDeviceToHost));

    // check solution
    checkSolutionStreamStrided<tpe>(dest, src, nx, nIt + nItWarmUp, strideRead, strideWrite);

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
