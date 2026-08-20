#include "stencil-3d-util.h"

#include "../../cuda-util.h"


template <typename tpe>
__global__ void stencil3D(const tpe *__restrict__ u, tpe *__restrict__ uNew, size_t nx, size_t ny, size_t nz) {
    const size_t i0 = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t i1 = blockIdx.y * blockDim.y + threadIdx.y;
    const size_t i2 = blockIdx.z * blockDim.z + threadIdx.z;

    if (i0 >= 1 && i0 < nx - 1 && i1 >= 1 && i1 < ny - 1 && i2 >= 1 && i2 < nz - 1) {
        uNew[i0 + i1 * nx + i2 * nx * ny] = 0.166666666666667 * u[i0 + i1 * nx + i2 * nx * ny + 1] + 0.166666666666667 * u[i0 + i1 * nx + i2 * nx * ny - 1] + 0.166666666666667 * u[i0 + i1 * nx + nx * ny * (i2 + 1)] + 0.166666666666667 * u[i0 + i1 * nx + nx * ny * (i2 - 1)] + 0.166666666666667 * u[i0 + i2 * nx * ny + nx * (i1 + 1)] + 0.166666666666667 * u[i0 + i2 * nx * ny + nx * (i1 - 1)];
    }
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

    tpe *u;
    checkCudaError(cudaMallocManaged((void **)&u, sizeof(tpe) * nx * ny * nz));
    tpe *uNew;
    checkCudaError(cudaMallocManaged((void **)&uNew, sizeof(tpe) * nx * ny * nz));

    // init
    initStencil3D<tpe>(u, uNew, nx, ny, nz);

    checkCudaError(cudaMemPrefetchAsync(u, sizeof(tpe) * nx * ny * nz, 0));
    checkCudaError(cudaMemPrefetchAsync(uNew, sizeof(tpe) * nx * ny * nz, 0));

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        stencil3D<<<dim3(ceilingDivide(nx - 1, 16), ceilingDivide(ny - 1, 4), ceilingDivide(nz - 1, 4)), dim3(16, 4, 4)>>>(u, uNew, nx, ny, nz);
        std::swap(u, uNew);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        stencil3D<<<dim3(ceilingDivide(nx - 1, 16), ceilingDivide(ny - 1, 4), ceilingDivide(nz - 1, 4)), dim3(16, 4, 4)>>>(u, uNew, nx, ny, nz);
        std::swap(u, uNew);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx * ny * nz, tpeName, sizeof(tpe) + sizeof(tpe), 11);

    checkCudaError(cudaMemPrefetchAsync(u, sizeof(tpe) * nx * ny * nz, cudaCpuDeviceId));
    checkCudaError(cudaMemPrefetchAsync(uNew, sizeof(tpe) * nx * ny * nz, cudaCpuDeviceId));

    // check solution
    checkSolutionStencil3D<tpe>(u, uNew, nx, ny, nz, nIt + nItWarmUp);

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
