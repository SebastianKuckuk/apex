#include "dmvp-util.h"
#include "../../cuda-util.h"


#include <cublas_v2.h>


#define CUBLAS_CHECK(status) \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        std::cerr << "cuBLAS Error: " << status << std::endl; \
        exit(1); \
    }


template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    long long nx = cla.get<long long>("nx", 1024);
    int nItWarmUp = cla.get<int>("nItWarmUp", 2);
    int nIt = cla.get<int>("nIt", 10);
    cla.warnUnreadParameters();

    double *mat, *src, *dest;
    checkCudaError(cudaMallocHost((void **) &mat, sizeof(double) * nx * nx));
    checkCudaError(cudaMallocHost((void **) &src, sizeof(double) * nx));
    checkCudaError(cudaMallocHost((void **) &dest, sizeof(double) * nx));

    // init
    initDMVP(mat, src, nx);

    double *d_mat, *d_src, *d_dest;
    checkCudaError(cudaMalloc((void **) &d_mat, sizeof(double) * nx * nx));
    checkCudaError(cudaMalloc((void **) &d_src, sizeof(double) * nx));
    checkCudaError(cudaMalloc((void **) &d_dest, sizeof(double) * nx));

    checkCudaError(cudaMemcpy(d_mat, mat, sizeof(double) * nx * nx, cudaMemcpyHostToDevice));
    checkCudaError(cudaMemcpy(d_src, src, sizeof(double) * nx, cudaMemcpyHostToDevice));
    checkCudaError(cudaMemcpy(d_dest, dest, sizeof(double) * nx, cudaMemcpyHostToDevice));

    // Create cuBLAS handle
    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate_v2(&handle));

    // warm-up
    for (int i = 0; i < nItWarmUp; ++i) {
        const auto alpha = 1.;
        const auto beta = 0.;
        CUBLAS_CHECK(cublasDgemv(handle, CUBLAS_OP_N, nx, nx, &alpha, d_mat, nx, d_src, 1, &beta, d_dest, 1));
        std::swap(d_src, d_dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < nIt; ++i) {
        const auto alpha = 1.;
        const auto beta = 0.;
        CUBLAS_CHECK(cublasDgemv(handle, CUBLAS_OP_N, nx, nx, &alpha, d_mat, nx, d_src, 1, &beta, d_dest, 1));
        std::swap(d_src, d_dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    auto end = std::chrono::steady_clock::now();

    // mem: matrix, dest, src; flops: 1 FMA per matrix entry
    printStatsDMVP<tpe>(end - start, nIt, nx, tpeName, nx * sizeof(tpe) + sizeof(tpe) + sizeof(tpe), 2 * nx);

    checkCudaError(cudaMemcpy(src, d_src, sizeof(double) * nx, cudaMemcpyDeviceToHost));
    checkCudaError(cudaMemcpy(dest, d_dest, sizeof(double) * nx, cudaMemcpyDeviceToHost));

    // check solution
    checkSolutionDMVP(src, nx, nIt + nItWarmUp);

    checkCudaError(cudaFree(d_mat));
    checkCudaError(cudaFree(d_src));
    checkCudaError(cudaFree(d_dest));

    checkCudaError(cudaFreeHost(mat));
    checkCudaError(cudaFreeHost(src));
    checkCudaError(cudaFreeHost(dest));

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
