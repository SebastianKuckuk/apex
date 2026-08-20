#include "dmvp-util.h"
#include "../../cuda-util.h"


template <typename tpe>
__global__ void dmvp(long long nx, const tpe *const __restrict__ mat, const tpe *const __restrict__ src, tpe *__restrict__ dest) {
    int colStart = blockIdx.x * blockDim.x + threadIdx.x;
    int colStride = gridDim.x * blockDim.x;
    int rowStart = blockIdx.y * blockDim.y + threadIdx.y;
    int rowStride = gridDim.y * blockDim.y;

    __shared__ double in[32];
    __shared__ double out[32];

    for (int row = rowStart; row < nx; row += rowStride) {
        if (threadIdx.x < 32 && 0 == threadIdx.y)
            out[threadIdx.x] = 0;

        __syncthreads();

        tpe acc = (tpe)0;
        for (int col = colStart; col < nx; col += colStride) {
            if (threadIdx.x < 32 && 0 == threadIdx.y)
                in[threadIdx.x] = src[col];

            __syncthreads();

            acc += mat[row * nx + col] * in[threadIdx.x];
        }
        atomicAdd(&out[threadIdx.y], acc);

        __syncthreads();

        if (threadIdx.x < 32 && 0 == threadIdx.y)
            atomicAdd(&dest[row + threadIdx.x], out[threadIdx.x]);

        // __syncthreads();
    }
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

    dim3 blockSize(32, 32);
    dim3 numBlocks(4, (nx + blockSize.y - 1) / blockSize.y);

    // warm-up
    for (int i = 0; i < nItWarmUp; ++i) {
        cudaMemset(d_dest, 0, sizeof(double) * nx);
        dmvp<<<numBlocks, blockSize>>>(nx, d_mat, d_src, d_dest);
        std::swap(d_src, d_dest);
    }
    checkCudaError(cudaDeviceSynchronize(), true);

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < nIt; ++i) {
        cudaMemset(d_dest, 0, sizeof(double) * nx);
        dmvp<<<numBlocks, blockSize>>>(nx, d_mat, d_src, d_dest);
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
