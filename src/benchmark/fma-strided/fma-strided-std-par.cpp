#include <algorithm>
#include <execution>

#include "fma-strided-util.h"


template <typename tpe>
inline void fmaStrided(tpe *__restrict__ data, size_t nx, size_t stride, int nRep) {
    std::for_each(std::execution::par_unseq, data, data + nx * stride, //
                  [=](const tpe &data_item) {                          //
                      const size_t i0 = &data_item - data;
                      if (i0 < nx * stride) {
                          tpe a = (tpe)0.5, b = (tpe)1;
                          // dummy op to prevent compiler from solving loop analytically
                          if (1 == nx) {
                              auto tmp = b;
                              b = a;
                              a = tmp;
                          }

                          tpe acc = i0;

                          if (0 == i0 % stride) {
                              acc = data[i0];
                              for (int r = 0; r < nRep; ++r)
                                  acc = a * acc + b;
                          }

                          // dummy check to prevent compiler from eliminating loop
                          if ((tpe)0 == acc)
                              data[i0 / stride] = acc;
                      }
                  });
}

template <typename tpe>
inline int realMain(const CLA &cla) {
    std::string tpeName = cla.get<std::string>("type", "double");
    size_t nx = cla.get<size_t>("nx", 64);
    size_t stride = cla.get<size_t>("stride", 1);
    int nRep = cla.get<int>("nRep", 64 * 1024);
    size_t nItWarmUp = cla.get<size_t>("nItWarmUp", 0);
    size_t nIt = cla.get<size_t>("nIt", 4);
    cla.warnUnreadParameters();

    tpe *data;
    data = new tpe[nx * stride];

    // init
    initFmaStrided<tpe>(data, nx, stride, nRep);

    // warm-up
    for (size_t i = 0; i < nItWarmUp; ++i) {
        fmaStrided(data, nx, stride, nRep);
    }

    // measurement
    auto start = std::chrono::steady_clock::now();

    for (size_t i = 0; i < nIt; ++i) {
        fmaStrided(data, nx, stride, nRep);
    }

    auto end = std::chrono::steady_clock::now();

    printStats<tpe>(end - start, nIt, nx, tpeName, sizeof(tpe), 2 * nRep);

    // check solution
    checkSolutionFmaStrided<tpe>(data, nx, nIt + nItWarmUp, stride, nRep);

    delete[] data;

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
