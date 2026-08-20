#pragma once

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <string>


#ifdef __NVCC__
#   define FCT_DECORATOR __host__ __device__
#else
#   define FCT_DECORATOR
#endif


// Named command line arguments of the form name=value, in arbitrary order.
//
// Values are converted on demand via get, which also marks the respective parameter as read.
// Parameters that are never read can be reported afterwards using warnUnreadParameters.
// Arguments that are not of the form name=value are reported and ignored.
//
// Example usage:
//   const CLA cla(argc, argv);
//   const size_t nx = cla.get<size_t>("nx", 1024);
//   cla.warnUnreadParameters();
//
// Always specify the template argument explicitly since it would otherwise be deduced from the default value, e.g. as int for cla.get("nx", 1024).
class CLA {
public:
    CLA(int argc, char **argv) : argc(argc), argv(argv) {
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);

            const size_t begin = arg.find_first_not_of('-');    // ignore leading dashes, if any
            const size_t sep = std::string::npos == begin ? std::string::npos : arg.find('=', begin);

            if (std::string::npos == sep)    // not of the form name=value
                std::cerr << "Warning: ignoring malformed command line parameter " << arg << std::endl;
            else                             // later occurrences override earlier ones
                params[arg.substr(begin, sep - begin)] = Parameter(arg.substr(sep + 1));
        }
    }

    // returns the value of the parameter name, or defaultValue if it has not been specified
    template<typename tpe>
    tpe get(const std::string& name, const tpe& defaultValue) const {
        const auto param = params.find(name);
        if (params.end() == param)
            return defaultValue;

        param->second.read = true;

        tpe value;
        std::istringstream stream(param->second.value);
        if (!(stream >> value) || !stream.eof()) {
            std::cerr << "Invalid value for command line parameter " << name << ": '" << param->second.value << "'" << std::endl;
            exit(EXIT_FAILURE);
        }

        return value;
    }

    // warns about all specified parameters that have not been read
    void warnUnreadParameters() const {
        std::string unread;

        for (const auto& param : params)
            if (!param.second.read)
                unread += (unread.empty() ? "" : ", ") + param.first + "=" + param.second.value;

        if (!unread.empty())
            std::cerr << "Warning: ignoring unknown command line parameter(s) " << unread << std::endl;
    }

    // save and expose the original argc and argv for later use (MPI init, Kokkos init, etc.)
    int argc;
    char **argv;

protected:
    struct Parameter {
        Parameter() : value(), read(false) {}
        Parameter(const std::string& value) : value(value), read(false) {}

        std::string value;
        mutable bool read;      // mutable to allow marking parameters as read through a const CLA
    };

    std::map<std::string, Parameter> params;
};

template<typename tpe>
void printStats(const std::chrono::duration<double> elapsedSeconds, size_t nIt, size_t nCells, const std::string& tpeName, size_t numBytesPerCell, size_t numFlopsPerCell) {
    std::cout << "  #cells / #it:  " << nCells << " / " << nIt << "\n";
    std::cout << "  type:          " << tpeName << "\n";
    std::cout << "  elapsed time:  " << 1e3 * elapsedSeconds.count() << " ms\n";
    std::cout << "  per iteration: " << 1e3 * elapsedSeconds.count() / nIt << " ms\n";
    std::cout << "  MLUP/s:        " << 1e-6 * nCells * nIt / elapsedSeconds.count() << "\n";
    std::cout << "  bandwidth:     " << 1e-9 * numBytesPerCell * nCells * nIt / elapsedSeconds.count() << " GB/s\n";
    std::cout << "  compute:       " << 1e-9 * numFlopsPerCell * nCells * nIt / elapsedSeconds.count() << " GFLOP/s\n";
}

FCT_DECORATOR size_t ceilingDivide(size_t a, size_t b) {
    return (a + b - 1) / b;
}

FCT_DECORATOR size_t ceilToMultipleOf(size_t a, size_t b) {
    return ceilingDivide(a, b) * b;
}
