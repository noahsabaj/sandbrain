#pragma once
#include "package.hpp"
#include <cstdio>
#include <cstdlib>
#include <unistd.h>
namespace sb::test {
struct TemporaryFile {
    string path = (fs::temp_directory_path() / "sb-test-XXXXXX").string();
    TemporaryFile() {
        int fd = mkstemp(path.data());
        require(fd >= 0, "cannot create temporary file");
        close(fd);
    }
    TemporaryFile(const TemporaryFile &) = delete;
    TemporaryFile &operator=(const TemporaryFile &) = delete;
    ~TemporaryFile() { std::remove(path.c_str()); }
};
inline void closeEnough(double actual, double expected, const string &label, double eps = 2.e-6) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > eps * (1 + std::abs(expected))) {
        std::ostringstream why;
        why << label << " expected " << expected << ", got " << actual;
        throw std::runtime_error(why.str());
    }
}
template <class F> void rejects(F attempt, const char *what) {
    try {
        attempt();
    } catch (const std::exception &) {
        return;
    }
    throw std::logic_error(what);
}
} // namespace sb::test
