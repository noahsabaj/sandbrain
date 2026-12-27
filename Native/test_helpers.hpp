#pragma once
#include "package.hpp"
namespace sb::test {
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
