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
// Supply a complete, paired panel and a function that should reject
// malformed data. The first two rows must be opposite seats of one start.
template <class Panel, class F> void rejectMalformedFixtures(const Panel &good, F attempt) {
    auto trial = [&](auto edit) {
        auto bad = good;
        edit(bad);
        rejects([&] { attempt(bad); }, "invalid evaluation panel accepted");
    };
    trial([](auto &p) { p.pop_back(); });
    trial([](auto &p) { p.push_back(p.front()); });
    trial([](auto &p) { p.front().points = 3; });
    trial([](auto &p) { p.front().seat = -1; });
    trial([](auto &p) { p.front().opponent = -1; });
    trial([](auto &p) { p.front().layout = -1; });
    trial([](auto &p) { p.erase(p.begin(), p.begin() + 2); });
    trial([](auto &p) {
        for (auto &r : p)
            r.key += 1;
    });
}
} // namespace sb::test
