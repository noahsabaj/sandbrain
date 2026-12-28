#include "ecosystem.hpp"
#include "test_helpers.hpp"
#include <limits>

using namespace sb;
using sb::test::rejects;
using Case = Ecosystem<3>;
int main() try {
    Case e;
    std::mt19937 rng(2201);
    auto wave = [](int stage) {
        vector<Case::Snapshot> out;
        for (int i : {4, 1, 9})
            out.push_back({{i, stage}, {double(stage), double(-stage), double(i)}});
        return out;
    };
    rejects([&] { e.schedule(4, 2, 1, rng); }, "empty roster");
    auto initial = wave(0);
    e.publish(initial);
    rejects([&] { e.publish(initial); }, "reused checkpoint");
    auto next = wave(1);
    auto invalid = next;
    invalid.back().id.family = 2;
    rejects([&] { e.publish(invalid); }, "unknown family");
    invalid = next;
    invalid[2].metrics[0] = std::numeric_limits<double>::infinity();
    rejects([&] { e.publish(invalid); }, "invalid last member");
    invalid.pop_back();
    rejects([&] { e.publish(invalid); }, "partial update");
    for (auto &s : initial)
        require(e.current(s.id.family) == 0, "partial state leaked");
    e.publish(next);
    auto roster = e.schedule(1, 2, 1, rng);
    require(roster.size() == 16, "unbalanced cohort");
    int self = 0;
    std::set<int> retained, latest;
    for (size_t i = 0; i < roster.size(); i += 2) {
        const auto &a = roster[i], &b = roster[i + 1];
        require(a.learnerSeat == 0 && b.learnerSeat == 1 && a.rival == b.rival && a.source == b.source,
                "different match on reversal");
        if (a.source == Case::Self) {
            require(a.rival == Case::Id{1, 1}, "wrong online policy");
            ++self;
        } else if (a.source == Case::Retained) {
            require(a.rival.step == 0, "lost older skill leader");
            retained.insert(a.rival.family);
        } else {
            require(a.rival.step == 1, "stale policy");
            latest.insert(a.rival.family);
        }
    }
    require(self == 2 && latest == retained && latest.size() == 3, "missing family");
    rejects([&] { e.schedule(20, 0, 1, rng); }, "out-of-family learner");
    std::cout << "Mixed cohorts, specialists, seat swaps and wave boundaries passed\n";
} catch (std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
