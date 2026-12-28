#include "skill_archive.hpp"
#include "test_helpers.hpp"
#include <set>

namespace {
using namespace sb;
using test::rejects;
using Archive = SkillArchive<4>;

void preserve() {
    Archive a;
    // Two early fighters progressed in different skills despite losing more matches.
    // The fourth metric is a cost expressed as a negative score.
    require(a.add(2, 768, {93, 15.50, 8.47, -10}), "missing initial champion");
    require(a.add(2, 1280, {62, 55.88, 17.68, -12}), "discarded developing fighter");
    require(a.add(2, 1536, {85, 59.18, 18.46, -8}), "ignored record");
    require(a.best(2, 0).step == 768 && a.best(2, 1).step == 1536 && a.best(2, 2).step == 1536 &&
                a.best(2, 3).step == 1536,
            "incorrect per-skill maxima");
    require(a.retained().size() == 2, "multi-skill specialist counted twice");
    require(!a.add(2, 2000, {80, 23, 10, -9}), "skills regressed");
    require(!a.add(2, 768, {93, 15.50, 8.47, -10}), "identical replay changed archive");
    a.add(0, 768, {-30, -5, -7, -20});
    const auto all = a.retained();
    require(all.size() == 3 && all[0].family == 0 && all[0].step == 768 && all[1].family == 2 &&
                all[1].step == 768 && all[2].step == 1536,
            "family isolation or ordering");
    require(a.retained(1).empty() && a.best(0, 0).scores[0] == -30, "negative leader lost");
    std::mt19937 rng(152), reference(152);
    for (int i = 0; i < 128; ++i) {
        size_t slot = std::uniform_int_distribution<size_t>(0, 1)(reference);
        require(a.sample(2, rng) == all[slot + 1], "biased or cross-family sample");
    }
    require(a.sample(0, rng) == all.front(), "single choice");
}

void guards() {
    Archive a;
    std::mt19937 rng(43);
    rejects([&] { a.sample(1, rng); }, "sampled empty archive");
    rejects([&] { a.best(1, 0); }, "fabricated a best score");
    rejects([&] { a.retained(-1); }, "negative family queried");
    rejects([&] { a.add(-1, 0, {}); }, "negative family saved");
    rejects([&] { a.add(0, -1, {}); }, "negative step saved");
    for (double invalid : {double(NAN), double(INFINITY), -double(INFINITY)})
        rejects([&] { a.add(0, 2, {1, 2, invalid, 3}); }, "invalid measurement");
    require(a.retained().empty(), "invalid data changed archive");
    a.add(0, 0, {});
    a.add(0, 1, {1, 2, 3, 4});
    auto before = a.retained();
    rejects([&] { a.best(0, 4); }, "invalid index");
    rejects([&] { a.add(0, 0, {5, 0, 0, 0}); }, "displaced ID changed");
    rejects([&] { a.add(0, 1, {1, 2, 3, 8}); }, "active ID changed");
    require(a.retained() == before, "bad input changed active models");
}

void replay() {
    using A = SkillArchive<3>;
    std::mt19937 rng(446);
    vector<A::Entry> records;
    for (int i = 0; i < 800; ++i)
        records.push_back({i % 5, i / 5, {double(rng() % 10), double(rng() % 20), double(rng() % 30)}});
    A chronological;
    for (auto &entry : records)
        chronological.add(entry.family, entry.step, entry.scores);
    std::shuffle(records.begin(), records.end(), rng);
    A shuffled;
    for (auto &entry : records)
        shuffled.add(entry.family, entry.step, entry.scores);
    require(chronological.retained() == shuffled.retained(), "order-dependent retention");
    for (int family = 0; family < 5; ++family) {
        std::set<int> expected;
        for (size_t k = 0; k < 3; ++k) {
            auto best = shuffled.best(family, k);
            expected.insert(best.step);
            for (auto &r : records)
                if (r.family == family)
                    require(r.scores[k] < best.scores[k] ||
                                (r.scores[k] == best.scores[k] && r.step >= best.step),
                            "wrong score or tie break");
        }
        for (const auto &r : shuffled.retained(family))
            require(expected.erase(r.step) == 1, "spurious specialist");
        require(expected.empty(), "missing specialist");
    }
}
} // namespace

int main() try {
    preserve();
    guards();
    replay();
    std::cout << "Per-family skill retention, ties, unique sampling and input validation passed.\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
