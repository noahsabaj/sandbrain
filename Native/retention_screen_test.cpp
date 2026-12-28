#include "retention_screen.hpp"
#include "test_helpers.hpp"
namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using M = RetentionScreen::Match;
using Opp = RetentionScreen::Opponent;
const std::array lineages{Opp{0, 5, 0}, Opp{1, 7, 0}, Opp{2, 7, 0}, Opp{3, 9, 1}};
void exact() {
    std::mt19937 rng(237);
    for (int reps = 0; reps < 500; reps++) {
        int n = int(rng() % 11);
        vector<int> values(n);
        for (int &i : values)
            i = (int(rng() % 101) - 50) * 3;
        int sum = std::accumulate(values.begin(), values.end(), 0);
        int count = 0;
        for (int signs = 0; signs < (1 << n); signs++) {
            int total = 0;
            for (int j = 0; j < n; j++)
                total += values[j] * ((signs >> j) & 1 ? 1 : -1);
            count += total >= sum;
        }
        closeEnough(Competitive::clusterTail(values), double(count) / (1 << n), "wrong sign probability",
                    1e-14);
    }
    rejects([] { Competitive::tail(array{5}); }, "two seats exceeded");
    rejects([] { Competitive::clusterTail(array{std::numeric_limits<int>::min()}); }, "integer overflow");
}
vector<M> fixtures() {
    vector<M> games;
    for (int key = 0; key < 10; key++)
        for (int layout = 0; layout < (key < 4 ? 4 : 1); layout++)
            for (auto &r : lineages)
                for (int s : {0, 1})
                    games.push_back({uint64_t(key), layout, r.id, s, 1});
    return games;
}
void screening() {
    RetentionScreen gate(lineages);
    auto a = fixtures(), b = a;
    for (auto &r : b)
        if (r.opponent == 0 || r.opponent == 3)
            r.points = 2;
    std::reverse(b.begin(), b.end());
    auto choose = [&](const auto &original, const auto &candidate, double limit = .05) {
        return gate.select(original, array<span<const M>, 2>{candidate, candidate}, 10, limit);
    };
    auto result = choose(a, b);
    require(result.best == 0 && result.results.size() == 2, "order broke tie");
    closeEnough(result.threshold, .025, "bad correction");
    auto &c = result.results[0];
    closeEnough(c.all.delta(), 1. / 3., "larger family got more votes");
    closeEnough(c.probability, 1. / 1024., "same key split across maps or opponents");
    require(c.keys == 10 && c.family.size() == 3 && c.group.size() == 2 && c.eligible,
            "incorrect dimensions");
    auto x = b;
    for (auto &r : x)
        if (r.opponent == 1)
            r.points = 0;
    auto rejected = choose(a, x);
    require(!rejected.best && rejected.results[0].probability < .025, "ignored family decline");
    require(choose(a, x, .25).best == 0, "boundary veto");
    for (auto &r : x)
        r.points = r.opponent == 3 ? 0 : 2;
    require(!choose(a, x, 1).best, "declining group accepted");
    require(!choose(a, a).best, "accepted no change");
    auto y = b;
    for (auto &r : y)
        if (r.key >= 5)
            r.points = 1;
    require(!choose(a, y).best, "ignored multiple tests");
    rejects([&] { choose(a, b, NAN); }, "NaN threshold");
    rejects([&] { gate.select(a, array<span<const M>, 1>{b}, 11, .05); }, "missing starts");
    test::rejectMalformedFixtures(b, [&](const auto &x) { choose(a, x); });
    auto missing = b;
    missing[0].opponent = 9;
    rejects([&] { choose(a, missing); }, "unknown opponent");
    rejects([] { RetentionScreen x(array{Opp{0, 1, 1}, Opp{1, 1, 2}}); }, "family split across groups");
    rejects([] { RetentionScreen x(array{Opp{0, 1, 1}, Opp{0, 2, 1}}); }, "duplicate member");
}
} // namespace
int main() {
    exact();
    screening();
}
