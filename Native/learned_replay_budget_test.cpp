#include "learned_replay_budget.hpp"
#include "test_helpers.hpp"
#include <numeric>
namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using Budget = LearnedReplayBudget<5>;
using Goal = Budget::Objective;
PairedOutcomes single(unsigned id, int difference) {
    PairedOutcomes x;
    x.add(id, std::max(-difference, 0), std::max(difference, 0));
    return x;
}
ReplayPilot row(int a, int b, Scope scope = Scope::Remainder) {
    ReplayPilot x{123, scope, {}};
    x.outcomes.add(0, std::max(-a, 0), std::max(a, 0));
    x.outcomes.add(1, std::max(-b, 0), std::max(b, 0));
    return x;
}
auto draws(std::initializer_list<int> differences) {
    std::vector<PairedOutcomes> result;
    for (int x : differences)
        result.push_back(single(2 + result.size(), x));
    return result;
}
void bruteForce() {
    auto pilot = row(2, -1);
    auto v = draws({2, -2, 1, 2, 0, -1, 0, 2});
    Budget b(0);
    b.observe(pilot, v);
    auto learned = b.predict(row(1, -2), Goal::Decision);
    auto precision = b.predict(pilot, Goal::Precision);
    PairedOutcomes all;
    for (unsigned k = 0; k < v.size(); k++) {
        int t = int(v[k].mean() * 2);
        all.add(k, std::max(0, -t), std::max(0, t));
    }
    for (int n = 2; n <= 5; n++) {
        double score = 0, count = 0;
        for (unsigned mask = 0; mask < (1u << v.size()); mask++) {
            if (std::popcount(mask) != n)
                continue;
            double label = 0, holdout = 0;
            for (unsigned i = 0; i < v.size(); i++) {
                if (mask & (1u << i))
                    label += v[i].mean();
                else
                    holdout += v[i].mean();
            }
            if (label > 0)
                score += holdout / (v.size() - n);
            ++count;
        }
        closeEnough(learned[n], score / count, "incorrect subset score", 1e-12);
        closeEnough(precision[n], -all.variance() / n, "incorrect expected loss", 1e-12);
    }
    std::reverse(v.begin(), v.end());
    Budget other(0);
    other.observe(pilot, v);
    require(other.predict(pilot, Goal::Decision) == learned, "order-dependent estimate");
    require(b.predict(row(1, 2, Scope::Segment), Goal::Decision) == Budget::Curve{}, "cross-scope leakage");
}
void spend() {
    Budget b(0);
    auto hard = row(2, -2), easy = row(0, 0), sparse = row(0, 2);
    std::array pilots{easy, hard, sparse};
    require(b.allocate(pilots, 12, Goal::Decision) == std::vector<unsigned>({4, 4, 4}), "empty fallback");
    b.observe(easy, draws({2, 2, 2, 2, 2, 2}));
    b.observe(hard, draws({-2, -2, -2, 2, 2, 2}));
    b.observe(sparse, draws({0, 1, 2, -1, 2, 0}));
    for (auto goal : {Goal::Decision, Goal::Precision}) {
        std::array values{b.predict(easy, goal), b.predict(hard, goal), b.predict(sparse, goal)};
        for (unsigned cost = 6; cost <= 15; cost++) {
            auto mix = b.allocate(pilots, cost, goal);
            require(mix.size() == 3 && std::accumulate(mix.begin(), mix.end(), 0u) == cost, "budget drift");
            double best = -100;
            for (unsigned a = 2; a <= 5; a++)
                for (unsigned c = 2; c <= 5; c++)
                    for (unsigned d = 2; d <= 5; d++)
                        if (a + c + d == cost)
                            best = std::max(best, values[0][a] + values[1][c] + values[2][d]);
            closeEnough(values[0].at(mix[0]) + values[1].at(mix[1]) + values[2].at(mix[2]), best,
                        "suboptimal budget", 1.e-12);
        }
    }
    require(b.allocate(pilots, 12, Goal::Precision) == std::vector<unsigned>({2, 5, 5}), "wrong priority");
    Budget smooth(1);
    smooth.observe(hard, draws({2, 2, 2, 2, 2, 2}));
    smooth.observe(easy, draws({-2, -2, -2, -2, -2, -2}));
    closeEnough(smooth.predict(hard, Goal::Decision)[3], .75, "incorrect smoothing");
    closeEnough(smooth.predict(sparse, Goal::Decision)[4], .5, "unseen category");
}
void largestGrid() {
    using Large = LearnedReplayBudget<61>;
    Large fit;
    std::vector<PairedOutcomes> repeated;
    for (unsigned i = 2; i < 64; i++)
        repeated.push_back(single(i, 1));
    auto pilot = row(0, 0);
    fit.observe(pilot, repeated);
    auto predicted = fit.predict(pilot, Large::Objective::Decision);
    for (unsigned n = 2; n <= 61; n++)
        closeEnough(predicted[n], .5, "overflow on large subset count", 1e-12);
    closeEnough(fit.predict(pilot, Large::Objective::Precision)[61], 0, "identical draws");
}
void errors() {
    Budget b;
    auto a = row(0, 0);
    std::array pilots{a};
    rejects([&] { Budget bad(-1); }, "negative prior");
    rejects([&] { Budget bad(std::numeric_limits<double>::infinity()); }, "infinite prior");
    rejects([&] { b.allocate({}, 4, Goal::Precision); }, "empty budget");
    rejects([&] { b.allocate(pilots, 1, Goal::Precision); }, "budget too small");
    rejects([&] { b.allocate(pilots, 6, Goal::Decision); }, "budget too large");
    rejects([&] { b.predict(a, Goal(42)); }, "unknown goal");
    rejects([&] { b.predict(row(0, 0, Scope(50)), Goal::Decision); }, "invalid scope");
    rejects([&] { b.observe(a, draws({1, 0, 1, 2, 0})); }, "no holdout");
    auto d = draws({1, 1, 1, 1, 1, 1});
    for (auto bad : {single(1, 1), single(3, 1), a.outcomes, PairedOutcomes{}}) {
        d[0] = bad;
        rejects([&] { b.observe(a, d); }, "malformed or reused draw");
    }
    a.outcomes = single(0, 2);
    rejects([&] { b.predict(a, Goal::Precision); }, "too few pilots");
    require(b.predict(row(0, 0), Goal::Decision) == Budget::Curve{}, "failed input changed allocation");
}
} // namespace
int main() {
    bruteForce();
    largestGrid();
    spend();
    errors();
}
