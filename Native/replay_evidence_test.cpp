#include "learned_update.hpp"
#include "policy_iteration.hpp"
#include "replay_evidence.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
PairedOutcomes pairAt(unsigned start, int x, int y) {
    PairedOutcomes out;
    out.add(start, std::max(-x, 0), std::max(x, 0));
    out.add(start + 1, std::max(-y, 0), std::max(y, 0));
    return out;
}
void moments() {
    PairedOutcomes a;
    rejects([&] { a.mean(); }, "empty comparison");
    rejects([&] { a.expectedScores(); }, "empty alternatives");
    a.add(0, 2, 1);
    rejects([&] { a.crossProduct(); }, "singleton repeat");
    rejects([&] { a.add(0, 0, 2); }, "same draw counted twice");
    rejects([&] { a.add(64, 2, 0); }, "stream collision");
    rejects([&] { a.add(1, -1, 1); }, "negative score");
    rejects([&] { a.add(1, 1, 3); }, "invalid proposal");
    a.add(63, 0, 2);
    closeEnough(a.mean(), .25, "partial points");
    closeEnough(a.variance(), 1.125, "paired variance");
    closeEnough(a.crossProduct(), -.5, "cross product of independent draws");
    a.add(3, 2, 2);
    auto [before, after] = a.expectedScores();
    closeEnough(before, 2. / 3, "parent score");
    closeEnough(after, 5. / 6, "proposal score");
    closeEnough(after - before, a.mean(), "paired difference");
    closeEnough(a.mean(), 1. / 6, "ties count toward expectations");
    closeEnough(a.crossProduct(), -1. / 6, "all ordered pairs");
}
void attenuation() {
    constexpr auto d = Scope::Decision, s = Scope::Segment;
    ReplayPilot q{3, d, pairAt(0, 2, 2)};
    auto mixed = pairAt(4, 0, 2), steady = pairAt(4, 1, 1);
    std::array<ReplayPilot, 5> calibration{q,
                                           ReplayPilot{3, d, pairAt(0, 2, 2)},
                                           {6, d, pairAt(0, 2, 2)},
                                           {4, d, pairAt(0, 1, 1)},
                                           {4, s, pairAt(0, 2, -2)}};
    ReplayEvidence model(calibration);
    auto estimate = model.estimate(q, mixed);
    closeEnough(estimate.variance, 1. / 6, "variance stabilization");
    closeEnough(estimate.effect(), .375, "self and same-fold exclusion");
    closeEnough(model.estimate(q, steady).effect(), .5, "deterministic evidence");
    q.outcomes = pairAt(0, -2, -2);
    closeEnough(model.estimate(q, mixed).effect(), .375, "pilot direction became the label");
    closeEnough(model.estimate(q, pairAt(2, -2, 0)).effect(), -.375, "effect sign reversal");
    mixed.add(6, 0, 2);
    mixed.add(7, 0, 0);
    require(model.estimate(q, mixed).reliability > estimate.reliability, "more agreement failed to help");
    q.scope = s;
    require(model.estimate(q, steady).effect() == 0, "unstable sequence got decision trust");
    q.scope = Scope::Remainder;
    require(model.estimate(q, mixed).effect() == 0, "no calibration support");
    rejects([&] { model.estimate(q, pairAt(1, 2, 2)); }, "pilot reused for training");
    q.scope = Scope(8);
    rejects([&] { model.estimate(q, mixed); }, "invalid intervention");
}
void spending() {
    std::array pilots{pairAt(0, 0, 0), pairAt(0, 2, 0), pairAt(0, 2, -2), pairAt(0, 0, -2)};
    for (unsigned budget = 8; budget <= 32; ++budget) {
        auto n = ReplayEvidence::allocate(pilots, budget, 2, 8);
        require(std::accumulate(n.begin(), n.end(), 0u) == budget &&
                    *std::min_element(n.begin(), n.end()) >= 2 && *std::max_element(n.begin(), n.end()) <= 8,
                "confirmation budget mismatch");
        if (budget == 16)
            require(n[1] > n[0] && n[2] > n[0] && n[1] == n[3], "unhelpful allocation");
    }
    rejects([&] { ReplayEvidence::allocate(pilots, 7, 2, 8); }, "insufficient floor");
    rejects([&] { ReplayEvidence::allocate(pilots, 33, 2, 8); }, "infeasible ceiling");
    rejects([&] { ReplayEvidence::allocate({}, 0, 2, 8); }, "empty allocation");
    rejects([&] { ReplayEvidence::allocate(pilots, 0, 1, 4); }, "zero allocation");
    pilots[1] = {};
    rejects([&] { ReplayEvidence::allocate(pilots, 16, 2, 8); }, "unmeasured pilot");
}
void credit() {
    int a[]{1}, b[]{2, 2, 2, 2};
    std::array paths{std::span<const int>(a), std::span<const int>(b)};
    double total = 0;
    auto add = [&](int mark, double credit) { total += mark * credit; };
    sequenceCredit<int>(paths, -.5, add);
    closeEnough(total, -.75, "long path changed total learning mass");
    paths[1] = {};
    rejects([&] { sequenceCredit<int>(paths, 1, add); }, "missing path");
    closeEnough(total, -.75, "partial credit after rejection");
    rejects([&] { sequenceCredit<int>({}, 0, add); }, "missing sequence");
}
void weightedLearning() {
    using Gate = UpdateGate<1>;
    std::array<Gate::Example, 2> rows{Gate::Example{{1}, 2, 0, .25}, {{1}, 0, 2, .75}};
    Gate g;
    g.fit(rows, .1);
    std::array<Gate::Example, 4> integer{Gate::Example{{1}, 2, 0}, {{1}, 0, 2}, {{1}, 0, 2}, {{1}, 0, 2}};
    Gate copy;
    copy.fit(integer, .1);
    closeEnough(g.logit({1}), copy.logit({1}), "weight did not match replicates");
    using Edit = LearnedUpdate<1, 2>;
    vector<Edit::Example> own;
    for (unsigned key : {1, 2, 3})
        for (auto r : rows)
            own.push_back({{1}, {-1, 1}, r.parent, r.proposal, key, r.weight});
    std::array<float, 2> basis{-1, 1};
    auto result = Edit::fit(own, basis, 2, .02, .1);
    require(result.delta[1] > 0 && result.delta[0] < 0, "edit ignored relative evidence");
    for (auto &r : own)
        r.weight = 0;
    require(Edit::fit(own, basis, 2, .02, .1).norm == 0, "no trust changed actor");
    for (double invalid : {-1., 1.01, double(NAN)}) {
        rows[0].weight = own[0].weight = invalid;
        rejects([&] { g.fit(rows, .1); }, "invalid gate credit");
        rejects([&] { Edit::fit(own, basis, 2, .02, .1); }, "invalid readout credit");
    }
    PolicyIteration<1> loop("test");
    for (unsigned key : {1, 2}) {
        auto batch = loop.begin();
        for (unsigned seat : {0, 1})
            batch.trials.push_back({key, seat, true, {{1}, 0, 2, key == 1 ? 1. : 0.}});
        auto before = loop.current().bias;
        auto stats = loop.advance(batch, .02);
        if (key == 2)
            require(before > 0 && stats.decisive == 0 && loop.current().bias == before,
                    "gating diluted by no evidence");
    }
}
} // namespace
int main() {
    moments();
    attenuation();
    spending();
    credit();
    weightedLearning();
}
