#include "competitive.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using Trial = Competitive::Match;
void updates() {
    using Trainer = CounterfactualReadout<2, 4>;
    Trainer t;
    Trainer::Features h{.25f, -.5f};
    Trainer::Logits z{4, 1, 2, -3};
    array<float, 8> a{}, b{};
    t.learn(h, z, 1, 3, 2, 1, 2, 2);
    require(t.comparisons == 1 && !t.decisive, "spurious label");
    rejects([&] { t.propose(a, b, .5f); }, "updated a tie");
    t.learn(h, z, 1, 3, 2, 1, 0, 2);
    auto old = a;
    t.propose(a, b, .5f);
    require(a == old && b[0] == 0 && b[3] == 0 && b[4] == 0 && b[7] == 0, "unrelated parameters moved");
    closeEnough(std::inner_product(b.begin(), b.end(), b.begin(), 0.), .25, "wrong step norm");
    require(b[1] > b[2] && b[5] < b[6] && b[1] == -b[2], "preference direction");
    closeEnough(t.direction[1], .25 * logistic(1), "wrong pairwise gradient");
    Trainer reversed;
    reversed.learn(h, z, 1, 3, 1, 2, 2, 0);
    require(reversed.direction == t.direction, "reversing a pair changed its effect");
    rejects([&] { t.learn(h, z, 1, 3, 0, 1, 2, 1); }, "category mismatch");
    rejects([&] { t.learn(h, z, 1, 3, 1, 1, 0, 2); }, "same command");
    rejects([&] { t.propose(a, a, 1); }, "mutated parent");
    rejects([&] { t.learn(h, z, 1, 3, 1, 2, -1, 0); }, "invalid points");
}
void selection() {
    vector<Trial> base;
    for (uint64_t k = 0; k < 8; ++k)
        for (int seat : {0, 1})
            base.push_back({k, 0, 1, seat, 0});
    auto better = [&](int keys) {
        auto copy = base;
        for (int i = 0; i < keys; ++i)
            copy[2 * i].points = 2;
        return copy;
    };
    auto weak = better(5), good = better(6), best = better(7);
    using Pair = array<span<const Trial>, 2>;
    auto abstain = Competitive::select(base, Pair{weak, base}, 8);
    require(!abstain.winner && !abstain.comparisons[0].accepted, "ignored multiple trials");
    closeEnough(abstain.cutoff, .025, "selection cutoff");
    auto pass = Competitive::select(base, Pair{good, best}, 8);
    require(pass.winner == 1 && !pass.comparisons[0].accepted && pass.comparisons[1].accepted,
            "incorrect best update");
    require(Competitive::select(base, Pair{best, best}, 8).winner == 0, "unstable tie preference");
    rejects([&] { Competitive::select(base, {}, 8); }, "no candidates");
    rejects([&] { Competitive::select(base, Pair{good, best}, 9); }, "short sample");
    rejects([&] { Competitive::select(base, Pair{good, best}, 8, NAN); }, "invalid selection risk");
    weak[0].key += 32;
    rejects([&] { Competitive::select(base, Pair{best, weak}, 8); }, "unmatched late candidate");
}
void outcomes() {
    // Three keys, two seats each. Exact sum distribution with weights 2, 2 and 4.
    closeEnough(Competitive::tail(array{2, -2, 4}), .375, "wrong exact probability");
    closeEnough(Competitive::tail(array{0, 0}), 1, "ties count as wins");
    vector<Trial> early, late;
    for (int k = 0; k < 10; k++)
        for (int seat : {0, 1}) {
            early.push_back({uint64_t(k), 1, 2, seat, 0});
            late.push_back({uint64_t(k), 1, 2, seat, 2});
        }
    auto r = Competitive::compare(early, late);
    closeEnough(r.probability, 1. / 1024, "seats treated independently", 1e-12);
    closeEnough(r.delta(), 100, "wrong point scale");
    Competitive::Gate gate("base", 3, 10);
    closeEnough(gate.cutoff(), .05 / 3, "missing multiple-comparison control");
    auto bad = late;
    bad[0].opponent = 9;
    rejects([&] { gate.challenge("base", "next", early, bad); }, "mismatched rival");
    rejects([&] { gate.challenge("base", "next", span(early).first(18), span(late).first(18)); },
            "few starts");
    rejects([&] { gate.challenge("base", "base", early, late); }, "sham promotion");
    require(!gate.challenge("base", "worse", late, early).accepted && gate.current() == "base",
            "promoted loser");
    rejects([&] { gate.challenge("base", "next", early, late); }, "reused starts");
    auto advance = [&] {
        for (auto *rows : {&early, &late})
            for (auto &match : *rows)
                match.key += 10;
    };
    advance();
    require(gate.challenge("base", "next", early, late).accepted && gate.current() == "next", "missed win");
    rejects([&] { gate.challenge("base", "new", early, late); }, "stale parent");
    advance();
    auto marginal = early;
    marginal[2].points = 2;
    auto test = gate.challenge("next", "edge", early, marginal);
    require(!test.accepted && test.delta() > 0 && gate.current() == "next", "unconfirmed improvement");
    rejects([&] { gate.challenge("next", "best", early, late); }, "budget exceeded");
    Competitive::Gate fresh("base", 1, 10);
    fresh.exclude(early.front().key);
    rejects([&] { fresh.challenge("base", "later", early, late); }, "trained on validation key");
    late[0].seat = 1;
    early[0].seat = 1;
    rejects([&] { Competitive::compare(early, late); }, "repeated seat");
}
} // namespace
int main() try {
    updates();
    selection();
    outcomes();
    std::cout << "Counterfactual credit and promotion checks passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
