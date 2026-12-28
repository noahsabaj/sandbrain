#include "policy_iteration.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::rejects;
using Loop = PolicyIteration<2>;
using Example = Loop::Gate::Example;
Loop::Batch collect(const Loop &loop, uint64_t first, bool reverse) {
    auto batch = loop.begin();
    for (unsigned k = 0; k < 12; k++)
        for (unsigned seat : {0, 1}) {
            bool left = bool(k % 2);
            bool prefer = left != reverse;
            Example e{{left ? 1.f : -1.f, 0}, prefer ? 0 : 2, prefer ? 2 : 0};
            batch.trials.push_back({first + k, seat, true, e});
        }
    return batch;
}
void learn() {
    Loop loop("fixture");
    auto original = collect(loop, 0, false);
    auto a = loop.advance(original, .02);
    require(a.reached == 24 && a.proposed == 0 && a.correct == 12 && loop.step() == 1,
            "wrong initial scores");
    float previous = loop.current().logit({1, 0});
    require(previous > 0 && loop.current().logit({-1, 0}) < 0, "no conditional preference");
    rejects([&] { loop.advance(original, .02); }, "accepted stale batch");
    auto fresh = collect(loop, 12, true);
    auto sameRevision = collect(loop, 24, false);
    auto b = loop.advance(fresh, .02);
    require(b.proposed == 12 && b.correct == 0 && b.decisive == 24, "pre-update score uses future data");
    test::closeEnough(loop.current().logit({1, 0}), 0, "incorrect averaging of opposite evidence");
    rejects([&] { loop.advance(sameRevision, .02); }, "old policy with new keys");
    auto tied = collect(loop, 24, true);
    for (auto &t : tied.trials)
        t.example.parent = t.example.proposal;
    tied.trials.back().reached = false;
    auto t = loop.advance(tied, .02);
    require(t.decisive == 0 && t.reached == 23, "unreached decision counted");
    auto final = collect(loop, 36, false);
    loop.advance(final, .02);
    test::closeEnough(loop.current().logit({1, 0}), previous / 3, "ties diluted informative rounds");
}
void validate() {
    rejects([] { Loop bad(""); }, "missing provenance");
    Loop loop("primary"), other("different");
    auto batch = collect(loop, 12, false);
    rejects([&] { other.advance(batch, .02); }, "wrong actor pair");
    rejects([&] { loop.advance(loop.begin(), .02); }, "empty batch");
    auto invalid = [&](auto edit) {
        auto bad = batch;
        edit(bad);
        rejects([&] { loop.advance(bad, .02); }, "invalid batch accepted");
    };
    invalid([](auto &b) { b.trials.pop_back(); });
    invalid([](auto &b) { b.trials[0].seat = 2; });
    invalid([](auto &b) { b.trials[1].seat = 0; });
    invalid([](auto &b) { b.trials.back().reached = false; });
    invalid([](auto &b) { b.trials.back().example.input[1] = NAN; });
    invalid([](auto &b) { b.trials.back().example.parent = 3; });
    rejects([&] { loop.advance(batch, 0); }, "invalid regularizer");
    require(loop.step() == 0, "failed check spent revision");
    loop.advance(batch, .02);
    rejects([&] { loop.advance(collect(loop, 23, true), .02); }, "overlapping training starts");
    Loop second("primary");
    second.advance(collect(second, 0, true), .02);
    rejects([&] { loop.advance(collect(second, 80, false), .02); }, "same revision, different gate");
}
} // namespace
int main() try {
    learn();
    validate();
    std::cout << "On-policy snapshots, key pairing, pre-update metrics and averaging passed\n";
} catch (std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
