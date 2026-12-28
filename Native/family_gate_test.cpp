#include "family_gate.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;

struct Panel {
    vector<FamilyGate::Match> a, b;
    // Interleave three family labels. Each nonzero change converts two
    // draws on one key into a pair of wins or a pair of losses.
    Panel(uint64_t first, array<int, 3> changes) {
        for (int seat : {1, 0})
            for (int row = 0; row < 8; ++row)
                for (int id = 0; id < 3; ++id) {
                    auto key = first + 3 * row + id;
                    a.push_back({key, row, id, seat, 1});
                    b.push_back(a.back());
                    if (row < std::abs(changes[id]))
                        b.back().points += changes[id] > 0 ? 1 : -1;
                }
    }
    FamilyGate::Verdict submit(FamilyGate &gate, string parent = "A", string trial = "B") const {
        return gate.challenge(parent, trial, a, b);
    }
};

void promotion() {
    FamilyGate gate("A", 4, 8, {2, 0, 1});
    closeEnough(gate.cutoff(), .0125, "uncorrected promotion cutoff");
    auto specialist = Panel(100, {8, 0, 0}).submit(gate);
    require(specialist.pooledPass && specialist.improved == 1 && !specialist.accepted,
            "promoted a one-family specialist");

    Panel worse(200, {8, -1, 8});
    auto v = worse.submit(gate);
    require(v.pooledPass && v.regressed == 1 && v.improved == 2 && !v.accepted && gate.current() == "A",
            "pooled result hid a regression");
    closeEnough(v.byFamily.at(1).delta(), -6.25, "negative family delta");
    rejects([&] { worse.submit(gate, "A", "C"); }, "reused a rejected panel");

    // Six independent key gains pass at .05, but fail at .05 / 4.
    auto weak = Panel(300, {2, 2, 2}).submit(gate);
    closeEnough(weak.probability, 1. / 64, "wrong sign-flip block");
    require(!weak.pooledPass && weak.improved == 3 && !weak.accepted, "ignored planned attempts");

    auto good = Panel(400, {4, 3, 0}).submit(gate);
    require(good.accepted && good.pooledPass && good.improved == 2 && !good.regressed &&
                gate.current() == "B" && good.keys == 24 && good.gains == 14 && good.losses == 0,
            "failed valid multi-family promotion");
    closeEnough(good.probability, 1. / 128, "seats not paired");
    closeEnough(good.delta(), 100. * 7 / 48, "pooled score units");
    closeEnough(good.byFamily.at(0).delta(), 25, "first family score");
    require(good.byFamily.at(2).keys == 8 && good.byFamily.at(2).delta() == 0, "lost tied family");
    rejects([&] { Panel(500, {8, 8, 8}).submit(gate, "B", "C"); }, "extra attempt allowed");

    FamilyGate four("A", 1, 8, {0, 1, 2, 42});
    Panel half(500, {7, 7, 0});
    for (int i = 0; i < 16; ++i) {
        half.a.push_back({uint64_t(530 + i / 2), 1, 42, i % 2, 0});
        half.b.push_back(half.a.back());
    }
    auto split = half.submit(four);
    require(split.pooledPass && split.improved == 2 && !split.accepted, "accepted exactly half");
}

void design() {
    rejects([] { FamilyGate("A", 2, 3, {1}); }, "only one family");
    rejects([] { FamilyGate("A", 2, 3, {4, 1, 4}); }, "duplicate family ID");
    rejects([] { FamilyGate("A", 0, 3, {0, 1}); }, "no attempts");
    rejects([] { FamilyGate("A", 1, 0, {0, 1}); }, "no minimum");
    rejects([] { FamilyGate("A", 1, 4, {0, 1}, NAN); }, "invalid risk");
    Panel regular(2000, {8, 8, 8});
    FamilyGate gate("A", 2, 8, {0, 1, 2});
    gate.exclude(1980);
    rejects([&] { Panel(1970, {8, 8, 8}).submit(gate); }, "included a screening key");
    rejects([&] { regular.submit(gate, "A", "A"); }, "same identity");
    rejects([&] { regular.submit(gate, "A", ""); }, "empty candidate");
    auto malformed = [&](auto edit) {
        auto broken = regular;
        edit(broken);
        rejects([&] { broken.submit(gate); }, "invalid family panel");
    };
    malformed([](Panel &p) { p.b.front().points = -1; });
    malformed([](Panel &p) { p.b.front().layout += 1; });
    malformed([](Panel &p) { p.b.back().opponent = 1; });
    malformed([](Panel &p) { p.a.pop_back(); });
    malformed([](Panel &p) { p.a[0].seat = p.b[0].seat = 0; });
    // These preserve every individual seat pairing.
    for (int label : {1, 9})
        malformed([&](Panel &p) {
            for (size_t i : {0, 24})
                p.a[i].opponent = p.b[i].opponent = label;
        });
    malformed([](Panel &p) {
        for (size_t i : {1, 25})
            p.a[i].key = p.b[i].key = p.a.front().key;
    });
    malformed([](Panel &p) {
        p.a.resize(42);
        p.b.resize(42);
    });
    require(regular.submit(gate).accepted, "invalid request consumed a key or attempt");
    Panel more(3000, {8, 8, 8});
    rejects([&] { more.submit(gate); }, "stale parent allowed");
    rejects([&] { regular.submit(gate, "B", "C"); }, "reused promoted panel");
    require(more.submit(gate, "B", "C").accepted && gate.current() == "C", "lost second attempt");
}
} // namespace

int main() try {
    design();
    promotion();
    std::cout << "Balanced family selection, exact paired evidence and validation isolation passed.\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
