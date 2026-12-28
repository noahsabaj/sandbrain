#include "island.hpp"
#include "test_helpers.hpp"
#include <set>

namespace {
using namespace sb;
using test::rejects;
using Circuit = Evolving<8, 5, 7, 6>;
using World = Islands<Circuit>;

bool exact(const Circuit &x, const Circuit &y) { return std::memcmp(&x, &y, sizeof(x)) == 0; }

void failureModes() {
    rejects([] { World w(1, 8, 2, 5); }, "lone island");
    rejects([] { World w(3, 7, 2, 5); }, "unpairable population");
    rejects([] { World w(3, 8, 0, 5); }, "empty selection");
    rejects([] { World w(3, 8, 8, 5); }, "no turnover");
    rejects([] { World w(INT_MAX, 8, 1, 5); }, "overflow");
    World w(4, 8, 2, 101);
    require(w.games() == 0, "nonzero initial exposure");
    rejects([&] { w.schedule(0); }, "zero games");
    rejects([&] { w.schedule(127); }, "missing game");
    rejects([&] { w.train(0); }, "pre-slate update");
    rejects([&] { w.score({}); }, "score without fixtures");
    w.schedule(128);
    rejects([&] { w.schedule(256); }, "changed pending games");
    rejects([&] { w.elite(); }, "premature standings");
    rejects([&] { w.reproduce(); }, "bred before results");
    vector<uint8_t> scored(127, 0);
    rejects([&] { w.score(scored); }, "partial winners accepted");
    scored.push_back(2);
    rejects([&] { w.score(scored); }, "unknown winning seat accepted");
    require(w.players().size() == 32, "incomplete slate changed archive");
    scored.back() = 0;
    auto wins = w.score(scored);
    require(std::all_of(wins.begin(), wins.end(), [](int n) { return n == 4; }), "first-seat exposure");
    require(w.players().size() == 36, "missing initial champions");
    rejects([&] { w.score(scored); }, "recorded twice");
    rejects([&] { w.train(33); }, "altered a frozen policy");
    rejects([&] { w.train(-1); }, "invalid ID");
    int loser = 0;
    while (std::find(w.elite().begin(), w.elite().end(), loser) != w.elite().end())
        ++loser;
    rejects([&] { w.train(loser); }, "updated a non-survivor");
    w.reproduce(true);
    rejects([&] { w.reproduce(); }, "reproduced twice");
}

void run(int groups, int members, int repeats) {
    int live = groups * members;
    World a(groups, members, 2, 292701), b(groups, members, 2, 292701);
    vector<Circuit> archive;
    for (int i = members; i < live; i += members)
        require(!exact(a.players()[i], a.players()[0]), "matching island seeds");
    for (int generation = 0; generation < repeats; ++generation) {
        int blocks = 1 << (generation % 4);
        int total = 4 * blocks * live;
        const auto &slate = a.schedule(total);
        require(int(slate.size()) == total && slate == b.schedule(total), "unrepeatable slate");
        vector<array<int, 3>> counts(live);
        vector<vector<int>> past(live);
        vector<int> expected(live);
        vector<uint8_t> outcomes(total);
        for (int m = 0; m < total; m += 2) {
            auto [i, j] = slate[m];
            auto reverse = slate[m + 1];
            require(reverse.first == j && reverse.second == i && i != j, "seat swap incorrect");
            require(i >= 0 && j >= 0 && std::min(i, j) < live && std::max(i, j) < int(a.players().size()),
                    "bad ID");
            for (int pos = 0; pos < 2; ++pos) {
                auto [self, foe] = slate[m + pos];
                if (self >= live)
                    continue;
                if (foe >= live)
                    past[self].push_back(foe);
                counts[self][foe >= live ? 2 : self / members == foe / members ? 0 : 1] += 2;
            }
            // Current players always lose to historical players. Otherwise
            // the lower numbered active player wins independently of seat.
            int top = std::max(i, j) >= live ? std::max(i, j) : std::min(i, j);
            outcomes[m] = top == j;
            outcomes[m + 1] = top == i;
            if (top < live)
                expected[top] += 2;
        }
        int same = generation ? blocks * 2 : blocks * 4, restored = generation ? blocks * 2 : 0;
        for (int id = 0; id < live; ++id) {
            require(counts[id] == array{same, same, restored} && a.games() == 2 * same + restored,
                    "unbalanced origins");
            std::sort(past[id].begin(), past[id].end());
            require(past[id] == past[id / members * members], "different historical rivals in one island");
        }
        require(a.score(outcomes) == expected && b.score(outcomes) == expected,
                "selected by wrong primary game");
        auto retain = a.elite();
        require(int(retain.size()) == 2 * groups && retain == b.elite(), "unstable tie ordering");
        vector<Circuit> originals;
        for (int g = 0; g < groups; ++g) {
            int first = retain[g * 2], second = retain[g * 2 + 1];
            require(first / members == g && second / members == g && first != second &&
                        expected[first] >= expected[second],
                    "wrong island ranking");
            for (int id = g * members; id < (g + 1) * members; ++id)
                if (id != first)
                    require(expected[id] <= expected[second], "skipped a stronger survivor");
            originals.push_back(a.players()[first]);
            archive.push_back(originals.back());
        }
        for (int id : retain) {
            a.train(id).intercept[1] += 1;
            b.train(id).intercept[1] += 1;
        }
        auto prev = a.players();
        bool anchor = generation % 2 == 0;
        a.reproduce(anchor);
        b.reproduce(anchor);
        for (int id = 0; id < live; ++id) {
            int group = id / members;
            int parent = retain[2 * group + id % 2];
            require(parent == a.lineage()[id] && parent == b.lineage()[id], "wrong lineage");
            const Circuit &child = a.players()[id];
            if (id % members < 2)
                require(exact(child, anchor && id % members == 0 ? originals[group] : prev[parent]),
                        "unexpected retained state");
            child.validate();
            require(exact(child, b.players()[id]), "seed did not replay");
        }
        require(a.players().size() == live + archive.size(), "lost snapshot");
        for (size_t k = 0; k < archive.size(); ++k)
            require(exact(a.players()[live + k], archive[k]), "archive was trained or mutated");
    }
}
} // namespace

int main() try {
    failureModes();
    // Every participant gets credit for a drawn game. A draw with
    // an archived opponent counts for the active player only.
    World tied(4, 8, 2, 421);
    for (int gen = 0; gen < 2; gen++) {
        auto slate = tied.schedule(256);
        vector<uint8_t> outcomes(slate.size(), 2);
        outcomes.front() = 3;
        rejects([&] { tied.halfPoints(outcomes); }, "invalid drawn result");
        outcomes.front() = 0;
        vector<int> points(32, tied.games());
        if (slate[0].first < 32)
            ++points[slate[0].first];
        if (slate[0].second < 32)
            --points[slate[0].second];
        require(tied.halfPoints(outcomes) == points, "draw scoring changed");
        tied.reproduce(true);
    }
    run(4, 8, 8);
    run(3, 4, 7);
    std::cout << "Paired island schedules, immutable history and gradient inheritance passed.\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
