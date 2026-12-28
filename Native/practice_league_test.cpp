#include "practice_league.hpp"
#include "test_helpers.hpp"
namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using Game = PracticeLeague::Game;
const std::array ids{0, 2, 4, 6, 8, 10};
std::vector<Game> makePanel(int time) {
    std::vector<Game> set;
    for (int id : ids)
        for (int theme : {0, 1})
            for (int k = 0; k < 8; k++)
                for (int s : {0, 1}) {
                    int pts = 0;
                    if (id == 0)
                        pts = 2;
                    if (id == 6)
                        pts = s * 2;
                    if (id == 8)
                        pts = (k % 2) * 2;
                    if (id == 10 && theme == 1)
                        pts = time == 1 ? 2 : 0;
                    set.push_back({uint64_t(100 + id * 20 + theme * 8 + k), theme, id, s, pts});
                }
    return set;
}
void coverage() {
    PracticeLeague pool(ids, 2);
    std::map<int, int> count;
    for (unsigned round = 0; round < 3; round++) {
        auto plan = pool.schedule(round, 4, 2, false);
        std::set<int> distinct;
        for (auto t : plan) {
            require(distinct.insert(t.opponent).second, "repeated opponent");
            if (t.coverage)
                count[t.opponent]++;
        }
        require(plan.size() == 4 && plan[0].coverage && plan[1].coverage && !plan[2].coverage, "ticket role");
    }
    for (auto i : ids)
        require(count[i] == 1, "no coverage");
    rejects([&] { pool.schedule(1, 4, 0, false); }, "no protected exposure");
    rejects([&] { pool.schedule(1, 7, 1, false); }, "oversized pool");
    rejects([&] { pool.schedule(1, 2, 3, false); }, "excess coverage");
    rejects([&] { pool.schedule(1, 4, 1, true); }, "missing results");
}
void progress() {
    PracticeLeague p(ids, 2);
    p.observe(0, makePanel(0));
    auto old = p.schedule(0, 4, 2, true);
    require(old[2].opponent == 6 && old[3].opponent == 8, "did not select close contests");
    auto second = makePanel(1);
    std::reverse(second.begin(), second.end());
    p.observe(50, second);
    require(p.measurements().at({10, 1}).drop == 0, "confused gain with loss");
    p.observe(100, makePanel(2));
    auto v = p.measurements().at({10, 1});
    closeEnough(v.past, 1., "earlier capability lost from archive");
    closeEnough(v.drop, 1., "consistent regression");
    closeEnough(p.measurements().at({10, 0}).drop, 0., "other situation contaminated");
    closeEnough(p.measurements().at({6, 0}).rate, .5, "paired rate");
    auto next = p.schedule(0, 4, 2, true);
    require(next[2].opponent == 10 && next[3].opponent == 6, "past weakness ignored");
    p.observe(101, makePanel(1));
    require(p.measurements().at({10, 1}).drop == 0, "stale deficit");
    auto noisy = makePanel(1);
    for (auto &g : noisy)
        if (g.opponent == 10 && g.layout == 1 && g.key % 8 == 0)
            g.points = 0;
    p.observe(102, noisy);
    closeEnough(p.measurements().at({10, 1}).drop, 0., "one paired loss treated as certain");
    closeEnough(p.measurements().at({10, 1}).rate, .875, "wrong noise fixture");
}
void malformed() {
    rejects([] { PracticeLeague p(std::array{0, 0}, 1); }, "bad roster");
    rejects([] { PracticeLeague p(ids, 0); }, "empty schedule");
    PracticeLeague p(ids, 2);
    auto panel = makePanel(0);
    p.observe(1, panel);
    rejects([&] { p.observe(1, panel); }, "duplicate probe");
    auto plan = p.schedule(2, 4, 2, true);
    for (int m = 0; m < 7; m++) {
        auto x = panel;
        if (m == 0)
            x.pop_back();
        if (m == 1)
            x.push_back(x[0]);
        if (m == 2)
            x[0].points = 3;
        if (m == 3)
            x[0].seat = -1;
        if (m == 4)
            x[0].key = x[1].key = 987654;
        if (m == 5)
            x.erase(x.begin(), x.begin() + 2);
        if (m == 6)
            x[0].opponent = 234;
        rejects([&] { p.observe(2, x); }, "invalid panel accepted");
        require(p.schedule(2, 4, 2, true) == plan, "bad data affected schedule");
    }
    p.observe(2, panel);
}
} // namespace
int main() {
    coverage();
    progress();
    malformed();
}
