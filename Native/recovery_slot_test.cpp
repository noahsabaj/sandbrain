#include "recovery_slot.hpp"
#include "test_helpers.hpp"
namespace {
using namespace sb;
using test::rejects;
using Replay = RecoverySlot;
const std::array opponents{2, 5, 6, 3};
auto matches(int challenged) {
    vector<PracticeLeague::Game> games;
    for (int opponent : opponents)
        for (int map = 0; map < 2; map++)
            for (int trial = 0; trial < 5; trial++)
                for (int seat = 0; seat < 2; seat++) {
                    int win = opponent == 6 || opponent == 5 ? seat : 1;
                    if (opponent == challenged && map == 1)
                        win = 0;
                    games.push_back({uint64_t(30 + trial), map, opponent, seat, win * 2});
                }
    return games;
}
void policy() {
    PracticeLeague league(opponents, 2);
    rejects([&] { Replay::choose(league, 0, 3, 1); }, "missing probe");
    auto baseline = matches(-1);
    league.observe(0, baseline);
    auto initial = Replay::choose(league, 0, 3, 1);
    require(!initial.priority && initial.uncertain == initial.recovery &&
                initial.recovery == league.schedule(0, 3, 1, true),
            "tie order changed");
    auto now = matches(3);
    league.observe(1, now);
    PracticeLeague noHistory(opponents, 2);
    noHistory.observe(1, now);
    auto plan = Replay::choose(league, 0, 3, 1);
    require(plan.uncertain == noHistory.schedule(0, 3, 1, true), "uncertainty changed with history");
    require(plan.priority == PracticeLeague::Cell{3, 1} && plan.decline == 1 &&
                plan.uncertain.back().opponent == 6 && plan.recovery.back().opponent == 3,
            "regression ignored");
    require(plan.recovery.front() == plan.uncertain.front() && plan.recovery[1] == plan.uncertain[1],
            "replaced a protected or leading entry");
    auto full = Replay::choose(league, 0, 4, 1);
    require(full.uncertain == full.recovery, "reordered retained partners");
    auto guaranteed = Replay::choose(league, 3, 3, 1);
    require(!guaranteed.priority && guaranteed.recovery[0] == Replay::Ticket{3, true},
            "duplicate protection");
    league.observe(2, baseline);
    require(!Replay::choose(league, 0, 3, 1).priority, "kept old debt after recovery");
    rejects([&] { Replay::choose(league, 0, 2, 2); }, "no optional place");
    rejects([&] { Replay::choose(league, 0, 5, 2); }, "missing opponent");
}
} // namespace
int main() { policy(); }
