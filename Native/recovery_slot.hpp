#pragma once
#include "practice_league.hpp"
#include <optional>
namespace sb {
// Two controls for the combined practice score. Preserve coverage and
// ordering if no unprotected partner has a stronger claim on practice.
struct RecoverySlot {
    using Ticket = PracticeLeague::Ticket;
    std::vector<Ticket> uncertain, recovery;
    std::optional<PracticeLeague::Cell> priority;
    double decline = 0;
    static RecoverySlot choose(const PracticeLeague &league, size_t wave, size_t slots, size_t coverage) {
        std::map<int, double> uncertainty;
        for (auto &[cell, need] : league.measurements())
            uncertainty[cell.opponent] += need.uncertainty;
        require(coverage > 0 && coverage < slots && slots <= uncertainty.size(),
                "need measurements and a flexible place");
        auto order = league.schedule(wave, uncertainty.size(), coverage, false);
        std::stable_sort(order.begin() + coverage, order.end(), [&](auto a, auto b) {
            return uncertainty.at(a.opponent) > uncertainty.at(b.opponent);
        });
        RecoverySlot plan;
        plan.uncertain.assign(order.begin(), order.begin() + slots);
        plan.recovery = plan.uncertain;
        for (size_t i = coverage; i < order.size(); i++) {
            int id = order[i].opponent;
            auto &data = league.measurements();
            for (auto p = data.lower_bound({id, 0}); p != data.end() && p->first.opponent == id; ++p) {
                if (p->second.drop > plan.decline) {
                    plan.priority = p->first;
                    plan.decline = p->second.drop;
                }
            }
        }
        if (plan.priority) {
            Ticket rival{plan.priority->opponent, false};
            if (std::find(plan.uncertain.begin(), plan.uncertain.end(), rival) == plan.uncertain.end())
                plan.recovery.back() = rival;
        }
        return plan;
    }
};
} // namespace sb
