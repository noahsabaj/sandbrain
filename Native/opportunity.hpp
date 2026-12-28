#pragma once
#include "package.hpp"
namespace sb {
// Learn which regions of the simulator and input channels produce useful
// comparisons. One trial is a matched pair. Unreached proposals cost a
// trial and cannot be credited with an effect.
class Opportunity {
    struct Arm {
        double attempts = 0, changes = 0;
    };
    vector<Arm> bins;

  public:
    explicit Opportunity(size_t count) : bins(count) { require(count > 0, "empty curriculum"); }
    void observe(size_t id, bool reached, bool different) {
        require(id < bins.size() && (reached || !different), "invalid counterfactual");
        auto &b = bins[id];
        b.attempts += 1;
        b.changes += int(different);
    }
    // Decay old evidence as the actor and opposition change. Square the
    // posterior mean to spend most of the budget on consequential choices.
    // Reserve a uniform share so previously inert choices can return.
    vector<double> weights(double explore = .2) const {
        require(explore > 0 && explore <= 1, "invalid exploration share");
        vector<double> w;
        double total = 0;
        for (const auto &b : bins) {
            double mean = (b.changes + 1) / (b.attempts + 10);
            double score = mean * mean + mean * (1 - mean) / (b.attempts + 11);
            total += score;
            w.push_back(score);
        }
        for (double &p : w)
            p = explore / w.size() + (1 - explore) * p / total;
        return w;
    }
    void age(double factor = .92) {
        require(factor >= 0 && factor <= 1, "invalid curriculum decay");
        for (auto &b : bins) {
            b.attempts *= factor;
            b.changes *= factor;
        }
    }
};
// Validate the intervention independently of model predictions. Indices
// returned are absolute output offsets within the chosen category.
template <class Action> struct SingleChange {
    int first = 0, second = 0, sign = 0;
    SingleChange(span<const int> widths, span<const Action> baseline, span<const Action> other,
                 size_t category, int seat, int baseWinner, int otherWinner) {
        require(!baseline.empty() && baseline.size() == other.size() &&
                    category < widths.size() && (seat == 0 || seat == 1) &&
                    (baseWinner == 0 || baseWinner == 1) && (otherWinner == 0 || otherWinner == 1),
                "invalid comparison");
        for (size_t i = 0; i < baseline.size(); ++i)
            if (baseline[i].size() != widths.size() || other[i].size() != widths.size())
                throw std::invalid_argument("wrong command count");
        uint64_t start = 0;
        for (size_t j = 0; j < widths.size(); ++j) {
            require(widths[j] > 0 && start + widths[j] <= uint64_t(std::numeric_limits<int>::max()),
                    "invalid command width");
            for (size_t i = 0; i < baseline.size(); ++i) {
                uint64_t x = baseline[i][j], y = other[i][j];
                bool target = i + 1 == baseline.size() && j == category;
                if (x >= uint64_t(widths[j]) || y >= uint64_t(widths[j]) || (x != y) != target)
                    throw std::invalid_argument("fork differs outside the designated decision");
                if (target) {
                    first = int(start + x);
                    second = int(start + y);
                }
            }
            start += widths[j];
        }
        sign = int(baseWinner == seat) - int(otherWinner == seat);
    }
};
} // namespace sb
