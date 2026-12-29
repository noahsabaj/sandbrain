#pragma once
#include "player.hpp"
namespace sbx {
// Model progress is measured on paired games with a disjoint, training-only
// panel. Only the assigned objective can affect that condition's scheduler.
struct Monitor {
    double round = 0, match = 0;
    double utility(int objective) const {
        return objective == MatchOnly ? match : objective == RoundOnly ? round : .5 * (round + match);
    }
};
template <int Modes> struct Distribution {
    using Budget = std::int64_t;
    std::array<int, Modes> prior{};
    std::array<Budget, Modes> used{}, quota{};
    std::array<double, Modes> benefit{};
    std::array<U, Modes> visits{};
    U step = 0, origin = 0;
    Budget target = 0, first = 0;
    bool adaptive = false, locked = false;
    static Budget total(const std::array<Budget, Modes> &a) {
        return std::accumulate(a.begin(), a.end(), Budget(0));
    }
    void init(std::array<int, Modes> shares, Budget decisions, U seed, bool learned) {
        *this = {};
        prior = shares;
        target = decisions;
        origin = seed;
        adaptive = learned;
        require(target > 0 && target % 200 == 0 && std::accumulate(prior.begin(), prior.end(), 0) == 100,
                "schedule units");
        first = target / 2;
        for (int k = 0; k < Modes; k++) {
            require(prior[k] >= 0, "negative share");
            quota[k] = first * prior[k] / 100;
        }
        locked = false;
    }
    // First half samples the common fixed distribution. Allocate the rest
    // according to a regularized softmax over out-of-sample practice gains.
    // Every change, including the held-out measurement, is recorded.
    void allocate() {
        require(!locked && total(used) == first, "premature adaptation");
        std::array<double, Modes> weights{};
        double sum = 0;
        for (int i = 0; i < Modes; i++) {
            double gain = benefit[i] / (visits[i] + 1.0);
            double tilt = adaptive ? std::clamp(12.0 * gain, -1.6, 1.6) : 0;
            sum += (weights[i] = prior[i] * std::exp(tilt));
        }
        Budget remain = target - first;
        for (int i = 0; i < Modes; i++)
            quota[i] += Budget(remain * weights[i] / sum);
        // Account for indivisible final samples without starving a group.
        quota[std::max_element(prior.begin(), prior.end()) - prior.begin()] += target - total(quota);
        locked = true;
    }
    int next() {
        if (total(used) == target)
            return -1;
        if (!locked && total(used) == first)
            allocate();
        double best = -1e100;
        int chosen = -1;
        for (int i = 0; i < Modes; i++)
            if (used[i] < quota[i]) {
                double missing = double(quota[i] - used[i]) / double(quota[i]);
                double rank = missing + .12 * randPair(origin ^ (step * 131071u), i);
                if (rank > best) {
                    chosen = i;
                    best = rank;
                }
            }
        require(chosen >= 0, "inconsistent allocation");
        return chosen;
    }
    void submit(int i, Budget active, int task, Monitor before, Monitor after) {
        require(active > 0 && active <= quota[i] - used[i], "invalid decision accounting");
        double delta = after.utility(task) - before.utility(task);
        require(std::isfinite(delta) && std::abs(delta) <= 2.000001, "invalid paired outcome");
        benefit[i] += delta;
        visits[i]++;
        step++;
        used[i] += active;
    }
};
} // namespace sbx
