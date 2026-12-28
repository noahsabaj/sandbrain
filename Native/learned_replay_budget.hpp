#pragma once
#include "replay_evidence.hpp"
#include <limits>
#include <map>

namespace sb {

// Learn a value curve for the number of *additional* paired trials. Training
// panels and future queries must come from separate games. No identity,
// action or game-specific feature is required to allocate a new budget.
template <unsigned Maximum = 8> class LearnedReplayBudget {
    static_assert(Maximum >= 2 && Maximum <= 61);

  public:
    enum class Objective { Decision, Precision };
    using Curve = std::array<double, Maximum + 1>; // Indices 0 and 1 are unused.

  private:
    using Signature = std::pair<double, double>;
    struct Sums {
        double positions = 0;
        Curve decision{}, precision{};
        void add(const Curve &gains, double variance) {
            positions++;
            for (unsigned n = 2; n <= Maximum; n++) {
                decision[n] += gains[n];
                precision[n] -= variance / n;
            }
        }
        const Curve &get(Objective goal) const { return goal == Objective::Decision ? decision : precision; }
    };
    struct Population {
        Sums all;
        std::map<Signature, Sums> groups;
    };
    std::array<Population, 3> populations;
    double prior;
    static Signature signature(const ReplayPilot &p) {
        if (p.outcomes.count() != 2 || std::size_t(p.scope) >= 3)
            throw std::invalid_argument("expected two pilots and a valid scope");
        // These are exact dyadic fractions for two matched half-point scores.
        return {std::abs(p.outcomes.mean()), p.outcomes.variance()};
    }

  public:
    explicit LearnedReplayBudget(double priorPositions = 16) : prior(priorPositions) {
        if (!(std::isfinite(prior) && prior >= 0.))
            throw std::invalid_argument("invalid prior mass");
    }

    // Enumerate subsets by size and signed half-point sum. If the subset
    // chooses Q, evaluate it on its complement. A tie keeps P. Each paired
    // continuation appears on at most one side of any such split.
    void observe(const ReplayPilot &pilot, std::span<const PairedOutcomes> draws) {
        auto key = signature(pilot);
        if (draws.size() <= Maximum || draws.size() > 62)
            throw std::invalid_argument("missing independent scoring draws");
        constexpr int zero = 2 * Maximum;
        std::array<std::array<std::uint64_t, 4 * Maximum + 1>, Maximum + 1> histogram{};
        histogram[0][zero] = 1;
        int total = 0, squares = 0;
        unsigned count = 0;
        for (auto &x : draws) {
            if (x.count() != 1 || x.overlaps(pilot.outcomes))
                throw std::invalid_argument("invalid budget example");
            for (auto &priorDraw : draws.first(count))
                if (x.overlaps(priorDraw))
                    throw std::invalid_argument("duplicate training draw");
            int d = int(2 * x.mean());
            total += d;
            squares += d * d;
            ++count;
            // Descend to avoid including this draw twice. All counts are
            // bounded by binomial(62, 31), which fits in uint64_t.
            for (int i = int(std::min(count, Maximum)); i > 0; i--)
                for (int j = zero - 2 * (i - 1); j <= zero + 2 * (i - 1); j++)
                    histogram[i][j + d] += histogram[i - 1][j];
        }
        Curve rewards{};
        for (unsigned n = 2; n <= Maximum; n++) {
            std::uint64_t subsets = 0;
            double gain = 0;
            for (int j = -2 * int(n); j <= 2 * int(n); j++) {
                auto frequency = histogram[n][zero + j];
                subsets += frequency;
                if (j > 0)
                    gain += double(frequency) * (total - j);
            }
            rewards[n] = gain / (2. * (count - n) * subsets);
        }
        double variance = (int(count) * squares - total * total) / (4. * count * (count - 1));
        auto &pop = populations[std::size_t(pilot.scope)];
        pop.groups[key].add(rewards, variance);
        pop.all.add(rewards, variance);
    }

    Curve predict(const ReplayPilot &pilot, Objective objective) const {
        auto key = signature(pilot);
        if (objective != Objective::Decision && objective != Objective::Precision)
            throw std::invalid_argument("invalid allocation objective");
        const auto &pop = populations[std::size_t(pilot.scope)];
        Curve values{};
        if (pop.all.positions == 0)
            return values;
        const auto found = pop.groups.find(key);
        for (unsigned n = 2; n <= Maximum; n++) {
            auto mean = pop.all.get(objective)[n] / pop.all.positions;
            if (found == pop.groups.end()) {
                values[n] = mean;
                continue;
            }
            auto &group = found->second;
            double fraction = group.positions / (prior + group.positions);
            values[n] = std::lerp(mean, group.get(objective)[n] / group.positions, fraction);
        }
        return values;
    }

    // Decision value need not increase monotonically in the number of
    // confirmations. Solve the exact discrete allocation within each stratum.
    // Break ties by minimizing the sum of squared counts (even allocation).
    std::vector<unsigned> allocate(std::span<const ReplayPilot> pilots, std::size_t budget,
                                   Objective objective) const {
        auto n = pilots.size();
        if (!n || budget / n < 2 || (budget - 1) / n >= Maximum)
            throw std::invalid_argument("infeasible learned budget");
        auto extra = budget - 2 * n;
        struct Value {
            double gain = -std::numeric_limits<double>::infinity();
            double cost = 0;
        };
        auto width = extra + 1;
        if (width > std::vector<unsigned char>().max_size() / n)
            throw std::length_error("allocation stratum too large");
        std::vector<unsigned char> path(n * width);
        std::vector<Value> best(width), next(width);
        best[0].gain = 0;
        for (std::size_t i = 0; i < n; i++) {
            Curve curve = predict(pilots[i], objective);
            std::fill(next.begin(), next.end(), Value{});
            for (std::size_t used = 0; used <= extra; used++) {
                if (!std::isfinite(best[used].gain))
                    continue;
                for (unsigned k = 0; k <= Maximum - 2 && used + k <= extra; k++) {
                    auto gain = best[used].gain + (curve[k + 2] - curve[2]);
                    auto cost = best[used].cost + k * k;
                    auto &v = next[used + k];
                    if (gain > v.gain || (gain == v.gain && cost < v.cost)) {
                        v = {gain, cost};
                        path[i * width + used + k] = static_cast<unsigned char>(k);
                    }
                }
            }
            best.swap(next);
        }
        std::vector<unsigned> counts(n);
        for (std::size_t i = n; i-- > 0;) {
            auto increment = path[i * width + extra];
            counts[i] = 2 + increment;
            extra -= increment;
        }
        return counts;
    }
};
} // namespace sb
