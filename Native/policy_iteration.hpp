#pragma once
#include "update_gate.hpp"
#include <cstdint>
#include <utility>
#include <map>
#include <set>
#include <string>

namespace sb {
// The host must actually play the supplied snapshot on both branches
// before and after the intervention. Each batch is valid for one revision.
template <std::size_t D> class PolicyIteration {
  public:
    using Gate = UpdateGate<D>;
    struct Trial {
        std::uint64_t key;
        unsigned seat;
        bool reached;
        typename Gate::Example example;
    };
    struct Batch {
        std::string source;
        std::size_t revision;
        std::vector<Trial> trials;
    };
    struct Stats {
        std::size_t reached{}, decisive{}, correct{}, proposed{};
    };
    const Gate &current() const noexcept { return gate; }
    std::size_t step() const noexcept { return revision; }
    explicit PolicyIteration(std::string identity) : pair(std::move(identity)) {
        if (pair.empty())
            throw std::invalid_argument("missing frozen policy pair");
    }
    Batch begin() const { return {identity(), revision, {}}; }
    Stats advance(const Batch &batch, double l2) {
        if (batch.trials.empty() || batch.revision != revision || batch.source != identity())
            throw std::invalid_argument("stale or empty on-policy batch");
        std::map<std::uint64_t, unsigned> seats;
        Stats stats{};
        std::vector<typename Gate::Example> rows;
        for (const auto &trial : batch.trials) {
            if (trial.seat >= 2 || used.contains(trial.key) || (seats[trial.key] & (1u << trial.seat)))
                throw std::invalid_argument("duplicate key or invalid seat");
            seats[trial.key] |= 1u << trial.seat;
            const auto &e = trial.example;
            if (!trial.reached) {
                if (e.parent != e.proposal || e.parent < 0 || e.parent > 2)
                    throw std::invalid_argument("invalid unreached twin");
                continue;
            }
            ++stats.reached;
            bool use = gate.logit(e.input) > 0;
            stats.proposed += use;
            if (e.parent != e.proposal && e.weight > 0) {
                ++stats.decisive;
                stats.correct += use == (e.proposal > e.parent);
            }
            rows.push_back(e);
        }
        for (auto [key, mask] : seats)
            if (mask != 3)
                throw std::invalid_argument("missing reverse seat");
        Gate delta;
        delta.fit(rows, l2);
        if (stats.decisive) {
            // Average fitted logits, never replay labels from an obsolete policy.
            float rate = 1.f / float(fits + 1);
            for (std::size_t i = 0; i < D; i++)
                gate.weights[i] = std::lerp(gate.weights[i], delta.weights[i], rate);
            gate.bias = std::lerp(gate.bias, delta.bias, rate);
            ++fits;
        }
        for (auto [key, mask] : seats)
            used.insert(key);
        ++revision;
        return stats;
    }

  private:
    std::string pair;
    std::size_t revision = 0, fits = 0;
    Gate gate{};
    std::set<std::uint64_t> used;
    std::string identity() const {
        std::string id = pair;
        id.append(reinterpret_cast<const char *>(gate.weights.data()), sizeof(gate.weights));
        id.append(reinterpret_cast<const char *>(&gate.bias), sizeof(gate.bias));
        return id;
    }
};
} // namespace sb
