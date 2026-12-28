#pragma once
#include "update_gate.hpp"
#include <cstdint>

namespace sb {
// Fit a linear combination of readout edits using out-of-fold payoff
// differences. Rows of the readout correspond to hidden units. The supplied
// ordinary update must be computed independently of the comparison outcomes.
template <std::size_t H, std::size_t O> struct LearnedUpdate {
    static_assert(H > 0 && O > 0 && H <= std::numeric_limits<std::size_t>::max() / O);
    static constexpr std::size_t directions = 4, foldCount = 3;
    struct Example {
        std::array<float, H> hidden;
        std::array<float, O> difference; // proposal one-hot minus parent one-hot, summed over action groups
        int parent, proposal;            // Half-points from the same starting position.
        std::uint64_t key;
        double weight = 1; // Relative credit within a repeated or multi-step comparison.
    };
    struct Result {
        std::array<float, H * O> delta{};
        std::array<float, directions> coefficients{}; // Ordinary, raw, RMS-scaled, sign.
        std::size_t decisive = 0;
        std::array<std::size_t, foldCount> folds{};
        double norm = 0, unclippedNorm = 0;
    };
    static constexpr std::size_t fold(std::uint64_t key) { return key % foldCount; }

  private:
    using Gate = UpdateGate<directions>;
    using Direction = std::vector<double>;
    using Basis = std::array<Direction, directions>;
    using Examples = std::vector<const Example *>;

    template <class F> static void visit(const Example &e, std::size_t eligible, F fn) {
        // Iterate only nonzero action columns. Internal vectors use column
        // order for contiguous reads across the hidden features.
        for (std::size_t k = 0; k < eligible; ++k)
            if (e.difference[k] != 0)
                for (std::size_t i = 0; i < H; ++i)
                    fn(k * H + i, double(e.hidden[i]) * e.difference[k]);
    }

    static Basis build(const Examples &rows, std::span<const float> ordinary, std::size_t eligible,
                       std::size_t heldOut) {
        Basis basis;
        for (auto &v : basis)
            v.resize(H * eligible);
        auto &[base, raw, rms, sign] = basis;
        for (std::size_t k = 0; k < eligible; ++k)
            for (std::size_t i = 0; i < H; ++i)
                base[k * H + i] = ordinary[i * O + k];
        for (auto e : rows) {
            if (fold(e->key) == heldOut)
                continue;
            const double advantage = .5 * (e->proposal - e->parent) * e->weight;
            visit(*e, eligible, [&](std::size_t j, double x) {
                double g = advantage * x;
                raw[j] += g;
                rms[j] += g * g;
            });
        }
        // The common count factors of the first and second moments cancel
        // during unit normalization. Inactive coordinates stay exactly zero.
        for (std::size_t j = 0; j < raw.size(); ++j) {
            if (rms[j] > 0)
                rms[j] = raw[j] / std::sqrt(rms[j]);
            sign[j] = (raw[j] > 0) - (raw[j] < 0);
        }
        for (auto &v : basis) {
            double norm = std::sqrt(std::inner_product(v.begin(), v.end(), v.begin(), 0.));
            if (norm > 0)
                for (auto &x : v)
                    x /= norm;
        }
        return basis;
    }

    static Gate::Input project(const Example &e, const Basis &basis, std::size_t eligible) {
        std::array<double, directions> sum{};
        visit(e, eligible, [&](std::size_t j, double x) {
            for (std::size_t k = 0; k < directions; ++k)
                sum[k] += x * basis[k][j];
        });
        Gate::Input input;
        for (std::size_t k = 0; k < directions; ++k) {
            if (std::abs(sum[k]) > std::numeric_limits<float>::max())
                throw std::overflow_error("readout margin outside float range");
            input[k] = float(sum[k]);
        }
        return input;
    }

    static void validate(const Example &e, std::size_t eligible) {
        if (!(e.weight >= 0 && e.weight <= 1))
            throw std::invalid_argument("invalid edit weight");
        for (int points : {e.parent, e.proposal})
            if (points < 0 || points > 2)
                throw std::invalid_argument("invalid edit outcome");
        for (auto h : e.hidden)
            if (!std::isfinite(h))
                throw std::invalid_argument("invalid edit feature");
        std::ptrdiff_t balance = 0;
        for (std::size_t k = 0; k < O; ++k) {
            float d = e.difference[k];
            if (d == 0)
                continue;
            if (k >= eligible || (d != 1 && d != -1))
                throw std::invalid_argument("invalid change of action");
            balance += int(d);
        }
        if (balance)
            throw std::invalid_argument("unpaired action choices");
    }

  public:
    static Result fit(std::span<const Example> examples, std::span<const float> ordinaryDelta,
                      std::size_t eligibleOutputs, float l2, float maxNorm) {
        if (!eligibleOutputs || eligibleOutputs > O || ordinaryDelta.size() != H * O ||
            !(l2 > 0 && std::isfinite(l2) && maxNorm >= 0 && std::isfinite(maxNorm)))
            throw std::invalid_argument("invalid readout fit");
        for (float v : ordinaryDelta)
            if (!std::isfinite(v))
                throw std::invalid_argument("nonfinite ordinary delta");
        Result result;
        Examples rows;
        for (const auto &e : examples) {
            validate(e, eligibleOutputs);
            if (e.proposal == e.parent || e.weight == 0)
                continue;
            rows.push_back(&e);
            ++result.folds[fold(e.key)];
        }
        result.decisive = rows.size();
        if (rows.empty())
            return result;

        std::vector<Gate::Example> training;
        training.reserve(2 * rows.size());
        for (std::size_t f = 0; f < foldCount; ++f) {
            if (result.folds[f] == 0)
                continue;
            auto basis = build(rows, ordinaryDelta, eligibleOutputs, f);
            for (auto e : rows) {
                if (fold(e->key) != f)
                    continue;
                auto x = project(*e, basis, eligibleOutputs);
                training.push_back({x, e->parent, e->proposal, e->weight});
                // Reversing the same pair keeps a global intercept from
                // explaining the outcome instead of a change in action margin.
                for (auto &v : x)
                    v = -v;
                training.push_back({x, e->proposal, e->parent, e->weight});
            }
        }
        Gate gate;
        gate.fit(training, l2);
        result.coefficients = gate.weights;
        auto basis = build(rows, ordinaryDelta, eligibleOutputs, foldCount);
        Direction edit(H * eligibleOutputs);
        for (std::size_t j = 0; j < edit.size(); ++j)
            for (std::size_t k = 0; k < directions; ++k)
                edit[j] += gate.weights[k] * basis[k][j];
        result.unclippedNorm = std::sqrt(std::inner_product(edit.begin(), edit.end(), edit.begin(), 0.));
        const bool clip = result.unclippedNorm > maxNorm;
        const double scale = clip ? maxNorm / result.unclippedNorm : 1.;
        for (std::size_t k = 0; k < eligibleOutputs; ++k)
            for (std::size_t i = 0; i < H; ++i) {
                double target = scale * edit[k * H + i];
                float value = float(target);
                if (clip && std::abs(value) > std::abs(target))
                    value = std::nextafter(value, 0.f);
                result.delta[i * O + k] = value;
                result.norm += double(value) * value;
            }
        result.norm = std::sqrt(result.norm);
        return result;
    }
};
} // namespace sb
