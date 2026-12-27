#pragma once
#include "policy_gradient.hpp"
namespace sb {

// Add logits from the state carried INTO a decision. Zero carry gives exactly
// zero correction. The original network is also evaluated on that decision.
template <int Memory, int Outputs, int Heads> struct Counterfactual {
    static_assert(Memory > 0 && Outputs > 0 && Heads > 0);
    using State = array<float, Memory>;
    using Scores = array<float, Outputs>;
    using Command = array<uint8_t, Heads>;
    using Weights = array<float, Memory * Outputs>;
    JointRatio<Outputs, Heads> policy;
    explicit Counterfactual(const array<int, Heads> &layout) : policy(layout) {}

    // Paired returns are point differences, so side sign conventions cancel.
    static float advantage(int actual, int alternative, int local, int other, float finalShare) {
        if (!(finalShare >= 0 && finalShare <= 1) || actual < -1 || actual > 1 || alternative < -1 ||
            alternative > 1 || local < -1 || local > 1 || other < -1 || other > 1)
            throw std::invalid_argument("invalid matched reward");
        return .5f * (finalShare * (actual - alternative) + (1 - finalShare) * (local - other));
    }
    // Freeze the entire zero-state policy. Only weights multiplying old
    // state may move. Use fresh optimizer moments and no weight decay.
    template <int Inputs> static void carryOnly(Gated<Inputs, Memory, Outputs> &grad) {
        for (int row = 0; row < 2 * Memory; ++row)
            std::fill_n(grad.cell.w.data() + row * (Inputs + Memory), Inputs, 0.f);
        for (auto *v : {&grad.cell.b, &grad.out.w, &grad.out.b})
            std::fill(v->begin(), v->end(), 0.f);
    }
    static void apply(const Weights &readout, const State &carry, float *scores) {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, Outputs, Memory, 1, readout.data(), Memory, carry.data(), 1,
                    1, scores, 1);
    }
    // When the intervention changed only one sampled command, prefer the
    // command with better realized continuation. Heads that agree cancel.
    Scores preference(const Command &intact, const Command &control, float difference) const {
        if (!std::isfinite(difference))
            throw std::invalid_argument("invalid preference weight");
        Scores y{};
        for (int g = 0, i = 0; g < Heads; i += policy.groups[g++]) {
            check(g, intact[g]);
            check(g, control[g]);
            y[i + intact[g]] += difference;
            y[i + control[g]] -= difference;
        }
        return y;
    }
    // For sustained interventions, use the intact trajectory's log-policy
    // gradient, weighted by the contrast. No gradient descends the control.
    Scores credit(const Scores &reference, const Command &command, float difference) const {
        if (!std::isfinite(difference) ||
            !std::all_of(reference.begin(), reference.end(), [](float v) { return std::isfinite(v); }))
            throw std::invalid_argument("invalid score or return");
        Scores y{};
        for (int g = 0, i = 0; g < Heads; ++g) {
            check(g, command[g]);
            int w = policy.groups[g];
            JointRatio<Outputs, Heads>::softmax(reference.data() + i, y.data() + i, w);
            for (int j = i; j < i + w; ++j)
                y[j] *= -difference;
            y[i + command[g]] += difference;
            i += w;
        }
        return y;
    }
    struct Normal {
        array<double, Memory * Memory> gram{};
        array<double, Memory * Outputs> target{};
        array<double, Memory> mean{};
        double mass = 0;
        void add(const State &state, const Scores &effect, double weight = 1) {
            if (!(weight >= 0 && std::isfinite(weight)))
                throw std::invalid_argument("invalid example weight");
            if (!weight)
                return;
            for (float v : state)
                if (!std::isfinite(v))
                    throw std::invalid_argument("invalid memory");
            for (float v : effect)
                if (!std::isfinite(v))
                    throw std::invalid_argument("invalid credit");
            mass += weight;
            for (int i = 0; i < Memory; ++i) {
                double s = weight * state[i];
                mean[i] += s;
                for (int j = 0; j < Memory; ++j)
                    gram[i * Memory + j] += s * state[j];
            }
            for (int i = 0; i < Outputs; ++i)
                if (effect[i] != 0) {
                    double a = weight * effect[i];
                    for (int j = 0; j < Memory; ++j)
                        target[i * Memory + j] += a * state[j];
                }
        }
        void merge(const Normal &b) {
            mass += b.mass;
            for (size_t i = 0; i < mean.size(); ++i)
                mean[i] += b.mean[i];
            for (size_t i = 0; i < gram.size(); ++i)
                gram[i] += b.gram[i];
            for (size_t i = 0; i < target.size(); ++i)
                target[i] += b.target[i];
        }
        // Ridge fit, optionally constrained to give zero logits at the mean
        // training memory. Scale to the requested RMS on these examples.
        Weights fit(double damping, double rms, bool removeMean = false) const {
            require(mass > 0 && damping > 0 && std::isfinite(damping) && rms >= 0 && std::isfinite(rms),
                    "bad memory fit");
            auto a = gram;
            double trace = 0;
            for (int i = 0; i < Memory; ++i)
                trace += a[i * Memory + i];
            if (trace == 0 || rms == 0)
                return {};
            for (int i = 0; i < Memory; ++i) {
                for (int j = 0; j <= i; ++j) {
                    double v = a[i * Memory + j] + (i == j ? damping * trace / Memory : 0);
                    for (int k = 0; k < j; ++k)
                        v -= a[i * Memory + k] * a[j * Memory + k];
                    if (i == j)
                        require(v > 0 && std::isfinite(v), "invalid carry covariance");
                    a[i * Memory + j] = i == j ? std::sqrt(v) : v / a[j * Memory + j];
                }
            }
            auto solve = [&](double *r) {
                for (auto op : {CblasNoTrans, CblasTrans})
                    cblas_dtrsv(CblasRowMajor, CblasLower, op, CblasNonUnit, Memory, a.data(), Memory, r, 1);
            };
            auto projection = mean;
            solve(projection.data());
            double denom = cblas_ddot(Memory, mean.data(), 1, projection.data(), 1);
            auto w = target;
            double energy = 0;
            for (int i = 0; i < Outputs; ++i) {
                auto row = w.data() + i * Memory;
                solve(row);
                if (removeMean && denom > 1.e-18) {
                    double dot = cblas_ddot(Memory, mean.data(), 1, row, 1);
                    cblas_daxpy(Memory, -dot / denom, projection.data(), 1, row, 1);
                }
                for (int j = 0; j < Memory; ++j)
                    energy += row[j] * cblas_ddot(Memory, row, 1, gram.data() + j * Memory, 1);
            }
            require(std::isfinite(energy), "nonfinite memory response");
            Weights result{};
            if (energy <= 1.e-20)
                return result;
            double rate = rms * std::sqrt(mass * Outputs / energy);
            for (size_t i = 0; i < w.size(); ++i) {
                result[i] = float(rate * w[i]);
                if (!std::isfinite(result[i]))
                    throw std::overflow_error("nonfinite readout");
            }
            return result;
        }
    };

  private:
    void check(int g, int index) const {
        if (index >= policy.groups[g])
            throw std::invalid_argument("action outside group");
    }
};
} // namespace sb
