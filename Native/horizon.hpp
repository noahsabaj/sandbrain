#pragma once
#include "optimizer.hpp"
#include "continuations.hpp"
namespace sb {
// A contextual estimate of the change in terminal payoff vs a one-event
// search. Only context available BEFORE search may be passed to select().
// Each sampled target comes from paired real continuations, not the model's
// predicted values. No privileged per-state optimal horizon is required.
template <int Inputs, int Hidden, int Limit> struct Horizon {
    static_assert(Inputs > 0 && Hidden > 0 && Limit >= 2);
    using Context = array<float, Inputs>;
    using Features = array<float, Hidden>;
    static constexpr int width = Inputs + 4;
    // Context projection, hidden biases and a learned embedding for each
    // horizon. A shared output layer scores all admissible alternatives.
    static constexpr int block = width + Limit - 1;
    static constexpr int output = Hidden * block;
    static constexpr int count = output + Hidden + 1;
    vector<float> weights = vector<float>(count);
    void init(unsigned seed) {
        weights.resize(count);
        std::mt19937 rng(seed);
        std::normal_distribution<float> sample;
        for (int j = 0; j < Hidden; ++j) {
            auto p = weights.data() + j * block;
            for (int i = 0; i < width; i++)
                p[i] = sample(rng) / std::sqrt(float(width));
            for (int i = width; i < block; i++)
                p[i] = .1f * sample(rng);
            weights[output + j] = .01f * sample(rng);
        }
        weights.back() = 0;
    }
    struct Trial {
        Context x{};
        int remaining{}, depth{};
        float target{};
        template <int A, int R>
        static Trial paired(const Context &x, int remaining, int depth,
                            const typename Continuations<A, R>::Outcomes &results) {
            return {x, remaining, depth, results.gap()};
        }
    };
    static void check(const Context &x, int remaining) {
        require(remaining > 0 && remaining <= Limit, "invalid remaining budget");
        for (auto f : x)
            if (!std::isfinite(f))
                throw std::invalid_argument("nonfinite horizon input");
    }
    static array<float, width> fill(const Context &x, int n, int d) {
        array<float, width> u{};
        std::copy(x.begin(), x.end(), u.begin());
        u[Inputs] = 1;
        u[Inputs + 1] = float(n) / Limit;
        u[Inputs + 2] = float(d) / n;
        u[Inputs + 3] = float(d) / Limit;
        return u;
    }
    float predict(const Context &x, int n, int depth, Features *saved = nullptr) const {
        check(x, n);
        require(depth >= 1 && depth <= n && weights.size() == count, "incompatible planning query");
        if (depth == 1)
            return 0.f;
        const auto u = fill(x, n, depth);
        float y = weights.back();
        for (int j = 0; j < Hidden; j++) {
            auto p = weights.data() + j * block;
            float z = p[width + depth - 2];
            for (int i = 0; i < width; i++)
                z += p[i] * u[i];
            z = std::tanh(z);
            if (saved)
                (*saved)[j] = z;
            y += weights[output + j] * z;
        }
        require(std::isfinite(y), "invalid horizon estimate");
        return std::tanh(y);
    }
    // Exact ties retain the cheaper search. No minimum rollout, entropy
    // bonus, or post-hoc rule forces use of a longer horizon.
    int select(const Context &x, int remaining) const {
        require(weights.size() == count, "bad horizon shape");
        check(x, remaining);
        int best = 1;
        float utility = 0;
        for (int d = 2; d <= remaining; d++) {
            float gain = predict(x, remaining, d);
            if (gain > utility) {
                utility = gain;
                best = d;
            }
        }
        return best;
    }
    float backward(const Trial &t, span<float> gradient) const {
        require(gradient.data() != weights.data() && gradient.size() == count && t.depth > 1 &&
                    std::abs(t.target) <= 1,
                "bad horizon supervision");
        Features a{};
        float y = predict(t.x, t.remaining, t.depth, &a);
        const float err = y - t.target;
        const float delta = err * (1 - y * y);
        gradient.back() += delta;
        const auto u = fill(t.x, t.remaining, t.depth);
        for (int j = 0; j < Hidden; j++) {
            gradient[output + j] += delta * a[j];
            const float g = delta * weights[output + j] * (1 - a[j] * a[j]);
            auto row = gradient.data() + j * block;
            for (int k = 0; k < width; k++)
                row[k] += g * u[k];
            row[width + t.depth - 2] += g;
        }
        return .5f * err * err;
    }
    float learn(span<const Trial> samples, Adam &opt, float rate, float decay) {
        require(!samples.empty() && rate > 0 && std::isfinite(rate) && decay >= 0 && std::isfinite(decay) &&
                    opt.grad.size() == count && opt.m.size() == count && opt.v.size() == count,
                "bad horizon optimizer");
        array<float, count> g{};
        float loss = 0;
        for (const auto &sample : samples)
            loss += backward(sample, g);
        for (int j = 0; j < count; j++)
            opt.grad[j] = g[j] / samples.size();
        opt.update(weights, rate, decay);
        return loss / samples.size();
    }
};
} // namespace sb
