#pragma once
#include "continuations.hpp"
#include "gated.hpp"

namespace sb {
// Learn a controlled process at event boundaries. A is the width of a
// continuous action, D the observed features, M the recurrent belief.
// There are no opponent IDs. A model output describes a local response
// surface in action space, shared across all options at a given history.
template <int D, int A, int M, int Repeats> struct Foresight {
    static_assert(D > 0 && A > 0 && M > 0);
    using Forks = Continuations<A, Repeats>;
    using Action = typename Forks::Choice;
    using Observation = array<float, D>;
    static constexpr int context = D + A + 1;
    static constexpr int terminal = 1 + A, origin = terminal + 1, shift = origin + D, effects = shift + D,
                         terms = effects + D * A;
    using Net = Gated<context, M, terms>;
    using Scores = array<float, terms>;
    using State = typename Net::State;
    using Input = array<float, context>;
    Net net;

    struct Sample {
        Observation x{};
        float result = 0;
    };
    struct Event {
        array<Action, 2> options{};
        array<array<Sample, 2>, Repeats> draws{};
        // Last sibling, last repeat is the trajectory that actually continued.
        const Sample &actual() const { return draws.back().back(); }
    };
    static Input feedback(const Action &u, const Sample &next) {
        Input row{};
        std::copy(next.x.begin(), next.x.end(), row.begin());
        std::copy(u.begin(), u.end(), row.begin() + D);
        row.back() = next.result;
        return row;
    }
    struct Belief {
        State h{};
        Scores s{};
    };
    Belief fresh() const {
        Belief b;
        std::copy_n(net.out.b.data(), terms, b.s.data());
        return b;
    }
    void observe(Belief &b, const Action &a, const Sample &y) const {
        auto row = feedback(a, y);
        net.step(row.data(), b.h, b.s.data());
    }
    static float logit(const float *s, const Action &a) {
        float v = s[0];
        for (int k = 0; k < A; k++)
            v += s[k + 1] * a[k];
        return v;
    }
    static Sample predict(const float *s, const Action &a, float outcome) {
        Sample next{};
        next.result = outcome;
        for (int i = 0; i < D; i++) {
            float v = s[origin + i] + outcome * s[shift + i];
            for (int k = 0; k < A; k++)
                v += s[effects + i * A + k] * a[k];
            next.x[i] = std::tanh(v);
        }
        return next;
    }
    // Produce optional training inputs from a frozen copy of the predictor.
    // The caller chooses the mask. The latest realized action and result
    // are public at the next decision. No alternative label is read.
    template <class Mask>
    size_t rollIn(span<const Event> game, span<Observation> inputs, Mask replace) const {
        require(!game.empty() && inputs.size() == game.size() - 1, "bad teacher history");
        Belief state = fresh();
        size_t synthesized = 0;
        for (size_t t = 0; t < inputs.size(); ++t) {
            const auto &option = game[t].options.back();
            auto seen = game[t].actual();
            if (replace(t)) {
                seen = predict(state.s.data(), option, seen.result);
                ++synthesized;
            }
            inputs[t] = seen.x;
            observe(state, option, seen);
        }
        return synthesized;
    }
    struct Loss {
        double prediction = 0, reward = 0, contrast = 0, finish = 0;
        int events = 0;
        double sum() const { return prediction + reward + contrast + finish; }
    };
    struct Objective {
        float sensory = 1, paired = 2, final = .2f;
    };
    // Differentiate all siblings through the shared prefix exactly once.
    // A one-sided trajectory is also supported for passive pretraining.
    static Loss local(const float *s, const Event &event, float won, Objective w, float *grad,
                      bool passive = false) {
        const int n = passive ? 1 : Repeats;
        const int arms = passive ? 1 : 2;
        const float weight = 1.f / (arms * n);
        auto bce = [](float v, float target) {
            return std::max(v, 0.f) - v * target + std::log1p(std::exp(-std::abs(v)));
        };
        Loss l{};
        l.events = 1;
        float target = .5f * (1 + won);
        l.finish = w.final * bce(s[terminal], target);
        grad[terminal] += w.final * (logistic(s[terminal]) - target);
        float p[2]{}, dp[2]{};
        typename Forks::Outcomes returns;
        for (int j = 2 - arms; j < 2; j++) {
            const auto &a = event.options[j];
            float v = logit(s, a);
            p[j] = logistic(v);
            for (int r = Repeats - n; r < Repeats; r++) {
                const auto &row = event.draws[r][j];
                float points = .5f * (row.result + 1);
                returns.scores[r][j] = points;
                l.reward += weight * bce(v, points);
                dp[j] += weight * (p[j] - points);
                auto predicted = predict(s, a, row.result);
                for (int i = 0; i < D; i++) {
                    float err = predicted.x[i] - row.x[i];
                    l.prediction += .5f * w.sensory * weight * err * err / D;
                    float d = w.sensory * weight * err * (1 - predicted.x[i] * predicted.x[i]) / D;
                    grad[origin + i] += d;
                    grad[shift + i] += d * row.result;
                    for (int k = 0; k < A; k++)
                        grad[effects + i * A + k] += d * a[k];
                }
            }
        }
        if (!passive) {
            float residual = p[1] - p[0] - returns.gap();
            l.contrast = .5f * w.paired * residual * residual;
            for (int j = 0; j < 2; j++)
                dp[j] += (j ? 1 : -1) * w.paired * residual * p[j] * (1 - p[j]);
        }
        for (int j = 2 - arms; j < 2; j++) {
            grad[0] += dp[j];
            for (int k = 0; k < A; k++)
                grad[1 + k] += dp[j] * event.options[j][k];
        }
        return l;
    }
    struct Tape {
        vector<float> x, delta;
        typename Net::Tape record;
    };
    Loss backward(span<const Event> game, float winner, Objective w, Net &grad, Tape &tmp,
                  bool passive = false, span<const Observation> rollin = {}) const {
        require(&grad != &net && !game.empty() && winner >= -1 && winner <= 1, "bad game");
        require(std::isfinite(w.sensory) && std::isfinite(w.paired) && std::isfinite(w.final) &&
                    w.sensory >= 0 && w.paired >= 0 && w.final >= 0,
                "invalid forecast objective");
        size_t steps = game.size() - 1;
        require(rollin.empty() || rollin.size() == steps, "wrong imagined prefix length");
        for (const auto &x : rollin)
            for (const auto v : x)
                if (!std::isfinite(v))
                    throw std::invalid_argument("nonfinite imagined state");
        tmp.x.resize(steps * context);
        for (size_t t = 0; t < steps; t++) {
            auto row = feedback(game[t].options.back(), game[t].actual());
            if (!rollin.empty())
                std::copy(rollin[t].begin(), rollin[t].end(), row.begin());
            std::copy(row.begin(), row.end(), tmp.x.begin() + t * context);
        }
        if (steps)
            net.forward(tmp.x, tmp.record);
        else
            tmp.record = {};
        tmp.delta.assign(steps * terms, 0);
        Loss sum;
        for (size_t t = 0; t < game.size(); t++) {
            const float *s = t ? tmp.record.logits.data() + (t - 1) * terms : net.out.b.data();
            float *delta = t ? tmp.delta.data() + (t - 1) * terms : grad.out.b.data();
            auto l = local(s, game[t], winner, w, delta, passive);
            sum.reward += l.reward;
            sum.finish += l.finish;
            sum.prediction += l.prediction;
            sum.contrast += l.contrast;
            ++sum.events;
        }
        if (steps)
            net.backward(tmp.x, tmp.record, tmp.delta, grad);
        return sum;
    }
};
} // namespace sb
