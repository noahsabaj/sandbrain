#pragma once
#include "foresight.hpp"
namespace sb {
// Receding-horizon planning. Each trial control induces two learned
// observation forecasts. Simulate a distinct continuation inside each
// conditional future. No call to the actual game is possible from here.
template <class Model> struct Imagination {
    using Belief = typename Model::Belief;
    using Action = typename Model::Action;
    struct Plan {
        Action choice{};
        float value = 0, neutral = 0, immediate = 0;
        int nodes = 0;
    };
    const Model &model;
    int depth = 3;
    float radius = 1.f;
    // Only the simulation uses this continuation policy. The real
    // next action is replanned after the observation arrives.
    Action follow(const Belief &b) const {
        Action a{};
        for (size_t k = 0; k < a.size(); k++)
            a[k] = radius * std::tanh(12.f * b.s[1 + k]);
        return a;
    }

  private:
    template <class Boundary>
    float imagine(const Belief &b, const Action &a, int remaining, const Boundary &game, int &nodes) const {
        ++nodes;
        float p = logistic(Model::logit(b.s.data(), a));
        if (depth == 1)
            return p;
        auto conditional = [&](int sign) {
            auto end = game;
            float score = 0;
            if (end.advance(sign, score))
                return score;
            auto child = b;
            model.observe(child, a, Model::predict(b.s.data(), a, float(sign)));
            if (remaining == 1)
                return logistic(child.s[Model::terminal]);
            return imagine(child, follow(child), remaining - 1, end, nodes);
        };
        float win = conditional(1), loss = conditional(-1);
        return p * win + (1 - p) * loss;
    }

  public:
    // Evaluate both sides of each learned coordinate, then one joint
    // proposal along the estimated gradient. Keep the zero action if
    // the model prefers it to both the proposal and every probe.
    template <class Boundary> Plan decide(const Belief &b, const Boundary &state) const {
        require(depth >= 1 && depth <= 6 && radius > 0 && std::isfinite(radius), "invalid planning budget");
        Plan best;
        auto value = [&](const Action &a) { return imagine(b, a, depth, state, best.nodes); };
        best.value = best.neutral = value({});
        auto evaluate = [&](const Action &a) {
            float v = value(a);
            require(std::isfinite(v) && v >= 0 && v <= 1, "invalid forecast");
            if (v > best.value) {
                best.choice = a;
                best.value = v;
            }
            return v;
        };
        Action proposal{};
        for (size_t k = 0; k < proposal.size(); k++) {
            Action probe{};
            probe[k] = radius;
            const float plus = evaluate(probe);
            probe[k] = -radius;
            const float minus = evaluate(probe);
            proposal[k] = radius * std::tanh((plus - minus) * (depth == 1 ? 24.f : 55.f) / radius);
        }
        evaluate(proposal);
        best.immediate = logistic(Model::logit(b.s.data(), best.choice));
        return best;
    }
};
} // namespace sb
