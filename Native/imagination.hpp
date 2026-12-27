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
    // Use the same backed-up match value and proposal scale at every
    // horizon when comparing search depths. Legacy depth one is greedy.
    bool valueAtOne = false;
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
        if (depth == 1 && !valueAtOne)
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
        return optimize(b, [&](const Action &a, int &nodes) { return imagine(b, a, depth, state, nodes); });
    }

    // In a two-score race, group nonterminal histories by score and latest
    // result. Keep probability-weighted states, then recover the linear
    // readout once per occupied group. Before any merge this is exact.
    // This reduction bounds cost even when looking through the entire race.
    // A boundary's future terminal rule must depend only on the two counts.
    template <int Limit, class Race> Plan race(const Belief &b, const Race &state) const {
        static_assert(Limit > 0);
        require(depth >= 1 && depth <= Limit && radius > 0 && std::isfinite(radius), "bad race horizon");
        // The first possible state merge is after the third outcome.
        if (depth <= 3)
            return decide(b, state);
        return optimize(b, [&](const Action &first, int &nodes) {
            struct Group {
                double mass = 0;
                typename Model::State h{};
                Race score;
            };
            array<Group, 2 * (Limit + 1)> current{}, next{};
            current[0].mass = 1;
            current[0].h = b.h;
            current[0].score = state;
            double value = 0;
            for (int step = 0; step < depth; ++step) {
                for (int j = 0; j < 2 * (step + 2); j++)
                    next[j].mass = 0;
                for (int j = 0; j < 2 * (step + 1); j++) {
                    auto &group = current[j];
                    if (group.mass == 0)
                        continue;
                    Belief origin = b;
                    if (step) {
                        origin.h = group.h;
                        model.net.out.run(origin.h.data(), origin.s.data(), 1);
                    }
                    auto act = step ? follow(origin) : first;
                    ++nodes;
                    double p = logistic(Model::logit(origin.s.data(), act));
                    for (int win = 0; win <= 1; win++) {
                        int sign = 2 * win - 1;
                        double weight = group.mass * (win ? p : 1 - p);
                        if (weight <= 0)
                            continue;
                        auto boundary = group.score;
                        float payoff = 0;
                        if (boundary.advance(sign, payoff)) {
                            value += weight * payoff;
                            continue;
                        }
                        auto evolved = origin;
                        model.observe(evolved, act, Model::predict(origin.s.data(), act, float(sign)));
                        if (step + 1 == depth) {
                            value += weight * logistic(evolved.s[Model::terminal]);
                            continue;
                        }
                        auto &child = next[2 * (j / 2 + win) + win];
                        if (!child.mass) {
                            child.score = boundary;
                            child.h = evolved.h;
                        } else {
                            const float fraction = float(weight / (child.mass + weight));
                            for (size_t k = 0; k < child.h.size(); k++)
                                child.h[k] += fraction * (evolved.h[k] - child.h[k]);
                        }
                        child.mass += weight;
                    }
                }
                if (step + 1 < depth)
                    std::copy_n(next.begin(), 2 * (step + 2), current.begin());
            }
            return float(value);
        });
    }

    // Reuse the exact same action probes with an external branch evaluator.
    template <class Evaluate> Plan optimize(const Belief &b, Evaluate evaluatePlan) const {
        require(std::isfinite(radius) && radius > 0, "invalid search radius");
        Plan best;
        auto value = [&](const Action &a) {
            float v = evaluatePlan(a, best.nodes);
            require(std::isfinite(v) && v >= 0 && v <= 1, "invalid plan value");
            return v;
        };
        best.value = best.neutral = value({});
        auto evaluate = [&](const Action &a) {
            float v = value(a);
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
            proposal[k] =
                radius * std::tanh((plus - minus) * (depth == 1 && !valueAtOne ? 24.f : 55.f) / radius);
        }
        evaluate(proposal);
        best.immediate = logistic(Model::logit(b.s.data(), best.choice));
        return best;
    }
};
} // namespace sb
