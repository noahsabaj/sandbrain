#pragma once
#include "stopping.hpp"

namespace sb {
// Train a decision to spend compute with a matched experimental intervention.
// The simulator supplies realized, not predicted, payoffs. Both choices are
// evaluated on the same input with the same policy everywhere else.
template <class Gate> struct ValueOfThought {
    using Site = typename Gate::Site;
    using Features = typename Gate::Features;
    using Search = typename Gate::Search;
    using Plan = typename Search::Plan;
    struct Decision {
        Site site;
        Features x;
        float prior;
    };
    struct Intervention {
        Decision at;
        Plan stop, go;
        int additional() const { return go.nodes - stop.nodes; }
    };
    template <class Race>
    static Plan force(const Gate &gate, const Search &search, const typename Gate::Belief &b,
                      const Race &score, int limit, const Decision &target, bool open) {
        typename Gate::Trace stats;
        int visits = 0;
        auto controlled = [&](Site site, const Features &x) {
            if (site != target.site)
                return gate.raw(x);
            require(!visits++ && target.x == x, "intervention changed prefix");
            return open ? 1.f : -1.f;
        };
        auto p = gate.controlled(search, b, score, limit, stats, controlled);
        require(visits == 1, "unreachable intervention");
        return p;
    }
    // Record the reference plan once. Recomputing the opposite choice also
    // regenerates any joint proposal that depends on the disturbed estimate.
    template <class Race, class RNG, class Accept>
    static Intervention sample(const Gate &gate, const Search &search, const typename Gate::Belief &b,
                               const Race &score, int limit, RNG &rng, int attempts, Accept accept) {
        require(attempts > 0, "empty intervention sample");
        typename Gate::Trace stats;
        vector<Decision> choices;
        auto record = [&](Site site, const Features &x) {
            float z = gate.raw(x);
            choices.push_back({site, x, z});
            return z;
        };
        auto base = gate.controlled(search, b, score, limit, stats, record);
        require(!choices.empty(), "no nonterminal branch to intervene on");
        std::shuffle(choices.begin(), choices.end(), rng);
        Intervention first;
        for (int i = 0; i < std::min(attempts, int(choices.size())); i++) {
            const auto &d = choices[i];
            auto alt = force(gate, search, b, score, limit, d, d.prior <= 0);
            auto pair = d.prior > 0 ? Intervention{d, alt, base} : Intervention{d, base, alt};
            if (!i)
                first = pair;
            if (accept(pair.stop.choice, pair.go.choice))
                return pair;
        }
        return first;
    }
    struct Trial {
        Features x;
        float reference; // P(continue) under the soft reference controller
        float gap;       // mean realized payoff of continuing minus stopping
        int work;        // net extra computations including any downstream changes
        float advantage(float price) const {
            require(reference >= 0 && reference <= 1 && gap >= -1 && gap <= 1 && price >= 0 &&
                        std::isfinite(price),
                    "invalid thinking target");
            float y = gap - price * work;
            require(std::isfinite(y), "nonfinite thinking target");
            return y;
        }
    };
    // Expected utility of a Bernoulli gate, stabilized with a cross entropy
    // to a frozen prior. Optimize the measured change directly. Do not
    // differentiate through model forecasts or through discrete plan choices.
    static double gradient(const Gate &gate, const Trial &t, float price, float trust, span<float> grad,
                           float scale = 1) {
        require(std::isfinite(trust) && trust >= 0 && std::isfinite(scale) && scale > 0, "bad policy update");
        auto a = t.advantage(price);
        typename Gate::Activation h;
        float z = gate.raw(t.x, &h), p = logistic(z);
        float d = trust * (p - t.reference) - a * p * (1 - p);
        gate.accumulate(t.x, h, scale * d, grad);
        return scale * (trust * (std::max(0., double(z)) + std::log1p(std::exp(-std::abs(double(z)))) -
                                 double(z) * t.reference) -
                        double(a) * p);
    }
};
} // namespace sb
