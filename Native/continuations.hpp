#pragma once
#include "package.hpp"
namespace sb {
// A continuation shares exogenous randomness with its sibling, never with
// the next draw. Seeds are positive integers exactly representable as float.
template <int Actions, int Repeats> struct Continuations {
    static_assert(Actions > 0 && Repeats > 1);
    using Choice = array<float, Actions>;
    using Seeds = array<int, 3>;
    struct Schedule {
        array<Choice, 2> choices{};
        array<Seeds, Repeats> seeds{};
    };
    struct Outcomes {
        array<array<float, 2>, Repeats> scores{};
        float gap() const {
            float s = 0;
            for (const auto &r : scores) {
                require(std::isfinite(r[0]) && std::isfinite(r[1]), "invalid continuation");
                s += r[1] - r[0];
            }
            return s / Repeats;
        }
        float standardError() const {
            const float mean = gap();
            float sum = 0;
            for (const auto &r : scores) {
                float d = r[1] - r[0] - mean;
                sum += d * d;
            }
            return std::sqrt(sum / (Repeats * (Repeats - 1)));
        }
    };
    // Independent schedules per example make collection invariant to worker order.
    static Schedule sample(unsigned salt, unsigned match, unsigned index, float spread) {
        require(spread > 0 && std::isfinite(spread), "bad exploration scale");
        std::seed_seq seq{salt, match, index};
        std::mt19937 rng(seq);
        std::normal_distribution<float> noise;
        std::uniform_int_distribution<int> seed(1, (1 << 24) - 1);
        Schedule q;
        for (int j = 0; j < Actions; j++) {
            const float a = std::clamp(noise(rng), -2.f, 2.f) * spread;
            q.choices[0][j] = -a;
            q.choices[1][j] = a;
        }
        for (int r = 0; r < Repeats; r++) {
            do {
                for (auto &x : q.seeds[r])
                    x = seed(rng);
            } while (std::find(q.seeds.begin(), q.seeds.begin() + r, q.seeds[r]) != q.seeds.begin() + r);
        }
        return q;
    }
};
} // namespace sb
