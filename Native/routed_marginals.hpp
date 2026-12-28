#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace sb {

// Two categorical policies share one independent uniform variate per head.
// A linear gate chooses the entire second proposal when bias plus the sum of
// w[new]-w[old] over heads is positive. Integrate a head's own uniform exactly,
// conditioning on samples of the other heads. Cross-head correlations
// can be lost when training a student from these marginals.
template <std::size_t Heads, std::size_t Actions, std::size_t Samples> struct RoutedMarginals {
    static_assert(Heads > 0 && Actions >= Heads && Samples > 0);
    static_assert(Actions <= std::numeric_limits<unsigned>::max() / 2 &&
                  Samples <= std::numeric_limits<unsigned>::max());

    using Prob = std::array<double, Actions>;
    using Edges = std::array<unsigned, Heads + 1>;
    using Quantiles = std::array<std::array<double, Heads>, Samples>;
    static Prob project(const Edges &edges, const Prob &p, const Prob &q, const Prob &w, double bias,
                        const Quantiles &u) {
        if (edges.front() != 0 || edges.back() != Actions || !std::isfinite(bias))
            throw std::invalid_argument("bad action layout or offset");
        struct Pair {
            unsigned a, b;
            double mass, gain;
        };
        std::array<Pair, 2 * Actions> parts;
        std::array<unsigned, Heads + 1> begin{};
        std::array<std::array<double, Samples>, Heads> terms{};
        unsigned count = 0;
        for (unsigned h = 0; h < Heads; h++) {
            unsigned left = edges[h], end = edges[h + 1];
            if (end <= left || end > Actions)
                throw std::invalid_argument("empty action head");
            double ps = 0, qs = 0;
            for (unsigned z = left; z < end; z++) {
                if (!(p[z] >= 0 && q[z] >= 0 && std::isfinite(w[z])))
                    throw std::invalid_argument("invalid probability or weight");
                ps += p[z];
                qs += q[z];
            }
            if (!(std::abs(ps - 1) <= 1e-6 && std::abs(qs - 1) <= 1e-6))
                throw std::invalid_argument("unnormalized head");
            unsigned a = left, b = left;
            double lo = 0, pa = p[a] / ps, qb = q[b] / qs;
            while (a < end && b < end) {
                if (a + 1 == end)
                    pa = 1;
                if (b + 1 == end)
                    qb = 1;
                double hi = std::min(pa, qb);
                auto weight = w[b] - w[a];
                if (!std::isfinite(weight))
                    throw std::invalid_argument("overflow in gate");
                if (hi > lo)
                    parts[count++] = {a, b, hi - lo, weight};
                bool stepA = pa <= qb, stepB = qb <= pa;
                lo = hi;
                if (stepA && ++a < end)
                    pa += p[a] / ps;
                if (stepB && ++b < end)
                    qb += q[b] / qs;
            }
            begin[h + 1] = count;
            for (unsigned i = 0; i < Samples; i++) {
                double at = u[i][h];
                if (!(at >= 0 && at < 1))
                    throw std::invalid_argument("invalid quantile");
                unsigned z = begin[h];
                while (z + 1 < count && at >= parts[z].mass) {
                    at -= parts[z].mass;
                    ++z;
                }
                terms[h][i] = parts[z].gain;
            }
        }
        Prob result{};
        for (unsigned h = 0; h < Heads; h++) {
            std::array<double, Samples> others;
            others.fill(bias);
            for (unsigned k = 0; k < Heads; k++)
                if (k != h)
                    for (unsigned d = 0; d < Samples; d++)
                        others[d] += terms[k][d];
            for (double value : others)
                if (!std::isfinite(value))
                    throw std::invalid_argument("nonfinite score");
            for (unsigned z = begin[h]; z < begin[h + 1]; z++) {
                auto [a, b, mass, delta] = parts[z];
                if (a == b) {
                    result[a] += mass;
                    continue;
                }
                unsigned selected = 0;
                for (double value : others)
                    selected += value > -delta;
                double second = mass * (double(selected) / Samples);
                result[a] += mass - second;
                result[b] += second;
            }
        }
        return result;
    }
};
} // namespace sb
