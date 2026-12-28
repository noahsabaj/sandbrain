#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace sb {
// The inputs must be available before either match is played. A positive logit
// favors the proposal, conditional on a decisive comparison and weighted by
// the size of the result change. This is not the proposal's absolute win rate.
template <std::size_t D> struct UpdateGate {
    using Input = std::array<float, D>;
    struct Example {
        Input input;
        int parent, proposal; // Half-points: 0 loss, 1 draw, 2 win.
        double weight = 1; // Relative mass, e.g. the absolute estimated score change.
    };
    // One pre-action observation, four branches. The low bit selects
    // the immediate action, the high bit selects who finishes the match.
    struct Fork {
        Input input;
        std::array<int, 4> outcomes;
    };
    enum class Target { Action, Remainder };
    Input weights{};
    float bias{};

    float logit(const Input &x) const {
        double result = bias;
        for (std::size_t j = 0; j < D; ++j)
            result += double(weights[j]) * x[j];
        return checked(result);
    }

    static std::vector<Example> comparisons(std::span<const Fork> forks, Target target) {
        if (target != Target::Action && target != Target::Remainder)
            throw std::invalid_argument("unknown update target");
        std::vector<Example> rows;
        rows.reserve(forks.size() * (target == Target::Action ? 2 : 1));
        for (const auto &f : forks) {
            const auto &p = f.outcomes;
            for (int score : p)
                if (score < 0 || score > 2)
                    throw std::invalid_argument("invalid branch outcome");
            if (target == Target::Action) {
                rows.push_back({f.input, p[0], p[1]});
                rows.push_back({f.input, p[2], p[3]});
            } else {
                rows.push_back({f.input, p[0], p[3]});
            }
        }
        return rows;
    }

    // Always refit from zero. Minimize weighted mean logistic loss plus
    // l2/2 times the squared parameter norm, including the intercept.
    void fit(std::span<const Example> examples, double l2) {
        if (!(l2 > 0 && std::isfinite(l2)))
            throw std::invalid_argument("invalid update gate regularization");
        std::vector<Row> rows;
        double mass = 0, trace = 0;
        for (const auto &e : examples) {
            if (e.parent < 0 || e.parent > 2 || e.proposal < 0 || e.proposal > 2)
                throw std::invalid_argument("invalid paired terminal points");
            if (!(e.weight >= 0 && e.weight <= 1))
                throw std::invalid_argument("invalid preference weight");
            double squared = 1;
            for (float v : e.input) {
                if (!std::isfinite(v))
                    throw std::invalid_argument("nonfinite update gate feature");
                squared += double(v) * v;
            }
            int diff = e.proposal - e.parent;
            if (!diff || e.weight == 0)
                continue;
            double weight = std::abs(diff) * .5 * e.weight;
            mass += weight;
            trace += weight * squared;
            rows.push_back({&e.input, diff > 0 ? 1. : -1., weight});
        }
        UpdateGate fresh;
        if (!rows.empty()) {
            for (auto &r : rows)
                r.weight /= mass;
            // Logistic curvature is bounded by a quarter. Use this global
            // bound only until local secant curvature becomes available.
            auto x = minimize(rows, l2, 1. / (l2 + .25 * (trace / mass)));
            for (std::size_t j = 0; j < D; ++j)
                fresh.weights[j] = checked(x[j]);
            fresh.bias = checked(x[D]);
        }
        *this = fresh;
    }

  private:
    struct Row {
        const Input *features;
        double sign, weight;
    };
    using Params = std::array<double, D + 1>;
    static float checked(double x) {
        if (!std::isfinite(x) || std::abs(x) > std::numeric_limits<float>::max())
            throw std::overflow_error("unrepresentable update gate value");
        return float(x);
    }
    static double dot(const Params &a, const Params &b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
    }
    static void add(Params &a, const Params &b, double scale) {
        for (std::size_t j = 0; j <= D; ++j)
            a[j] += scale * b[j];
    }
    static double evaluate(std::span<const Row> rows, double l2, const Params &x, Params &grad) {
        grad.fill(0);
        add(grad, x, l2);
        double cost = .5 * l2 * dot(x, x);
        for (const auto &r : rows) {
            const Input &input = *r.features;
            double score = std::inner_product(x.begin(), x.begin() + D, input.begin(), x[D]);
            double margin = r.sign * score;
            double tail = std::exp(-std::abs(margin));
            cost += r.weight * (std::max(0., -margin) + std::log1p(tail));
            double slope = -r.weight * r.sign * (margin >= 0 ? tail : 1.) / (1. + tail);
            for (std::size_t j = 0; j < D; ++j)
                grad[j] += slope * input[j];
            grad[D] += slope;
        }
        return cost;
    }

    // Limited-memory BFGS. Keep the correction vectors off the stack and
    // consume no RNG state. No D-by-D Hessian or external solver is needed.
    struct Correction {
        Params step, change;
        double curvature, alpha;
    };
    static Params minimize(std::span<const Row> rows, double l2, double scale) {
        std::vector<Correction> history;
        history.reserve(8);
        Params x{}, grad;
        double cost = evaluate(rows, l2, x, grad);
        for (int iteration = 0; iteration < 128 && dot(grad, grad) > 1.e-16; ++iteration) {
            Params direction = grad;
            for (auto it = history.rbegin(); it != history.rend(); ++it) {
                it->alpha = dot(it->step, direction) / it->curvature;
                add(direction, it->change, -it->alpha);
            }
            for (double &v : direction)
                v *= scale;
            for (const auto &c : history)
                add(direction, c.step, c.alpha - dot(c.change, direction) / c.curvature);

            double descent = dot(grad, direction);
            if (!(descent > 0 && std::isfinite(descent)))
                throw std::runtime_error("invalid update gate descent");
            Params trial, next;
            double rate = 1;
            for (;;) {
                trial = x;
                add(trial, direction, -rate);
                double candidate = evaluate(rows, l2, trial, next);
                if (std::isfinite(candidate) && candidate <= cost - 1.e-4 * rate * descent) {
                    cost = candidate;
                    break;
                }
                rate *= .5;
                if (rate < 1.e-14)
                    return x; // Further progress is below objective precision.
            }
            Correction c{trial, next, 0, 0};
            add(c.step, x, -1);
            add(c.change, grad, -1);
            c.curvature = dot(c.step, c.change);
            double norm = dot(c.change, c.change);
            if (c.curvature > 0 && norm > 0) {
                scale = c.curvature / norm;
                if (history.size() == 8)
                    history.erase(history.begin());
                history.push_back(c);
            }
            x = trial;
            grad = next;
        }
        return x;
    }
};
} // namespace sb
