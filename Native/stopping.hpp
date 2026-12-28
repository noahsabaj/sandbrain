#pragma once
#include "imagination.hpp"
#include "optimizer.hpp"
namespace sb {
// A continuation decision is made only after a nonterminal child exists.
// The frozen predictor and the gate have disjoint storage.
template <class Model, int Hidden> struct Stopping {
    static_assert(Hidden > 0);
    using Belief = typename Model::Belief;
    using Action = typename Model::Action;
    using Search = Imagination<Model>;
    static constexpr int memory = std::tuple_size_v<typename Model::State>;
    static constexpr int width = memory + 8, output = Hidden * width, count = output + Hidden + 1;
    using Features = array<float, width>;
    using Activation = array<float, Hidden>;
    vector<float> weights = vector<float>(count);
    void init(unsigned seed) {
        std::mt19937 random(seed);
        std::normal_distribution<float> normal;
        weights.resize(count);
        for (int k = 0; k < output; k++)
            weights[k] = normal(random) / std::sqrt(float(width));
        for (int k = output; k < output + Hidden; k++)
            weights[k] = normal(random) * .08f;
        weights.back() = 0;
    }
    float raw(const Features &x, Activation *a = nullptr) const {
        if (weights.size() != count)
            throw std::invalid_argument("invalid gate size");
        float z = weights.back();
        for (int j = 0; j < Hidden; j++) {
            const auto w = weights.data() + j * width;
            float h = 0;
            for (int i = 0; i < width; i++)
                h += w[i] * x[i];
            const float v = std::tanh(h);
            if (a)
                (*a)[j] = v;
            z += weights[output + j] * v;
        }
        if (!std::isfinite(z))
            throw std::invalid_argument("invalid gate logit");
        return z;
    }
    struct Node {
        Features x{};
        float leaf = 0, p = 0;
        int children[2]{-1, -1};
        bool terminal = false;
    };
    using Tree = vector<Node>;
    struct Trace {
        int stopped = 0, expanded = 0, splits = 0, maxDepth = 0, roots = 0, opportunities = 0;
        int onlyWin = 0, onlyLoss = 0;
        double length = 0;
        double mean() const { return roots ? length / roots : 0; }
    };
    struct Response {
        Belief b;
        Node n;
    };
    // The boundary supplies normalized progress for both sides. It knows
    // the score, but neither future labels nor any private observations.
    template <class Race>
    static Response child(const Search &search, const Belief &b, const Action &action, int sign,
                          float probability, int level, Race &race) {
        Response result;
        Node &n = result.n;
        if (race.advance(sign, n.leaf)) {
            n.terminal = true;
            return result;
        }
        auto &next = result.b;
        next = b;
        search.model.observe(next, action, Model::predict(b.s.data(), action, float(sign)));
        n.leaf = logistic(next.s[Model::terminal]);
        n.p = logistic(Model::logit(next.s.data(), search.follow(next)));
        auto &x = n.x;
        std::copy(next.h.begin(), next.h.end(), x.begin());
        auto [a, c] = race.progress();
        x[memory] = 1;
        x[memory + 1] = a;
        x[memory + 2] = c;
        x[memory + 3] = float(sign);
        x[memory + 4] = 1.f - 1.f / float(level);
        x[memory + 5] = 2 * n.leaf - 1;
        x[memory + 6] = 2 * probability - 1;
        x[memory + 7] = 2 * n.p - 1;
        return result;
    }
    // Cached trees are training data only. Each gate has access only to its
    // own incoming state, never to precomputed descendant values.
    template <class Race>
    static Tree cache(const Search &search, const Belief &b, const Action &a, const Race &boundary,
                      int limit) {
        require(limit >= 1 && limit <= 16, "invalid training horizon");
        Tree tree(1);
        tree.front().p = logistic(Model::logit(b.s.data(), a));
        auto expand = [&](auto &self, int index, const Belief &old, const Action &act, const Race &before,
                          int depth) -> void {
            require(depth <= limit, "race did not end");
            for (int j = 0; j < 2; j++) {
                auto race = before;
                auto r = child(search, old, act, j * 2 - 1, tree[index].p, depth, race);
                int idx = int(tree.size());
                tree[index].children[j] = idx;
                tree.push_back(r.n);
                if (!r.n.terminal)
                    self(self, idx, r.b, search.follow(r.b), race, depth + 1);
            }
        };
        expand(expand, 0, b, a, boundary, 1);
        return tree;
    }
    struct Step {
        Activation act;
        float g, value, delta, work, costDelta;
    };
    using Tape = vector<Step>;
    static void validate(const Node &n, size_t index, size_t size) {
        if (!(n.p >= 0 && n.p <= 1 && n.leaf >= 0 && n.leaf <= 1))
            throw std::invalid_argument("invalid node values");
        if (!n.terminal)
            for (int id : n.children)
                if (id <= int(index) || size_t(id) >= size)
                    throw std::invalid_argument("bad stopping tree");
    }
    float forward(const Tree &tree, Tape &t, bool hard = false) const {
        require(!tree.empty() && weights.size() == count, "bad training inputs");
        t.resize(tree.size());
        for (size_t i = tree.size(); i-- > 0;) {
            validate(tree[i], i, tree.size());
            const auto &n = tree[i];
            auto &s = t[i];
            s.delta = 0;
            s.work = 0;
            s.costDelta = 0;
            if (n.terminal) {
                s.value = n.leaf;
                continue;
            }
            float logit = i ? raw(n.x, &s.act) : 0;
            s.g = i == 0 ? 1.f : hard ? float(logit > 0) : logistic(logit);
            float deeper = n.p * t[n.children[1]].value + (1 - n.p) * t[n.children[0]].value;
            s.value = (1 - s.g) * n.leaf + s.g * deeper;
            // Both children must be computed if a node expands, irrespective
            // of which outcome has higher predictive probability.
            s.work = s.g * ((i == 0 ? 0.f : 1.f) + t[n.children[0]].work + t[n.children[1]].work);
        }
        return t[0].value;
    }
    void backward(const Tree &tree, Tape &t, float derivative, span<float> gradient,
                  float workDerivative = 0) const {
        require(t.size() == tree.size() && !t.empty() && gradient.size() == count &&
                    weights.size() == count && gradient.data() != weights.data() &&
                    std::isfinite(derivative) && std::isfinite(workDerivative),
                "bad stopping gradient");
        for (size_t i = 0; i < tree.size(); i++) {
            validate(tree[i], i, tree.size());
            if (!std::isfinite(t[i].value) || !std::isfinite(t[i].work) ||
                (!tree[i].terminal && !(t[i].g >= 0 && t[i].g <= 1)))
                throw std::invalid_argument("invalid tape");
        }
        t.front().delta = derivative;
        t.front().costDelta = workDerivative;
        for (size_t i = 0; i < tree.size(); i++) {
            const auto &n = tree[i];
            auto &s = t[i];
            if (n.terminal)
                continue;
            auto &loss = t[n.children[0]];
            auto &win = t[n.children[1]];
            loss.delta = s.delta * s.g * (1 - n.p);
            win.delta = s.delta * s.g * n.p;
            loss.costDelta = win.costDelta = s.costDelta * s.g;
            if (i == 0)
                continue;
            float next = n.p * win.value + (1 - n.p) * loss.value;
            float d = s.delta * s.g * (1 - s.g) * (next - n.leaf);
            d += s.costDelta * s.g * (1 - s.g) * (1 + win.work + loss.work);
            accumulate(n.x, s.act, d, gradient);
        }
    }
    void accumulate(const Features &x, const Activation &a, float d, span<float> gradient) const {
        require(weights.size() == count && gradient.size() == count && gradient.data() != weights.data() &&
                    std::isfinite(d),
                "invalid gate derivative");
        gradient.back() += d;
        for (int j = 0; j < Hidden; j++) {
            float v = a[j];
            gradient[output + j] += d * v;
            float h = d * (1 - v * v) * weights[output + j];
            for (int k = 0; k < width; k++)
                gradient[j * width + k] += h * x[k];
        }
    }
    template <class Race>
    typename Search::Plan decide(const Search &search, const Belief &b, const Race &root, int limit,
                                 Trace &stats, bool tie = false) const {
        return controlled(
            search, b, root, limit, stats, [this](Site, const Features &x) { return raw(x); }, tie);
    }
    struct Site {
        int proposal;
        // Bits after the leading 1 identify a unique sequence of outcomes.
        unsigned path;
        bool operator==(const Site &) const = default;
    };
    template <class Race, class Control>
    typename Search::Plan controlled(const Search &search, const Belief &b, const Race &root, int limit,
                                     Trace &stats, Control control, bool tie = false) const {
        require(weights.size() == count && limit >= 1 && limit <= 16 && std::isfinite(search.radius) &&
                    search.radius > 0,
                "bad stopping query");
        stats = {};
        return search.optimize(b, [&](const Action &a, int &nodes) {
            return evaluate(search, b, a, root, limit, stats, control, tie, nodes);
        });
    }
    template <class Race, class Control>
    float evaluate(const Search &search, const Belief &b, const Action &a, const Race &root, int limit,
                   Trace &stats, Control &control, bool tie, int &nodes) const {
        require(limit >= 1 && limit <= 16 && std::isfinite(search.radius) && search.radius > 0,
                "invalid proposal query");
        for (float v : a)
            if (!std::isfinite(v))
                throw std::invalid_argument("invalid search action");
        ++stats.roots;
        auto walk = [&](auto &self, const Belief &parent, const Action &act, const Race &score, int depth,
                        double mass, unsigned path) -> float {
            if (depth > limit)
                throw std::invalid_argument("nonterminal race beyond limit");
            ++nodes;
            stats.maxDepth = std::max(depth, stats.maxDepth);
            stats.length += mass;
            float p = logistic(Model::logit(parent.s.data(), act));
            array<Race, 2> sides{score, score};
            array<Response, 2> branch;
            float logits[2]{};
            for (int j = 0; j < 2; j++) {
                branch[j] = child(search, parent, act, 2 * j - 1, p, depth, sides[j]);
                if (!branch[j].n.terminal)
                    logits[j] = control(Site{stats.roots - 1, 2 * path + unsigned(j)}, branch[j].n.x);
                if (!std::isfinite(logits[j]))
                    throw std::invalid_argument("nonfinite stopping control");
            }
            if (!branch[0].n.terminal && !branch[1].n.terminal) {
                stats.opportunities++;
                if (tie)
                    logits[0] = logits[1] = (logits[0] + logits[1]) * .5f;
                stats.splits += (logits[0] > 0) != (logits[1] > 0);
                stats.onlyWin += logits[0] <= 0 && logits[1] > 0;
                stats.onlyLoss += logits[0] > 0 && logits[1] <= 0;
            }
            float q[2];
            for (int j = 0; j < 2; j++) {
                auto &r = branch[j];
                q[j] = r.n.leaf;
                if (r.n.terminal)
                    continue;
                if (logits[j] <= 0) {
                    ++stats.stopped;
                    continue;
                }
                ++stats.expanded;
                q[j] = self(self, r.b, search.follow(r.b), sides[j], depth + 1, mass * (j ? p : 1 - p),
                            2 * path + unsigned(j));
            }
            return p * q[1] + (1 - p) * q[0];
        };
        return walk(walk, b, a, root, 1, 1., 1u);
    }
};
} // namespace sb
