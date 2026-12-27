#pragma once
#include "gated.hpp"
#include "optimizer.hpp"
namespace sb {
// Joint categorical PPO. One likelihood ratio covers the entire command.
// Reference logits are frozen at sampling. delta is wrt current logits.
template <int O, int G> struct JointRatio {
    array<int, G> groups;
    explicit JointRatio(const array<int, G> &widths) : groups(widths) {
        require(std::all_of(groups.begin(), groups.end(), [](int w) { return w > 0; }) &&
                    std::accumulate(groups.begin(), groups.end(), 0) == O,
                "bad categorical layout");
    }
    struct Stats {
        double kl = 0;
        size_t actions = 0, clipped = 0;
    };
    static float softmax(const float *x, float *probs, int n) {
        float m = *std::max_element(x, x + n), s = 0;
        for (int i = 0; i < n; i++)
            s += probs[i] = std::exp(x[i] - m);
        for (int i = 0; i < n; i++)
            probs[i] /= s;
        return m + std::log(s);
    }
    float loss(const float *prior, const float *now, const uint8_t *action, float advantage, float clip,
               float penalty, float *delta, Stats &stats) const {
        if (!(clip >= 0 && clip < 1 && penalty >= 0 && std::isfinite(penalty) && std::isfinite(advantage)))
            throw std::invalid_argument("invalid policy loss options");
        array<float, O> p, q;
        float logratio = 0, kl = 0;
        int from = 0;
        for (int j = 0; j < G; ++j) {
            int n = groups[j], a = action[j];
            if (a >= n)
                throw std::runtime_error("category out of range");
            float prev = softmax(prior + from, q.data() + from, n),
                  cur = softmax(now + from, p.data() + from, n);
            logratio += (now[from + a] - cur) - (prior[from + a] - prev);
            kl += cur - prev;
            for (int i = from; i < from + n; i++)
                kl += q[i] * (prior[i] - now[i]);
            from += n;
        }
        float r = std::exp(std::clamp(logratio, -30.f, 30.f));
        float limited = std::clamp(r, 1 - clip, 1 + clip);
        bool cut = advantage * r > advantage * limited;
        stats.kl += kl;
        stats.actions++;
        stats.clipped += cut;
        float c = (cut || std::abs(logratio) > 30.f) ? 0.f : -advantage * r;
        for (int k = 0; k < O; k++)
            delta[k] = penalty * (p[k] - q[k]) - c * p[k];
        for (int g = 0, i = 0; g < G; i += groups[g++])
            delta[i + action[g]] += c;
        return -advantage * (cut ? limited : r) + penalty * kl;
    }
};
template <class Net> struct PolicyUpdate {
    Net accum{};
    Adam w0{accum.cell.w.size()}, b0{accum.cell.b.size()}, w1{accum.out.w.size()}, b1{accum.out.b.size()};
    void add(const Net &g) {
        auto plus = [](auto &dst, const auto &src) {
            for (size_t j = 0; j < dst.size(); j++)
                dst[j] += src[j];
        };
        plus(accum.cell.w, g.cell.w);
        plus(accum.cell.b, g.cell.b);
        plus(accum.out.w, g.out.w);
        plus(accum.out.b, g.out.b);
    }
    void apply(Net &model, float scale, float lr, float decay) {
        require(std::isfinite(scale) && scale > 0 && std::isfinite(lr) && lr > 0 && std::isfinite(decay) &&
                    decay >= 0,
                "invalid policy update");
        for (auto *g : {&accum.cell.w, &accum.cell.b, &accum.out.w, &accum.out.b})
            require(std::all_of(g->begin(), g->end(), [&](float v) { return std::isfinite(v * scale); }),
                    "invalid gradient");
        auto update = [&](Adam &optimizer, vector<float> &param, vector<float> &g, float reg) {
            for (size_t j = 0; j < g.size(); j++) {
                optimizer.grad[j] = g[j] * scale;
                g[j] = 0;
            }
            optimizer.update(param, lr, reg);
        };
        update(w0, model.cell.w, accum.cell.w, decay);
        update(b0, model.cell.b, accum.cell.b, 0);
        update(w1, model.out.w, accum.out.w, decay);
        update(b1, model.out.b, accum.out.b, 0);
    }
};
} // namespace sb
