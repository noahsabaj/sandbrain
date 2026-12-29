#pragma once
#include "player.hpp"

namespace sbx {
struct Decision {
    Frame frame{};
    Code action{};
    Outcome target{};
    bool boundary = false;
};
struct Estimator {
    History prior{};
    std::vector<Decision> steps;
    std::vector<Features> input;
    std::vector<Gates> gates;
    std::vector<Projection> projection;
    std::vector<Scores> predictions;
    History memory{};
    void reset(History initial = {}) {
        steps.clear();
        input.clear();
        gates.clear();
        projection.clear();
        predictions.clear();
        prior = memory = initial;
    }
    void record(const Weights &w, const Frame &frame) {
        auto &x = input.emplace_back();
        auto &z = gates.emplace_back();
        auto &r = projection.emplace_back();
        auto &s = predictions.emplace_back();
        encode(w, frame, x.x);
        std::copy_n(memory.h, Hidden, x.x + Inputs);
        recurrent(w, x.x, z.p, r.p);
        std::copy_n(r.p, Hidden, memory.h);
        readout(w, r.p, s.y);
    }
    void observe(const Weights &w, const Frame &frame, const HeadLayout &layout, int objective, U seed) {
        Decision &d = steps.emplace_back();
        d.frame = frame;
        record(w, d.frame);
        choose(layout, predictions.back(), objective, seed, d.action.index, frame);
    }
    void replay(const Weights &w) {
        input.clear();
        gates.clear();
        projection.clear();
        predictions.clear();
        memory = prior;
        for (auto &d : steps)
            record(w, d.frame);
    }
};
struct Tape {
    std::vector<Scores> delta;
    std::vector<Projection> dr;
    std::vector<Gates> dz;
    std::vector<Features> dx;
    std::vector<float> query, dy, dk;
    // Regression on a stopped, observation-dependent future code.
    // Each example conditions on the current action and a sampled lead time.
    float forecast(const Weights &w, const Estimator &t, const HeadLayout &layout, Weights &grad, U salt,
                   float scale, U lane = 0, U stride = 1) {
        int n = int(t.steps.size());
        query.resize(size_t(n) * ForecastIn);
        dy.resize(size_t(n) * Hidden);
        dk.resize(query.size());
        for (int i = 0; i < n; i++) {
            auto *q = query.data() + i * ForecastIn;
            std::copy_n(t.projection[i].p, Hidden, q);
            std::fill_n(q + Hidden, Echo, 0.f);
            for (int g = 0; g < layout.groups; g++)
                q[Hidden + layout.offset[g] + t.steps[i].action.index[g]] = 1;
            int limit = std::min(128, n - 1 - i);
            int lag = limit > 0 ? 1 + int(pickUniform((i * stride + lane) ^ salt, limit)) : 0;
            for (int j = 0; j < lag; j++)
                if (t.steps[i + j].boundary) {
                    lag = j;
                    break;
                }
            q[ForecastIn - 1] = lag / 128.f;
        }
        auto *params = w.data + OffsetForecast;
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, Hidden, ForecastIn, 1.f, query.data(),
                    ForecastIn, params, Hidden, 0.f, dy.data(), Hidden);
        double loss = 0;
        for (int i = 0; i < n; i++) {
            int lag = int(query[(i + 1) * ForecastIn - 1] * 128.f);
            for (int h = 0; h < Hidden; h++) {
                auto &g = dy[i * Hidden + h];
                float v = fastTanh(g), err = lag ? v - t.projection[i + lag].p[Hidden + h] : 0.f;
                loss += err * err;
                g = scale * t.steps[i].target.factor * err * derive(v) / float(Hidden);
            }
        }
        accumulate(query.data(), dy.data(), grad.data + OffsetForecast, n, ForecastIn, Hidden);
        backprop(dy.data(), params, dk.data(), n, ForecastIn, Hidden);
        for (int i = 0; i < n; i++)
            for (int j = 0; j < Hidden; j++)
                dr[i].p[j] += dk[i * ForecastIn + j];
        return float(loss / (n * Hidden));
    }
    // Reverse the whole unbroken history. A round end changes the targets,
    // never truncates the memory gradient. Chunking is a storage choice only.
    History reverse(const Weights &w, const Estimator &t, Weights &grad, History carry = {}) {
        int n = int(t.steps.size());
        require(n > 0 && delta.size() == size_t(n) && t.input.size() == size_t(n), "invalid training tape");
        dz.resize(n);
        dx.resize(n);
        for (int i = n - 1; i >= 0; i--) {
            const float *z = t.gates[i].p, *r = dr[i].p;
            auto *d = dz[i].p;
            for (int j = 0; j < Hidden; j++)
                gateGrad(z[j], z[Hidden + j], t.input[i].x[Inputs + j], carry.h[j] + r[j], r[j + Hidden], d[j],
                         d[Hidden + j], carry.h[j]);
            cblas_sgemv(CblasRowMajor, CblasNoTrans, Hidden, GateRows, 1.f,
                        w.data + OffsetInput + Inputs * GateRows, GateRows, d, 1, 1.f, carry.h, 1);
            for (int j = 0; j < GateRows; j++)
                grad.data[OffsetBias + j] += d[j];
            for (int j = 0; j < Heads; j++)
                grad.data[OffsetY + j] += delta[i].y[j];
        }
        accumulate(t.input.front().x, dz.front().p, grad.data + OffsetInput, n, Joined, GateRows);
        backprop(dz.front().p, w.data + OffsetInput, dx.front().x, n, Joined, GateRows);
        for (int i = 0; i < n; i++)
            encodeGrad(t.steps[i].frame, t.input[i].x, dx[i].x, grad);
        return carry;
    }
    History backward(const Weights &w, const Estimator &t, Weights &grad, const HeadLayout &layout,
                     LearnOptions opt, U salt, History carry = {}, float *predictionError = nullptr, U lane = 0,
                     U stride = 1) {
        int n = int(t.steps.size());
        require(n > 0 && t.predictions.size() == size_t(n), "incomplete trajectory");
        delta.resize(n);
        dr.resize(n);
        for (int i = 0; i < n; i++)
            supervise(t.predictions[i].y, delta[i].y, t.steps[i].action.index, t.steps[i].target, layout, opt,
                      t.steps[i].frame);
        accumulate(t.projection.front().p, delta.front().y, grad.data + OffsetAction, n, Readout, Heads);
        backprop(delta.front().y, w.data + OffsetAction, dr.front().p, n, Readout, Heads);
        if (opt.forecastScale > 0) {
            float err = forecast(w, t, layout, grad, salt, opt.forecastScale, lane, stride);
            if (predictionError)
                *predictionError = err;
        }
        return reverse(w, t, grad, carry);
    }
};
struct Optimizer {
    Weights mean{}, square{};
    unsigned stepNo = 0;
    float apply(Weights &w, const Weights &g, float denom, float lr) {
        double sum = 0;
        require(denom > 0 && lr > 0 && lr < .1f, "optimizer parameters");
        for (float x : g.data)
            sum += double(x) * x;
        require(std::isfinite(sum), "gradient diverged");
        float norm = float(std::sqrt(sum) / denom);
        float scale = 1.f / (denom * hi(norm, 1.f));
        float rate = lr / (1 - std::pow(.9f, float(++stepNo)));
        float invVar = 1.f / (1.f - std::pow(.999f, float(stepNo)));
        for (int j = 0; j < Parameters; j++) {
            float d = g.data[j] * scale;
            float m = mean.data[j] = mean.data[j] * .9f + d * .1f;
            float v = square.data[j] = square.data[j] * .999f + d * d * .001f;
            w.data[j] -= rate * m / (root(v * invVar) + 1e-6f);
        }
        return norm;
    }
};
struct Session {
    Weights model{};
    Optimizer optimizer{};
};
} // namespace sbx
