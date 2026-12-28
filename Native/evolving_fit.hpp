#pragma once
#include "evolving.hpp"
#include <climits>

namespace sb {
// The simulator supplies contiguous snippets and optionally one comparison
// on the final observation. The initial state is treated as a constant.
// Topology is discrete. All real coefficients receive exact gradients
// through the current topology for the full length of each snippet.
template <int I, int H, int O, int Fan> struct EvolvingFit {
    using Net = Evolving<I, H, O, Fan>;
    using State = typename Net::State;
    using Input = array<float, I>;
    using Output = typename Net::Output;
    static constexpr int context = O + 1, features = H + context + 1;

    // Training only. Condition on the action's main effect and its interaction
    // with the recurrent state. The queried lag is never exposed to the policy.
    struct Aux {
        array<float, context * H> mix{};
        array<float, features * I> decoder{};
        void init(unsigned seed) {
            std::mt19937 rng(seed);
            std::normal_distribution<float> z;
            for (auto &v : mix)
                v = z(rng) * .20f / std::sqrt(float(context));
            for (auto &v : decoder)
                v = z(rng) * .02f / std::sqrt(float(features));
        }
    };
    struct Stats {
        double prediction = 0, pair = 0, persistence = 0, margin = 0;
        int targets = 0;
    };

    struct Recurrent {
        vector<float> write = vector<float>(Net::links), gate = vector<float>(Net::links);
        State bias{}, open{};
    };
    struct Preference : Recurrent {
        vector<float> readout = vector<float>(H * O);
        Output intercept{};
    };
    struct Prediction : Recurrent {
        vector<float> mix = vector<float>(context * H), decoder = vector<float>(features * I);
    };
    Preference policy;
    Prediction model;

    // For each step t scored by the predictor, the target is x[t+lag]-x[t].
    // next is x[obs.size()]. A comparison uses absolute output indices in
    // one categorical group. Positive terminal advantage favors a, negative
    // favors b, and a tie leaves the policy loss at zero. A lag of 0
    // disables the auxiliary objective when no successor is available.
    struct Sample {
        const State &initial;
        span<const Input> observations;
        span<const Output> commands;
        const Input &successor;
        int first = 0, second = 0;
        float signedWin = 0;
        int futureOffset = 1;
    };
    Stats add(const Net &net, const Aux &aux, const Sample &sample) { return run<true>(net, aux, sample); }
    Stats loss(const Net &net, const Aux &aux, const Sample &sample) { return run<false>(net, aux, sample); }

    // Step lengths cap the L2 change contributed by each gradient stream.
    // The prediction objective changes the recurrent coefficients but never
    // directly targets a control. No momentum survives a graph mutation.
    void apply(Net &net, Aux &aux, float policyStep = .04f, float modelStep = .012f,
               float decoderStep = .05f) {
        require(samples > 0, "empty gradient batch");
        auto p = rate(policyStep, policy.write, policy.gate, policy.bias, policy.open, policy.readout,
                      policy.intercept);
        auto q = rate(modelStep, model.write, model.gate, model.bias, model.open);
        auto d = rate(decoderStep, model.mix, model.decoder);
        auto move = [](auto &x, const auto &dx, float factor) {
            for (size_t i = 0; i < x.size(); ++i)
                x[i] -= factor * dx[i];
        };
        auto update = [&](const Recurrent &g, float scale) {
            move(net.write, g.write, scale);
            move(net.gate, g.gate, scale);
            move(net.bias, g.bias, scale);
            move(net.open, g.open, scale);
        };
        update(policy, p);
        update(model, q);
        move(net.readout, policy.readout, p);
        move(net.intercept, policy.intercept, p);
        move(aux.mix, model.mix, d);
        move(aux.decoder, model.decoder, d);
        reset();
    }
    void reset() {
        auto clear = [](auto &...v) { (std::fill(v.begin(), v.end(), 0.f), ...); };
        clear(policy.write, policy.gate, policy.bias, policy.open, policy.readout, policy.intercept);
        clear(model.write, model.gate, model.bias, model.open, model.mix, model.decoder);
        samples = 0;
    }

  private:
    size_t samples = 0;
    struct Record {
        State h, z, value;
    };
    vector<Record> tape;
    vector<float> x, mod, phi, residual, back;

    static float rate(float step, const auto &...g) {
        double n = 0;
        auto addSquares = [&](const auto &v) {
            for (float a : v)
                n += double(a) * a;
        };
        (addSquares(g), ...);
        require(std::isfinite(n) && step >= 0 && std::isfinite(step) && step <= 1,
                "invalid gradient or step");
        return float(step / std::max(1.e-6, std::sqrt(n)));
    }
    static bool finite(const auto &xs) {
        return std::all_of(xs.begin(), xs.end(), [](float v) { return std::isfinite(v); });
    }
    static void mul(int n, int m, int k, const float *a, const float *b, float *dst) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, m, k, 1, a, k, b, m, 0, dst, m);
    }
    static void weightGradient(int n, int m, int k, const float *a, const float *delta, float *dw) {
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, k, m, n, 1, a, k, delta, m, 1, dw, m);
    }

    template <bool record> Stats run(const Net &net, const Aux &aux, const Sample &sample) {
        const auto &[h0, obs, actions, next, a, b, win, lag] = sample;
        require(!obs.empty() && obs.size() <= INT_MAX / features && obs.size() <= INT_MAX / I &&
                    obs.size() == actions.size() && lag >= 0 && size_t(lag) <= obs.size(),
                "invalid prediction window");
        require(std::isfinite(win) && a >= 0 && b >= 0 && a < O && b < O && (win == 0 || a != b),
                "invalid paired comparison");
        require(finite(h0) && (!lag || finite(next)), "nonfinite state or future");
        const int len = int(obs.size()), count = lag ? len + 1 - lag : 0;
        tape.resize(len + 1);
        tape[0].h = h0;
        Output logits{};
        x.resize(count * context);
        float horizon = lag ? std::log(float(lag)) : 0;
        for (int t = 0; t < len; ++t) {
            if (!finite(obs[t]) || !finite(actions[t]))
                throw std::invalid_argument("nonfinite observation or action");
            auto &rec = tape[t + 1];
            rec.h = tape[t].h;
            logits = net.step(obs[t], rec.h, &rec.z, &rec.value);
            if (t < count) {
                std::copy_n(actions[t].data(), O, x.data() + t * context);
                x[t * context + O] = horizon;
            }
        }
        Stats stats;
        stats.targets = count;
        stats.margin = double(logits[a]) - logits[b];
        double signedLoss = win > 0 ? -stats.margin : stats.margin;
        stats.pair = std::abs(win) * (std::max(signedLoss, 0.) + std::log1p(std::exp(-std::abs(signedLoss))));
        require(std::isfinite(stats.pair), "nonfinite pair loss");
        if (count)
            prediction<record>(stats, net, aux, obs, next, lag);
        if constexpr (record) {
            if (win != 0) {
                float dm = -win * logistic(float(signedLoss));
                policy.intercept[a] += dm;
                policy.intercept[b] -= dm;
                State carry{};
                for (int j = 0; j < H; ++j) {
                    policy.readout[j * O + a] += dm * tape[len].h[j];
                    policy.readout[j * O + b] -= dm * tape[len].h[j];
                    carry[j] = dm * (net.readout[j * O + a] - net.readout[j * O + b]);
                }
                backward(net, obs, len, policy, carry, nullptr);
            }
            ++samples;
        }
        return stats;
    }

    template <bool record>
    void prediction(Stats &stats, const Net &net, const Aux &aux, span<const Input> obs, const Input &next,
                    int lag) {
        int count = stats.targets, len = int(obs.size());
        mod.resize(count * H);
        phi.resize(count * features);
        residual.resize(count * I);
        mul(count, H, context, x.data(), aux.mix.data(), mod.data());
        for (int t = 0; t < count; ++t) {
            auto *row = phi.data() + t * features;
            for (int j = 0; j < H; ++j) {
                auto &v = mod[t * H + j];
                v = std::tanh(v);
                row[j] = (1 + v) * tape[t + 1].h[j];
            }
            std::copy_n(x.data() + t * context, context, row + H);
            row[H + context] = 1;
        }
        mul(count, I, features, phi.data(), aux.decoder.data(), residual.data());
        double scale = 1. / (count * I);
        for (int t = 0; t < count; ++t) {
            const auto &future = t + lag == len ? next : obs[t + lag];
            for (int k = 0; k < I; ++k) {
                float target = future[k] - obs[t][k];
                auto &e = residual[t * I + k];
                e -= target;
                stats.persistence += double(target) * target;
                stats.prediction += double(e) * e;
                e *= float(2 * scale);
            }
        }
        stats.prediction *= scale;
        stats.persistence *= scale;
        require(std::isfinite(stats.prediction), "nonfinite prediction");
        if constexpr (record) {
            back.resize(count * features);
            weightGradient(count, I, features, phi.data(), residual.data(), model.decoder.data());
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, count, features, I, 1, residual.data(), I,
                        aux.decoder.data(), I, 0, back.data(), features);
            for (int t = 0; t < count; ++t)
                for (int j = 0; j < H; ++j) {
                    auto &dz = mod[t * H + j];
                    auto &g = back[t * features + j];
                    float v = dz;
                    dz = g * tape[t + 1].h[j] * (1 - v * v);
                    g *= 1 + v;
                }
            weightGradient(count, H, context, x.data(), mod.data(), model.mix.data());
            backward(net, obs, count, model, State{}, back.data());
        }
    }

    // The state at t+1 reads only the state at t. First differentiate
    // every destination, then scatter all contributions to shared sources.
    void backward(const Net &net, span<const Input> obs, int n, Recurrent &grad, State carry,
                  const float *extra) const {
        for (int t = n; t-- > 0;) {
            const auto &prev = tape[t].h;
            const auto &rec = tape[t + 1];
            State dz, dv;
            for (int j = 0; j < H; ++j) {
                float g = carry[j] + (extra ? extra[t * features + j] : 0.f);
                float z = rec.z[j], v = rec.value[j];
                carry[j] = g * (1 - z);
                dz[j] = g * (v - prev[j]) * z * (1 - z);
                dv[j] = g * z * (1 - v * v);
                grad.bias[j] += dv[j];
                grad.open[j] += dz[j];
            }
            for (int k = 0; k < Net::links; ++k) {
                auto i = net.source[k];
                int j = k % H;
                float src = i < I ? obs[t][i] : prev[i - I];
                grad.write[k] += dv[j] * src;
                grad.gate[k] += dz[j] * src;
                if (i >= I)
                    carry[i - I] += dv[j] * net.write[k] + dz[j] * net.gate[k];
            }
        }
    }
};
} // namespace sb
