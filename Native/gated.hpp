#pragma once
#include "package.hpp"

namespace sb {
// A gated recurrent action head. The host supplies one ordered sensor
// stream per episode. Only an explicit reset of State forgets the episode.
template <int I, int H, int O> struct Gated {
    static_assert(I > 0 && H > 0 && O > 0);
    static constexpr int stride = I + H;
    using State = array<float, H>;
    Layer cell{stride, 2 * H}, out{H, O};
    struct Tape {
        vector<float> features, states, logits, hidden;
    };
    void init(unsigned seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        for (auto &v : cell.w)
            v = normal(rng) * (.68f / std::sqrt(float(stride)));
        for (int j = 0; j < H; j++) {
            // Vary the initial retention. Every gate remains trainable.
            cell.b[j] = std::clamp(-3.f + normal(rng) * 2.f, -7.f, 1.f);
            cell.b[H + j] = 0;
        }
        for (auto &v : out.w)
            v = normal(rng) * (.14f / std::sqrt(float(H)));
        std::fill(out.b.begin(), out.b.end(), 0.f);
    }
    void update(float *p, const float *old, float *next) const {
        cblas_sgemv(CblasRowMajor, CblasNoTrans, 2 * H, H, 1, cell.w.data() + I, stride, old, 1, 1, p, 1);
        for (int j = 0; j < H; j++) {
            float z = p[j] = 1.f / (1.f + std::exp(-(p[j] + cell.b[j])));
            float v = p[H + j] = std::tanh(p[H + j] + cell.b[H + j]);
            next[j] = old[j] + (v - old[j]) * z;
        }
    }
    void step(const float *input, State &state, float *scores) const {
        alignas(64) float p[2 * H];
        cblas_sgemv(CblasRowMajor, CblasNoTrans, 2 * H, I, 1, cell.w.data(), stride, input, 1, 0, p, 1);
        update(p, state.data(), state.data());
        out.run(state.data(), scores, 1);
    }
    // Project the whole input sequence at once. Only the smaller recurrent
    // projection and gate operations depend on the previous decision.
    void forward(span<const float> x, Tape &t) const {
        require(!x.empty() && x.size() % I == 0 && x.size() / I < INT_MAX, "invalid sequence length");
        int n = int(x.size() / I);
        t.features.resize(size_t(n) * 2 * H);
        t.states.resize(size_t(n + 1) * H);
        t.logits.resize(size_t(n) * O);
        std::fill_n(t.states.data(), H, 0.f);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, 2 * H, I, 1, x.data(), I, cell.w.data(),
                    stride, 0, t.features.data(), 2 * H);
        auto h = t.states.data();
        for (int i = 0; i < n; i++, h += H)
            update(t.features.data() + size_t(i) * 2 * H, h, h + H);
        out.run(t.states.data() + H, t.logits.data(), n);
    }
    // Accumulate across one complete trajectory, including all memory paths.
    // features is reused as the pre-activation gradient and consumed here.
    void backward(span<const float> x, Tape &t, span<const float> delta, Gated &gradient) const {
        const size_t count = x.size() / I;
        require(&gradient != this && count > 0 && count < INT_MAX && x.size() == count * I &&
                    t.states.size() == (count + 1) * H && t.features.size() == count * 2 * H &&
                    delta.size() == count * O,
                "incompatible sequence gradient");
        int n = int(count);
        auto h = t.states.data(), f = t.features.data();
        auto &a = gradient.cell;
        auto &b = gradient.out;
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, O, H, n, 1, delta.data(), O, h + H, H, 1,
                    b.w.data(), H);
        t.hidden.resize(count * H);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, H, O, 1, delta.data(), O, out.w.data(), H,
                    0, t.hidden.data(), H);
        State carry{};
        for (size_t i = count; i-- > 0;) {
            auto p = f + i * 2 * H;
            for (int j = 0; j < O; j++)
                b.b[j] += delta[i * O + j];
            for (int j = 0; j < H; j++) {
                const float g = carry[j] + t.hidden[i * H + j], z = p[j], v = p[H + j];
                carry[j] = g * (1 - z);
                a.b[j] += p[j] = g * (v - h[i * H + j]) * z * (1 - z);
                a.b[H + j] += p[H + j] = g * z * (1 - v * v);
            }
            cblas_sgemv(CblasRowMajor, CblasTrans, 2 * H, H, 1, cell.w.data() + I, stride, p, 1, 1,
                        carry.data(), 1);
        }
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 2 * H, I, n, 1, f, 2 * H, x.data(), I, 1,
                    a.w.data(), stride);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, 2 * H, H, n, 1, f, 2 * H, h, H, 1,
                    a.w.data() + I, stride);
        t.features.clear();
    }
};
} // namespace sb
