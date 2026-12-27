#pragma once
#include "experience.hpp"
#include "package.hpp"
namespace sb {
// A match-specific readout for a single actor. No decision between controllers.
// The first K parameters move the logits. The remaining H parameters adjust
// their log scale. Each group shares a scale to avoid depending on a common
// additive shift of all its logits.
template <int K, int H> struct Modulation {
    static constexpr int count = K + H;
    using Values = array<float, count>;
    static array<float, 2 * K> affine(const Values &x, const array<int, H> &widths) {
        require(std::all_of(x.begin(), x.end(), [](float v) { return std::isfinite(v); }),
                "invalid modulation");
        array<float, 2 * K> p{};
        int i = 0;
        for (int g = 0; g < H; g++) {
            const auto w = widths[g];
            require(w > 0 && w <= K - i, "invalid action groups");
            float slope = std::exp(std::clamp(x[K + g], -1.4f, 1.4f));
            for (int j = 0; j < w; j++, i++) {
                p[i] = slope;
                p[i + K] = x[i];
            }
        }
        require(i == K, "missing action groups");
        return p;
    }
    static void apply(float *logits, const array<float, 2 * K> &p) {
        for (int i = 0; i < K; i++)
            logits[i] = logits[i] * p[i] + p[i + K];
    }
};
template <int N> struct Trace {
    static constexpr int d = N * 4 + 2;
    using Input = array<float, d>;
    Input sum{};
    int size = 0;
    void add(const Segment<N> &r) {
        require(r.valid() &&
                    std::all_of(r.signal.begin(), r.signal.end(), [](float v) { return std::isfinite(v); }),
                "invalid experience");
        for (int i = 0; i < 4 * N; i++)
            sum[i] += r.signal[i];
        sum[d - 2] += r.turns;
        sum[d - 1] += r.outcome;
        ++size;
    }
    Input mean() const {
        auto x = sum;
        if (size)
            for (auto &v : x)
                v /= size;
        return x;
    }
};
// Learn distributed features that persist across disjoint pieces of a match.
// The symmetrized cross-product suppresses variation seen on only one side.
template <int N, int F, int P> struct ConditionalHead {
    using Memory = Trace<N>;
    using Input = typename Memory::Input;
    using Output = array<float, P>;
    using Hidden = array<float, F>;
    static constexpr int d = Memory::d;
    Input center{}, scale{};
    array<Input, F> encoder{};
    array<Output, F> weights{};
    Output bias{};
    Input normalized(Input x) const {
        for (int i = 0; i < d; i++)
            x[i] = std::clamp((x[i] - center[i]) * scale[i], -4.f, 4.f);
        return x;
    }
    Hidden encode(const Memory &s) const {
        Hidden v{};
        if (!s.size)
            return v;
        const auto x = normalized(s.mean());
        for (int i = 0; i < F; i++)
            v[i] = std::tanh(cblas_sdot(d, x.data(), 1, encoder[i].data(), 1));
        return v;
    }
    Output operator()(const Memory &s, float trust = 1) const {
        auto y = bias;
        auto z = encode(s);
        for (int j = 0; j < F; j++)
            for (int k = 0; k < P; k++)
                y[k] += trust * z[j] * weights[j][k];
        return y;
    }
    void learnFeatures(span<const Input> a, span<const Input> b, unsigned seed) {
        const auto n = a.size();
        require(n == b.size() && n >= F && n < INT_MAX, "invalid feature pairs");
        vector<float> x(n * d), y(n * d), cov(d * d);
        for (int j = 0; j < d; j++) {
            double u = 0, v = 0;
            for (size_t i = 0; i < n; i++) {
                u += a[i][j] + b[i][j];
                v += a[i][j] * a[i][j] + b[i][j] * b[i][j];
            }
            u /= 2 * n;
            v = v / (2 * n) - u * u;
            require(std::isfinite(u) && std::isfinite(v), "invalid feature pair");
            center[j] = u;
            scale[j] = v > 1.e-8f ? float(1 / std::sqrt(v)) : 0;
        }
        for (size_t i = 0; i < n; i++) {
            auto p = normalized(a[i]), q = normalized(b[i]);
            std::copy(p.begin(), p.end(), x.data() + i * d);
            std::copy(q.begin(), q.end(), y.data() + i * d);
        }
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, d, d, int(n), 1.f / n, x.data(), d, y.data(), d,
                    0, cov.data(), d);
        for (int i = 0; i < d; i++)
            for (int j = 0; j < i; j++)
                cov[i * d + j] = cov[j * d + i] = (cov[i * d + j] + cov[j * d + i]) * .5f;
        std::mt19937 rng(seed);
        std::normal_distribution<float> draw;
        int learned = 0;
        encoder = {};
        for (int mode = 0; mode < std::min(d, 2 * F) && learned < F; mode++) {
            auto &v = encoder[learned];
            Input tmp{};
            for (float &f : v)
                f = draw(rng);
            float signedValue = 0;
            for (int step = 0; step < 30; step++) {
                cblas_sgemv(CblasRowMajor, CblasNoTrans, d, d, 1, cov.data(), d, v.data(), 1, 0, tmp.data(),
                            1);
                signedValue = cblas_sdot(d, tmp.data(), 1, v.data(), 1);
                float norm = cblas_snrm2(d, tmp.data(), 1);
                if (norm < 1.e-5f) {
                    v = {};
                    break;
                }
                for (int j = 0; j < d; j++)
                    v[j] = tmp[j] / norm;
            }
            const float val = signedValue;
            if (std::abs(val) < 1.e-5f) {
                v = {};
                break;
            }
            cblas_sger(CblasRowMajor, d, d, -val, v.data(), 1, v.data(), 1, cov.data(), d);
            if (val < 0) {
                v = {};
                continue;
            }
            for (float &f : v)
                f /= std::sqrt(std::max(1.f, val));
            ++learned;
        }
    }
    void save(const fs::path &path) const {
        static_assert(std::is_trivially_copyable_v<ConditionalHead>);
        string s = signature();
        s.append(reinterpret_cast<const char *>(this), sizeof(*this));
        write(path, s + hash(s));
    }
    static ConditionalHead load(const fs::path &path) {
        auto s = read(path), header = signature();
        const auto n = sizeof(ConditionalHead) + header.size();
        require(s.size() == n + 64 && s.starts_with(header) &&
                    hash(std::string_view(s).substr(0, n)) == s.substr(n),
                "invalid conditional readout");
        ConditionalHead head;
        std::memcpy(&head, s.data() + header.size(), sizeof(head));
        auto valid = [](const auto &x) {
            return std::all_of(x.begin(), x.end(), [](float f) { return std::isfinite(f); });
        };
        require(valid(head.center) && valid(head.bias) && valid(head.scale) &&
                    std::all_of(head.scale.begin(), head.scale.end(), [](float f) { return f >= 0; }) &&
                    std::all_of(head.weights.begin(), head.weights.end(), valid) &&
                    std::all_of(head.encoder.begin(), head.encoder.end(), valid),
                "invalid conditional weights");
        return head;
    }

  private:
    static string signature() {
        return "sb-conditional-1 " + std::to_string(N) + " " + std::to_string(F) + " " + std::to_string(P) +
               "\n";
    }
};
} // namespace sb
