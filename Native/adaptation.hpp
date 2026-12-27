#pragma once
#include "experience.hpp"
#include "optimizer.hpp"
namespace sb {
// A binary contextual policy over two frozen neural controllers. Only the
// local sequence of completed segments crosses the inference boundary.
enum class Evidence : int { All, Feedback, Perception };
template <int width> struct Record {
    using Row = Segment<width>;
    static constexpr int channels = width * 4, stride = channels + 3, dim = stride * 2;
    std::array<float, dim> sum{};
    int n[2]{};
    void add(const Row &row) {
        require(row.valid(), "invalid episode");
        auto *dst = sum.data() + row.arm * stride;
        ++n[row.arm];
        for (int j = 0; j < channels; j++)
            dst[j] += row.signal[j];
        dst[channels] += row.turns;
        dst[channels + 1] += row.outcome;
    }
    void encode(float *x, Evidence kind) const {
        for (int a = 0; a < 2; ++a) {
            auto *dst = x + a * stride;
            const auto *src = sum.data() + a * stride;
            const float scale = 1.f / std::max(1, n[a]);
            for (int j = 0; j < channels + 1; ++j)
                dst[j] = kind == Evidence::Feedback ? 0.f : src[j] * scale;
            dst[channels + 1] = kind == Evidence::Perception ? 0.f : src[channels + 1] * scale;
            dst[channels + 2] = float(n[a]);
        }
    }
};

template <int width> struct Adaptation {
    using History = Record<width>;
    static constexpr int dim = History::dim, units = 48;
    static constexpr uint32_t version = 0x41445031;
    Evidence kind = Evidence::All;
    std::array<float, dim> center{}, scale{};
    float prior = 0;
    Layer features{dim, units}, head{units, 1};

    void normalize(float *row) const {
        for (int j = 0; j < dim; j++)
            row[j] = std::clamp((row[j] - center[j]) * scale[j], -5.f, 5.f);
    }
    float estimate(const History &data) const {
        if (!data.n[0] && !data.n[1])
            return prior;
        alignas(64) float x[dim], z[units], q;
        data.encode(x, kind);
        normalize(x);
        features.run(x, z, 1, true);
        head.run(z, &q, 1);
        return q;
    }
    void save(const fs::path &path) const {
        string bytes;
        auto append = [&](const void *p, size_t n) { bytes.append((const char *)p, n); };
        uint32_t header[] = {version, width, units, (uint32_t)kind};
        append(header, sizeof header);
        append(&prior, sizeof prior);
        append(center.data(), sizeof center);
        append(scale.data(), sizeof scale);
        for (auto l : {&features, &head})
            for (auto v : {&l->w, &l->b})
                append(v->data(), v->size() * sizeof(float));
        write(path, bytes + hash(bytes));
    }
    static Adaptation load(const fs::path &path) {
        auto bytes = read(path);
        Adaptation m;
        require(bytes.size() >= sizeof(uint32_t) * 4 + 64, "truncated adaptation");
        auto body = std::string_view(bytes).substr(0, bytes.size() - 64);
        require(hash(body) == bytes.substr(body.size()), "damaged adaptation");
        auto take = [&](void *dst, size_t n) {
            require(n <= body.size(), "bad adaptation length");
            std::memcpy(dst, body.data(), n);
            body.remove_prefix(n);
        };
        uint32_t header[4];
        take(header, sizeof header);
        require(header[0] == version && header[1] == width && header[2] == units && header[3] <= 2,
                "incompatible adaptation");
        m.kind = Evidence(header[3]);
        take(&m.prior, sizeof(float));
        take(m.center.data(), sizeof m.center);
        take(m.scale.data(), sizeof m.scale);
        for (auto l : {&m.features, &m.head})
            for (auto v : {&l->w, &l->b})
                take(v->data(), v->size() * sizeof(float));
        require(body.empty(), "unexpected data in adaptation");
        auto finite = [](float v) { return std::isfinite(v); };
        auto valid = [&](const auto &data) { return std::all_of(data.begin(), data.end(), finite); };
        require(finite(m.prior) && valid(m.center) && valid(m.scale) &&
                    std::all_of(m.scale.begin(), m.scale.end(), [](float s) { return s >= 0; }),
                "invalid adaptation normalization");
        for (auto l : {&m.features, &m.head})
            require(valid(l->w) && valid(l->b), "invalid adaptation parameters");
        return m;
    }
};

template <int width> struct StudyAdaptation {
    using Model = Adaptation<width>;
    using History = Record<width>;
    using Row = Segment<width>;
    static constexpr int d = Model::dim, h = Model::units, batch = 128;
    struct Samples {
        vector<float> x, y;
        double prior = 0;
        int episodes = 0;
        // Independent equiprobable choices make the signed result an unbiased
        // target for the difference in expected scores. Future rows never enter x.
        void ingest(span<const Row> match, Evidence evidence, bool partial = false) {
            History before;
            History separate[2];
            require(match.size() >= 2, "no later decisions in episode");
            for (size_t t = 0; t < match.size(); ++t) {
                const auto &row = match[t];
                require(row.valid(), "invalid training observation");
                float contrast = (2 * row.arm - 1) * row.outcome;
                if (!t) {
                    ++episodes;
                    prior += contrast;
                } else {
                    auto append = [&](const History &history) {
                        auto offset = x.size();
                        x.resize(offset + d);
                        history.encode(x.data() + offset, evidence);
                        y.push_back(contrast);
                    };
                    append(before);
                    // Include single-controller prefixes. Greedy controllers often
                    // stay with the same action longer than the training sampler.
                    if (partial && before.n[0] && before.n[1]) {
                        append(separate[0]);
                        append(separate[1]);
                    }
                }
                before.add(row);
                if (partial)
                    separate[row.arm].add(row);
            }
        }
        void normalize(const Model &model) {
            for (size_t i = 0; i < x.size(); i += d)
                model.normalize(x.data() + i);
        }
    };
    struct Metrics {
        double loss, gain, fraction;
    };
    static Metrics evaluate(const Model &model, const Samples &s) {
        size_t n = s.y.size();
        require(n > 0 && s.x.size() == n * d, "invalid scores");
        vector<float> latent(n * h), pred(n);
        model.features.run(s.x.data(), latent.data(), n, true);
        model.head.run(latent.data(), pred.data(), n);
        double mse = 0, gain = 0, choices = 0;
        for (size_t i = 0; i < n; ++i) {
            const double v = pred[i], r = s.y[i];
            mse += (v - r) * (v - r);
            gain += ((v > 0) - (model.prior > 0)) * r;
            choices += v > 0;
        }
        return {mse / n, gain / n, choices / n};
    }
    static Model fit(Samples &train, Samples &validation, Evidence mode, unsigned seed, int epochs,
                     std::ostream &log) {
        Model m, best;
        m.kind = mode;
        require(train.episodes > 0 && validation.episodes > 0 && epochs > 0, "empty experiment");
        size_t n = train.y.size();
        require(n >= batch && train.x.size() == n * d && validation.x.size() == validation.y.size() * d,
                "invalid experiences");
        m.prior = train.prior / train.episodes;
        vector<double> a(d), b(d);
        for (size_t i = 0; i < n; ++i)
            for (int k = 0; k < d; ++k) {
                double v = train.x[i * d + k];
                a[k] += v;
                b[k] += v * v;
            }
        for (int k = 0; k < d; ++k) {
            double mean = a[k] / n, sd = std::sqrt(std::max(0., b[k] / n - mean * mean));
            m.center[k] = mean;
            m.scale[k] = sd > 1.e-5 ? float(1. / sd) : 0;
        }
        train.normalize(m);
        validation.normalize(m);
        std::mt19937 rng(seed);
        std::normal_distribution<float> normal;
        for (auto &v : m.features.w)
            v = normal(rng) * float(.45 / std::sqrt(mode == Evidence::Feedback ? 4 : d));
        for (auto &v : m.head.w)
            v = normal(rng) * .01f;
        vector<size_t> order(n);
        std::iota(order.begin(), order.end(), 0);
        vector<float> x(batch * d), z(batch * h), y(batch);
        Adam W(d * h), bias(h), U(h), offset(1);
        double minLoss = 1.e30;
        log << "epoch,validationMse,estimatedGain,secondFraction\n";
        for (int epoch = 1; epoch <= epochs; epoch++) {
            std::shuffle(order.begin(), order.end(), rng);
            for (size_t begin = 0; begin + batch <= n; begin += batch) {
                for (int i = 0; i < batch; i++)
                    std::copy_n(train.x.data() + d * order[begin + i], d, x.data() + i * d);
                m.features.run(x.data(), z.data(), batch, true);
                m.head.run(z.data(), y.data(), batch);
                for (int i = 0; i < batch; ++i) {
                    float error = (y[i] - train.y[order[begin + i]]) / batch;
                    offset.grad[0] += error;
                    for (int j = 0; j < h; ++j) {
                        auto &f = z[i * h + j];
                        U.grad[j] += error * f;
                        f = error * m.head.w[j] * (1 - f * f);
                        bias.grad[j] += f;
                    }
                }
                cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, h, d, batch, 1, z.data(), h, x.data(), d,
                            0, W.grad.data(), d);
                const float lr = .0008f / (1.f + .1f * (epoch - 1));
                W.update(m.features.w, lr, .04f);
                bias.update(m.features.b, lr, 0);
                U.update(m.head.w, lr, .04f);
                offset.update(m.head.b, lr, 0);
            }
            auto test = evaluate(m, validation);
            log << epoch << ',' << test.loss << ',' << test.gain << ',' << test.fraction << '\n';
            if (test.loss < minLoss) {
                minLoss = test.loss;
                best = m;
            }
        }
        require(minLoss < 1.e20, "invalid validation loss");
        return best;
    }
};
} // namespace sb
