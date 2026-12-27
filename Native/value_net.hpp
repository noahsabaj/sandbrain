#pragma once
#include "trajectory.hpp"
namespace sb {
constexpr int units = 64;
struct Adam {
    vector<float> m, v, grad;
    int step = 0;
    explicit Adam(size_t n) : m(n), v(n), grad(n) {}
    void update(vector<float> &w, float lr, float regularize) {
        ++step;
        float rate = lr / (1 - std::pow(.9f, step)), scale = 1.f / (1 - std::pow(.999f, step));
        for (size_t j = 0; j < w.size(); j++) {
            float g = grad[j];
            m[j] = .9f * m[j] + .1f * g;
            v[j] = .999f * v[j] + .001f * g * g;
            w[j] = (1.f - lr * regularize) * w[j] - rate * m[j] / (std::sqrt(v[j] * scale) + 1e-6f);
            grad[j] = 0;
        }
    }
};
// Separable towers. Run the context tower once per position, never once
// per action. All branch-specific inputs come from the learned simulator.
struct Scoring {
    Network net;
    int capacity, width;
    Matrix context, change, left, right, scores;
    Scoring(const Network &n, int count, int paths)
        : net(n), capacity(count), width(paths), context(count * common), change(count * paths * effect),
          left(count * units), right(count * paths * units), scores(count * paths) {
        net.shape({{common, units}, {effect, units}, {2 * units, 1}});
    }
    void forward(int count) {
        if (count > capacity)
            throw std::runtime_error("batch too large");
        net.layers[0].run(context.data(), left.data(), count, true);
        net.layers[1].run(change.data(), right.data(), count * width, true);
        auto &out = net.layers[2];
        for (int i = 0; i < count; i++) {
            alignas(64) float direction[units];
            for (int k = 0; k < units; k++)
                direction[k] = out.w[k] + left[i * units + k] * out.w[k + units];
            for (int b = i * width; b < (i + 1) * width; b++)
                scores[b] = out.b[0] + cblas_sdot(units, right.data() + b * units, 1, direction, 1);
        }
    }
};
struct Archive {
    CacheInfo info{};
    vector<Encoded> data;
    Archive(const fs::path &p) {
        std::ifstream stream(p, std::ios::binary);
        stream.read(reinterpret_cast<char *>(&info), sizeof(info));
        require(stream.good() && info.format == 0x56414c31 && info.rows > 0 &&
                    fs::file_size(p) == sizeof(info) + sizeof(Encoded) * info.rows,
                "invalid cache " + p.string());
        data.resize(info.rows);
        stream.read(reinterpret_cast<char *>(data.data()), sizeof(Encoded) * data.size());
        require(stream.good(), "truncated cache");
    }
};
struct DecisionFit : Scoring {
    static constexpr int batch = 128;
    Adam a{common * units}, ab{units}, b{effect * units}, bb{units}, out{2 * units};
    float scale = 1;
    std::mt19937 rng;
    DecisionFit(const Network &n, unsigned seed) : Scoring(n, batch, siblings), rng(seed) {
        for (auto &l : net.layers) {
            std::normal_distribution<float> sample(0, l.out == 1 ? .009f : std::sqrt(1.f / l.in));
            for (auto &x : l.w)
                x = sample(rng);
            std::fill(l.b.begin(), l.b.end(), 0);
        }
    }
    void load(const Encoded &row, int j) {
        std::copy_n(row.context.data(), common, context.data() + common * j);
        for (int i = 0; i < siblings; i++)
            std::copy_n(row.forecast[i], effect, change.data() + (j * siblings + i) * effect);
    }
    // Huber loss on the measured return differences, centered per position.
    // Outlier branches cannot create unbounded policy updates.
    void update(const Archive &data, const array<float, 5> &wt, float lr) {
        array<const Encoded *, batch> use;
        for (int i = 0; i < batch; i++) {
            auto &r = data.data[rng() % data.data.size()];
            use[i] = &r;
            load(r, i);
        }
        forward(batch);
        auto &output = net.layers[2].w;
        for (int i = 0; i < batch; i++) {
            float g[siblings], avg = 0, adjustment = 0;
            for (int s = 0; s < siblings; s++) {
                float observed = 0;
                for (int k = 0; k < 5; k++)
                    observed += wt[k] * use[i]->label[s][k];
                g[s] = scores[i * siblings + s] - observed / scale;
                avg += g[s] / siblings;
            }
            for (float &v : g) {
                v = std::clamp(v - avg, -1.f, 1.f);
                adjustment += v / siblings;
            }
            auto *x = left.data() + i * units;
            alignas(64) float dc[units] = {};
            for (int s = 0; s < siblings; s++) {
                float diff = (g[s] - adjustment) / (batch * siblings);
                auto *y = right.data() + (i * siblings + s) * units;
                for (int k = 0; k < units; k++) {
                    float value = y[k], mix = output[units + k];
                    dc[k] += diff * value * mix;
                    out.grad[k] += diff * value;
                    out.grad[units + k] += diff * value * x[k];
                    bb.grad[k] += (y[k] = diff * (output[k] + x[k] * mix) * (1 - value * value));
                }
            }
            for (int k = 0; k < units; k++)
                ab.grad[k] += (x[k] = dc[k] * (1 - x[k] * x[k]));
        }
        auto project = [](const Matrix &delta, const Matrix &input, Adam &weights, int rows, int dim) {
            cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, units, dim, rows, 1, delta.data(), units,
                        input.data(), dim, 0, weights.grad.data(), dim);
        };
        project(left, context, a, batch, common);
        project(right, change, b, batch * siblings, effect);
        a.update(net.layers[0].w, lr, .04f);
        ab.update(net.layers[0].b, lr, 0);
        b.update(net.layers[1].w, lr, .04f);
        bb.update(net.layers[1].b, lr, 0);
        out.update(output, lr, .04f);
    }
    struct Evaluation {
        double mse, blank, gain, last;
        float cutoff;
        int overrides;
    };
    Evaluation evaluate(const Archive &d, const array<float, 5> &wt, float cutoff, size_t start, size_t end) {
        double se = 0, blank = 0, gain = 0, late = 0;
        vector<float> margins;
        int decisions = 0;
        size_t count = end - start;
        for (size_t i = start; i < end; i += batch) {
            int n = std::min<size_t>(batch, end - i);
            for (int j = 0; j < n; j++)
                load(d.data[i + j], j);
            forward(n);
            for (int j = 0; j < n; j++) {
                const auto &r = d.data[i + j];
                auto *q = scores.data() + j * siblings;
                float mean = 0, target[siblings] = {}, ym = 0;
                for (int s = 0; s < siblings; s++) {
                    mean += q[s] / siblings;
                    for (int k = 0; k < 5; k++)
                        target[s] += wt[k] * r.label[s][k];
                    ym += target[s] / siblings;
                }
                for (int s = 0; s < siblings; s++) {
                    double observed = (target[s] - ym) / scale;
                    se += std::pow(q[s] - mean - observed, 2);
                    blank += observed * observed;
                }
                int pick = std::max_element(q, q + siblings) - q;
                margins.push_back(q[pick] - q[0]);
                if (q[pick] - q[0] > cutoff) {
                    gain += target[pick] - target[0];
                    late += r.label[pick][4] - r.label[0][4];
                    decisions++;
                }
            }
        }
        auto threshold = margins.begin() + 9 * margins.size() / 10;
        std::nth_element(margins.begin(), threshold, margins.end());
        return {se / count / siblings,
                blank / count / siblings,
                gain / count,
                late / count,
                *threshold,
                decisions};
    }
};
} // namespace sb
