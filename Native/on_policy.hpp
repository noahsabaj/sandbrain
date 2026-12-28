#pragma once
#include "optimizer.hpp"
#include <random>
namespace sb {
// Estimate a paired change in terminal points for two complete actions.
// offset is a frozen forecast in points. The shared residual learns only
// differences. No action-specific slot, actor ID or tactic is required.
template <int Width, int Hidden, int A> struct OnPolicy {
    static_assert(Width > 0 && Hidden > 0 && A > 0);
    using Context = array<float, Width>;
    using Action = array<float, A>;
    struct Option {
        Context x{};
        Action control{};
        float offset = 0;
        bool operator==(const Option &) const = default;
    };
    static constexpr int output = Width * Hidden, count = output + Hidden;
    vector<float> weights = vector<float>(count);
    void init(unsigned seed) {
        weights.assign(count, 0.f);
        std::mt19937 rng(seed);
        std::normal_distribution<float> r;
        for (int i = 0; i < output; i++)
            weights[i] = r(rng) / std::sqrt(float(Width));
    }
    using Layer = array<float, Hidden>;
    float score(const Option &o, Layer *layer = nullptr) const {
        require(weights.size() == count && o.offset >= 0 && o.offset <= 1, "invalid paired scorer");
        for (float a : o.control)
            if (!std::isfinite(a))
                throw std::invalid_argument("bad candidate action");
        float v = o.offset;
        for (int j = 0; j < Hidden; j++) {
            float t = 0;
            for (int k = 0; k < Width; k++)
                t += o.x[k] * weights[j * Width + k];
            if (!std::isfinite(t))
                throw std::invalid_argument("nonfinite hidden input");
            float h = std::tanh(t);
            if (layer)
                (*layer)[j] = h;
            v += weights[output + j] * h;
        }
        if (!std::isfinite(v))
            throw std::invalid_argument("invalid action estimate");
        return v;
    }
    int best(span<const Option> options) const {
        require(!options.empty(), "no actions");
        int i = 0;
        float high = score(options[0]);
        for (int j = 1; j < int(options.size()); j++) {
            float s = score(options[j]);
            if (s > high) {
                high = s;
                i = j;
            }
        }
        return i;
    }
    struct Pair {
        Option current, other;
        float gap = 0;
        // Positive targets favor the counterfactual. Payoffs share the
        // viewpoint of the deciding player irrespective of seat or arm order.
        static float target(span<const array<float, 2>> returns, int played) {
            require(!returns.empty() && (played == 0 || played == 1), "bad paired returns");
            double sum = 0;
            for (const auto &r : returns) {
                require(r[0] >= 0 && r[0] <= 1 && r[1] >= 0 && r[1] <= 1, "invalid points");
                sum += r[1 - played] - r[played];
            }
            return float(sum / returns.size());
        }
    };
    float gradient(const Pair &e, span<float> dest, float scale = 1) const {
        require(e.gap >= -1 && e.gap <= 1 && e.current.control != e.other.control && dest.size() == count &&
                    dest.data() != weights.data() && scale > 0 && std::isfinite(scale),
                "bad action comparison");
        Layer a, b;
        float diff = score(e.other, &b) - score(e.current, &a), res = diff - e.gap;
        const float loss = .5f * res * res * scale;
        require(std::isfinite(loss), "nonfinite comparison loss");
        for (int j = 0; j < Hidden; j++) {
            float d = res * scale;
            dest[output + j] += d * (b[j] - a[j]);
            float u = d * weights[output + j];
            for (int k = 0; k < Width; k++)
                dest[j * Width + k] +=
                    u * ((1 - b[j] * b[j]) * e.other.x[k] - (1 - a[j] * a[j]) * e.current.x[k]);
        }
        for (float g : dest)
            if (!std::isfinite(g))
                throw std::invalid_argument("nonfinite paired gradient");
        return loss;
    }
    // A batch is stamped with the complete behavior identity supplied by
    // the application. Updating twice from a stale policy requires an
    // explicit replay call. The fresh path checks the deployed actions.
    struct Batch {
        const string source;
        const string environment;

      private:
        vector<Pair> recorded;

      public:
        span<const Pair> samples() const { return recorded; }
        Batch(const OnPolicy &actor, std::string_view env) : source(actor.identity(env)), environment(env) {}
        void append(const OnPolicy &actor, span<const Option> options, int played, int alternative,
                    float gap) {
            require(actor.identity(environment) == source && played >= 0 && alternative >= 0 &&
                        played < int(options.size()) && alternative < int(options.size()) &&
                        actor.best(options) == played &&
                        options[played].control != options[alternative].control && gap >= -1 && gap <= 1,
                    "wrong behavior action");
            recorded.push_back({options[played], options[alternative], gap});
        }
    };
    string identity(std::string_view environment) const {
        require(weights.size() == count && !environment.empty(), "missing policy identity");
        for (float w : weights)
            if (!std::isfinite(w))
                throw std::invalid_argument("nonfinite behavior weights");
        string data(environment);
        data.append((const char *)weights.data(), weights.size() * sizeof(float));
        return hash(data);
    }
    struct Schedule {
        int passes = 2, batch = 48;
        float rate = .002f, decay = .03f;
        unsigned seed = 0;
    };
    double update(const Batch &data, std::string_view environment, const Schedule &opt) {
        require(identity(environment) == data.source, "on-policy batch was collected by another checkpoint");
        return replay(data, opt);
    }
    // Backtrack a proposed parameter step against the complete sets of
    // available actions. This constrains change on these inputs only.
    float limitChange(const OnPolicy &before, span<const span<const Option>> slates, float fraction) {
        require(!slates.empty() && fraction >= 0 && fraction <= 1, "invalid action change budget");
        vector<int> picked;
        for (auto items : slates)
            picked.push_back(before.best(items));
        const size_t limit = size_t(double(fraction) * slates.size());
        auto candidate = *this;
        require(candidate.weights.size() == count, "invalid candidate");
        float step = 1;
        for (int trial = 0; trial < 26; ++trial, step *= .5f) {
            if (trial)
                for (int i = 0; i < count; ++i)
                    candidate.weights[i] = std::lerp(before.weights[i], weights[i], step);
            size_t changes = 0;
            for (size_t i = 0; i < slates.size(); ++i) {
                auto items = slates[i];
                changes += items[picked[i]].control != items[candidate.best(items)].control;
                if (changes > limit)
                    break;
            }
            if (changes <= limit) {
                weights.swap(candidate.weights);
                return step;
            }
        }
        weights = before.weights;
        return 0;
    }
    double replay(const Batch &data, const Schedule &opt) {
        auto rows = data.samples();
        require(!rows.empty() && opt.passes > 0 && opt.batch > 0 && std::isfinite(opt.rate) && opt.rate > 0 &&
                    std::isfinite(opt.decay) && opt.decay >= 0 && (opt.rate * opt.decay) < 1.f,
                "bad training schedule");
        Adam adam(count);
        vector<int> ids(rows.size());
        auto candidate = *this;
        std::iota(ids.begin(), ids.end(), 0);
        std::mt19937 rng(opt.seed);
        double loss = 0;
        for (int p = 0; p < opt.passes; p++) {
            std::shuffle(ids.begin(), ids.end(), rng);
            for (size_t i = 0; i < ids.size(); i += opt.batch) {
                size_t n = std::min<size_t>(opt.batch, ids.size() - i);
                for (size_t j = i; j < i + n; j++)
                    loss += candidate.gradient(rows[ids[j]], adam.grad, 1.f / n) * n;
                adam.update(candidate.weights, opt.rate, opt.decay);
            }
        }
        for (float v : candidate.weights)
            if (!std::isfinite(v))
                throw std::invalid_argument("invalid trained policy");
        weights.swap(candidate.weights);
        return loss / (ids.size() * opt.passes);
    }
};
} // namespace sb
