#include "policy_blend.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;

// Negative log probability of a sampled categorical action, weighted by advantage.
// The reference constructs the blended logits independently in double precision.
double sampledLoss(span<const float> anchor, span<const float> proposal, double logit, int selected,
                   double advantage) {
    double g = 1. / (1. + std::exp(-logit));
    auto score = [&](size_t i) { return anchor[i] + g * (double(proposal[i]) - anchor[i]); };
    double sum = 0;
    for (size_t i = 0; i < proposal.size(); ++i)
        sum += std::exp(score(i) - score(selected));
    return advantage * std::log(sum);
}

void groups() {
    constexpr int stride = 19;
    constexpr array<int, 4> widths{3, 1, 5, 7};
    using Batch = array<float, stride * 2>;
    Batch anchor{}, proposal{}, blended{}, gradient{};
    std::mt19937 rng(6291);
    std::uniform_real_distribution<float> draw(-3, 3);
    for (auto *v : {&anchor, &proposal})
        for (float &f : *v)
            f = draw(rng);
    auto before = anchor;
    blended.fill(17);
    gradient.fill(23);
    for (int row = 0; row < 2; ++row) {
        int from = row * stride + 1;
        for (int w : widths) {
            auto a = span(anchor).subspan(from, w), p = span(proposal).subspan(from, w);
            auto z = span(blended).subspan(from, w), dp = span(gradient).subspan(from, w);
            float logit = draw(rng);
            float g = PolicyBlend::forward(a, p, logit, z);
            double exact = 1. / (1. + std::exp(-double(logit)));
            closeEnough(g, exact, "wrong gate");
            for (int i = 0; i < w; ++i)
                closeEnough(z[i], (1. - exact) * a[i] + exact * p[i], "incorrect blended score");
            int pick = int(rng() % w);
            double advantage = row ? -.73 : 1.5;
            vector<float> upstream(w);
            double sum = 0;
            float best = *std::max_element(z.begin(), z.end());
            for (float v : z)
                sum += std::exp(double(v) - best);
            for (int i = 0; i < w; ++i)
                upstream[i] = float(advantage * (std::exp(double(z[i]) - best) / sum - (i == pick)));
            float dg = PolicyBlend::backward(a, p, g, upstream, dp);
            const double eps = 1.e-4;
            auto loss = [&](double t) { return sampledLoss(a, p, t, pick, advantage); };
            closeEnough(dg, (loss(logit + eps) - loss(logit - eps)) / (2 * eps), "gate derivative");
            for (int i = 0; i < w; ++i) {
                closeEnough(dp[i], g * upstream[i], "proposal derivative");
                float x = p[i], hi = float(x + eps), lo = float(x - eps);
                p[i] = hi;
                double plus = loss(logit);
                p[i] = lo;
                double minus = loss(logit);
                p[i] = x;
                closeEnough(dp[i], (plus - minus) / (hi - lo), "numerical proposal derivative");
            }
            from += w;
        }
        for (int j : {0, 17, 18}) {
            int idx = row * stride + j;
            require(blended[idx] == 17 && gradient[idx] == 23, "wrote outside a categorical group");
        }
    }
    require(anchor == before, "anchor changed");
}

void extremes() {
    constexpr float limit = std::numeric_limits<float>::max();
    array<float, 2> a{-limit, limit}, p{limit, -limit}, out{}, delta{1, 0};
    float g = PolicyBlend::forward(a, p, 0, out);
    require(g == .5f && out == array{0.f, 0.f}, "extreme midpoint");
    float d = PolicyBlend::backward(a, p, g, delta, out);
    require(d == limit / 2 && out == array{.5f, 0.f}, "extreme difference overflow");
    for (float t : {-limit, limit}) {
        g = PolicyBlend::forward(a, p, t, out);
        require(out == (t < 0 ? a : p), "saturation changed endpoints");
        require(PolicyBlend::backward(a, p, g, delta, out) == 0, "saturation gradient");
    }
    p = {1, -2};
    g = PolicyBlend::forward(p, p, -1, out);
    require(PolicyBlend::backward(p, p, g, delta, out) == 0, "spurious gate signal");
    a = {3, 2};
    auto copy = p;
    g = PolicyBlend::forward(a, p, 0, p);
    require(p == array{2.f, 0.f}, "in-place logits");
    closeEnough(PolicyBlend::backward(a, copy, g, delta, delta), -.5, "in-place gate derivative");
    require(delta == array{.5f, 0.f}, "in-place upstream gradient");
}

void guards() {
    using V = array<float, 2>;
    V a{3, 1}, p{1, -1}, u{-1, 1}, out{91, 87};
    auto previous = out;
    auto forward = [&](float t) { PolicyBlend::forward(a, p, t, out); };
    auto backward = [&](float g) { PolicyBlend::backward(a, p, g, u, out); };
    for (float bad : {NAN, INFINITY, -INFINITY}) {
        rejects([&] { forward(bad); }, "invalid gate logit");
        for (float *x : {&a[1], &p[1], &u[1]}) {
            float saved = *x;
            *x = bad;
            if (x != &u[1])
                rejects([&] { forward(0); }, "nonfinite policy");
            rejects([&] { backward(.5f); }, "nonfinite loss argument");
            *x = saved;
        }
    }
    for (float gate : {-.01f, 1.01f, NAN, INFINITY})
        rejects([&] { backward(gate); }, "invalid probability");
    rejects([&] { PolicyBlend::forward({}, {}, 0, {}); }, "empty group");
    rejects([&] { PolicyBlend::forward(a, span(p).first(1), 0, out); }, "mismatched scores");
    rejects([&] { PolicyBlend::backward(a, p, .2f, {}, out); }, "missing upstream");
    array<float, 3> shifted{};
    rejects([&] { PolicyBlend::forward(span(shifted).first(2), p, 0, span(shifted).last(2)); },
            "shifted overlap");
    p[1] = u[1] = std::numeric_limits<float>::max();
    rejects([&] { backward(.5f); }, "overflowed gate derivative");
    require(previous == out, "failed validation wrote output");
}

void penaltyGradient() {
    using V = array<float, 3>;
    V reference{.5f, -1.f, 2.f}, actor{-2.f, 1.f, 0.f}, delta{-.2f, -.3f, .5f};
    auto before = delta;
    auto divergence = [&](V logits) {
        V d{};
        return PolicyBlend::regularize(reference, logits, 0, d);
    };
    double kl = PolicyBlend::regularize(reference, actor, .37f, delta);
    require(kl > 0 && kl == divergence(actor) && divergence(reference) == 0, "KL identity");
    for (int i = 0; i < 3; ++i) {
        V plus = actor, minus = actor;
        plus[i] += .001f;
        minus[i] -= .001f;
        double numerical = (divergence(plus) - divergence(minus)) / (plus[i] - minus[i]);
        closeEnough(delta[i], before[i] + .37 * numerical, "KL gradient");
    }
    constexpr float high = std::numeric_limits<float>::max();
    V a{high, high, high}, b{-high, -high, -high}, d{};
    require(PolicyBlend::regularize(a, b, 1, d) == 0 && d == V{}, "constant shift changed KL");
    a[2] = -high;
    b[2] = high;
    require(std::isfinite(PolicyBlend::regularize(a, b, 1, d)) && d[2] == 1, "underflowed softmax");
    rejects([&] { PolicyBlend::regularize(a, b, -.1f, d); }, "negative penalty");
    rejects([&] { PolicyBlend::regularize(a, b, 1, b); }, "aliased gradient");
    d[2] = high;
    auto saved = d;
    rejects([&] { PolicyBlend::regularize(a, b, high, d); }, "gradient overflow");
    require(saved == d, "partial gradient on overflow");
}

void divergence() {
    constexpr float target = .003f;
    DivergencePenalty first(target, .2f), second(target, .2f);
    first.observe(target);
    require(first.weight() == .2f, "drift at target");
    first.observe(target * 1.5f);
    closeEnough(first.weight(), .2 * std::sqrt(1.5), "intermediate KL correction");
    first.observe(target * .5f);
    closeEnough(first.weight(), .2, "asymmetric drift");
    first.observe(4 * target);
    closeEnough(first.weight(), .3, "upward step bound");
    first.observe(target);
    closeEnough(first.weight(), .3, "extra momentum");
    first.observe(0);
    closeEnough(first.weight(), .2, "downward step bound");
    require(second.weight() == .2f, "shared coefficient across groups");

    for (int i = 0; i < 32; ++i) {
        first.observe(std::numeric_limits<float>::max());
        second.observe(0);
    }
    require(first.weight() == 8.f && second.weight() == .001f, "saturation bounds");
    first.observe(0);
    second.observe(2 * target);
    closeEnough(first.weight(), 8. / 1.5, "stuck at ceiling");
    closeEnough(second.weight(), .0015, "stuck at floor");
    require(DivergencePenalty(target, .0001f).weight() == .001f &&
                DivergencePenalty(target, 9.f).weight() == 8.f,
            "initial penalty beyond bounds");

    float prior = second.weight();
    for (float bad : {-1.f, NAN, INFINITY, -INFINITY}) {
        rejects([&] { second.observe(bad); }, "invalid observed KL");
        rejects([&] { DivergencePenalty(bad, .2f); }, "invalid KL target");
        rejects([&] { DivergencePenalty(target, bad); }, "invalid initial penalty");
    }
    rejects([&] { DivergencePenalty(0, .2f); }, "zero KL target");
    rejects([&] { DivergencePenalty(target, 0); }, "zero initial penalty");
    require(second.weight() == prior, "invalid observation mutated controller");
}
} // namespace

int main() try {
    groups();
    extremes();
    guards();
    penaltyGradient();
    divergence();
    std::cout << "Policy blend, grouped gradients, numeric checks and KL feedback passed.\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
