// The reference and synthetic environment are independent of Duel's score
// rules, the search implementation and all learned checkpoints.
#include "horizon.hpp"
#include "test_helpers.hpp"
namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;

// This scalar expansion fixes an asymmetric 3-input, 4-hidden, 5-budget
// instance. It deliberately does not use the selector's feature packing.
using Check = Horizon<3, 4, 5>;
static_assert(Check::count == 49);
double reference(const array<double, 49> &p, const Check::Trial &t) {
    double score = p[48];
    for (int unit = 0; unit < 4; unit++) {
        const double *row = p.data() + 11 * unit;
        double x = row[0] * t.x[0] + row[1] * t.x[1] + row[2] * t.x[2] + row[3];
        x += row[4] * t.remaining / 5. + row[5] * t.depth / t.remaining + row[6] * t.depth / 5.;
        score += p[44 + unit] * std::tanh(x + row[7 + t.depth - 2]);
    }
    double residual = std::tanh(score) - t.target;
    return residual * residual / 2;
}

void derivatives() {
    Check policy;
    array<double, 49> p{}, peak{};
    for (size_t j = 0; j < p.size(); j++) {
        policy.weights[j] = float(.34 * std::sin(1.37 * j + .25));
        p[j] = policy.weights[j];
    }
    double maxError = 0;
    array<float, Check::count> total{}, sum{};
    int comparisons = 0;
    for (int d = 2; d <= 5; d++)
        for (int n = d; n <= 5; n++) {
            Check::Trial t{{.69f, -.13f * n, .11f * d}, n, d, (n + d) % 2 ? .27f : -.53f};
            array<float, Check::count> g{};
            auto objective = policy.backward(t, g);
            closeEnough(objective, reference(p, t), "loss");
            policy.backward(t, total);
            const double step = 1e-5;
            for (int j = 0; j < Check::count; j++) {
                double saved = p[j];
                p[j] = saved + step;
                double right = reference(p, t);
                p[j] = saved - step;
                double left = reference(p, t);
                p[j] = saved;
                double expected = (right - left) / (2 * step);
                maxError = std::max(maxError, std::abs(expected - g[j]));
                peak[j] = std::max(peak[j], std::abs(expected));
                closeEnough(g[j], expected, "finite difference at weight " + std::to_string(j), 5.e-7);
                sum[j] += g[j];
                ++comparisons;
            }
        }
    require(*std::min_element(peak.begin(), peak.end()) > 1.e-5, "unexercised horizon parameter");
    for (int i = 0; i < Check::count; ++i)
        closeEnough(total[i], sum[i], "gradient did not accumulate");
    std::cout << comparisons << " scalar derivative checks covering " << Check::count
              << " parameters, maximum error " << maxError << '\n';
}

void boundaries() {
    Check policy;
    const Check::Context x{1, -.5f, .3f};
    require(policy.select(x, 5) == 1, "zero benefits must retain the immediate policy");
    policy.weights.back() = .25f;
    require(policy.select(x, 5) == 2 && policy.select(x, 1) == 1, "positive tie or forced single step");
    require(policy.predict(x, 5, 1) == 0, "baseline should have zero incremental payoff");
    policy.weights.back() = -.25f;
    require(policy.select(x, 5) == 1, "negative predicted gains");
    // The only positive candidate is outside the budget of a shorter search.
    policy.weights[10] = 1;
    policy.weights[44] = 1;
    require(policy.select(x, 5) == 5 && policy.select(x, 4) == 1, "illegal candidate won a clipped search");

    policy.init(42);
    auto before = policy.weights;
    Check::Trial t{x, 4, 2, .4f};
    array<float, Check::count> g{};
    for (int n : {-1, 0, 6})
        rejects([&] { policy.select(x, n); }, "invalid remaining budget");
    for (int d : {0, 4})
        rejects([&] { policy.predict(x, 3, d); }, "invalid candidate");
    for (float bad : {NAN, INFINITY})
        rejects([&] { policy.select({bad, 0, 0}, 1); }, "invalid input on final step");
    rejects([&] { policy.backward(t, policy.weights); }, "model aliases gradient");
    rejects([&] { policy.backward(t, span(g).subspan(1)); }, "short gradient");
    for (int d : {0, 1, 5})
        rejects([&] { policy.backward({x, 4, d, .5f}, g); }, "invalid training depth");
    for (float y : {1.01f, -1.1f, NAN, INFINITY})
        rejects([&] { policy.backward({x, 4, 2, y}, g); }, "invalid target");
    require(g == decltype(g){} && policy.weights == before, "invalid gradient call made changes");

    Adam opt(Check::count);
    const array batch{t, Check::Trial{x, 2, 3, .1f}};
    auto first = span(batch).first(1);
    rejects([&] { policy.learn({}, opt, .01f, 0); }, "empty batch");
    rejects([&] { policy.learn(batch, opt, .01f, 0); }, "invalid second sample");
    for (float rate : {0.f, -.1f, NAN, INFINITY})
        rejects([&] { policy.learn(first, opt, rate, 0); }, "invalid rate");
    for (float decay : {-.1f, NAN, INFINITY})
        rejects([&] { policy.learn(first, opt, .01f, decay); }, "invalid decay");
    for (auto buffer : {&opt.m, &opt.v, &opt.grad}) {
        buffer->pop_back();
        rejects([&] { policy.learn(first, opt, .01f, 0); }, "invalid optimizer width");
        buffer->push_back(0);
    }
    require(opt.step == 0 && policy.weights == before, "batch rejection was not atomic");
    policy.weights.resize(1);
    rejects([&] { policy.select(x, 1); }, "short model for depth one");
    rejects([&] { policy.predict(x, 2, 2); }, "short model for depth two");
    policy.init(42);
    require(policy.weights == before, "initialization failed to rebuild the original shape");
}

void cause() {
    Check policy;
    policy.init(31);
    Check::Context cue{.94f, .2f, -.5f};
    auto frozen = policy.weights;
    int chosen = policy.select(cue, 5);
    Continuations<1, 4>::Outcomes y;
    y.scores = {{{0, 1}, {0, 1}, {1, 1}, {0, 0}}};
    auto a = Check::Trial::paired<1, 4>(cue, 5, 3, y);
    for (auto &result : y.scores)
        std::swap(result[0], result[1]);
    auto b = Check::Trial::paired<1, 4>(cue, 5, 3, y);
    require(a.x == cue && a.x == b.x && a.remaining == b.remaining && a.depth == b.depth && a.target == .5f &&
                b.target == -.5f,
            "swapping future returns affected more than the training signal");
    array<float, Check::count> ga{}, gb{};
    policy.backward(a, ga);
    policy.backward(b, gb);
    require(ga != gb && policy.weights == frozen && policy.select(a.x, a.remaining) == chosen &&
                policy.select(b.x, b.remaining) == chosen,
            "payoff leaked into pre-update selection");
    y.scores[0][1] = NAN;
    rejects([&] { Check::Trial::paired<1, 4>(cue, 5, 3, y); }, "broken sibling score");
}

// Tiny terminal control problem. The simulator forecasts a sequence of
// displacements. A controller offsets their running sum at whichever depth
// is requested. The actual terrain produces one hidden displacement. Its
// signed cue is visible before choosing a plan. Neither the training payoff
// nor its estimator receives the best depth as a label.
double landing(double wind, int depth) {
    const array<double, 3> forecast{-.8, .8, .8};
    double correction = 0;
    for (int t = 0; t < depth; t++)
        correction -= forecast[t];
    double miss = wind + correction;
    return std::max(0., .95 - .65 * miss * miss);
}
void learnFromLandings() {
    using Policy = Horizon<2, 10, 3>;
    constexpr int repeats = 64;
    Policy model;
    model.init(71);
    Adam opt(Policy::count);
    std::mt19937 draws(25427);
    vector<Policy::Trial> batch;
    for (int s = -20; s <= 20; s++)
        for (int d = 2; d <= 3; d++) {
            float wind = s / 20.f;
            Continuations<1, repeats>::Outcomes returns;
            for (auto &both : returns.scores) {
                double coin = std::ldexp(double(draws()), -32);
                both = {float(coin < landing(wind, 1)), float(coin < landing(wind, d))};
            }
            // The second sensor is an irrelevant signed measurement.
            for (float other : {-1.f, 1.f})
                batch.push_back(Policy::Trial::paired<1, repeats>({wind, other}, 3, d, returns));
        }
    float initial = model.learn(batch, opt, .025f, .002f), final = initial;
    for (int i = 1; i < 360; i++)
        final = model.learn(batch, opt, .025f, .002f);
    require(final < initial * .1f, "paired training failed to reduce loss");
    // Midpoints and nuisance values never used in the training set.
    array<int, 3> used{};
    array<double, 3> fixed{};
    double earned = 0;
    int n = 0;
    for (int i = -20; i < 20; i++)
        for (float other : {-.6f, .45f}) {
            float wind = (i + .5f) / 20;
            int d = model.select({wind, other}, 3);
            ++used.at(d - 1);
            ++n;
            earned += landing(wind, d);
            for (int k = 1; k <= 3; k++)
                fixed[k - 1] += landing(wind, k);
        }
    double bestFixed = *std::max_element(fixed.begin(), fixed.end());
    require(*std::min_element(used.begin(), used.end()) > 5 && earned > bestFixed + .10 * n,
            "learned selector failed to beat a constant horizon");
    std::cout << "Synthetic held-out expected payoff " << earned / n << ", best constant " << bestFixed / n
              << ", depth counts " << used[0] << '/' << used[1] << '/' << used[2] << '\n';
}
} // namespace
int main() try {
    derivatives();
    boundaries();
    cause();
    learnFromLandings();
} catch (const std::exception &e) {
    std::cerr << "Horizon test failed: " << e.what() << '\n';
    return 1;
}
