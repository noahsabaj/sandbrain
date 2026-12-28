// Scalar risk, simulated returns and the proposal parity check use no game assets.
#include "on_policy.hpp"
#include "stopping.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using Head = OnPolicy<3, 2, 2>;
using Option = Head::Option;
using Pair = Head::Pair;
using Points = array<float, 2>;
constexpr Option incumbent{{-.7f, .1f, .35f}, {.45f, .6f}, .55f};
constexpr Option challenger{{.3f, -.9f, .21f}, {-.6f, .73f}, .45f};

void viewpoint() {
    array<Points, 5> points{{{0, 1}, {.25f, .75f}, {.5f, .5f}, {1, 0}, {0, 1}}};
    closeEnough(Pair::target(points, 0), .3, "expected advantage for the unplayed plan");
    closeEnough(Pair::target(points, 1), -.3, "incorrect payoff viewpoint on second arm");
    for (auto &row : points)
        std::swap(row[0], row[1]);
    closeEnough(Pair::target(points, 1), .3, "interchanging slots should leave the decision intact");
    auto before = points;
    for (auto &row : points)
        for (auto &y : row)
            y = 1.f - y;
    closeEnough(Pair::target(points, 1), -Pair::target(before, 1), "opposing reward orientation");
    rejects([&] { Pair::target({}, 0); }, "empty rollout bank");
    rejects([&] { Pair::target(points, 2); }, "unknown played arm");
    for (float bad : {-.1f, 1.001f, NAN, INFINITY}) {
        auto stale = points;
        stale[2][0] = bad;
        rejects([&] { Pair::target(stale, 1); }, "unplayed rollout outside point range");
        std::swap(stale[2][0], stale[2][1]);
        rejects([&] { Pair::target(stale, 1); }, "realized rollout outside point range");
    }
}

// An explicit asymmetric two-unit network. Use double arithmetic even at
// the hidden units, independently of the training path.
static_assert(Head::count == 8);
using Parameters = array<double, 8>;
double oracle(const Option &o, const Parameters &w) {
    const auto &u = o.x;
    double left = w[0] * u[0] + w[1] * u[1] + w[2] * u[2];
    double right = w[3] * u[0] + w[4] * u[1] + w[5] * u[2];
    return o.offset + std::tanh(left) * w[6] + std::tanh(right) * w[7];
}
void derivatives() {
    Head h;
    h.weights = {-.24f, .53f, .07f, .2f, -.1f, .85f, .42f, -.91f};
    auto snapshot = h.weights;
    Parameters weights;
    std::copy(snapshot.begin(), snapshot.end(), weights.begin());
    closeEnough(h.score(challenger), oracle(challenger, weights), "independent score");
    vector<float> buffer(8, -.037f);
    double worst = 0;
    int n = 0;
    for (float gap : {-.8f, 0.f, .65f}) {
        auto numeric = [&](const Parameters &w) {
            double difference = oracle(challenger, w) - oracle(incumbent, w) - gap;
            return .5 * difference * difference;
        };
        for (float scale : {.33f, 1.75f}) {
            auto prior = buffer;
            auto loss = h.gradient({incumbent, challenger, gap}, buffer, scale);
            closeEnough(loss, numeric(weights) * scale, "weighted pair loss");
            auto reversed = prior;
            closeEnough(h.gradient({challenger, incumbent, -gap}, reversed, scale), loss,
                        "asymmetric paired loss");
            for (int i = 0; i < 8; i++)
                closeEnough(buffer[i], reversed[i], "reversed gradient sign", 2.e-7);
            for (int k = 0; k < 8; k++) {
                auto shifted = weights;
                auto side = [&](double sign) {
                    shifted[k] = weights[k] + sign * 1.e-5;
                    return numeric(shifted);
                };
                double estimate = (side(1) - side(-1)) * scale / 2.e-5;
                double actual = double(buffer[k]) - prior[k];
                closeEnough(actual, estimate, "wrong residual derivative " + std::to_string(k), 5.e-7);
                worst = std::max(worst, std::abs(estimate - actual));
                ++n;
            }
        }
    }
    require(snapshot == h.weights, "scoring perturbed the behavior model");
    std::cout << n << " gradient terms, max error " << worst << '\n';
}

void behavior() {
    Head actor;
    actor.init(9112);
    const string environment = "toy-revision-4";
    auto options = array{challenger, incumbent, challenger};
    const auto signature = actor.identity(environment);
    require(actor.best(options) == 1 && actor.score(incumbent) == incumbent.offset,
            "initial offsets not preserved");
    std::swap(options[0], options[1]);
    options[2].offset = incumbent.offset;
    require(actor.best(options) == 0, "ties must retain the first proposal");
    rejects([&] { actor.best({}); }, "empty menu");
    Head::Batch set(actor, environment);
    require(set.source == signature, "wrong batch source");
    rejects([&] { set.append(actor, options, 2, 1, .1f); }, "wrong behavior on tied scores");
    rejects([&] { set.append(actor, options, 0, 3, 0); }, "counterfactual outside list");
    rejects([&] { set.append(actor, options, -1, 0, 0); }, "negative behavior index");
    auto alias = options;
    alias[1].control = alias[0].control;
    rejects([&] { set.append(actor, alias, 0, 1, .5f); }, "different features for identical controls");
    auto changed = actor;
    changed.weights[0] += .01f;
    require(changed.best(options) == 0 && changed.identity(environment) != signature,
            "weak stale-behavior fixture");
    rejects([&] { set.append(changed, options, 0, 1, .4f); }, "stale sampler with unchanged argmax");
    require(set.samples().empty(), "rejection enlarged batch");
    set.append(actor, options, 0, 1, .6f);
    options[1].x[0] = -1;
    require(set.samples().size() == 1 && set.samples()[0].current == incumbent &&
                set.samples()[0].other == challenger,
            "sample did not retain a snapshot");
    auto start = actor.weights;
    Head::Schedule s{1, 1, .01f, 0, 352};
    rejects([&] { actor.update(set, "different dynamics", s); }, "different frozen model");
    require(actor.weights == start, "failed source check changed actor");
    auto untouched = actor;
    double cost = actor.update(set, environment, s);
    closeEnough(cost, .245, "incorrect single-example mean");
    require(actor.identity(environment) != signature, "fresh step made no progress");
    auto after = actor.weights;
    rejects([&] { actor.update(set, environment, s); }, "same batch used twice through fresh path");
    require(after == actor.weights, "rejected stale batch performed an update");
    closeEnough(untouched.replay(set, s), cost, "replay mismatch from the same initialization");
    require(untouched.weights == after, "replay was nondeterministic");
    require(actor.replay(set, s) < cost && actor.weights != after,
            "explicit replay did not train on stale sample");
}

void trustRegion() {
    using Actor = OnPolicy<1, 1, 1>;
    Actor old;
    old.weights = {1, 0};
    Actor fit = old;
    fit.weights.back() = 1;
    // At full strength both switch. At half strength only the cheaper
    // challenge beats the incumbent. A lower budget admits neither.
    Actor::Option base{{0}, {0}, .6f};
    Actor::Option cheap{{1}, {1}, .4f}, hard{{1}, {1}, .1f};
    auto first = array{base, cheap}, second = array{base, hard};
    array<span<const Actor::Option>, 2> cases{first, second};
    auto step = fit;
    closeEnough(step.limitChange(old, cases, .5f), .5, "incorrect step limit");
    require(step.best(first) == 1 && step.best(second) == 0, "wrong accepted switches");
    step = fit;
    closeEnough(step.limitChange(old, cases, 0), .25, "zero changes permitted");
    require(step.best(first) == 0 && step.best(second) == 0, "zero cap ignored");
    step = fit;
    closeEnough(step.limitChange(old, cases, 1), 1, "rejected admissible update");
    require(step.weights == fit.weights, "full fit modified");
    rejects([&] { step.limitChange(old, {}, .5f); }, "empty action panel");
    for (float bad : {-.5f, 1.1f, NAN})
        rejects([&] { step.limitChange(old, cases, bad); }, "invalid change threshold");
    require(step.weights == fit.weights, "bad input changed candidate");
}

void invalidInput() {
    Head h;
    h.init(92);
    Head::Batch batch(h, "frozen");
    auto menu = array{incumbent, challenger};
    rejects([&] { h.identity(""); }, "unspecified behavior");
    rejects([&] { h.update(batch, "frozen", {}); }, "zero samples");
    vector<float> gradient(Head::count);
    Pair valid{incumbent, challenger, .5f};
    for (float bad : {INFINITY, -INFINITY, NAN}) {
        auto o = challenger;
        o.control[0] = bad;
        rejects([&] { h.score(o); }, "invalid control");
        rejects([&] { h.best(array{incumbent, o}); }, "invalid late candidate");
        o = challenger;
        o.x.back() = bad;
        rejects([&] { h.score(o); }, "invalid feature");
        auto corrupt = h;
        corrupt.weights[2] = bad;
        rejects([&] { corrupt.identity("bad"); }, "nonfinite model identity");
        rejects([&] { corrupt.score(incumbent); }, "saturated hidden input");
        rejects([&] { h.gradient(valid, gradient, bad); }, "invalid gradient scale");
    }
    auto shortModel = h;
    shortModel.weights.pop_back();
    rejects([&] { shortModel.identity("small"); }, "truncated paired weights");
    rejects([&] { shortModel.score(challenger); }, "truncated scorer");
    for (float bad : {1.2f, -1.01f, NAN}) {
        auto o = incumbent;
        o.offset = bad;
        rejects([&] { h.score(o); }, "invalid frozen value");
        rejects([&] { batch.append(h, menu, 0, 1, bad); }, "invalid preference target");
        rejects([&] { h.gradient({incumbent, challenger, bad}, gradient); }, "invalid learning gap");
    }
    rejects([&] { h.gradient({incumbent, incumbent, 0}, gradient); }, "a self-comparison");
    rejects([&] { h.gradient(valid, span(gradient).subspan(1)); }, "truncated paired gradient");
    rejects([&] { h.gradient(valid, h.weights); }, "weight gradient overlap");
    rejects([&] { h.gradient(valid, gradient, 0); }, "zero update weight");
    require(batch.samples().empty() && gradient == vector<float>(8), "invalid trial was recorded");
    batch.append(h, menu, 0, 1, -.25f);
    for (Head::Schedule invalid :
         {Head::Schedule{0, 1}, Head::Schedule{2, 0}, Head::Schedule{2, 1, 0}, Head::Schedule{1, 1, .1f, -1},
          Head::Schedule{1, 2, NAN, 0}, Head::Schedule{1, 1, .25f, 4}}) {
        rejects([&] { h.update(batch, "frozen", invalid); }, "bad optimizer configuration");
    }
    require(h.identity("frozen") == batch.source, "rejected schedule modified actor");
}

// Two candidate actions are evaluated against the same uniform threshold.
// The better side depends on the sensory cue. No optimal action labels or
// gradients of the physical process reach the learner.
void learning() {
    using Learner = OnPolicy<3, 8, 1>;
    Learner policy;
    policy.init(8343);
    auto menu = [](float cue) {
        return array<Learner::Option, 2>{Learner::Option{{cue, -1, 1}, {-1}, .53f},
                                         Learner::Option{{cue, 1, 1}, {1}, .47f}};
    };
    auto reward = [](float signal, float action) { return .5f + .4f * signal * action; };
    auto check = [&] {
        int correct = 0;
        for (int j = -15; j < 15; ++j) {
            float cue = (j + .5f) / 15;
            auto options = menu(cue);
            int selected = policy.best(options);
            auto reversed = array{options[1], options[0]};
            require(selected + policy.best(reversed) == 1, "slot-dependent ranking");
            correct += reward(cue, options[selected].control[0]) > .5f;
        }
        return correct;
    };
    int initial = check(), changed = 0;
    for (unsigned cycle = 0; cycle < 12; cycle++) {
        Learner::Batch live(policy, "paired-coin");
        for (int i = -19; i <= 19; i++) {
            float cue = i / 19.f;
            auto options = menu(cue);
            int actual = policy.best(options);
            changed += actual;
            array<Points, 31> paired{};
            for (int k = 0; k < 31; k++)
                for (int slot = 0; slot < 2; slot++)
                    paired[k][slot] = float((k + .5f) / 31 < reward(cue, options[slot].control[0]));
            live.append(policy, options, actual, 1 - actual, Learner::Pair::target(paired, actual));
        }
        double loss = policy.update(live, "paired-coin", {3, 7, .018f, .01f, cycle});
        require(loss >= 0 && std::isfinite(loss), "nonfinite fit");
    }
    int final = check();
    std::cout << "Synthetic preference accuracy " << initial << " to " << final << " of 30 held-out cues.\n";
    require(initial == 15 && changed > 0 && final >= 28,
            "counterfactual updates did not learn both preferences");
}

struct Lead {
    int us = 0, them = 0;
    auto progress() const { return std::pair{us / 2.f, them / 2.f}; }
    bool advance(int point, float &payoff) {
        us += point > 0;
        them += point < 0;
        payoff = us == 2;
        return us == 2 || them == 2;
    }
};

void parity() {
    using Predictor = Foresight<2, 2, 3, 2>;
    using Branch = Stopping<Predictor, 3>;
    using Action = Branch::Action;
    Predictor model;
    model.net.init(8127);
    auto start = model.fresh();
    model.observe(start, {.1f, .3f}, {{.4f, .9f}, -1});
    auto frozen = start;
    Branch controller;
    controller.init(2987);
    constexpr float step = .62f;
    Branch::Search search{model, 3, step, true};
    for (bool tie : {false, true}) {
        Branch::Trace single{}, all{};
        int visits = 0;
        auto gate = [&](Branch::Site where, const Branch::Features &x) {
            require(where.proposal == single.roots - 1, "single proposal ID counter");
            return controller.raw(x);
        };
        auto eval = [&](Action a) {
            return controller.evaluate(search, start, a, Lead{}, 3, single, gate, tie, visits);
        };
        // Score the same menu as a single search but reconstruct every
        // proposal explicitly using only the separate one-proposal API.
        array<Action, 6> options{Action{},        Action{step, 0},  Action{-step, 0},
                                 Action{0, step}, Action{0, -step}, Action{}};
        array<float, 6> scores{};
        for (int i = 0; i < 5; i++)
            scores[i] = eval(options[i]);
        options[5] = {step * std::tanh((scores[1] - scores[2]) * 55.f / step),
                      step * std::tanh((scores[3] - scores[4]) * 55.f / step)};
        scores[5] = eval(options[5]);
        size_t peak = std::max_element(scores.begin(), scores.end()) - scores.begin();
        auto full = controller.decide(search, start, Lead{}, 3, all, tie);
        require(full.value == scores[peak] && full.choice == options[peak] && full.neutral == scores[0],
                "separately scored menu disagrees with the planner");
        require(visits == full.nodes && single.roots == 6 && single.roots == all.roots &&
                    single.maxDepth == all.maxDepth && single.expanded == all.expanded &&
                    single.stopped == all.stopped && single.splits == all.splits &&
                    single.length == all.length,
                "incorrect accumulated work or split statistics");
        for (float invalid : {INFINITY, NAN})
            rejects([&] { eval({invalid, 0}); }, "invalid single proposal");
        require(single.roots == 6 && visits == full.nodes, "bad proposal entered trace");
    }
    Branch::Trace t{};
    int count = 0;
    auto unused = [](auto, const auto &) -> float { throw std::runtime_error("gate called after game end"); };
    Action shot{-.3f, .7f};
    float value = controller.evaluate(search, start, shot, Lead{1, 1}, 1, t, unused, false, count);
    double scalar = start.s[0] - .3 * start.s[1] + .7 * start.s[2];
    closeEnough(value, 1. / (1. + std::exp(-scalar)), "terminal probability for a non-probe action");
    require(count == 1 && start.s == frozen.s && start.h == frozen.h, "single evaluation mutated history");
}
} // namespace
int main() try {
    viewpoint();
    derivatives();
    behavior();
    trustRegion();
    invalidInput();
    learning();
    parity();
    std::cout << "Paired orientation, freshness, action checks and single-plan equivalence passed.\n";
} catch (const std::exception &e) {
    std::cerr << "on-policy test: " << e.what() << '\n';
    return 1;
}
