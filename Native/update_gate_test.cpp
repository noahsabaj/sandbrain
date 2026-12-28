#include "update_gate.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using Gate = UpdateGate<3>;
using Data = vector<Gate::Example>;

void targets() {
    // The proposal wins one local comparison and ties the other,
    // yet the parent finishing the match outweighs that single action.
    Gate::Fork fork{{.5f, 1, 0}, {1, 2, 0, 0}};
    auto batch = span(&fork, 1);
    auto action = Gate::comparisons(batch, Gate::Target::Action);
    auto rest = Gate::comparisons(batch, Gate::Target::Remainder);
    require(action.size() == 2 && action[0].parent == 1 && action[0].proposal == 2 &&
                action[1].parent == 0 && action[1].proposal == 0, "continuation changed within action pair");
    require(rest.size() == 1 && rest[0].parent == 1 && rest[0].proposal == 0, "wrong endpoint contrast");
    Gate g;
    g.fit(action, .02);
    require(g.logit(fork.input) > 0, "missed short-term benefit");
    g.fit(rest, .02);
    require(g.logit(fork.input) < 0, "missed long-term loss");
    fork.outcomes[1] = -1;
    rejects([&] { Gate::comparisons(batch, Gate::Target::Remainder); }, "missing branch accepted");
    rejects([&] { Gate::comparisons({}, static_cast<Gate::Target>(7)); }, "unknown contrast accepted");
}

void weightsAndIntercept() {
    // Two proposal wins and one one-point defeat have total weight 2.5.
    Data a{{{}, 0, 2}, {{}, 0, 2}, {{}, 1, 0}};
    Gate g;
    g.fit(a, .1);
    double b = g.bias;
    closeEnough(1. / (1. + std::exp(-b)) - .8 + .1 * b, 0, "regularized intercept equation");
    require(b > 0 && g.weights == Gate::Input{}, "spurious signal in constant features");
    // Four one-point wins and one one-point loss have the same optimum.
    Data equivalent{{{}, 0, 1}, {{}, 1, 2}, {{}, 0, 1}, {{}, 0, 1}, {{}, 1, 0}};
    g.fit(equivalent, .1);
    closeEnough(g.bias, b, "one-point weighting");
    auto doubled = a;
    doubled.insert(doubled.end(), a.begin(), a.end());
    g.fit(doubled, .1);
    closeEnough(g.bias, b, "regularizer depends on batch size");
    g.fit(a, 1.);
    require(g.bias > 0 && g.bias < b, "intercept not regularized");
}

void symmetry() {
    Data a{{{1, -.4f, 0}, 0, 2}, {{-1, -.3f, 0}, 2, 0}, {{.5f, .2f, 0}, 1, 2}, {{0, 3, 0}, 0, 1}};
    Gate g;
    g.fit(a, .02);
    require(g.logit({1, 0, 0}) > 0 && g.logit({-1, 0, 0}) < 0, "preference sign");
    require(g.weights.back() == 0, "inactive feature");
    auto flip = a;
    for (auto &e : flip)
        std::swap(e.parent, e.proposal);
    Gate h;
    h.fit(flip, .02);
    closeEnough(h.bias, -g.bias, "reversing outcomes changed intercept magnitude");
    for (int i = 0; i < 3; ++i)
        closeEnough(h.weights[i], -g.weights[i], "outcome antisymmetry");
    auto mirror = a;
    for (auto &e : mirror)
        e.input[1] = -e.input[1];
    h.fit(mirror, .02);
    closeEnough(h.bias, g.bias, "feature reflection changed intercept");
    for (int i = 0; i < 3; ++i)
        closeEnough(h.weights[i], (i == 1 ? -1 : 1) * g.weights[i], "feature reflection");

    for (int result = 0; result <= 2; ++result)
        a.push_back({{50, 60, 70}, result, result});
    h.weights.fill(400);
    h.bias = -7;
    h.fit(a, .02);
    require(g.weights == h.weights && g.bias == h.bias, "ties or old state influenced fit");
    g.fit(span(a).last(3), .02);
    h.fit({}, .02);
    for (const auto &m : {g, h})
        require(m.weights == Gate::Input{} && m.bias == 0, "empty information retained parameters");
}

void stationarity() {
    // Numerically independent check against a full 350-feature batch with
    // correlated columns. Bound the gradient at the returned float coefficients.
    constexpr size_t d = 350;
    using Big = UpdateGate<d>;
    std::mt19937 rng(82213);
    std::normal_distribution<float> draw(0.f, .09f);
    vector<Big::Example> rows(1400);
    for (auto &e : rows) {
        for (auto &x : e.input)
            x = draw(rng);
        e.input[2] = e.input[1];
        e.parent = int(rng() % 3);
        e.proposal = e.input[0] > 0 ? 2 : 0;
    }
    constexpr double l2 = .02;
    Big g;
    g.fit(rows, l2);
    double mass = 0;
    array<double, d + 1> grad{};
    for (const auto &e : rows) {
        double gap = e.proposal - e.parent;
        double z = g.logit(e.input);
        double residual = std::abs(gap) * (1. / (1. + std::exp(-z)) - (gap > 0));
        mass += std::abs(gap);
        grad[d] += residual;
        for (size_t j = 0; j < d; ++j)
            grad[j] += residual * e.input[j];
    }
    double norm = 0;
    for (size_t j = 0; j <= d; ++j) {
        double stationarity = grad[j] / mass + l2 * (j == d ? g.bias : g.weights[j]);
        norm += stationarity * stationarity;
    }
    require(std::sqrt(norm) < 2.e-7, "unconverged model");
    require(g.weights[0] > 0 && g.weights[1] == g.weights[2], "feature handling");
}

void validation() {
    Data a{{{1, 0, 0}, 0, 2}, {{-.5f, 0, 0}, 1, 1}};
    Gate g;
    g.fit(a, .02);
    auto saved = g;
    auto attempt = [&] { g.fit(a, .02); };
    for (double value : {0., -.1, double(INFINITY), double(NAN)})
        rejects([&] { g.fit(a, value); }, "invalid L2");
    a[0].parent = -1;
    rejects(attempt, "negative result");
    a[0].parent = 0;
    a[1].proposal = 3;
    rejects(attempt, "unknown result");
    a[1].proposal = 1;
    for (float bad : {NAN, INFINITY, -INFINITY}) {
        a.back().input[2] = bad;
        rejects(attempt, "bad tied observation");
        rejects([&] { g.logit(a.back().input); }, "invalid inference");
    }
    require(g.weights == saved.weights && g.bias == saved.bias, "rejected fit altered model");
    g.weights[2] = std::numeric_limits<float>::max();
    rejects([&] { g.logit({0, 0, 2}); }, "accepted unrepresentable logit");
}
} // namespace

int main() try {
    targets();
    weightsAndIntercept();
    symmetry();
    stationarity();
    validation();
    std::cout << "Update gate weighting, symmetries, stationarity and validation passed.\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
