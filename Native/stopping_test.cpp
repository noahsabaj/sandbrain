// Ground truth comes from a finite coin race and an independent scalar
// recursion. The predictor is frozen. All derivative checks are for gates.
#include "stopping.hpp"
#include "priority.hpp"
#include "test_helpers.hpp"
namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using Model = Foresight<2, 1, 2, 2>;
using Gate = Stopping<Model, 3>;
using Search = Imagination<Model>;
constexpr int probes = 4; // neutral, positive, negative and joint
struct Board {
    int positive = 0, negative = 0;
    auto progress() const { return std::pair{positive * .5f, negative * .5f}; }
    bool advance(int sign, float &payoff) {
        require(positive < 3 && negative < 3 && std::abs(sign) == 1, "nonexistent game node");
        int &value = sign == 1 ? positive : negative;
        payoff = float(++value == 3 && sign == 1);
        return value == 3;
    }
};
void budget() {
    using Control = array<float, 2>;
    const Control zero{}, far{2, 0}, near{.125f, 0};
    auto assess = [&](Control option, float p, float future = .5f) {
        return Priority::assess(zero, option, p, p, future, .5f);
    };
    auto noChange = assess(zero, .5f), small = assess(near, .5f), sure = assess(far, 1),
         uncertain = assess(far, .5f), conflict = assess(far, .5f, .75f);
    require(noChange.same && noChange.capacity() == 1 && noChange.score == 0, "identical pair repeated");
    require(uncertain.score > sure.score && uncertain.score > small.score && conflict.score > uncertain.score,
            "priority did not respond to uncertainty, distance or conflicting forecasts");
    closeEnough(conflict.score, Priority::assess(far, zero, .5f, .5f, .5f, .75f).score,
                "proposal order changed priority");
    for (auto low : {sure, small, uncertain}) {
        auto high = low.score == uncertain.score ? conflict : uncertain;
        auto chosen = Priority::allocate(array{low, high, noChange}, 4);
        require(chosen == vector<int>({1, 2, 1}), "one additional draw was misallocated");
    }
    array states{noChange, small, sure, uncertain, conflict};
    int limit = 0;
    for (auto &v : states)
        limit += v.capacity();
    vector<int> previous(states.size());
    for (int n = int(states.size()); n <= limit; n++) {
        auto counts = Priority::allocate(states, n);
        require(counts.size() == states.size() && std::accumulate(counts.begin(), counts.end(), 0) == n,
                "inexact budget");
        for (size_t i = 0; i < counts.size(); i++)
            require(counts[i] >= 1 && counts[i] >= previous[i] && counts[i] <= states[i].capacity(),
                    "invalid extra draw");
        previous = counts;
    }
    require(Priority::allocate(array{sure, sure}, 3) == vector<int>({2, 1}), "unstable bid tie");
    rejects([&] { Priority::allocate(states, 4); }, "insufficient budget");
    rejects([&] { Priority::allocate(states, limit + 1); }, "excessive budget");
    for (float v : {-.01f, 1.01f, NAN, INFINITY}) {
        rejects([&] { Priority::allocate(array{Priority{v, false}}, 1); }, "bad priority");
        rejects([&] { Priority::assess(zero, near, .5f, .5f, v, .2f); }, "bad probability");
    }
    rejects([&] { assess({1.f, NAN}, 1); }, "nonfinite proposal");
    for (vector<float> shortSide : {vector<float>{}, vector<float>{0}}) {
        rejects([&] { Priority::assess(shortSide, vector<float>{0, 1}, 0, 0, 0, 0); },
                "mismatched action width");
    }
    rejects([&] { Priority::assess(vector<float>{}, vector<float>{}, 0, 0, 0, 0); }, "empty action");
}

using DoubleWeights = array<double, Gate::count>;
double gateProbability(const Gate::Node &n, const DoubleWeights &w) {
    double z = w.back();
    for (int h = 0; h < 3; h++) {
        double activation = 0;
        for (size_t k = 0; k < n.x.size(); k++)
            activation += w.at(h * n.x.size() + k) * n.x[k];
        z += std::tanh(activation) * w.at(Gate::output + h);
    }
    return 1. / (1. + std::exp(-z));
}
// Unroll the complete first-to-three game, starting from terminal payoffs.
// Scalar recursion here is independent of the native reverse-order tape.
double truth(const Gate::Tree &tree, const DoubleWeights &w, int i = 0) {
    const auto &n = tree.at(i);
    if (n.terminal)
        return n.leaf;
    double deep = 0;
    for (int j = 0; j < 2; j++)
        deep += (j ? n.p : 1. - n.p) * truth(tree, w, n.children[j]);
    if (!i)
        return deep;
    return n.leaf + (deep - n.leaf) * gateProbability(n, w);
}
// Count the probability of reaching and expanding each eligible descendant.
// Both sisters are reached on parent expansion, so outcome odds do not enter.
double expectedWork(const Gate::Tree &tree, const DoubleWeights &w) {
    vector<double> reach(tree.size());
    reach.front() = 1.;
    double total = 0;
    for (size_t i = 0; i < tree.size(); ++i) {
        const auto &node = tree[i];
        if (node.terminal)
            continue;
        const double open = i ? reach[i] * gateProbability(node, w) : 1.;
        if (i)
            total += open;
        for (int child : node.children)
            reach.at(child) = open;
    }
    return total;
}
void derivatives() {
    Gate model;
    model.init(32784);
    Model predictor;
    predictor.net.init(1461);
    Search search{predictor, 3, .85f};
    auto b = predictor.fresh();
    predictor.observe(b, {-.42f}, {{.09f, -.38f}, -1});
    DoubleWeights weights;
    std::copy(model.weights.begin(), model.weights.end(), weights.begin());
    vector<float> grad(weights.size());
    Gate::Tape tape;
    constexpr double eps = 1e-5;
    double maxError = 0;
    int checks = 0;
    for (float control : {-.8f, .45f}) {
        auto tree = Gate::cache(search, b, {control}, Board{}, 5);
        require(tree.size() == 39, "incomplete training tree");
        closeEnough(model.forward(tree, tape), truth(tree, weights), "soft tree against scalar");
        closeEnough(tape.front().work, expectedWork(tree, weights), "reach-probability work");
        // Non-unit upstream derivatives, both signs, with accumulation.
        const float factor = control < 0 ? -.61f : 1.25f;
        for (auto [reward, cost] : {std::pair{factor, 0.f}, std::pair{0.f, -.37f}, std::pair{factor, .19f}}) {
            auto before = grad;
            model.backward(tree, tape, reward, grad, cost);
            auto objective = [&](const DoubleWeights &v) {
                return reward * truth(tree, v) + cost * expectedWork(tree, v);
            };
            for (size_t j = 0; j < weights.size(); j++) {
                auto a = weights, bw = weights;
                a[j] += eps;
                bw[j] -= eps;
                double fd = (objective(a) - objective(bw)) / (2 * eps);
                double measured = double(grad[j]) - before[j];
                closeEnough(measured, fd, "stopping derivative " + std::to_string(j), 8e-7);
                maxError = std::max(maxError, std::abs(measured - fd));
                checks++;
            }
        }
        // Backups use only the recorded prefix. Mutating the root's
        // fictitious leaf cannot train the always-open root gate.
        tree[0].leaf = 1;
        closeEnough(model.forward(tree, tape), truth(tree, weights), "root leaf leaked");
    }
    for (auto d : grad)
        require(std::abs(d) > 1.e-12, "uninformative gradient fixture");
    require(std::equal(model.weights.begin(), model.weights.end(), weights.begin()), "gate overwritten");
    std::cout << checks << " centered derivatives, largest absolute error " << maxError << '\n';
}

// Compare every root proposal with the hard backup on the complete cached tree,
// including the choice obtained from the estimated directional derivatives.
Search::Plan agree(const Gate &gate, const Search &search, const Model::Belief &b, Board position,
                   Gate::Trace &stats) {
    auto original = b;
    Gate::Tape tape;
    auto reference = search.optimize(b, [&](const Model::Action &a, int &nodes) {
        auto tree = Gate::cache(search, b, a, position, 5);
        auto v = gate.forward(tree, tape, true);
        float work = tape.front().work;
        require(work >= 0 && work == std::floor(work), "fractional hard budget");
        nodes += int(work);
        return v;
    });
    auto live = gate.decide(search, b, position, 5, stats);
    closeEnough(live.value, reference.value, "cached and live values");
    closeEnough(live.neutral, reference.neutral, "cached and live neutral");
    closeEnough(live.choice[0], reference.choice[0], "cached and live choice", 1.e-5);
    require(live.nodes == stats.roots + stats.expanded && stats.roots == probes, "live expansion accounting");
    require(reference.nodes == live.nodes - probes, "hard cached work disagrees with live descendants");
    require(b.h == original.h && b.s == original.s, "live search consumed real history");
    return live;
}
void splits() {
    constexpr double p = .625, v = .35;
    Model coin;
    coin.net.out.b[0] = float(std::log(p / (1 - p)));
    coin.net.out.b[Model::terminal] = float(std::log(v / (1 - v)));
    Search search{coin, 3, 1};
    auto b = coin.fresh();
    Gate gate;
    Gate::Trace t;
    // At a constant opening probability q there are 2,4,6,6 eligible
    // descendants. At q=1/2, work is 2q + 4q² + 6q³ + 6q⁴ = 3.125.
    // The derivative wrt the shared bias is q(1-q) times the derivative wrt q.
    auto tree = Gate::cache(search, b, {}, Board{}, 5);
    Gate::Tape tape;
    gate.forward(tree, tape);
    closeEnough(tape.front().work, 3.125, "uniform expected work");
    vector<float> derivative(Gate::count);
    gate.backward(tree, tape, 0, derivative, 1);
    closeEnough(derivative.back(), 3.375, "uniform work derivative");
    for (auto &n : tree)
        n.p = 0;
    gate.forward(tree, tape);
    closeEnough(tape.front().work, 3.125, "work depends on forecast odds");
    agree(gate, search, b, {}, t);
    // Keep imagining after a win only. An initial loss is worth v. Three
    // straight wins reach the terminal value 1. All other leaves are worth v.
    gate.weights[Gate::memory + 3] = 1;
    gate.weights[Gate::output] = 1;
    auto winOnly = agree(gate, search, b, {}, t);
    closeEnough(winOnly.value, v + (1 - v) * p * p * p, "one-sided continuation");
    closeEnough(t.mean(), 1 + p + p * p, "weighted search length");
    require(t.maxDepth == 3 && t.splits == 2 * probes && t.opportunities == t.splits &&
                t.onlyWin == t.splits && t.onlyLoss == 0 && t.expanded == 2 * probes &&
                t.stopped == 3 * probes,
            "conditional sibling counts");
    // Opposite signs cancel in the tied control. Zero is a stop.
    auto tied = gate.decide(search, b, Board{}, 5, t, true);
    closeEnough(tied.value, v, "tied backups");
    require(t.splits == 0 && t.maxDepth == 1 && t.stopped == 2 * probes && tied.nodes == probes,
            "unexpected joint continuation");
    // A terminal win does not suppress its still-eligible sibling.
    gate.weights[Gate::output] = -1;
    auto atPoint = gate.decide(search, b, Board{2, 1}, 5, t, true);
    closeEnough(atPoint.value, p + (1 - p) * p, "single live sibling");
    require(t.splits == 0 && t.opportunities == 0 && t.stopped == 0 && t.expanded == probes,
            "terminal sibling tied");
    auto sudden = agree(gate, search, b, {2, 2}, t);
    closeEnough(sudden.value, p, "sudden death");
    require(t.stopped + t.expanded + t.splits == 0 && t.maxDepth == 1 && sudden.nodes == probes,
            "terminal gate fired");
    Gate tiny;
    tiny.weights.back() = 1.e-10f;
    auto all = agree(tiny, search, b, {}, t);
    double expected = p * p * p * (1 + 3 * (1 - p) + 6 * (1 - p) * (1 - p));
    closeEnough(all.value, expected, "unpruned series");
    require(t.maxDepth == 5 && t.stopped == 0 && all.nodes == 19 * probes && t.opportunities == 5 * probes,
            "wrong full tree");
    Model varied;
    varied.net.init(845);
    gate.init(992);
    agree(gate, Search{varied, 3, .65f}, varied.fresh(), {}, t);
}
void validation() {
    Model world;
    Search search{world, 3, 1};
    auto start = world.fresh();
    Gate gate;
    Gate::Tape tape;
    Gate::Trace stats;
    rejects([&] { search.optimize(start, [](const auto &, int &) { return NAN; }); },
            "nonfinite neutral forecast");
    rejects([&] { Gate::cache(search, start, {}, Board{}, 4); }, "truncated race");
    rejects([&] { gate.decide(search, start, Board{}, 17, stats); }, "invalid tree bound");
    auto tree = Gate::cache(search, start, {}, Board{}, 5);
    rejects([&] { gate.forward({}, tape); }, "empty tree");
    gate.forward(tree, tape);
    vector<float> grad(Gate::count);
    rejects([&] { gate.backward(tree, tape, 1.f, gate.weights); }, "aliased weights");
    rejects([&] { gate.backward(tree, tape, NAN, grad); }, "invalid upstream derivative");
    rejects([&] { gate.backward(tree, tape, 0, grad, INFINITY); }, "invalid work derivative");
    auto damaged = tape;
    damaged.back().work = NAN;
    rejects([&] { gate.backward(tree, damaged, 0, grad, 1); }, "invalid work on tape");
    auto bad = tree;
    bad[0].children[0] = 0;
    rejects([&] { gate.backward(bad, tape, 1, grad); }, "cyclic training tree");
    rejects([&] { gate.forward(bad, tape); }, "cyclic forward graph");
    bad = tree;
    bad.front().p = 1.1f;
    rejects([&] { gate.forward(bad, tape); }, "invalid branch probability");
    bad = tree;
    bad.back().leaf = NAN;
    rejects([&] { gate.forward(bad, tape); }, "nonfinite terminal value");
    require(grad == vector<float>(Gate::count), "rejected derivative corrupted gradient");
    auto invalid = gate;
    invalid.weights.pop_back();
    rejects([&] { invalid.decide(search, start, Board{}, 5, stats); }, "truncated gate");
    gate.weights.back() = NAN;
    rejects([&] { gate.forward(tree, tape); }, "invalid parameters");
}
} // namespace
int main() try {
    budget();
    derivatives();
    splits();
    validation();
    std::cout << "Paired allocation, latent tree derivatives, hard/live parity, sibling decisions, matched "
                 "controls and terminal boundaries passed.\n";
} catch (const std::exception &e) {
    std::cerr << "stopping test failed: " << e.what() << '\n';
    return 1;
}
