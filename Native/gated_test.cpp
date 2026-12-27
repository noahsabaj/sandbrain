// A small, non-square recurrent cell. No checkpoints or training data required.
#include "gated.hpp"
namespace {
using namespace sb;
constexpr int inputs = 3, units = 5, outputs = 2, length = 8;
using Cell = Gated<inputs, units, outputs>;
using Sequence = array<float, length * inputs>;
using Errors = array<float, length * outputs>;
void closeEnough(double actual, double expected, const string &label, double eps = 2.e-6) {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        std::abs(actual - expected) > eps * (1 + std::abs(expected))) {
        std::ostringstream why;
        why << label << " expected " << expected << ", got " << actual;
        throw std::runtime_error(why.str());
    }
}

// Independent, double-precision reference. All units read the *same* old state.
void recurrence(const Cell &net, const Sequence &observations) {
    Cell::Tape t;
    net.forward(observations, t);
    require(t.states.size() == (length + 1) * units && t.logits.size() == length * outputs,
            "wrong trajectory shape");
    Cell::State streaming{};
    std::array<double, units> h{};
    for (int j = 0; j < units; j++)
        require(t.states[j] == 0, "sequence must start from zero");
    for (int i = 0; i < length; i++) {
        auto x = observations.data() + i * inputs;
        float output[outputs]{};
        net.step(x, streaming, output);
        const auto prev = h;
        auto dot = [&](int row) {
            double a = net.cell.b[row];
            for (int j = 0; j < inputs + units; j++)
                a += net.cell.w[row * (inputs + units) + j] * (j < inputs ? double(x[j]) : prev[j - inputs]);
            return a;
        };
        for (int j = 0; j < units; j++) {
            double z = 1. / (1. + std::exp(-dot(j)));
            h[j] = (1 - z) * prev[j] + z * std::tanh(dot(j + units));
            closeEnough(streaming[j], h[j], "streaming state");
            closeEnough(t.states[(i + 1) * units + j], h[j], "taped state");
        }
        for (int j = 0; j < outputs; j++) {
            double expected = net.out.b[j];
            for (int k = 0; k < units; k++)
                expected += h[k] * net.out.w[j * units + k];
            closeEnough(output[j], expected, "streaming readout");
            closeEnough(t.logits[i * outputs + j], expected, "sequence readout");
        }
    }
    auto changed = observations;
    constexpr int cut = 3;
    std::fill(changed.begin() + cut * inputs, changed.end(), -4.f);
    Cell::Tape alternate;
    net.forward(changed, alternate);
    for (int i = 0; i < cut * outputs; i++)
        closeEnough(t.logits[i], alternate.logits[i], "future input affected a prefix");
    require(t.logits != alternate.logits, "suffix test had no effect");
    // Reuse a populated tape for a new single-step match.
    net.forward(span<const float>(observations.data(), inputs), alternate);
    require(alternate.states.size() == 2 * units && alternate.logits.size() == outputs,
            "reset retained trailing entries");
    for (int i = 0; i < 2 * units; i++)
        closeEnough(alternate.states[i], t.states[i], "state leaked across matches");
    for (int i = 0; i < outputs; i++)
        closeEnough(alternate.logits[i], t.logits[i], "first answer depends on previous match");
}

void derivatives(Cell net, const Sequence &x, const Errors &delta) {
    Cell::Tape tape;
    Cell grad{};
    // backward may overwrite its scratch. Regenerate the forward pass each time.
    auto accumulate = [&]() {
        net.forward(x, tape);
        net.backward(x, tape, delta, grad);
    };
    accumulate();
    Cell once = grad;
    accumulate();
    auto objective = [&]() {
        net.forward(x, tape);
        double loss = 0;
        for (size_t j = 0; j < delta.size(); j++)
            loss += double(tape.logits[j]) * delta[j];
        return loss;
    };
    double worst = 0;
    size_t checked = 0;
    auto inspect = [&](const string &name, vector<float> &params, const vector<float> &analytic,
                       const vector<float> &doubled) {
        require(params.size() == analytic.size() && params.size() == doubled.size(),
                "gradient dimensions changed");
        constexpr float epsilon = 1.f / 256;
        double maxSignal = 0;
        for (size_t i = 0; i < params.size(); i++) {
            const string id = name + "[" + std::to_string(i) + "]";
            closeEnough(doubled[i], 2. * analytic[i], id + " accumulation");
            float original = params[i];
            params[i] = original + epsilon;
            const double high = objective();
            params[i] = original - epsilon;
            const double low = objective();
            params[i] = original;
            const double numeric = (high - low) / (2 * epsilon);
            closeEnough(analytic[i], numeric, id + " finite difference", 5.e-5);
            worst = std::max(worst, std::abs(numeric - analytic[i]));
            maxSignal = std::max(maxSignal, std::abs(numeric));
            ++checked;
        }
        require(maxSignal > 1.e-4, "degenerate check of " + name);
    };
    inspect("gate and candidate matrix", net.cell.w, once.cell.w, grad.cell.w);
    inspect("cell offsets", net.cell.b, once.cell.b, grad.cell.b);
    inspect("readout matrix", net.out.w, once.out.w, grad.out.w);
    inspect("readout offsets", net.out.b, once.out.b, grad.out.b);
    std::cout << checked << " recurrent policy derivatives, maximum absolute error " << worst << '\n';
}

// A pulse is the only nonzero input. Its two connections can receive credit
// from the final output only through seven intervening state carries.
void delayedCredit() {
    Cell pulse{}, gradient{};
    Sequence x{};
    x[0] = 1;
    Errors delta{};
    delta[(length - 1) * outputs] = 1;
    constexpr int target = units * (inputs + units);
    pulse.cell.w[target] = .75f;
    pulse.out.w[0] = 2;
    Cell::Tape trace;
    pulse.forward(x, trace);
    double v = std::tanh(.75), scale = std::ldexp(2., -length);
    closeEnough(trace.logits[(length - 1) * outputs], scale * v, "decayed pulse", 1.e-7);
    pulse.backward(x, trace, delta, gradient);
    closeEnough(gradient.cell.w[target], scale * (1 - v * v), "delayed candidate gradient", 1.e-7);
    closeEnough(gradient.cell.w[0], scale * v * .5, "delayed gate gradient", 1.e-7);
    require(gradient.cell.w[target + 1] == 0 && gradient.out.b[1] == 0,
            "unrelated coordinates received credit");
}
void invalidShapes(Cell &model, const Sequence &x, const Errors &delta) {
    Cell::Tape tape;
    Cell separate;
    int refused = 0;
    auto expectError = [&](auto f) {
        try {
            f();
        } catch (const std::exception &) {
            ++refused;
        }
    };
    expectError([&] { model.forward(span(x).subspan(1), tape); });
    model.forward(x, tape);
    expectError([&] { model.backward(x, tape, span(delta).first(1), separate); });
    expectError([&] { model.backward(x, tape, delta, model); });
    require(refused == 3, "accepted ragged data or aliased gradient storage");
}
} // namespace
int main() try {
    Cell test;
    test.init(571);
    Sequence samples{};
    for (size_t i = 0; i < samples.size(); i++)
        samples[i] = std::cos(.53f * i);
    Errors delta{};
    for (size_t i = 0; i < delta.size(); i++)
        delta[i] = .5f * std::sin(.79f * i + .5f);
    recurrence(test, samples);
    invalidShapes(test, samples, delta);
    // Exercise every parameter family away from saturation.
    int k = 1;
    for (auto part : {&test.cell.w, &test.cell.b, &test.out.w, &test.out.b})
        for (float &a : *part)
            a = .35f * std::sin(1.7f * k++);
    recurrence(test, samples);
    derivatives(test, samples, delta);
    delayedCredit();
    std::cout << "Step parity, causal prefix, reset and delayed credit passed.\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Gated recurrence test failed: " << e.what() << '\n';
    return 1;
}
