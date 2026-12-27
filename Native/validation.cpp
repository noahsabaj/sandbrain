// Synthetic counterfactuals only. Exercise both inference and the training gradient.
#include "readout.hpp"
#include "alternatives.hpp"
#include <unistd.h>
using namespace sb;

static double reference(const Network &net, const Encoded &row, int branch) {
    auto hidden = [](const Layer &layer, const auto &input, int k) {
        double sum = layer.b[k];
        for (int j = 0; j < layer.in; ++j)
            sum += double(input[j]) * layer.w[k * layer.in + j];
        return std::tanh(sum);
    };
    const auto &head = net.layers.at(2);
    double result = head.b[0];
    for (int k = 0; k < units; ++k) {
        double x = hidden(net.layers[0], row.context, k);
        double y = hidden(net.layers[1], row.forecast[branch], k);
        result += head.w[k] * y + head.w[k + units] * x * y;
    }
    return result;
}

static void symmetry(DecisionFit &model, Encoded row) {
    auto other = row;
    other.context[0] += 2;
    model.load(row, 0);
    model.load(other, 1);
    model.forward(2);
    for (int j = 0; j < 2 * siblings; ++j) {
        double expected = reference(model.net, j < siblings ? row : other, j % siblings);
        require(std::abs(model.scores[j] - expected) < 2e-6, "scalar and batched scores disagree");
    }
    auto initial = model.scores;
    require(initial.front() == initial[siblings - 1], "duplicate forecasts scored differently");
    for (int j = 0; j < siblings; ++j)
        std::copy_n(other.forecast[(j + 3) % siblings], effect, row.forecast[j]);
    model.load(row, 0);
    model.forward(1);
    for (int j = 0; j < siblings; ++j)
        require(std::abs(initial[(j + 3) % siblings] - model.scores[j]) < 2e-6,
                "branch order changed utility");
}

static Archive singleRow(const Encoded &row) {
    // A one-row archive makes every minibatch identical, independent of sampling order.
    auto path = (fs::temp_directory_path() / "sb-gradient-XXXXXX").string();
    int fd = mkstemp(path.data());
    require(fd >= 0, "temporary archive unavailable");
    close(fd);
    try {
        CacheInfo header{};
        header.rows = 1;
        string bytes(reinterpret_cast<const char *>(&header), sizeof header);
        bytes.append(reinterpret_cast<const char *>(&row), sizeof row);
        sb::write(path, bytes);
        Archive result(path);
        fs::remove(path);
        return result;
    } catch (...) {
        fs::remove(path);
        throw;
    }
}

static void gradient(DecisionFit &model, const Encoded &row) {
    const auto data = singleRow(row);
    model.scale = .75f;
    // A zero-rate step leaves the weights untouched but records 0.1 * gradient in Adam.
    model.update(data, {0, 0, .25f, 0, .75f}, 0.f);
    auto loss = [&]() {
        array<double, siblings> errors;
        double mean = 0, total = 0;
        for (int i = 0; i < siblings; ++i) {
            errors[i] =
                reference(model.net, row, i) - (.25 * row.label[i][2] + .75 * row.label[i][4]) / model.scale;
            mean += errors[i] / siblings;
        }
        for (double v : errors) {
            double x = std::abs(v - mean);
            total += x <= 1 ? x * x / 2 : x - .5;
        }
        return total / siblings;
    };
    auto check = [&](vector<float> &weights, const Adam &optimizer, size_t start, size_t count) {
        auto &m = optimizer.m;
        auto peak = std::max_element(m.begin() + start, m.begin() + start + count,
                                     [](float a, float b) { return std::abs(a) < std::abs(b); });
        float &w = weights.at(peak - m.begin());
        float saved = w, hi = saved + .001f, lo = saved - .001f;
        w = hi;
        double plus = loss();
        w = lo;
        double numeric = (plus - loss()) / (hi - lo);
        w = saved;
        require(std::abs(numeric) > 1e-7 && std::abs(numeric - 10. * *peak) < 1e-7 + .001 * std::abs(numeric),
                "training gradient disagrees with centered Huber loss");
    };
    auto &layers = model.net.layers;
    check(layers[0].w, model.a, 0, model.a.m.size());
    check(layers[0].b, model.ab, 0, units);
    check(layers[1].w, model.b, 0, model.b.m.size());
    check(layers[1].b, model.bb, 0, units);
    for (int offset : {0, units})
        check(layers[2].w, model.out, offset, units);
}

static void terminalFit(Network model) {
    Readout training;
    for (int i = 0; i < 100; ++i) {
        Readout::Position options(3);
        // The offset within a position has no bearing on the optimal choice.
        for (int j = 0; j < 3; ++j) {
            auto &option = options[j];
            option.x[0] = (i % 3 + 1) * (j - 1);
            option.x[units] = (i % 4 - 2) * (j % 2);
            option.outcome = i * .5 + .75 * option.x[0] - .25 * option.x[units];
        }
        training.add(i % 10, std::move(options));
    }
    auto original = model.layers[0].w;
    auto r = training.refit(model);
    require(training.keys.size() == 10 && training.held[0].count == 20, "start grouping changed");
    require(original == model.layers[0].w && r.cvLoss < .0001 * r.nullLoss && r.margin > 0,
            "paired return fit failed");
    require(std::abs(model.layers.back().w[0] - .75) < .001 &&
                std::abs(model.layers.back().w[units] + .25) < .001,
            "incorrect terminal coefficients");
}

static void merging() {
    // The last digit is an inactive control. A retry must not displace
    // a later move when its original class already exists in the batch.
    array<int, 4> original{31, 39, 17, 15};
    auto signature = [](int v) { return v / 10; };
    auto moves = original;
    auto skip = distinctAlternatives(
        moves, signature, []() -> int { throw std::runtime_error("unrequested draw"); }, 0);
    require(skip.unique == 2 && moves == array<int, 4>{31, 31, 17, 17}, "incorrect alias selection");
    moves = original;
    array<int, 4> replacements{18, 41, 42, 39};
    int index = 0;
    auto refill = distinctAlternatives(moves, signature, [&]() { return replacements.at(index++); }, 2);
    require(refill.refilled == 1 && refill.attempts == 4 && moves == array<int, 4>{31, 41, 17, 17},
            "retry limit or priority changed");
}

int main() try {
    merging();
    Network net;
    net.layers = {{common, units}, {effect, units}, {2 * units, 1}};
    DecisionFit model(net, 1909);
    for (auto &layer : model.net.layers)
        std::fill(layer.b.begin(), layer.b.end(), .04f);
    Encoded row{};
    uint32_t seed = 17841;
    auto sample = [&]() { return 2 * draw(seed) - 1; };
    std::generate(row.context.begin(), row.context.end(), sample);
    for (auto &path : row.forecast)
        std::generate(std::begin(path), std::end(path), sample);
    std::copy_n(row.forecast[0], effect, row.forecast[siblings - 1]);
    for (auto &target : row.label) {
        target[2] = sample();
        target[4] = sample();
    }
    row.label[0][4] = 3.f; // exercise the linear portion of Huber
    symmetry(model, row);
    gradient(model, row);
    terminalFit(model.net);
    std::cout << "Scores, permutation, duplicates, six gradients and grouped return fitting passed.\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
