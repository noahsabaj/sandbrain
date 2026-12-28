#include "learned_update.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using Rule = LearnedUpdate<2, 5>;
using Examples = vector<Rule::Example>;
using Weights = array<float, 10>;
constexpr array<float, 5> swapBoth{-1, 1, -1, 1, 0};

double margin(const Weights &change, const Rule::Example &e) {
    double value = 0;
    for (size_t k = 0; k < e.difference.size(); ++k)
        for (size_t i = 0; i < e.hidden.size(); ++i)
            value += change[i * e.difference.size() + k] * e.hidden[i] * e.difference[k];
    return value;
}

void fitAndClip() {
    Examples data;
    for (uint64_t key = 14; key < 23; ++key) {
        data.push_back({{1, 0}, swapBoth, 0, 2, key});
        data.push_back({{-1, 0}, swapBoth, 2, 0, key});
    }
    Weights wrong{1, -1, 1, -1, 5000, 0, 0, 0, 0, -5000};
    auto full = Rule::fit(data, wrong, 4, .02f, 100);
    require(full.decisive == 18 && full.folds == array<size_t, 3>{6, 6, 6}, "duplicated training count");
    require(full.coefficients[0] < 0, "did not reverse harmful ordinary step");
    for (int j = 1; j < 4; ++j)
        closeEnough(full.coefficients[j], -full.coefficients[0], "unit basis normalization");
    require(full.delta[4] == 0 && full.delta[9] == 0, "inactive outputs changed");
    closeEnough(full.norm, -4 * full.coefficients[0], "weight scales");
    closeEnough(full.norm, full.unclippedNorm, "spurious clipping");

    auto bounded = Rule::fit(data, wrong, 4, .02f, .125f);
    closeEnough(bounded.norm, .125, "norm bound");
    require(bounded.norm <= .125 && full.coefficients == bounded.coefficients, "changed fitted rule at cap");
    closeEnough(bounded.unclippedNorm, full.unclippedNorm, "pre-clip norm");
    // Unseen keys, new input magnitudes, and only one disputed command each.
    Rule::Example win{{.7f, -1}, {-1, 1, 0, 0, 0}, 1, 2, 35};
    Rule::Example loss{{-1.4f, .3f}, {0, 0, -1, 1, 0}, 1, 0, 36};
    require(margin(wrong, win) < 0 && margin(bounded.delta, win) > 0 && margin(bounded.delta, loss) < 0,
            "edit failed to predict unseen choices");
    require(Rule::fit(data, wrong, 4, .02f, 0).delta == Weights{}, "zero budget changed weights");

    for (auto &e : data)
        std::swap(e.parent, e.proposal);
    auto opposite = Rule::fit(data, wrong, 4, .02f, 100);
    for (size_t j = 0; j < wrong.size(); ++j)
        closeEnough(opposite.delta[j], -full.delta[j], "outcome antisymmetry");
    for (auto &e : data)
        for (auto &v : e.difference)
            v = -v;
    auto same = Rule::fit(data, wrong, 4, .02f, 100);
    require(same.delta == full.delta, "renaming the branches changed the learned edit");
}

void separation() {
    // Only the other seat shares the same hidden direction. If a fold leaks
    // either seat, its sibling will spuriously predict the outcome.
    Examples seats;
    for (uint64_t key : {9, 10}) {
        array<float, 2> x{float(key == 9), float(key == 10)};
        seats.push_back({x, swapBoth, 0, 2, key});
        seats.push_back({x, swapBoth, 1, 2, key});
    }
    auto isolated = Rule::fit(seats, Weights{}, 4, .02f, 1);
    require(isolated.folds == array<size_t, 3>{2, 2, 0} && isolated.delta == Weights{}, "cross-seat leakage");
    for (auto &row : seats)
        row.key = 30;
    require(Rule::fit(seats, Weights{}, 4, .02f, 1).norm == 0, "empty support leaked labels");

    // Opposite signs across the two populated folds teach a negative coefficient.
    // The larger positive score gap determines the direction on the full data.
    Examples clash{{{1, 0}, swapBoth, 0, 2, 30}, {{1, 0}, swapBoth, 1, 0, 31}};
    auto edit = Rule::fit(clash, Weights{}, 4, .02f, 1);
    require(edit.coefficients[1] < 0 && margin(edit.delta, clash[0]) < 0, "ignored holdout disagreement");
    clash.push_back({{-3, 10}, swapBoth, 1, 1, 31});
    auto tied = Rule::fit(clash, Weights{}, 4, .02f, 1);
    require(tied.delta == edit.delta && tied.decisive == 2, "tie changed fit");
    Weights ordinary{1, -1};
    for (auto part : {span(clash).last(1), span(clash).first(0)}) {
        auto empty = Rule::fit(part, ordinary, 4, .02f, 1);
        require(empty.delta == Weights{} && empty.decisive == 0 && empty.norm == 0,
                "ordinary update accepted without evidence");
    }
}

void guards() {
    Weights w{};
    Examples data{{{1, 2}, swapBoth, 0, 2, 1}};
    auto fit = [&](size_t width, float l2, float cap) { Rule::fit(data, w, width, l2, cap); };
    rejects([&] { fit(6, .02f, 1); }, "bad output count");
    rejects([&] { fit(3, .02f, 1); }, "compared excluded outputs");
    rejects([&] { Rule::fit(data, {}, 4, .02f, 1); }, "missing ordinary step");
    for (float bad : {NAN, INFINITY, -1.f}) {
        rejects([&] { fit(4, bad, 1); }, "invalid regularization");
        rejects([&] { fit(4, .02f, bad); }, "invalid cap");
    }
    auto attempt = [&] { fit(4, .02f, 1); };
    data[0].proposal = 3;
    rejects(attempt, "invalid payoff");
    data[0].proposal = 0;
    for (auto *v : {&w[9], &data[0].hidden[1], &data[0].difference[2]}) {
        float saved = *v;
        *v = NAN;
        rejects(attempt, "nonfinite on a tie");
        *v = saved;
    }
    data[0].difference[2] = 0;
    rejects(attempt, "unpaired command");
}
} // namespace

int main() try {
    fitAndClip();
    separation();
    guards();
    std::cout << "Cross-fitted readout updates, clipping, fold isolation and input checks passed.\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
