#include "trajectory.hpp"
#include <iostream>
using namespace sbx;
int main() try {
    auto net = std::make_unique<Weights>(), g = std::make_unique<Weights>();
    initialize(*net, 4927);
    int bins[] = {0, 3, 6, 10};
    HeadLayout layout = HeadLayout::make(bins);
    Estimator t;
    Frame f{};
    for (int i = 0; i < 72; i++) {
        for (int j = 0; j < Pixels; j++)
            f.pix[j] = mixBits(1 + i * Pixels + j);
        for (int j = 0; j < Samples * 2; j++)
            f.pcm[j] = sbx::normal(i + 6, j) * .22f;
        for (int j = 0; j < Aux; j++)
            f.hud[j] = randPair(i, j);
        t.observe(*net, f, layout, MatchOnly, 834 + i);
        auto &d = t.steps.back();
        d.target.roundResult = i < 34 ? -1 : 1;
        d.target.matchResult = 1;
        d.target.factor = i == 71 ? 1 : 0;
    }
    Tape tape;
    auto first = tape.backward(*net, t, *g, layout, {MatchOnly, .2f, 0, 1}, 1);
    for (int j = 0; j < BranchWidth; j++)
        require(tape.delta.back().y[j] == 0, "round head leaked");
    auto objective = [&]() {
        t.replay(*net);
        double loss = 0;
        for (int j = 0; j < Heads; j++)
            loss += double(t.predictions.back().y[j]) * tape.delta.back().y[j];
        return loss;
    };
    // Check each weight block using the strongest finite-difference direction
    // in the block and verify that the final output really crosses a boundary.
    double worst = 0;
    auto test = [&](float &param, float grad) {
        float old = param;
        constexpr float h = .001f;
        param = old + h;
        double plus = objective();
        param = old - h;
        double minus = objective();
        param = old;
        double numeric = (plus - minus) / (2 * h);
        worst = std::max(worst, std::abs(numeric - grad));
        require(std::abs(numeric - grad) < .0005 + .005 * std::abs(grad),
                "backprop mismatch " + std::to_string(numeric) + " " + std::to_string(grad));
    };
    int ends[] = {
        0,          OffsetSound, OffsetInput, OffsetInput + Inputs * GateRows, OffsetAction, OffsetForecast,
        OffsetBias, OffsetY,     Parameters};
    auto biggest = [](const float *v, int n) {
        return int(std::max_element(v, v + n, [](float a, float b) { return mag(a) < mag(b); }) - v);
    };
    for (int z = 0; z < 8; z++) {
        if (ends[z] == OffsetForecast)
            continue;
        int ix = ends[z] + biggest(g->data + ends[z], ends[z + 1] - ends[z]);
        test(net->data[ix], g->data[ix]);
    }
    int h = biggest(first.h, Hidden);
    require(mag(first.h[h]) > 1e-5f, "no long-term gradient");
    test(t.prior.h[h], first.h[h]);
    int a = biggest(tape.dx[0].x + Visual + Auditory, Aux);
    float early = tape.dx[0].x[Visual + Auditory + a];
    require(mag(early) > 1e-6f, "no feedback to early observation");
    test(t.steps[0].frame.hud[a], early);
    t.replay(*net);
    const auto initial = t.predictions.back();
    std::fill_n(g->data, Parameters, 0);
    tape.backward(*net, t, *g, layout, {RoundOnly, .2f, .25f, 1}, 4);
    for (int j = 0; j < BranchWidth; j++)
        require(tape.delta.back().y[j + BranchWidth] == 0, "match head leaked");
    auto opt = std::make_unique<Optimizer>();
    float norm = opt->apply(*net, *g, 1, .001f);
    t.replay(*net);
    require(norm > 0 && std::memcmp(&initial, &t.predictions.back(), sizeof(initial)), "ineffective update");
    std::cout << "gradient max error " << worst << ", final decision to first input " << early
              << ", first state " << first.h[h] << ", norm " << norm << '\n';
} catch (std::exception &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
