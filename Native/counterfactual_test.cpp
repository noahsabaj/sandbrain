// Synthetic matched interventions. No training files or simulator required.
#include "counterfactual.hpp"
namespace {
using namespace sb;
using Fit = Counterfactual<3, 6, 3>;
const Fit fit({3, 2, 1});
constexpr Fit::Command a{2, 0, 0}, b{0, 0, 0};
Fit::Scores predict(const Fit::Weights &w, const Fit::State &s, Fit::Scores initial = {}) {
    Fit::apply(w, s, initial.data());
    return initial;
}
void contributions() {
    auto y = fit.preference(a, b, 2);
    require(y == Fit::Scores{-2, 0, 2, 0, 0, 0} && fit.preference(b, a, -2) == y,
            "incorrect paired contrast");
    require(fit.preference(a, a, 2) == Fit::Scores{} && fit.preference(a, b, 0) == Fit::Scores{},
            "same command or tied return supplied credit");
    auto reversed = fit.preference(b, a, 2);
    for (int i = 0; i < 6; i++)
        require(reversed[i] == -y[i], "reversing a pair did not negate credit");
    Fit::Scores scores{0, 0, std::log(2.f), 0, std::log(3.f), 2};
    auto credited = fit.credit(scores, a, 2);
    const Fit::Scores correct{-.5f, -.5f, 1, 1.5f, -1.5f, 0};
    for (int i = 0; i < 6; i++)
        require(std::abs(credited[i] - correct[i]) < 1.e-6f, "unexpected policy gradient");
}

void response() {
    // A shared offset in every observation should not encode a constant preference.
    Fit::Normal left, right;
    for (int sign : {-1, 1})
        for (int step = 1; step <= 5; step++) {
            auto &group = sign < 0 ? left : right;
            group.add({float(sign * step), 2, 0}, fit.preference(a, b, sign == 1 ? 2.f : -1.f), step);
        }
    left.merge(right);
    auto w = left.fit(.05, .2, true);
    Fit::Scores prior{1, -2, .5f, 2, 5, 1};
    require(predict(w, {}, prior) == prior, "zero carry changed actor logits");
    for (auto v : predict(w, {0, 2, 0}))
        require(std::abs(v) < 1.e-6f, "nonzero change at the mean state");
    for (float x : {-.35f, .35f}) {
        auto q = predict(w, {x, 2, 0});
        require(x * (q[2] - q[0]) > 0 && q[1] == 0 && q[3] == 0 && q[4] == 0 && q[5] == 0,
                "hidden context reversal failed");
    }
    double sum = 0;
    for (int j = -5; j <= 5; j++)
        for (double v : predict(w, {float(j), 2, 0}))
            sum += std::abs(j) * v * v;
    require(left.mass == 30 && std::abs(std::sqrt(sum / (6 * left.mass)) - .2) < 1.e-6,
            "weighted RMS mismatch");
    require(left.fit(.05, 0) == Fit::Weights{}, "zero response scale should disable correction");
}

void damping() {
    Fit::Normal n;
    n.add({2, 0, 0}, fit.preference(a, b, 1));
    n.add({0, 1, 0}, fit.preference(a, b, 1));
    n.add({0, 0, 0}, fit.preference(a, b, 2), 0);
    // trace/width = 5/3. RMS normalization cancels from the coefficient ratio.
    for (double d : {.01, 1., 7.}) {
        auto w = n.fit(d, .7);
        double ridge = d * 5 / 3;
        require(std::abs(w[0] / w[1] - 2 * (1 + ridge) / (4 + ridge)) < 1.e-6, "incorrect ridge rescaling");
    }
    Fit::Normal blank;
    blank.add({}, fit.preference(a, b, 1));
    require(blank.fit(.2, .8) == Fit::Weights{}, "constant zero memory yielded a correction");
}

void rejects(auto test) {
    try {
        test();
    } catch (const std::invalid_argument &) {
        return;
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("accepted invalid counterfactual input");
}
void validation() {
    require(std::abs(Fit::advantage(1, -1, -1, 1, .75f) - .5f) < 1e-6f &&
                Fit::advantage(0, 0, 1, 1, .5f) == 0,
            "incorrect paired return");
    rejects([] { Fit::advantage(1, 2, -1, 0, .6f); });
    rejects([] { fit.preference(a, b, NAN); });
    rejects([] { fit.credit({NAN}, a, 1); });
    rejects([] { Fit invalid({4, 2, 0}); });
    rejects([] { fit.preference(a, {1, 2, 0}, 1); });
    rejects([] { fit.credit({}, {3, 0, 0}, -1); });
    Fit::Normal n;
    rejects([&] { n.fit(.3, 1); });
    rejects([&] { n.add({}, {}, -1); });
    rejects([&] { n.add({NAN, 0, 0}, {}); });
    rejects([&] { n.add({}, {INFINITY}); });
    n.add({1, 0, 0}, {});
    require(n.mass == 1, "rejected sample changed the fit");
    rejects([&] { n.fit(0, 1); });
    rejects([&] { n.fit(.01, -1); });
    rejects([&] { n.fit(NAN, .1); });
}
void preserveInstantPolicy() {
    using Player = Gated<2, 3, 6>;
    Player net, gradient;
    net.init(735);
    gradient.init(598);
    auto before = net;
    Fit::carryOnly(gradient);
    PolicyUpdate<Player> opt;
    opt.add(gradient);
    opt.apply(net, 1, .025f, 0);
    require(net.cell.w != before.cell.w, "recurrent weights stayed fixed");
    for (float carry : {0.f, 1.f}) {
        float x[]{.8f, -.2f};
        Player::State s{carry, -carry, carry}, t = s;
        Fit::Scores y{}, z{};
        net.step(x, s, y.data());
        before.step(x, t, z.data());
        require((y == z) == (carry == 0.f), "carry-only update leaked into the instantaneous policy");
    }
}
} // namespace
int main() try {
    contributions();
    response();
    damping();
    validation();
    preserveInstantPolicy();
    std::cout << "Matched credit, neutral and centered states, reversal, damping, weighted scale and "
                 "validation passed.\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
