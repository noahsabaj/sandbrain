// Joint-action PPO on three heads, including a single-choice head.
#include "policy_gradient.hpp"
namespace {
using namespace sb;
using Objective = JointRatio<6, 3>;
using Six = array<float, 6>;
const Objective policy({2, 1, 3});
constexpr uint8_t selected[]{1, 0, 2};
constexpr Six prior{.6f, .4f, 1, .35f, .4f, .25f};
Six logits(Six p) {
    for (float &v : p)
        v = std::log(v);
    return p;
}

void compare(Six p, float reward, float penalty, bool clipped) {
    const Six old = logits(prior);
    auto now = logits(p);
    auto loss = [&](const Six &input, Six &delta, Objective::Stats &stats) {
        return policy.loss(old.data(), input.data(), selected, reward, .2f, penalty, delta.data(), stats);
    };
    Objective::Stats info;
    Six direction;
    double actual = loss(now, direction, info);
    double ratio = double(p[1]) * p[5] / (prior[1] * prior[5]);
    double kl = 0;
    for (int k = 0; k < 6; k++)
        kl += prior[k] * std::log(double(prior[k]) / p[k]);
    double expected = penalty * kl - std::min(reward * ratio, reward * std::clamp(ratio, .8, 1.2));
    require(info.actions == 1 && info.clipped == int(clipped) && std::abs(info.kl - kl) < 1.e-6 &&
                std::abs(actual - expected) < 1.e-6,
            "incorrect joint command ratio or forward KL");
    for (int k = 0; k < 6; k++) {
        constexpr float h = .004f;
        auto up = now, down = now;
        up[k] += h;
        down[k] -= h;
        Six unused;
        Objective::Stats scratch;
        double plus = loss(up, unused, scratch), minus = loss(down, unused, scratch);
        require(std::abs(direction[k] - (plus - minus) / (2 * h)) < 1.e-4,
                "joint policy derivative mismatch");
        if (clipped || reward == 0)
            require(std::abs(direction[k] - penalty * (p[k] - prior[k])) < 1.e-6,
                    "clipped objective must retain only the KL derivative");
    }
}

void trainStep() {
    using Actor = Gated<2, 4, 6>;
    Actor actor, grad;
    actor.init(361);
    const Actor before = actor;
    Actor::Tape t;
    float data[]{.9f, -.8f, .1f, .4f};
    actor.forward(data, t);
    const auto old = t.logits;
    auto objective = [&](float *d) {
        Objective::Stats stats;
        return policy.loss(old.data() + 6, t.logits.data() + 6, selected, 1, .2f, .05f, d, stats);
    };
    array<float, 12> delta{};
    float start = objective(delta.data() + 6);
    actor.backward(data, t, delta, grad);
    PolicyUpdate<Actor> opt;
    opt.add(grad);
    opt.add(grad);
    opt.apply(actor, .5f, .002f, 0);
    require(actor.cell.w != before.cell.w && actor.out.b != before.out.b,
            "policy step did not reach both layers");
    for (auto *layer : {&opt.accum.cell, &opt.accum.out})
        for (auto *buffer : {&layer->w, &layer->b})
            for (float x : *buffer)
                require(x == 0, "batch carried a previous policy gradient");
    actor.forward(data, t);
    float finalLoss = objective(delta.data() + 6);
    require(std::abs(start + 1) < 1.e-6f && finalLoss < start - .001f,
            "joint command did not become more likely");
    std::cout << "Policy objective " << start << " -> " << finalLoss << '\n';
}
} // namespace
int main() try {
    // Each separate ratio crosses a clip boundary, but their product is 1.
    constexpr Six balanced{.375f, .625f, 1, .44f, .4f, .16f};
    compare(balanced, .7f, .09f, false);
    compare(balanced, 0, 1.f, false);
    // Each local ratio is inside the band. Only the joint ratio should clip.
    constexpr Six high{.54f, .46f, 1, .25f, .4625f, .2875f}, low{.652f, .348f, 1, .4f, .3825f, .2175f};
    compare(high, 1, .13f, true);
    compare(high, -1, 0, false);
    compare(low, -1, .17f, true);
    compare(low, 1, 0, false);
    // Numerical log-ratio saturation is distinct from the objective clip.
    Six unlikely{}, uniform{}, derivative{};
    unlikely[1] = -100;
    Objective::Stats stats;
    policy.loss(unlikely.data(), uniform.data(), selected, -1, .2f, 0, derivative.data(), stats);
    require(derivative == Six{} && !stats.clipped, "saturated ratio produced a gradient");
    trainStep();
    std::cout << "Joint PPO, clipping, KL and update checks passed.\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << "Policy gradient check: " << e.what() << '\n';
    return 1;
}
