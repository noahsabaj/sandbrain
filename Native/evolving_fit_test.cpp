#include "evolving_fit.hpp"
#include "test_helpers.hpp"

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;
using Fit = EvolvingFit<3, 4, 3, 3>;

struct Example {
    Fit::Net net;
    Fit::Aux aux;
    Fit::State prior{.2f, -.4f, .8f, -.7f};
    array<Fit::Input, 5> obs{
        {{.1f, -.2f, .1f}, {.4f, .7f, .2f}, {.2f, -.8f, .3f}, {.5f, .1f, .4f}, {-.1f, .3f, .9f}}};
    array<Fit::Output, 5> actions{{{1, 0, 1}, {0, 1, 1}, {1, 0, 1}, {0, 1, 1}, {1, 0, 1}}};
    Fit::Input next{-.3f, .6f, .2f};
    Example() {
        std::mt19937 rng(888);
        net.init(rng);
        // Self, cross and repeated sources. Earlier states must receive
        // gradients from every downstream destination.
        net.source = {0, 1, 2, 4, 4, 6, 3, 4, 3, 5, 3, 2};
        aux.init(351);
        for (auto &v : aux.decoder)
            v *= 19;
    }
};

void numerical() {
    Example e;
    Fit fit;
    const Fit::Sample sample{e.prior, e.obs, e.actions, e.next, 1, 0, -1.5f, 2};
    auto measure = [&] { return fit.loss(e.net, e.aux, sample); };
    auto base = fit.add(e.net, e.aux, sample);
    require(base.targets == 4, "wrong multi-step target count");
    auto diff = [&](auto &param, const float *action, const float *auxiliary) {
        int i = 0;
        for (float &value : param) {
            float initial = value;
            const float step = .003f;
            value = initial + step;
            auto plus = measure();
            value = initial - step;
            auto minus = measure();
            value = initial;
            closeEnough(action ? action[i] : 0, (plus.pair - minus.pair) / (2 * step), "paired gradient",
                        7e-5);
            closeEnough(auxiliary ? auxiliary[i] : 0, (plus.prediction - minus.prediction) / (2 * step),
                        "delta gradient", 7e-5);
            ++i;
        }
    };
    auto &p = fit.policy;
    auto &q = fit.model;
    diff(e.net.write, p.write.data(), q.write.data());
    diff(e.net.bias, p.bias.data(), q.bias.data());
    diff(e.net.gate, p.gate.data(), q.gate.data());
    diff(e.net.open, p.open.data(), q.open.data());
    diff(e.net.readout, p.readout.data(), nullptr);
    diff(e.net.intercept, p.intercept.data(), nullptr);
    diff(e.aux.mix, nullptr, q.mix.data());
    diff(e.aux.decoder, nullptr, q.decoder.data());
    auto sign = fit.loss(e.net, e.aux, {e.prior, e.obs, e.actions, e.next, 0, 1, 1.5f, 5});
    closeEnough(sign.pair, base.pair, "swapped alternatives");
    require(sign.targets == 1, "last observation missing");
    auto old = e.net;
    fit.apply(e.net, e.aux, .01f, 0, 0);
    require(old.source == e.net.source && old.gate != e.net.gate && old.readout != e.net.readout,
            "parameter path disconnected");
    require(measure().pair < base.pair, "policy moved against signed return");
    rejects([&] { fit.apply(e.net, e.aux); }, "reused stale gradients");
}

void prediction() {
    Example e;
    Fit fit;
    // Identical state, two different commands, opposite changes. Actions
    // must affect the predictor even with a one-observation prefix.
    array<Fit::Input, 1> still{};
    array<Fit::Output, 1> a{{{0, 1, 1}}}, b{{{1, 0, 1}}};
    Fit::Input up{0, .75f, 0}, down{0, -.75f, 0};
    auto original = e.net;
    double before = fit.loss(e.net, e.aux, {e.prior, still, a, up}).prediction;
    for (int i = 0; i < 90; i++) {
        auto row = fit.add(e.net, e.aux, {e.prior, still, a, up});
        closeEnough(row.persistence, .1875, "no-change baseline");
        require(row.pair == 0, "invented credit on tie");
        fit.add(e.net, e.aux, {e.prior, still, b, down});
        fit.apply(e.net, e.aux, .1f, .003f, .04f);
    }
    auto same = fit.loss(e.net, e.aux, {e.prior, still, a, up});
    auto opposite = fit.loss(e.net, e.aux, {e.prior, still, a, down});
    require(same.prediction < .01 * before && opposite.prediction > .5,
            "action-conditioned delta not learned");
    require(e.net.write != original.write && original.readout == e.net.readout &&
                e.net.intercept == original.intercept && e.net.source == original.source,
            "auxiliary update leaked into logits or disconnected");
    auto held = e.aux;
    auto old = e.net;
    Fit::Input missing{NAN, NAN, NAN};
    auto result = fit.add(e.net, e.aux, {e.prior, e.obs, e.actions, missing, 0, 2, 1, 0});
    require(!result.targets && result.prediction == 0 && result.pair > 0,
            "terminal comparison required a future");
    fit.apply(e.net, e.aux);
    require(e.aux.mix == held.mix && e.aux.decoder == held.decoder && old.readout != e.net.readout,
            "terminal model changed");
}

void guards() {
    Example e;
    Fit fit;
    auto rejectSample = [&](int a, int b, float win, int lag, const char *what) {
        rejects([&] { fit.add(e.net, e.aux, {e.prior, e.obs, e.actions, e.next, a, b, win, lag}); }, what);
    };
    rejectSample(1, 1, 1, 1, "self-comparison");
    rejectSample(0, 3, 1, 1, "oversized output index");
    rejectSample(0, 1, NAN, 1, "bad terminal outcome");
    rejectSample(0, 1, 1, 6, "invalid horizon");
    auto prev = e.prior;
    Fit::State tmp{};
    rejects([&] { e.net.step(e.obs[0], prev, &tmp, &tmp); }, "aliased training tapes");
    rejects([&] { e.net.step(e.obs[0], prev, &tmp, &prev); }, "alias overwrote state");
    require(prev == e.prior, "bad trace changed state");
    auto bad = e.obs;
    bad[3][2] = NAN;
    rejects([&] { fit.add(e.net, e.aux, {e.prior, bad, e.actions, e.next}); }, "NaN sensor");
    rejects([&] { fit.apply(e.net, e.aux); }, "invalid example populated batch");
    auto old = e.net;
    fit.add(e.net, e.aux, {e.prior, e.obs, e.actions, e.next, 2, 0, 1});
    rejects([&] { fit.apply(e.net, e.aux, .02f, .02f, -1); }, "invalid decoder step");
    require(old.intercept == e.net.intercept && old.write == e.net.write, "partial bad update");
    fit.reset();
    rejects([&] { fit.apply(e.net, e.aux); }, "reset retained batch");
}
} // namespace
int main() try {
    numerical();
    prediction();
    guards();
    std::cout << "Sparse recurrent pair credit, action-conditioned future deltas and full numerical "
                 "gradients passed.\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
