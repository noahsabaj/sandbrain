#include "evolving.hpp"
#include "test_helpers.hpp"
#include <cstdlib>

namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;

// Crossed recurrent inputs and a second edge per unit from the sensor bank.
void simultaneous() {
    using Pair = Evolving<3, 2, 3, 2>;
    Pair n;
    n.source = {4, 3, 0, 2};
    n.write = {1.25f, -.75f, -.5f, .6f};
    n.gate = {-.3f, .9f, .5f, -.2f};
    n.bias = {.1f, -.5f};
    n.open = {.4f, -.2f};
    n.readout = {1, 0, .7f, 0, 1, -2};
    n.intercept = {0, 0, .25f};
    Pair::State h{.8f, -.25f}, plain = h, writes{};
    rejects([&] { n.step(array{1.f, 0.f, 0.f}, h, &h); }, "allowed gate trace to overwrite memory");
    require(h == plain, "trace validation changed state");
    double a = h[0], b = h[1];
    for (float v : {.5f, -.75f, .1f, 0.f}) {
        array<float, 3> sensors{v, 0, -.5f};
        double left = 1 / (1 + std::exp(-(.4 - .3 * b + .5 * v)));
        double right = 1 / (1 + std::exp(-(-.2 + .9 * a + .1)));
        double nextA = a + left * (std::tanh(.1 + 1.25 * b - .5 * v) - a);
        double nextB = b + right * (std::tanh(-.5 - .75 * a - .3) - b);
        auto out = n.step(sensors, h, &writes);
        require(out == n.step(sensors, plain) && h == plain, "recording writes changed the policy");
        closeEnough(writes[0], left, "left write rate");
        closeEnough(writes[1], right, "right write rate");
        closeEnough(out[0], nextA, "left cell");
        closeEnough(out[1], nextB, "right cell");
        closeEnough(out[2], .25 + .7 * nextA - 2 * nextB, "readout of updated state");
        a = nextA;
        b = nextB;
    }
}

void retention() {
    using Unit = Evolving<2, 1, 1, 2>;
    Unit n;
    n.source = {0, 1};
    n.write[0] = n.readout[0] = 1;
    n.gate[1] = 10;
    Unit::State h{};
    double stored = n.step(array{1.f, 1.f}, h)[0];
    closeEnough(stored, std::tanh(1.) / (1 + std::exp(-10.)), "initial cue");
    for (int i = 0; i < 4096; ++i)
        n.step(array{0.f, -1.f}, h);
    closeEnough(h[0], stored * std::pow(1 / (1 + std::exp(-10.)), 4096), "slow decay", 1.e-5);
    require(n.step(array{-1.f, 1.f}, h)[0] < -.75f, "new cue did not replace old memory");
    h = {};
    closeEnough(n.step(array{0.f, -1.f}, h)[0], 0, "old state survived reset");
}

using Net = Evolving<4, 7, 3, 5>;
bool same(const Net &a, const Net &b) {
    return a.source == b.source && a.write == b.write && a.gate == b.gate && a.bias == b.bias &&
           a.open == b.open && a.readout == b.readout && a.intercept == b.intercept;
}

Net mutations() {
    std::mt19937 first(915), again(915);
    Net n, replay;
    n.init(first);
    replay.init(again);
    require(same(n, replay), "unrepeatable initialization");
    n.mutate(first, .3f, .75f, .5f);
    replay.mutate(again, .3f, .75f, .5f);
    require(same(n, replay), "same stream produced different edits");
    n.mutate(first, 0, 1, 0);
    require(same(n, replay), "mutation with zero probabilities");
    n.mutate(first, 0, 1, 1);
    n.validate();
    require(n.source != replay.source, "no source edges changed");
    replay.source = n.source;
    require(same(n, replay), "rewiring changed coefficients");
    n.mutate(first, 1, 100, 0);
    require(n.source == replay.source, "weight mutation rewired graph");
    auto check = [](const auto &x, const auto &y) {
        require(x != y && std::all_of(x.begin(), x.end(), [](float v) { return std::abs(v) <= 12; }),
                "unchanged or unbounded parameters");
    };
    check(n.write, replay.write);
    check(n.gate, replay.gate);
    check(n.bias, replay.bias);
    check(n.open, replay.open);
    check(n.readout, replay.readout);
    check(n.intercept, replay.intercept);
    for (float bad : {-.1f, 1.01f, NAN, INFINITY}) {
        rejects([&] { n.mutate(first, bad, 1, .5f); }, "accepted invalid edit probability");
        rejects([&] { n.mutate(first, .5f, 1, bad); }, "accepted invalid reroute probability");
        if (!(bad >= 0 && std::isfinite(bad)))
            rejects([&] { n.mutate(first, .5f, bad, .5f); }, "accepted invalid edit scale");
    }
    return replay;
}

void checkpoints(const Net &n) {
    test::TemporaryFile file;
    const auto &name = file.path;
    n.save(name);
    require(same(Net::load(name), n), "checkpoint changed graph or coefficients");
    rejects([&] { Evolving<5, 7, 3, 5>::load(name); }, "accepted different sensor count with same byte size");
    auto bytes = read(name);
    auto invalid = [&](const string &data) {
        sb::write(name, data);
        rejects([&] { Net::load(name); }, "invalid checkpoint loaded");
    };
    invalid(bytes.substr(0, bytes.size() - 1));
    bytes[bytes.size() / 2] ^= 1;
    invalid(bytes);
    // A valid checksum alone must not admit an illegal source or a nonfinite weight.
    auto malformed = [&](const Net &bad) {
        rejects([&] { bad.save(name); }, "saved invalid circuit");
        auto payload = Net::header();
        payload.append(reinterpret_cast<const char *>(&bad), sizeof bad);
        invalid(payload + hash(payload));
    };
    auto bad = n;
    bad.source.back() = 4 + 7;
    malformed(bad);
    auto nonfinite = [&](auto field) {
        auto broken = n;
        (broken.*field).back() = NAN;
        malformed(broken);
    };
    nonfinite(&Net::write);
    nonfinite(&Net::gate);
    nonfinite(&Net::bias);
    nonfinite(&Net::open);
    nonfinite(&Net::readout);
    nonfinite(&Net::intercept);
}
} // namespace

int main() try {
    simultaneous();
    retention();
    checkpoints(mutations());
    std::cout << "Synchronous recurrence, retention, graph edits and checkpoint validation passed.\n";
} catch (const std::exception &e) {
    std::cerr << "evolving test: " << e.what() << '\n';
    return 1;
}
