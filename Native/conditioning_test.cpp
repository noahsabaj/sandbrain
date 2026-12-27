// Synthetic targets. No Duel assets or opponent IDs enter these tests.
#include "response_fit.hpp"
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace {
using namespace sb;
using Groups = Modulation<5, 2>;
using Fit = ResponseFit<2, 2, Groups::count>;
using Head = Fit::Model;
using Memory = Head::Memory;
constexpr array<int, 2> sizes{2, 3};
constexpr float nanValue = std::numeric_limits<float>::quiet_NaN();

template <class F> void rejects(F attempt, const char *what) {
    try {
        attempt();
    } catch (const std::exception &) {
        return;
    }
    throw std::logic_error(what);
}

void modulation() {
    const array<float, 5> raw{2, -1, 5, 4, -2};
    auto y = raw;
    Groups::apply(y.data(), Groups::affine({}, sizes));
    require(y == raw, "neutral readout moved a logit");
    Groups::Values controls{1, -2, 3, 0, 1, std::log(2.f), std::log(.5f)};
    Groups::apply(y.data(), Groups::affine(controls, sizes));
    require(y == array<float, 5>{5, -4, 5.5f, 2, 0}, "incorrect action shifts or shared slopes");
    controls[5] = 32;
    controls[6] = -32;
    auto clip = Groups::affine(controls, sizes);
    require(clip[1] == std::exp(1.4f) && clip[2] == std::exp(-1.4f), "log scale escaped clipping");
    for (auto widths : {array{1, 2}, array{4, 2}, array{5, 0}})
        rejects([&] { Groups::affine(controls, widths); }, "accepted invalid partition");
    controls[0] = nanValue;
    rejects([&] { Groups::affine(controls, sizes); }, "accepted NaN logit shift");
}

// Two coordinates are perfectly anticorrelated between halves of each game.
// The independent stable signal must survive deflation of that stronger mode.
void deflation() {
    array<Head::Input, 4> a{}, b{};
    for (int i = 0; i < 4; i++) {
        a[i][0] = a[i][1] = i % 2 ? 1.f : -1.f;
        b[i][0] = b[i][1] = -a[i][0];
        a[i][2] = b[i][2] = i < 2 ? 1.f : -1.f;
    }
    Head m;
    m.learnFeatures(a, b, 133);
    float strength = 0;
    for (auto &v : m.encoder)
        strength += std::abs(v[2]);
    require(strength > .99f && m.scale.back() == 0, "persistent direction lost to a negative eigenvalue");
    rejects([&] { m.learnFeatures(a, {}, 17); }, "unpaired features accepted");
    a[0][1] = nanValue;
    rejects([&] { m.learnFeatures(a, b, 17); }, "nonfinite features accepted");
}

// Each independent match has a persistent noisy cue and unrelated variation.
// Neither the round length nor the opening outcome reveals the right move.
struct Generator {
    std::mt19937 rng;
    explicit Generator(unsigned seed) : rng(seed) {}
    std::normal_distribution<float> normal;
    Memory opener(int sign) {
        Summarizer<2> observations;
        for (int i = 0; i < 4; i++) {
            float sample[]{.75f * sign + .3f * normal(rng), normal(rng)};
            observations.observe(sample, 1);
        }
        Memory history;
        history.add(observations.finish(0, 0));
        return history;
    }
};

Head train() {
    Generator features(1201), trial(775);
    vector<Head::Input> earlier, later;
    for (int i = 0; i < 512; i++) {
        int context = i % 2 ? 1 : -1;
        earlier.push_back(features.opener(context).mean());
        later.push_back(features.opener(context).mean());
    }
    Head model;
    model.learnFeatures(earlier, later, 844);
    Fit fit;
    for (int i = 0; i < 4096; i++) {
        int sign = i % 2 ? 1 : -1;
        auto history = trial.opener(sign);
        Head::Output noise{};
        for (auto &x : noise)
            x = trial.normal(trial.rng);
        // Independent Gaussian perturbations choose a move. Its reward reverses
        // with the hidden context. Fit sees only the old trace, noise and reward.
        int outcome = noise[0] > noise[1] ? sign : -sign;
        fit.add(model, history, noise, float(outcome));
    }
    Head::Output rates{1, 1, 0, 0, 0, 0, 0};
    fit.improve(model, rates, .1f);
    for (float v : model.bias)
        require(std::isfinite(v), "bias is not finite");
    require(model.bias[2] == 0 && model.weights[0][2] == 0, "frozen parameter changed");
    rejects([&] { fit.add(model, {}, rates, nanValue); }, "accepted invalid reward");
    rejects([&] { fit.improve(model, rates, 0); }, "accepted zero regularization");
    rates[1] = nanValue;
    rejects([&] { fit.add(model, {}, rates, 1); }, "accepted invalid exploration");
    rejects([&] { fit.improve(model, rates, 1.f); }, "accepted broken rate");
    return model;
}
void heldOut(const Head &model) {
    Generator test(8128);
    int hits = 0;
    double gain = 0;
    for (int i = 0; i < 512; i++) {
        int sign = i % 2 ? 1 : -1;
        auto h = test.opener(sign);
        auto y = model(h);
        require(model(h, 0) == model.bias, "masked history changed prediction");
        array<float, 5> logits{};
        Groups::apply(logits.data(), Groups::affine(y, sizes));
        float advantage = (logits[0] - logits[1]) * sign;
        hits += advantage > 0;
        gain += std::tanh(.5f * advantage);
    }
    require(hits >= 490 && gain / 512 > .25, "unseen context failed to reverse the action preference");
    std::cout << hits << "/512 held-out choices correct, expected reward " << gain / 512
              << " vs 0 without context\n";
}
void chronology(const Head &model) {
    Memory history;
    Fit rows;
    const Segment<2> one{0, -1, 4, {2}}, two{1, 1, 10, {-8}};
    history.add(one);
    rows.add(model, history, {}, 1);
    const auto snapshot = rows.x;
    history.add(two);
    rows.add(model, history, {}, -1);
    auto x = history.mean();
    require(x[0] == -3 && x[8] == 7 && x[9] == 0 && history.size == 2, "incorrect trace reduction");
    require(std::equal(snapshot.begin(), snapshot.end(), rows.x.begin()),
            "future outcome modified earlier input");
    history = {};
    require(model(history) == model.bias && model.encode(history) == Head::Hidden{},
            "new match inherited state");
    rows.add(model, history, {}, -1);
    require(rows.x[2 * Fit::width] == 1 && std::all_of(rows.x.begin() + 2 * Fit::width + 1, rows.x.end(),
                                                       [](float v) { return v == 0; }),
            "unexpected context at first decision");
    history.add(one);
    Fit clean;
    clean.add(model, history, {}, -1);
    require(clean.x == snapshot, "target changed predictor inputs");
    rejects([&] { history.add({0, 0, 0, {}}); }, "empty experience accepted");
    rejects([&] { history.add({0, 1, 3, {nanValue}}); }, "invalid sensor accepted");
    require(history.size == 1, "rejected samples changed history");
}
void files(const Head &model) {
    string temp = (fs::temp_directory_path() / "conditional.XXXXXX").string();
    int fd = mkstemp(temp.data());
    require(fd >= 0, "cannot open temporary file");
    close(fd);
    struct Cleanup {
        string path;
        ~Cleanup() { std::remove(path.c_str()); }
    } guard{temp};
    model.save(temp);
    Head copy = Head::load(temp);
    require(copy.center == model.center && copy.scale == model.scale && copy.bias == model.bias &&
                copy.encoder == model.encoder && copy.weights == model.weights,
            "conditional parameters changed on disk");
    rejects([&] { ConditionalHead<2, 3, 7>::load(temp); }, "loaded incompatible head");
    string bytes = read(temp);
    auto invalid = [&](const string &data) {
        sb::write(temp, data);
        rejects([&] { Head::load(temp); }, "accepted invalid checkpoint");
    };
    invalid(bytes.substr(1));
    bytes.back() ^= 1;
    invalid(bytes);
    // Recompute a valid checksum for malformed model contents. Check semantic
    // validation independently from corruption detection.
    bytes.resize(bytes.size() - 64);
    std::memcpy(bytes.data() + bytes.size() - sizeof(Head) + offsetof(Head, bias), &nanValue, sizeof(float));
    invalid(bytes + sb::hash(bytes));
}
} // namespace

int main() try {
    modulation();
    deflation();
    auto fitted = train();
    heldOut(fitted);
    chronology(fitted);
    files(fitted);
    std::cout << "Conditional policy tests passed.\n";
    return 0;
} catch (const std::exception &problem) {
    std::cerr << "Conditional policy: " << problem.what() << '\n';
    return 1;
}
