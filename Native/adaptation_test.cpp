// Test the contextual controller without a game, recorded traces or network checkpoints.
#include "adaptation.hpp"
#include <cstdlib>
using namespace sb;

namespace {
using Study = StudyAdaptation<3>;
using History = Study::History;
using Inputs = array<float, Study::d>;

Inputs encode(const History &h, Evidence kind) {
    Inputs x;
    x.fill(999.f);
    h.encode(x.data(), kind);
    return x;
}

void layout() {
    Summarizer<3> dense, strided;
    for (auto v : {array{-5.f, 1.f, 7.f}, array{-1.f, -1.f, 7.f}}) {
        float packed[] = {99, v[0], 98, 97, v[1], 96, 95, v[2]};
        dense.observe(v.data(), 1);
        strided.observe(packed + 1, 3);
    }
    auto first = strided.finish(0, 1);
    const array<float, 12> expected{-3, 0, 7, 2, 1, 0, 2, 1, 0, -1, 1, 7};
    require(first.arm == 0 && first.turns == 2 && first.outcome == 1 && first.signal == expected &&
                dense.finish(0, 1).signal == expected,
            "unexpected strided statistics");
    auto second = dense.finish(1, -1);
    second.signal.fill(0);
    second.turns = 6;
    auto third = second;
    third.arm = 0;
    third.outcome = 0;
    History h, opposite;
    for (auto row : {first, second, third}) {
        h.add(row);
        row.arm ^= 1;
        opposite.add(row);
    }
    auto all = encode(h, Evidence::All), results = encode(h, Evidence::Feedback),
         observations = encode(h, Evidence::Perception);
    for (int j = 0; j < Study::d; ++j) {
        int i = j % History::stride;
        bool left = j < History::stride;
        float answer;
        if (i < History::channels)
            answer = left ? expected[i] / 2 : 0;
        else if (i == History::channels)
            answer = left ? 4 : 6;
        else if (i == History::channels + 1)
            answer = left ? .5f : -1.f;
        else
            answer = left ? 2 : 1;
        require(all[j] == answer && results[j] == (i <= History::channels ? 0 : answer) &&
                    observations[j] == (i == History::channels + 1 ? 0 : answer),
                "evidence isolation failed");
    }
    for (auto kind : {Evidence::All, Evidence::Feedback, Evidence::Perception}) {
        auto x = encode(h, kind);
        std::rotate(x.begin(), x.begin() + History::stride, x.end());
        require(x == encode(opposite, kind), "swapping arms must swap only their feature blocks");
    }
    h = {};
    require(encode(h, Evidence::All) == Inputs{}, "reset left history behind");
}

void chronology() {
    Study::Samples seen, swapped;
    for (int i = 0; i < 2; i++) {
        array<Study::Row, 2> game{{{i, i, 3, {}}, {1 - i, 1, 8, {}}}};
        game[0].signal[1] = 10.f + i;
        game[1].signal.fill(-42.f);
        seen.ingest(game, Evidence::All);
        History h;
        h.add(game[0]);
        auto onlyFirst = encode(h, Evidence::All);
        require(std::equal(onlyFirst.begin(), onlyFirst.end(), seen.x.begin() + i * Study::d),
                "future or previous-match information leaked");
        for (auto &row : game)
            row.arm ^= 1;
        swapped.ingest(game, Evidence::All);
    }
    require(seen.y == vector<float>{1, -1} && swapped.y == vector<float>{-1, 1} && seen.prior == 1 &&
                swapped.prior == -1 && seen.episodes == 2,
            "contrast sign changed");
    Study::Samples partial;
    array<Study::Row, 3> game{{{0, 1, 10, {3}}, {1, -1, 14, {7}}, {0, -1, 12, {-5}}}};
    partial.ingest(game, Evidence::All, true);
    require(partial.y == vector<float>{-1, 1, 1, 1}, "prefix targets changed");
    for (int k = 1; k < 4; k++) {
        History expected;
        if (k != 3)
            expected.add(game[0]);
        if (k != 2)
            expected.add(game[1]);
        auto x = encode(expected, Evidence::All);
        require(std::equal(x.begin(), x.end(), partial.x.begin() + k * Study::d), "invalid masked history");
    }
}

// A tie gives a noisy observation. On the next segment the same arm wins in
// one context and loses in the other. Logged arm assignments are independent
// coins. Both signs in a pair share the same nuisance inputs and assignments.
Study::Samples games(unsigned seed, int pairs, float magnitude, Evidence mode) {
    std::mt19937 rng(seed);
    Study::Samples examples;
    for (int i = 0; i < pairs; i++) {
        int opener = rng() % 2, choice = rng() % 2;
        float noise = float(rng() % 100) / 100.f;
        for (int law : {-1, 1}) {
            Summarizer<3> cues;
            for (float offset : {-.1f, .1f}) {
                float x[] = {law * magnitude + offset, noise, float(opener)};
                cues.observe(x, 1);
            }
            array<Study::Row, 2> game{cues.finish(opener, 0), {choice, law * (2 * choice - 1), 1, {}}};
            examples.ingest(game, mode);
        }
    }
    return examples;
}

void roundTrip(const Study::Model &m) {
    auto name = (fs::temp_directory_path() / "sb-adaptation-XXXXXX").string();
    require(::mkdtemp(name.data()) != nullptr, "cannot create scratch directory");
    struct Temp {
        fs::path dir;
        ~Temp() {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    } scratch{name};
    auto path = scratch.dir / "policy.bin";
    m.save(path);
    auto restored = Study::Model::load(path);
    History h;
    h.add({1, -1, 5, {.5f, -.2f}});
    require(restored.kind == m.kind && restored.center == m.center && restored.scale == m.scale &&
                restored.estimate({}) == m.prior && restored.estimate(h) == m.estimate(h),
            "restored policy changed");
    restored.prior = std::numeric_limits<float>::quiet_NaN();
    restored.save(path);
    try {
        (void)Study::Model::load(path);
        throw std::logic_error("non-finite prior accepted");
    } catch (const std::runtime_error &) {
    }
    m.save(path);
    auto bytes = read(path);
    bytes.at(bytes.size() / 2) ^= 1;
    sb::write(path, bytes);
    try {
        (void)Study::Model::load(path);
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("modified policy accepted");
}

void reversal(Evidence mode) {
    auto train = games(591, 512, .65f, mode), validation = games(772, 96, .85f, mode),
         test = games(875, 128, .95f, mode);
    std::ostringstream log;
    auto m = Study::fit(train, validation, mode, 931, 28, log);
    test.normalize(m);
    auto r = Study::evaluate(m, test);
    require(m.kind == mode && m.estimate({}) == 0 && std::isfinite(r.loss), "invalid fitted policy");
    if (mode == Evidence::Feedback)
        require(std::abs(r.gain) < 1e-6 && r.loss >= .999, "masked cue influenced blind controller");
    else
        require(r.gain > .49 && r.loss < .25 && std::abs(r.fraction - .5) < .01,
                "failed contextual reversal");
    std::cout << "Evidence " << int(mode) << " held-out loss " << r.loss << " gain " << r.gain << '\n';
    roundTrip(m);
}
} // namespace
int main() try {
    layout();
    chronology();
    for (auto mode : {Evidence::All, Evidence::Feedback, Evidence::Perception})
        reversal(mode);
    std::cout << "Strided inputs, history, reversal, serialization and damage detection passed.\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
