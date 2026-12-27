// Synthetic fair coin with a readable state. The action never biases the coin,
// so which single branch was opened has an exact, independently known value.
#include "thinking.hpp"
#include "test_helpers.hpp"
#include <map>
namespace {
using namespace sb;
using test::closeEnough;
using test::rejects;

struct Coin {
    using State = array<float, 2>;
    using Action = array<float, 1>;
    static constexpr int terminal = 2;
    struct Belief {
        State h{};
        array<float, 3> s{};
    };
    static float logit(const float *, const Action &) { return 0; }
    static float predict(const float *, const Action &, float sign) { return sign; }
    void observe(Belief &b, const Action &a, float sign) const { b.h = {a[0], b.h[1] * 2 + sign}; }
};

struct FirstTwo {
    int wins = 0, losses = 0;
    bool advance(int side, float &score) {
        score = float(side == 1);
        return ++(side > 0 ? wins : losses) == 2;
    }
    auto progress() const { return std::pair{wins * .5f, losses * .5f}; }
};

using Gate = Stopping<Coin, 2>;
using Study = ValueOfThought<Gate>;
using Plan = Study::Plan;
using Entry = Study::Decision;
using Trial = Study::Trial;

bool same(const Plan &a, const Plan &b) {
    return a.choice == b.choice && a.nodes == b.nodes && a.value == b.value && a.neutral == b.neutral &&
           a.immediate == b.immediate;
}
struct Lab {
    Coin coin;
    Gate gate;
    Coin::Belief root;
    FirstTwo board;
    Study::Search search{coin, 3, 1.f, true};
    using Key = std::pair<int, unsigned>;
    std::map<Key, Entry> dictionary;
    Gate::Trace stats;

    Plan run(Gate::Site flip = {-1, 0}) {
        dictionary.clear();
        return gate.controlled(search, root, board, 3, stats, [&](Gate::Site site, const Gate::Features &x) {
            auto raw = gate.raw(x);
            auto key = Key{site.proposal, site.path};
            require(dictionary.emplace(key, Entry{site, x, raw}).second, "repeated site");
            return flip == site ? (raw > 0 ? -1.f : 1.f) : raw;
        });
    }
    Plan replay(const Entry &e, bool go) const { return Study::force(gate, search, root, board, 3, e, go); }
    template <class Accept> Study::Intervention sample(int tries, Accept predicate) const {
        std::mt19937 random(12439);
        return Study::sample(gate, search, root, board, 3, random, tries, predicate);
    }
};

void sites() {
    Lab lab;
    auto stop = lab.run();
    require(stop.value == .5f && stop.nodes == 4 && lab.dictionary.size() == 8, "closed reference");
    auto right = lab.dictionary.at({1, 3});
    // One positive-probe win now sees another flip. Chance of ultimate
    // success is 3/4 on that branch and 1/2 on its sibling.
    auto plus = lab.replay(right, true);
    require(plus.choice[0] == 1 && plus.value == .625f && plus.neutral == .5f && plus.nodes == 5,
            "incorrect single open");
    require(same(plus, lab.run(right.site)) && lab.dictionary.size() == 9 && lab.stats.onlyWin == 1,
            "extra intervention");
    closeEnough(lab.dictionary.at({3, 2}).x[0], std::tanh(55. * .125),
                "joint regenerated from corrected slope");
    auto descendant = lab.dictionary.at({1, 6});
    require(descendant.x[1] == 1.f && descendant.x[Gate::memory + 3] == -1, "win/loss prefix");
    rejects([&] { lab.replay(descendant, true); }, "forced a descendant beneath a closed parent");
    auto invalid = right;
    invalid.x[0] = .75f;
    rejects([&] { lab.replay(invalid, false); }, "accepted a stale prefix");
    for (auto site : {Gate::Site{-1, 3}, Gate::Site{4, 2}, Gate::Site{0, 1}, Gate::Site{0, 0}}) {
        invalid = right;
        invalid.site = site;
        rejects([&] { lab.replay(invalid, false); }, "accepted unknown decision address");
    }

    lab.gate.weights.back() = .25f;
    auto open = lab.run();
    require(open.nodes == 20 && open.value == .5f && lab.dictionary.size() == 16, "complete race");
    auto full = lab.dictionary;
    for (int proposal = 0; proposal < 4; proposal++) {
        auto entry = [&](unsigned path) { return full.at({proposal, path}); };
        for (auto path : {2u, 3u, 5u, 6u}) {
            auto e = entry(path);
            require(same(lab.replay(e, true), open), "forcing reference changed plan");
            auto toggled = lab.replay(e, false);
            auto direct = lab.run(e.site);
            require(same(toggled, direct) && toggled.nodes == 20 - (path >= 4 ? 1 : 2), "wrong site toggled");
            // A direct cut removes only the reachable descendants of its own probe.
            for (const auto &[key, record] : full) {
                bool pruned = key.first == proposal && key.second / 2 == path;
                require(lab.dictionary.contains(key) != pruned, "unrelated branch pruned");
                if (!pruned && key.first != 3)
                    require(lab.dictionary.at(key).x == record.x, "sibling or ancestor state changed");
            }
        }
        for (auto ended : {4u, 7u}) {
            auto e = entry(2);
            e.site.path = ended;
            rejects([&] { lab.replay(e, true); }, "terminal node exposed as opportunity");
        }
    }
    require(lab.root.h == Coin::State{} && lab.board.wins == 0 && lab.board.losses == 0,
            "real state mutated");
}

void sampling() {
    Lab lab;
    for (float bias : {-.25f, 0.f, .1f}) {
        lab.gate.weights.back() = bias;
        Gate::Trace trace;
        auto reference = lab.gate.decide(lab.search, lab.root, lab.board, 3, trace);
        auto any = [](const auto &, const auto &) { return true; };
        auto first = lab.sample(1, any);
        int calls = 0;
        auto fallback = lab.sample(99, [&](const auto &, const auto &) {
            ++calls;
            return false;
        });
        require(calls == (bias > 0 ? 16 : 8) && first.at.site == fallback.at.site &&
                    same(first.stop, fallback.stop) && same(first.go, fallback.go),
                "failed sampling fallback");
        int accepted = 0;
        auto switcher = lab.sample(30, [&](const auto &a, const auto &b) {
            if (a != b) {
                accepted++;
                return true;
            }
            return false;
        });
        require(accepted == 1 && switcher.stop.choice != switcher.go.choice && switcher.additional() > 0,
                "missing action-changing intervention");
        require(same(bias > 0 ? switcher.go : switcher.stop, reference) && switcher.at.prior == bias,
                "reference arm orientation");
        require(same(lab.replay(switcher.at, false), switcher.stop) &&
                    same(lab.replay(switcher.at, true), switcher.go),
                "sampled decisions not replayable");
    }
    auto refuse = [&] { lab.sample(0, [](auto, auto) { return true; }); };
    rejects(refuse, "empty attempts");
    lab.board = {1, 1};
    rejects([&] { lab.sample(2, [](auto, auto) { return true; }); }, "all-terminal race");
    for (float bad : {NAN, INFINITY, -INFINITY}) {
        rejects(
            [&] {
                lab.gate.controlled(lab.search, lab.root, FirstTwo{}, 3, lab.stats,
                                    [&](auto, const auto &) { return bad; });
            },
            "nonfinite custom gate");
    }
}

// Independent double-precision reference. Hidden units and output weights
// use explicit offsets to check both parameter layout and policy gradient.
static_assert(Gate::count == 23);
double objective(const vector<double> &w, const Trial &trial, double price, double trust, double scale) {
    auto hidden = [&](int offset) {
        double v = 0;
        for (int j = 0; j < 10; j++)
            v += w[offset + j] * trial.x[j];
        return std::tanh(v);
    };
    double y = w[22] + w[20] * hidden(0) + w[21] * hidden(10);
    double p = 1. / (1. + std::exp(-y));
    double penalty = trial.reference * std::log(p) + (1. - trial.reference) * std::log(1. - p);
    return scale * (p * (price * trial.work - trial.gap) - trust * penalty);
}
void derivative() {
    Gate model;
    for (int j = 0; j < 23; j++)
        model.weights[j] = float(.38 * std::sin(j + .5));
    const vector<double> base(model.weights.begin(), model.weights.end());
    vector<float> accumulated(23, .013f);
    int checks = 0;
    double worst = 0;
    for (auto [cost, trust, scale, work, gap] :
         {std::tuple{.0f, .0f, 1.f, 3, .5f}, std::tuple{.03125f, .2f, 2.f, 7, -.25f},
          std::tuple{.125f, 1.2f, .75f, -2, .0f}, std::tuple{.0f, .9f, 1.3f, 0, .0f}}) {
        Trial t{{.3f, -.75f, .6f, -.45f, .2f, -.7f, .8f, .9f, -1.f, .4f}, .23f, gap, work};
        auto before = accumulated;
        auto value = Study::gradient(model, t, cost, trust, accumulated, scale);
        auto loss = [&](const vector<double> &q) { return objective(q, t, cost, trust, scale); };
        closeEnough(value, loss(base), "gate risk");
        constexpr double delta = .00001;
        for (int i = 0; i < 23; i++) {
            auto perturb = base;
            perturb[i] += delta;
            double plus = loss(perturb);
            perturb[i] -= 2 * delta;
            double numeric = (plus - loss(perturb)) / (2 * delta);
            double measured = double(accumulated[i]) - before[i];
            worst = std::max(worst, std::abs(numeric - measured));
            closeEnough(measured, numeric, "intervention derivative " + std::to_string(i), 4e-7);
            ++checks;
        }
    }
    require(std::equal(base.begin(), base.end(), model.weights.begin()), "gradient mutated policy");
    std::cout << checks << " policy derivatives, max error " << worst << '\n';
}

void incentives() {
    // With zero features and initial weights only the output bias can move.
    // At p=.5, a .25 payoff gain pays for exactly two units at .125 each.
    auto update = [](float price, int work, float prior) {
        Gate g;
        Trial t{{}, prior, .25f, work};
        vector<float> v(Gate::count);
        auto loss = Study::gradient(g, t, price, .5f, v);
        closeEnough(v.back(), .5 * (.5 - prior) - .25 * (.25 - work * price), "bias update");
        g.weights.back() -= v.back();
        if (v.back() != 0)
            require(Study::gradient(g, t, price, .5f, v) < loss, "gradient step worsened gate objective");
        return g.raw(t.x);
    };
    require(update(0, 2, .5f) > 0 && update(.125f, 2, .5f) == 0 && update(.25f, 2, .5f) < 0,
            "computation price did not reverse choice");
    require(update(.25f, -2, .5f) > update(0, 2, .5f), "saved work must increase gain");
    require(update(.125f, 2, .1f) < 0 && update(.125f, 2, .9f) > 0, "trust term must restore prior");

    Gate g;
    Trial t{{}, .5f, .25f, 2};
    vector<float> v(Gate::count);
    auto invalid = [&](Trial sample, float cost, float trust, float scale) {
        rejects([&] { Study::gradient(g, sample, cost, trust, v, scale); }, "malformed thinking trial");
    };
    for (float x : {-1.f, NAN, INFINITY}) {
        invalid(t, x, 0, 1);
        invalid(t, 0, x, 1);
        invalid(t, 0, 0, x);
    }
    invalid(t, 0, 0, 0);
    for (float x : {1.01f, -1.01f, NAN}) {
        auto broken = t;
        broken.gap = x;
        invalid(broken, 0, 0, 1);
        broken = t;
        broken.reference = x;
        invalid(broken, 0, 0, 1);
    }
    auto malformed = t;
    malformed.x[2] = NAN;
    invalid(malformed, 0, 0, 1);
    invalid(t, std::numeric_limits<float>::max(), 0, 1);
    rejects([&] { Study::gradient(g, t, 0, 0, span(v).first(22)); }, "truncated derivative buffer");
    rejects([&] { Study::gradient(g, t, 0, 0, g.weights); }, "overlapping gate weights");
    require(g.weights == v && v == vector<float>(23), "bad trial modified gate or accumulated derivatives");
    for (float z : {-1000.f, 1000.f}) {
        g.weights.back() = z;
        require(std::isfinite(Study::gradient(g, t, 0, 1, v)), "saturated gate lost finite loss");
    }
}
} // namespace
int main() try {
    sites();
    sampling();
    derivative();
    incentives();
    std::cout << "Intervention addresses, causal replay, costs and policy update checks passed.\n";
} catch (const std::exception &e) {
    std::cerr << "thinking test: " << e.what() << '\n';
    return 1;
}
