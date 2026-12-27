// Delayed binary recall with distractors. Only the environment knows whether
// the sampled final action was right. Training never uses the correct action.
#include <policy_gradient.hpp>
#include <chrono>
#include <iomanip>
namespace {
using namespace sb;
constexpr int inputs = 5, units = 16, choices = 2, batch = 64, updates = 320, epochs = 2;
using Agent = Gated<inputs, units, choices>;
using Policy = JointRatio<choices, 1>;
using Pair = array<float, 2>;
constexpr int testPairs = 256;
const Policy objective({choices});

struct Environment {
    std::mt19937 rng;
    explicit Environment(unsigned seed) : rng(seed) {}
    float uniform() { return float(rng() >> 8) * 0x1p-24f; }
    void episode(vector<float> &x, int minDelay, int maxDelay) {
        const int d = std::uniform_int_distribution<int>(minDelay, maxDelay)(rng);
        x.resize(inputs * (d + 2));
        for (int t = 0; t <= d + 1; t++) {
            float *at = x.data() + t * inputs;
            at[0] = t == d + 1 ? 0.f : (rng() & 1 ? 1.f : -1.f);
            at[1] = t == 0;
            at[2] = t == d + 1;
            at[3] = uniform() * 2 - 1;
            at[4] = uniform() * 2 - 1;
        }
    }
    static int payoff(const vector<float> &played, uint8_t move) {
        return move == int(played.front() > 0) ? 1 : -1;
    }
};
struct Trajectory {
    vector<float> input;
    Pair previous{};
    uint8_t sampled = 0;
    float reward = 0;
};
float probability(const float *logits) {
    float p[choices];
    Policy::softmax(logits, p, choices);
    return p[1];
}
struct Trainer {
    PolicyUpdate<Agent> adam;
    Agent::Tape tape;
    vector<float> derivative;
    array<Trajectory, batch> data;
    Environment environment;
    explicit Trainer(unsigned seed) : environment(seed) {}
    int update(Agent &model, bool freezeCell) {
        int won = 0;
        // One reward per episode, no shaping, no criterion at intermediate turns.
        for (auto &row : data) {
            environment.episode(row.input, 1, 12);
            model.forward(row.input, tape);
            std::copy_n(tape.logits.end() - choices, choices, row.previous.data());
            row.sampled = environment.uniform() < probability(row.previous.data());
            row.reward = Environment::payoff(row.input, row.sampled);
            won += row.reward > 0;
        }
        // The randomly initialized cell baseline learns only its linear readout.
        for (int step = 0; step < epochs; step++) {
            Agent accumulated{};
            Policy::Stats stats;
            for (const auto &row : data) {
                model.forward(row.input, tape);
                derivative.assign(tape.logits.size(), 0.f);
                const auto end = tape.logits.size() - choices;
                objective.loss(row.previous.data(), tape.logits.data() + end, &row.sampled, row.reward, .2f,
                               .01f, derivative.data() + end, stats);
                model.backward(row.input, tape, derivative, accumulated);
            }
            require(stats.actions == batch && std::isfinite(stats.kl), "invalid on-policy update");
            if (freezeCell) {
                std::fill(accumulated.cell.w.begin(), accumulated.cell.w.end(), 0.f);
                std::fill(accumulated.cell.b.begin(), accumulated.cell.b.end(), 0.f);
            }
            adam.add(accumulated);
            adam.apply(model, 1.f / batch, .008f, 0);
        }
        return won;
    }
};
float infer(const Agent &model, span<const float> data, bool reset) {
    Agent::State state{};
    Pair logits{};
    for (size_t at = 0; at < data.size(); at += inputs) {
        if (reset && at + inputs == data.size())
            state = {};
        model.step(data.data() + at, state, logits.data());
    }
    return probability(logits.data());
}
struct Scores {
    int hits = 0;
    double expected = 0;
    void record(bool target, float p, float u) {
        require(std::isfinite(p) && p >= 0 && p <= 1, "invalid categorical probability");
        hits += (u < p) == target;
        expected += target ? p : 1. - p;
    }
};
using Panel = array<Scores, 5>;
Panel evaluate(const Agent &net, const Agent &start, const Agent &fixed, int low, int high, unsigned seed) {
    Environment held(seed);
    Panel results{};
    vector<float> x;
    for (int i = 0; i < testPairs; i++) {
        held.episode(x, low, high);
        auto draw = held.uniform();
        // Counterfactual twins share delays, nuisance channels and action draws.
        // Only the sign at the first observation differs. Both contexts are scored.
        for (bool target : {false, true}) {
            x[0] = target ? 1.f : -1.f;
            results[0].record(target, infer(net, x, false), draw);
            results[1].record(target, infer(net, x, true), draw);
            results[2].record(target, infer(start, x, false), draw);
            results[3].record(target, infer(fixed, x, false), draw);
            x[0] *= -1;
            results[4].record(target, infer(net, x, false), draw);
        }
    }
    require(results[1].hits == testPairs && results[0].hits + results[4].hits == 2 * testPairs,
            "inconsistent matched action draws");
    return results;
}
void run(unsigned seed) {
    Agent net;
    net.init(seed);
    const Agent frozen = net;
    Agent readout = net;
    Trainer full(seed + 31001), control(seed + 31001);
    int score = 0, ctrl = 0;
    std::cout << "seed " << seed << "\nupdates,episodes,last32_train_pct,readout_only_train_pct\n";
    for (int i = 1; i <= updates; i++) {
        score += full.update(net, false);
        ctrl += control.update(readout, true);
        if (i % 32 == 0) {
            std::cout << i << ',' << i * batch << ',' << 100. * score / (batch * 32) << ','
                      << 100. * ctrl / (batch * 32) << '\n';
            score = ctrl = 0;
        }
    }
    require(frozen.cell.w == readout.cell.w && frozen.cell.b == readout.cell.b && frozen.cell.w != net.cell.w,
            "invalid cell control");
    std::cout << "distractors,condition,correct,episodes,sampled_pct,expected_pct\n";
    const char *labels[] = {"full", "reset_before_query", "frozen_initial", "readout_only", "wrong_cue"};
    for (auto [low, high] : {std::pair{1, 12}, std::pair{13, 36}, std::pair{37, 72}}) {
        const auto stats = evaluate(net, frozen, readout, low, high, seed + 730031 + low);
        for (size_t j = 0; j < stats.size(); j++) {
            auto &s = stats[j];
            std::cout << low << '-' << high << ',' << labels[j] << ',' << s.hits << ',' << testPairs * 2
                      << ',' << 50. * s.hits / testPairs << ',' << 50. * s.expected / testPairs << '\n';
        }
    }
    std::cout << std::flush;
}
} // namespace
int main() try {
    auto begin = std::chrono::steady_clock::now();
    std::cout << std::fixed << std::setprecision(3)
              << "Synthetic binary recall. Chance 50%. One marked cue, 1-12 independent distractor signs,"
                 " marked query, two noise channels throughout.\n"
              << "s&brain Gated<5,16,2>. Single sampled terminal action, reward +/-1, 64 episodes/batch,"
                 " two PPO passes, clip 0.2, KL 0.01, Adam 0.008.\n"
              << "Training percentages are disjoint trailing windows. Final evaluation uses"
                 " 256 balanced twin pairs per delay band per seed, no checkpoint selection.\n";
    for (unsigned seed : {7309u, 18421u, 59711u})
        run(seed);
    std::cout << "wall_seconds "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() << '\n';
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
