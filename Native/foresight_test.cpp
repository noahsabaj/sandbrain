// A deterministic small controlled process with non-square matrices, draws,
// multiple continuations and a single observed history.
#include "foresight.hpp"
#include "test_helpers.hpp"
using sb::test::closeEnough;
using sb::test::rejects;

namespace {
using namespace sb;
constexpr int D = 3, A = 2, M = 4, R = 3, T = 6;
using Model = Foresight<D, A, M, R>;
using Game = array<Model::Event, T>;
using Forks = Model::Forks;
using Net = Model::Net;
constexpr Model::Objective objective{1.3f, 1.7f, .4f};
static_assert(Model::context == D + A + 1 && Model::terms == A + 2 + 2 * D + D * A);

void schedules() {
    constexpr float amplitude = 1.25f;
    auto draw = [](unsigned job) { return Forks::sample(77493, job, 9, amplitude); };
    array<Forks::Schedule, 23> jobs;
    for (unsigned i = 0; i < jobs.size(); ++i)
        jobs[i] = draw(i);
    for (int i = int(jobs.size()) - 1; i >= 0; --i) {
        const auto q = draw(i);
        require(q.choices == jobs[i].choices && q.seeds == jobs[i].seeds, "order-dependent draw");
        require(q.seeds != Forks::sample(77494, i, 9, amplitude).seeds &&
                    q.seeds != Forks::sample(77493, i, 10, amplitude).seeds && q.seeds != draw(i + 1).seeds,
                "schedule ignored a key");
        for (int k = 0; k < A; k++)
            require(q.choices[0][k] == -q.choices[1][k] && std::abs(q.choices[0][k]) <= 2 * amplitude,
                    "asymmetric choices");
        Forks::Outcomes returns;
        for (int r = 0; r < R; r++) {
            for (auto s : q.seeds[r])
                require(s > 0 && s < 1 << 24 && int(float(s)) == s, "unrepresentable simulator seed");
            for (int t = 0; t < r; t++)
                require(q.seeds[r] != q.seeds[t], "duplicate continuation stream");
            // Each sibling sees identical random nuisance. Only its action
            // changes the outcome. Unpaired variance would be wrong here.
            for (int j = 0; j < 2; j++) {
                auto seed = q.seeds[r];
                std::seed_seq keys(seed.begin(), seed.end());
                std::mt19937 random(keys);
                returns.scores[r][j] = float(random() % 512) / 1024.f + j * .25f;
            }
        }
        closeEnough(returns.gap(), .25, "paired return sign");
        closeEnough(returns.standardError(), 0, "uncancelled common randomness");
    }
    Forks::Outcomes y;
    y.scores = {{{.25f, .75f}, {.5f, .5f}, {1.f, .5f}}};
    closeEnough(y.gap(), 0, "balanced returns");
    closeEnough(y.standardError(), std::sqrt(1. / 12), "paired standard error");
    y.scores[1][1] = NAN;
    rejects([&] { y.standardError(); }, "nonfinite sibling");
    for (float bad : {-1.f, 0.f, NAN, INFINITY})
        rejects([&] { Forks::sample(0, 0, 0, bad); }, "exploration scale");
}

Game example() {
    Game game{};
    for (int t = 0; t < T; t++) {
        auto &e = game[t];
        for (int j = 0; j < 2; j++) {
            e.options[j] = {.18f * (t - 2) + .29f * j, .7f - .23f * t - .52f * j};
            for (int repeat = 0; repeat < R; repeat++) {
                auto &y = e.draws[repeat][j];
                for (int i = 0; i < D; i++)
                    y.x[i] = std::sin(.39f * (2 + t * 3 + i * 2 + j * 5 + repeat));
                y.result = float((t + repeat * repeat + 2 * j) % 3 - 1);
            }
        }
    }
    return game;
}

// Double-precision scalar reference. Compute every forecast before its own
// event, using only the previous realized observation, choice and outcome.
Model::Loss oracle(const Net &net, const Game &game, bool passive, span<const Model::Observation> rollin) {
    auto sigmoid = [](double x) { return 1 / (1 + std::exp(-x)); };
    auto bce = [](double x, double point) { return std::log1p(std::exp(x)) - point * x; };
    array<double, M> state{};
    Model::Loss losses{};
    constexpr int C = D + A + 1;
    for (size_t t = 0; t < game.size(); ++t) {
        const auto &e = game[t];
        array<double, Model::terms> scores{};
        for (int i = 0; i < Model::terms; i++) {
            scores[i] = net.out.b[i];
            for (int k = 0; k < M; k++)
                scores[i] += net.out.w[i * M + k] * state[k];
        }
        losses.finish += objective.final * bce(scores[1 + A], 1);
        array<double, 2> residual{};
        double weight = passive ? 1. : 1. / (2 * R);
        for (int j = passive ? 1 : 0; j < 2; j++) {
            auto &u = e.options[j];
            double logit = scores[0];
            for (int k = 0; k < A; k++)
                logit += u[k] * scores[1 + k];
            for (int r = passive ? R - 1 : 0; r < R; r++) {
                const auto &y = e.draws[r][j];
                double target = (1. + y.result) / 2;
                residual[j] += (sigmoid(logit) - target) / R;
                losses.reward += weight * bce(logit, target);
                for (int i = 0; i < D; i++) {
                    double v = scores[A + 2 + i] + y.result * scores[A + 2 + D + i];
                    for (int k = 0; k < A; k++)
                        v += scores[A + 2 + 2 * D + i * A + k] * u[k];
                    double delta = std::tanh(v) - y.x[i];
                    losses.prediction += objective.sensory * weight * delta * delta / (2 * D);
                }
            }
        }
        if (!passive) {
            double diff = residual[1] - residual[0];
            losses.contrast += .5 * objective.paired * diff * diff;
        }
        if (t + 1 == game.size())
            break;
        auto &actual = e.draws[R - 1][1];
        array<double, C + M> input{};
        auto &inputFeatures = rollin.empty() ? actual.x : rollin[t];
        std::copy_n(inputFeatures.begin(), D, input.begin());
        std::copy_n(e.options[1].begin(), A, input.begin() + D);
        input[C - 1] = actual.result;
        std::copy_n(state.begin(), M, input.begin() + C);
        auto project = [&](int row) {
            double v = net.cell.b[row];
            for (int i = 0; i < C + M; i++)
                v += input[i] * net.cell.w[row * (C + M) + i];
            return v;
        };
        for (int i = 0; i < M; i++) {
            double z = sigmoid(project(i));
            state[i] = (1 - z) * state[i] + z * std::tanh(project(M + i));
        }
    }
    return losses;
}

void derivatives(Model model, const Game &game, bool passive, span<const Model::Observation> rollin = {}) {
    Net grad{};
    Model::Tape work;
    auto loss = model.backward(game, 1, objective, grad, work, passive, rollin);
    auto ref = oracle(model.net, game, passive, rollin);
    require(loss.events == T, "invalid event count");
    closeEnough(loss.prediction, ref.prediction, "predicted observation loss");
    closeEnough(loss.reward, ref.reward, "event reward loss");
    closeEnough(loss.contrast, ref.contrast, "paired preference loss");
    closeEnough(loss.finish, ref.finish, "terminal loss");
    const Net first = grad;
    model.backward(game, 1, objective, grad, work, passive, rollin);
    double worst = 0;
    int n = 0;
    auto compare = [&](vector<float> &v, const vector<float> &g, const vector<float> &twice,
                       const string &name) {
        double largest = 0;
        for (size_t i = 0; i < v.size(); i++) {
            auto id = name + "[" + std::to_string(i) + "]";
            float old = v[i];
            constexpr float eps = 1.f / 4096;
            v[i] = old + eps;
            double upper = oracle(model.net, game, passive, rollin).sum(), hi = v[i];
            v[i] = old - eps;
            double lower = oracle(model.net, game, passive, rollin).sum(), lo = v[i];
            v[i] = old;
            double numerical = (upper - lower) / (hi - lo);
            closeEnough(g[i], numerical, id);
            closeEnough(twice[i], 2. * g[i], id + " accumulation");
            worst = std::max(worst, std::abs(numerical - g[i]));
            largest = std::max(largest, std::abs(numerical));
            n++;
        }
        require(largest > 1.e-5, "uninformative finite difference for " + name);
    };
    compare(model.net.cell.w, first.cell.w, grad.cell.w, "encoder and recurrence");
    compare(model.net.cell.b, first.cell.b, grad.cell.b, "gate and candidate biases");
    compare(model.net.out.w, first.out.w, grad.out.w, "forecast readout");
    compare(model.net.out.b, first.out.b, grad.out.b, "forecast biases");
    std::cout << (rollin.empty() ? "" : "roll-in ") << (passive ? "passive" : "paired") << " derivatives "
              << n << ", maximum absolute error " << worst << '\n';
}

bool equalNet(const Net &a, const Net &b) {
    return a.cell.w == b.cell.w && a.cell.b == b.cell.b && a.out.w == b.out.w && a.out.b == b.out.b;
}
void imagined(const Model &model, const Game &game) {
    array<Model::Observation, T - 1> prefix;
    auto belief = model.fresh();
    for (int t = 0; t < T - 1; t++) {
        auto &action = game[t].options.back();
        auto next = Model::predict(belief.s.data(), action, game[t].actual().result);
        prefix[t] = next.x;
        model.observe(belief, action, next);
    }
    array<Model::Observation, T - 1> fromModel{};
    require(model.rollIn(game, fromModel, [](size_t) { return true; }) == T - 1 && fromModel == prefix,
            "rolled forecasts diverged");
    require(model.rollIn(game, fromModel, [](size_t) { return false; }) == 0, "real input mask");
    for (int i = 0; i < T - 1; ++i)
        require(fromModel[i] == game[i].actual().x, "observed trajectory was altered");
    // A frozen teacher's features replace inputs only. The derivative
    // does not pass into the teacher. All targets remain real samples.
    derivatives(model, game, false, prefix);
    derivatives(model, game, true, prefix);
    Net gradient{};
    Model::Tape a, b;
    auto loss = model.backward(game, 1, objective, gradient, a, false, prefix);
    auto revised = game;
    revised[1].draws[R - 1][1].x.fill(-1.f);
    auto second = model.backward(revised, 1, objective, gradient, b, false, prefix);
    require(a.x == b.x && a.record.logits == b.record.logits && loss.prediction != second.prediction,
            "teacher inputs leaked real features or overwrote the targets");
    prefix.back()[0] += .85f;
    model.backward(game, 1, objective, gradient, b, false, prefix);
    const auto &first = a.record.logits;
    require(std::equal(first.begin(), first.end() - Model::terms, b.record.logits.begin()) &&
                first != b.record.logits,
            "last roll-in feature influenced earlier forecasts or was ignored");
    auto old = gradient;
    for (auto count : {T - 2, T}) {
        vector<Model::Observation> invalid(count);
        rejects([&] { model.backward(game, 1, objective, gradient, b, false, invalid); },
                "wrong teacher span");
    }
    require(equalNet(old, gradient), "invalid prefix changed gradient");
}
void histories(const Model &model, const Game &game) {
    Model::Tape tmp;
    Net gradient{};
    model.backward(game, 1, objective, gradient, tmp);
    auto &t = tmp.record;
    require(t.states.size() == T * M && t.logits.size() == (T - 1) * Model::terms &&
                tmp.x.size() == (T - 1) * Model::context && tmp.delta.size() == t.logits.size(),
            "unexpected forecast tape");
    auto belief = model.fresh();
    require(belief.h == Model::State{} &&
                std::equal(belief.s.begin(), belief.s.end(), model.net.out.b.begin()),
            "initial belief must use only biases");
    for (int i = 0; i < T - 1; i++) {
        auto &e = game[i];
        model.observe(belief, e.options[1], e.draws[R - 1][1]);
        for (int j = 0; j < M; j++)
            closeEnough(belief.h[j], t.states[(i + 1) * M + j], "streaming belief");
        for (int j = 0; j < Model::terms; j++)
            closeEnough(belief.s[j], t.logits[i * Model::terms + j], "streaming forecast");
    }
    // Earlier branches that did not continue are labels, never observations.
    Game alternate = game;
    auto replaceSiblings = [&](float choice, float feature, float result) {
        for (auto &e : alternate) {
            e.options[0].fill(choice);
            for (int r = 0; r < R; r++)
                for (int j = 0; j < 2; j++)
                    if (r != R - 1 || j == 0) {
                        e.draws[r][j].x.fill(feature);
                        e.draws[r][j].result = result;
                    }
        }
    };
    replaceSiblings(-.75f, 1.f, -1);
    Model::Tape other;
    Net changed{};
    model.backward(alternate, 1, objective, changed, other);
    require(!equalNet(changed, gradient), "counterfactual labels ignored");
    require(other.x == tmp.x && other.record.logits == t.logits && other.record.states == t.states,
            "sibling leaked into later belief");
    replaceSiblings(NAN, NAN, NAN);
    Net masked{}, normal{};
    double left = model.backward(alternate, 1, objective, masked, other, true).sum();
    double right = model.backward(game, 1, objective, normal, other, true).sum();
    require(left == right && equalNet(masked, normal), "unused data entered passive gradient");

    // Altering a realized observation may affect the *next* prediction.
    // Neither it nor the terminal result may inform any earlier predictions.
    auto revised = game;
    revised[2].draws[R - 1][1].x[0] += .7f;
    Net scratch{};
    model.backward(revised, -1, objective, scratch, other);
    auto after = t.logits.begin() + 2 * Model::terms;
    require(std::equal(t.logits.begin(), after, other.record.logits.begin()) &&
                t.logits != other.record.logits,
            "noncausal or ignored observation");
    model.backward(game, -1, objective, scratch, other);
    require(t.logits == other.record.logits, "future winner leaked into input");
    // A one-event game sees no history, even with a recycled tape.
    Net single{};
    model.backward(span(game).first(1), 1, objective, single, tmp);
    require(t.states.empty() && t.logits.empty() && tmp.x.empty() && tmp.delta.empty(),
            "single-event stale history");
    Net zeros{};
    require(single.cell.w == zeros.cell.w && single.cell.b == zeros.cell.b && single.out.w == zeros.out.w &&
                single.out.b != zeros.out.b,
            "first prediction should update only the bias");
}

// The first observation is the sole nonzero input on coordinate 0. Compare
// gradients under opposite labels *only at the last event*, holding every
// prediction fixed. The final reward delta must flow through T-1 carries.
void delayed() {
    Model m{};
    Game g{};
    constexpr int candidate = M * Net::stride;
    m.net.cell.w[candidate] = .75f;
    m.net.out.w[0] = 2;
    g[0].draws[R - 1][1].x[0] = 1;
    auto run = [&](float outcome, Net &gradient) {
        Model::Tape t;
        for (auto &pair : g.back().draws)
            for (auto &y : pair)
                y.result = outcome;
        return m.backward(g, 0, {0, 0, 0}, gradient, t).sum();
    };
    Net win{}, loss{};
    double change = run(1, win) - run(-1, loss);
    double v = std::tanh(.75), factor = -std::ldexp(2., 1 - T);
    closeEnough(change, factor * v, "delayed reward gap");
    closeEnough(win.cell.w[candidate] - loss.cell.w[candidate], factor * (1 - v * v),
                "long-range candidate derivative");
    closeEnough(win.cell.w[0] - loss.cell.w[0], factor * .5 * v, "long-range write derivative");
}

void errors(Model model, const Game &game) {
    Model::Tape temp;
    Net gradient{};
    auto before = model.net;
    rejects([&] { model.backward({}, 1, objective, gradient, temp); }, "empty game");
    rejects([&] { model.backward(game, NAN, objective, gradient, temp); }, "nonfinite winner");
    rejects([&] { model.backward(game, 2, objective, gradient, temp); }, "winner outside range");
    rejects([&] { model.backward(game, 1, {-1, 0, 0}, gradient, temp); }, "negative objective");
    rejects([&] { model.backward(game, 1, {1, INFINITY, 0}, gradient, temp); }, "infinite objective");
    rejects([&] { model.backward(game, 1, {0, 1, NAN}, gradient, temp); }, "nonfinite objective");
    rejects([&] { model.backward(span(game).first(1), 1, objective, model.net, temp); },
            "aliased first forecast");
    rejects([&] { model.backward(game, 1, objective, model.net, temp); }, "aliased history");
    array<Model::Observation, T - 1> invalid{};
    invalid.front().front() = NAN;
    rejects([&] { model.backward(game, 1, objective, gradient, temp, false, invalid); },
            "nonfinite teacher input");
    require(equalNet(before, model.net) && equalNet(gradient, Net{}), "rejection corrupted weights");
    Model::Input row{};
    Net::Tape record;
    rejects([&] { model.net.forward(span(row).subspan(1), record); }, "incomplete observation");
    model.net.forward(row, record);
    rejects([&] { model.net.backward(row, record, span(row).first(1), gradient); },
            "incomplete prediction gradient");
}
} // namespace
int main() try {
    schedules();
    Model model{};
    int i = 0;
    for (auto v : {&model.net.cell.w, &model.net.cell.b, &model.net.out.w, &model.net.out.b})
        for (float &x : *v) {
            ++i;
            x = .27f * std::sin(.71f * i + .09f * std::cos(1.3f * i));
        }
    auto game = example();
    derivatives(model, game, false);
    derivatives(model, game, true);
    imagined(model, game);
    histories(model, game);
    delayed();
    errors(model, game);
    std::cout << "Continuation pairing, matched errors, delayed credit, passive isolation, causal forecasts, "
                 "resets and validation passed.\n";
} catch (const std::exception &e) {
    std::cerr << "Foresight test failed: " << e.what() << '\n';
    return 1;
}
