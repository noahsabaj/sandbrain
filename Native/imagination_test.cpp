// Exact, hand-set fixtures for the real recurrent model and planner. These
// check the planning algorithm independently of optimization or game data.
#include "imagination.hpp"
namespace {
using namespace sb;
struct BestOfThree {
    int wins = 0, losses = 0;
    bool advance(int sign, float &value) {
        require(wins < 2 && losses < 2 && (sign == 1 || sign == -1), "invalid imagined transition");
        wins += sign == 1;
        losses += sign == -1;
        value = wins == 2 ? 1.f : 0.f;
        return wins == 2 || losses == 2;
    }
};
void closeTo(float actual, float target, const string &label) {
    require(std::abs(actual - target) < 1.e-5f, label);
}

// Two possible histories carry opposite cues. The current observation and
// the scoreboard are identical. Matching the cue wins the opening exchange,
// but commits the player to losing the two remaining exchanges.
using Task = Foresight<3, 1, 2, 3>;
Task scriptedProcess() {
    Task model{};
    auto &cell = model.net.cell;
    auto &out = model.net.out;
    constexpr int stride = Task::Net::stride;
    // Channel 2 opens or closes the first cell's write gate. Cell 1 stores
    // the predicted consequence on channel 1 and decays by half each step.
    cell.w[2] = 32;
    cell.w[2 * stride] = 16;
    cell.w[3 * stride + 1] = 16;
    out.w[1] = 96; // log-odds from cell 1
    out.w[2] = 32; // slope of immediate reward from cell 0
    out.b[Task::origin + 2] = 16;
    out.w[(Task::effects + 1) * 2] = -16; // delayed response to the chosen action
    return model;
}
Task::Belief history(const Task &m, float cue) {
    auto b = m.fresh();
    m.observe(b, {}, {{cue, 0, 1}, 0});
    m.observe(b, {}, {{0, 0, -1}, 0});
    return b;
}
string play(const Task &m, int depth, float cue) {
    const Imagination<Task> policy{m, depth, 1};
    auto b = history(m, cue);
    BestOfThree score;
    string events;
    int opening = 0;
    while (events.size() < 3) {
        auto plan = policy.decide(b, score);
        // Resolve the synthetic game directly, without consulting the
        // network's prediction or its imagined match value.
        bool first = events.empty();
        if (first) {
            closeTo(plan.choice[0], depth == 1 ? cue : -cue, "decision failed to use history");
            closeTo(plan.immediate, depth == 1 ? 1.f : 0.f, "wrong immediate forecast");
            closeTo(plan.neutral, .5f, "neutral option");
            closeTo(plan.value, 1.f, "selected value");
            require(plan.nodes == (depth == 1 ? 4 : 20), "unexpected search tree");
            opening = plan.choice[0] * cue > 0 ? 1 : -1;
        }
        int result = first ? opening : -opening;
        events += result > 0 ? 'W' : 'L';
        float payoff;
        if (score.advance(result, payoff))
            break;
        m.observe(b, plan.choice, {{0, first ? -float(opening) : 0.f, 1}, float(result)});
    }
    return events;
}
void delayedChoice() {
    auto m = scriptedProcess();
    for (float cue : {-1.f, 1.f}) {
        require(play(m, 1, cue) == "WLL" && play(m, 3, cue) == "LWW",
                "three-step plan failed to beat greedy");
        // Removing the imagined consequence alone makes planning prefer
        // the immediate payoff again, with the same prior observation.
        Task impaired = m;
        impaired.net.out.w[(Task::effects + 1) * 2] = 0;
        Imagination<Task> blind{impaired, 3, 1};
        closeTo(blind.decide(history(impaired, cue), BestOfThree{}).choice[0], cue, "forecast ablation");
    }
    Imagination<Task> planner{m, 3, 1};
    auto erased = planner.decide(history(m, 0), BestOfThree{});
    require(erased.choice[0] == 0 && erased.value == erased.neutral, "erased cue should give a tie");
}

void branchConditioning() {
    // In one imagined branch positive actions work, in the other negative
    // actions work. A single shared follow-up cannot win both continuations.
    using Model = Foresight<1, 1, 1, 2>;
    Model m{};
    m.net.out.b[Model::shift] = 16;
    m.net.cell.b[0] = 32;
    m.net.cell.w[Model::Net::stride] = 16;
    m.net.out.w[1] = 24;
    Imagination<Model> policy{m, 3, 1};
    auto b = m.fresh();
    auto saved = b;
    BestOfThree board;
    auto plan = policy.decide(b, board);
    closeTo(plan.immediate, .5f, "unconditioned opening");
    closeTo(plan.value, 1.f, "branches need separate responses");
    require(b.h == saved.h && b.s == saved.s && board.wins == 0 && board.losses == 0,
            "simulation changed real state");
}
void horizon() {
    using Model = Foresight<1, 2, 1, 2>;
    Model m{};
    m.net.out.b[0] = std::log(3.f);                // p = .75 for each round
    m.net.out.b[Model::terminal] = -std::log(3.f); // value of an unresolved leaf = .25
    auto start = m.fresh();
    auto decide = [&](int depth, float radius = 1, BestOfThree board = {}) {
        return Imagination<Model>{m, depth, radius}.decide(start, board);
    };
    closeTo(decide(1).value, .75f, "greedy probability");
    closeTo(decide(2).value, .75f * .75f + 2 * .75f * .25f * .25f, "leaf valuation");
    closeTo(decide(3).value, 27.f / 32, "full best-of-three expectation");
    auto tie = decide(6, 1, {1, 1});
    closeTo(tie.value, .75f, "terminal probability");
    require(tie.nodes == 6 && tie.choice == Model::Action{}, "searched beyond terminal or broke neutral tie");
    for (auto [depth, radius] : {std::pair{0, 1.f}, {7, 1.f}, {1, 0.f}, {1, NAN}, {1, INFINITY}}) {
        bool rejected = false;
        try {
            decide(depth, radius);
        } catch (const std::exception &) {
            rejected = true;
        }
        require(rejected, "invalid planning budget accepted");
    }
    start.s[0] = 0;
    start.s[1] = 1;
    start.s[2] = -1;
    auto joint = decide(1, .4f);
    require(joint.choice[0] > 0 && joint.choice[0] <= .4f && joint.choice[1] < 0 && joint.choice[1] >= -.4f &&
                joint.value > logistic(.4f),
            "joint proposal failed to improve individual probes");
}
} // namespace
int main() try {
    delayedChoice();
    branchConditioning();
    horizon();
    std::cout << "Synthetic best-of-three, both cue signs: greedy WLL, three-step LWW. Branches, leaf "
                 "values, stopping, joint proposals and budgets passed.\n";
} catch (const std::exception &e) {
    std::cerr << "Imagination test failed: " << e.what() << '\n';
    return 1;
}
