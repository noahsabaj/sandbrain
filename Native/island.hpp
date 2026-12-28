#pragma once
#include "evolving.hpp"
#include <climits>
#include <utility>

namespace sb {
// Independent populations, shared opponents. IDs [0,active) are live.
// Every generation appends one frozen, pre-gradient champion per island.
// Only the unmodified match in each counterfactual pair supplies a win.
template <class Policy> class Islands {
    using Match = std::pair<int, int>;
    int groups, width, keep, active, perPlayer = 0;
    std::mt19937 draw;
    vector<std::mt19937> variation;
    vector<Policy> roster;
    vector<int> origins, selected;
    vector<Match> plan;
    enum class Phase { ready, playing, scored } phase = Phase::ready;

    vector<int> shuffled(int count) {
        vector<int> ids(count);
        std::iota(ids.begin(), ids.end(), 0);
        std::shuffle(ids.begin(), ids.end(), draw);
        return ids;
    }
    // Two random perfect matchings. Splitting each group in half and
    // passing one half to the next also works for odd numbers of islands.
    void liveRounds(vector<Match> &pairs) {
        auto cycle = shuffled(groups);
        vector<int> seats;
        seats.reserve(active);
        for (int group : cycle) {
            auto local = shuffled(width);
            for (int id : local)
                seats.push_back(group * width + id);
        }
        int half = width / 2;
        for (int row = 0; row < active; row += width) {
            auto local = shuffled(width);
            for (int k = 0; k < half; ++k) {
                pairs.emplace_back(seats[row + local[2 * k]], seats[row + local[2 * k + 1]]);
                pairs.emplace_back(seats[row + k], seats[(row + width) % active + half + k]);
            }
        }
    }
    // Give all contenders within an island the same historical opponents.
    // Draw without replacement while a pool of unused champions remains.
    void historyRounds(vector<Match> &pairs, int count) {
        auto past = shuffled(int(roster.size()) - active);
        size_t i = 0;
        for (int pass = 0; pass < count; ++pass) {
            for (int base = 0; base < active; base += width) {
                if (i == past.size()) {
                    std::shuffle(past.begin(), past.end(), draw);
                    i = 0;
                }
                int opponent = active + past[i++];
                for (int id = base; id < base + width; ++id)
                    pairs.emplace_back(id, opponent);
            }
        }
    }
    void retainChampions(const vector<int> &wins) {
        selected.clear();
        for (int g = 0; g < groups; ++g) {
            auto ranked = shuffled(width);
            for (int &i : ranked)
                i += g * width;
            std::stable_sort(ranked.begin(), ranked.end(), [&](int a, int b) { return wins[a] > wins[b]; });
            selected.insert(selected.end(), ranked.begin(), ranked.begin() + keep);
            roster.push_back(roster[ranked.front()]);
        }
    }

  public:
    Islands(int islands, int members, int survivors, unsigned seed)
        : groups(islands), width(members), keep(survivors), draw(seed) {
        require(islands >= 2 && members >= 2 && members % 2 == 0 && survivors > 0 && survivors < members &&
                    islands <= INT_MAX / 4 / members,
                "invalid island dimensions");
        active = groups * width;
        origins.assign(active, -1);
        roster.resize(active);
        variation.reserve(groups);
        for (int g = 0; g < groups; ++g) {
            std::seed_seq sequence{seed, unsigned(g), 0x43aebde7u};
            auto &rng = variation.emplace_back(sequence);
            for (int i = 0; i < width; ++i)
                roster[g * width + i].init(rng);
        }
    }
    const vector<Policy> &players() const { return roster; }
    const vector<int> &lineage() const { return origins; }
    int games() const { return perPlayer; }

    // One entry per primary game, adjacent entries swap the seats. Use
    // identical initial conditions for both entries and independent states.
    const vector<Match> &schedule(int matches) {
        require(phase == Phase::ready && matches > 0 && matches % (4 * active) == 0, "invalid island slate");
        int blocks = matches / (4 * active);
        bool history = int(roster.size()) > active;
        int rounds = history ? blocks : 2 * blocks;
        vector<Match> pairs;
        pairs.reserve(matches / 2);
        for (int j = 0; j < rounds; ++j)
            liveRounds(pairs);
        if (history)
            historyRounds(pairs, blocks);
        perPlayer = (history ? 6 : 8) * blocks;
        std::shuffle(pairs.begin(), pairs.end(), draw);
        plan.clear();
        plan.reserve(matches);
        for (auto [a, b] : pairs) {
            if (draw() & 1u)
                std::swap(a, b);
            plan.emplace_back(a, b);
            plan.emplace_back(b, a);
        }
        phase = Phase::playing;
        return plan;
    }

    // Count only active players. A historical winner never becomes eligible
    // to parent a new child. Ranking uses equal exposures and shuffled ties.
    vector<int> score(span<const uint8_t> winningSeat) { return standings(winningSeat, false); }
    // Draw-capable simulators can use code 2 for a tie. Scores in this
    // variant are half-points (2 for a win, 1 for a draw, 0 for a loss).
    vector<int> halfPoints(span<const uint8_t> winningSeat) { return standings(winningSeat, true); }

  private:
    vector<int> standings(span<const uint8_t> winningSeat, bool draws) {
        require(phase == Phase::playing && winningSeat.size() == plan.size(), "missing primary results");
        require(roster.size() <= size_t(INT_MAX - groups), "island archive exhausted");
        vector<int> wins(active);
        for (size_t i = 0; i < plan.size(); ++i) {
            if (draws && winningSeat[i] == 2) {
                if (plan[i].first < active)
                    ++wins[plan[i].first];
                if (plan[i].second < active)
                    ++wins[plan[i].second];
                continue;
            }
            if (winningSeat[i] > 1)
                throw std::invalid_argument("unresolved primary match");
            int winner = winningSeat[i] ? plan[i].second : plan[i].first;
            if (winner < active)
                wins[winner] += draws ? 2 : 1;
        }
        retainChampions(wins);
        phase = Phase::scored;
        return wins;
    }

  public:
    const vector<int> &elite() const {
        require(phase == Phase::scored, "no island standings");
        return selected;
    }
    // Update before reproduction. The archive holds the untouched snapshot.
    Policy &train(int id) {
        require(phase == Phase::scored && std::find(selected.begin(), selected.end(), id) != selected.end(),
                "only ranked survivors may be trained");
        return roster[id];
    }

    // Children inherit updated elites, including edits to recurrent weights.
    // Optionally keep the original champion as an unmodified anchor at rank
    // zero. Callers should restore any corresponding auxiliary state too.
    void reproduce(bool preserveChampion = false) {
        auto &ids = elite();
        vector<Policy> parents;
        parents.reserve(keep);
        for (int g = 0; g < groups; ++g) {
            auto &rng = variation[g];
            parents.clear();
            for (int k = 0; k < keep; ++k)
                parents.push_back(roster[ids[g * keep + k]]);
            for (int k = 0; k < width; ++k) {
                int child = g * width + k;
                origins[child] = ids[g * keep + k % keep];
                roster[child] = parents[k % keep];
                if (k < keep)
                    continue;
                float strength = std::exp(std::uniform_real_distribution<float>(-2.5f, -.1f)(rng));
                float chance = std::exp(std::uniform_real_distribution<float>(-4.f, -.2f)(rng));
                roster[child].mutate(rng, chance, strength, .3f * chance * strength);
            }
            if (preserveChampion)
                roster[g * width] = roster[roster.size() - groups + g];
        }
        phase = Phase::ready;
    }
};
} // namespace sb
