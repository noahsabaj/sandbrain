#pragma once
#include "evolving.hpp"
#include <climits>

namespace sb {
// Population training on terminal outcomes. Keeps the simulator outside
// the optimizer. Consecutive fixtures are seat swaps on a shared start.
template <class Policy> class League {
    std::mt19937 rng;
    vector<int> rank;
    vector<int> parents;
    vector<Policy> bank;
    vector<uint32_t> fixtures;
    bool rated = false;
    int keep;

  public:
    League(int count, int elite, unsigned seed) : rng(seed), keep(elite) {
        require(count >= 2 && count % 2 == 0 && elite > 0 && elite < count, "invalid league size");
        rank.resize(count);
        parents.assign(count, -1);
        bank.resize(count);
        for (auto &policy : bank)
            policy.init(rng);
        std::iota(rank.begin(), rank.end(), 0);
    }
    const auto &players() const { return bank; }
    const auto &lineage() const { return parents; }
    // Seat zero occupies the first half. Seat one occupies the second half.
    span<const uint32_t> schedule(int games) {
        const int n = static_cast<int>(bank.size());
        require(!rated && fixtures.empty() && games >= n && games % n == 0 && games <= INT_MAX / 2,
                "invalid schedule");
        fixtures.resize(2 * games);
        for (int j = 0; j < games; j += n) {
            std::shuffle(rank.begin(), rank.end(), rng);
            for (int k = 0; k < n; k += 2) {
                fixtures[j + k] = fixtures[j + k + 1 + games] = rank[k];
                fixtures[j + k + 1] = fixtures[j + k + games] = rank[k + 1];
            }
        }
        return fixtures;
    }
    // Exactly one winner per completed match. No partial standings,
    // round scores, episode lengths or side rewards enter the ranking.
    vector<int> score(span<const uint8_t> winningSeats) {
        require(!rated && !fixtures.empty() && winningSeats.size() == fixtures.size() / 2,
                "incomplete league");
        vector<int> wins(rank.size());
        for (size_t i = 0; i < winningSeats.size(); ++i) {
            if (winningSeats[i] > 1)
                throw std::invalid_argument("invalid winning seat");
            ++wins[fixtures[i + winningSeats[i] * winningSeats.size()]];
        }
        restoreStandings(wins);
        return wins;
    }
    // Reproduce the offspring of a saved generation from aggregate
    // win counts. This checks the training record, not the simulator.
    void restoreStandings(span<const int> wins) {
        require(!rated && !fixtures.empty() && wins.size() == bank.size(), "invalid standings");
        const int limit = int(fixtures.size() / bank.size());
        require(std::all_of(wins.begin(), wins.end(), [limit](int w) { return w >= 0 && w <= limit; }) &&
                    std::accumulate(wins.begin(), wins.end(), int64_t(0)) == int64_t(fixtures.size() / 2),
                "invalid wins");
        std::shuffle(rank.begin(), rank.end(), rng);
        std::stable_sort(rank.begin(), rank.end(), [&](int a, int b) { return wins[a] > wins[b]; });
        rated = true;
    }
    span<const int> elite() const {
        require(rated, "league is not scored");
        return {rank.data(), size_t(keep)};
    }
    void reproduce() {
        require(rated, "no result for selection");
        vector<Policy> old;
        old.reserve(keep);
        for (int i : elite())
            old.push_back(bank[i]);
        for (size_t i = 0; i < rank.size(); ++i) {
            parents[i] = rank[i % keep];
            bank[i] = old[i % keep];
            if (i < size_t(keep))
                continue;
            float scale = std::exp(std::uniform_real_distribution<float>(-2.2f, .18f)(rng));
            float fraction = std::exp(std::uniform_real_distribution<float>(-3.6f, 0)(rng));
            bank[i].mutate(rng, fraction, scale, fraction * scale * .32f);
        }
        fixtures.clear();
        rated = false;
    }
};
} // namespace sb
