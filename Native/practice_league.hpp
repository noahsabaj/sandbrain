#pragma once
#include "competitive.hpp"
#include <limits>
#include <map>
#include <set>
#include <tuple>
namespace sb {

// A complete probe contains the same opponents, situations, game keys and
// both seats every time. Scores in half-points belong to the learner.
// The policy being evaluated is the only thing allowed to change.
class PracticeLeague {
  public:
    using Game = Competitive::Match;
    struct Cell {
        int opponent, situation;
        auto operator<=>(const Cell &) const = default;
    };
    struct Need {
        int keys{};
        double rate{}, past{}, drop{}, uncertainty{}, priority{};
    };
    struct Ticket {
        int opponent;
        bool coverage;
        bool operator==(const Ticket &) const = default;
    };

  private:
    using Panel = std::map<Cell, std::map<uint64_t, int>>;
    std::map<int, Panel> history;
    std::map<Cell, Need> cells;
    std::vector<int> roster;
    std::size_t situations{};
    static Panel collect(std::span<const Game> games) {
        using Key = std::pair<Cell, uint64_t>;
        std::map<Key, std::array<int, 2>> pairs;
        for (auto &g : games) {
            require(g.opponent >= 0 && g.layout >= 0 && (g.seat == 0 || g.seat == 1) && g.points >= 0 &&
                        g.points <= 2,
                    "invalid practice game");
            auto &v = pairs[{{g.opponent, g.layout}, g.key}][g.seat];
            require(v == 0, "duplicate seat in practice game");
            v = g.points + 1;
        }
        Panel result;
        for (auto &[key, scores] : pairs) {
            require(scores[0] > 0 && scores[1] > 0, "missing practice seat");
            result[key.first][key.second] = scores[0] + scores[1] - 2;
        }
        return result;
    }

  public:
    PracticeLeague(std::span<const int> opponents, std::size_t categories)
        : roster(opponents.begin(), opponents.end()), situations(categories) {
        require(!roster.empty() && categories > 0 &&
                    categories <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                "empty or invalid practice roster");
        std::set<int> ids;
        for (auto id : roster)
            require(id >= 0 && ids.insert(id).second, "bad practice opponent");
    }
    void observe(int step, std::span<const Game> games) {
        require(step >= 0 && (history.empty() || step > history.rbegin()->first), "out-of-order probe");
        Panel next = collect(games);
        require(next.size() / roster.size() == situations && next.size() % roster.size() == 0,
                "incomplete practice matrix");
        auto count = next.begin()->second.size();
        require(count >= 2 && count <= std::size_t(std::numeric_limits<int>::max()),
                "need multiple matched starts");
        std::map<Cell, Need> updated;
        for (int rival : roster)
            for (int s = 0; s < int(situations); s++) {
                Cell id{rival, s};
                auto it = next.find(id);
                require(it != next.end() && it->second.size() == count, "unbalanced practice cells");
                auto &now = it->second;
                double n = count, sum = 0;
                for (auto &[_, x] : now)
                    sum += x * .25;
                Need v;
                v.keys = int(count);
                v.past = v.rate = sum / n;
                // Half an observation on each side. Never give a new obstacle
                // zero probability because of one perfect or winless probe.
                double p = (sum + .5) / (n + 1.);
                v.uncertainty = p * (1. - p);
                for (auto &[_, panel] : history) {
                    auto &before = panel.at(id);
                    double gain = 0, squares = 0;
                    require(before.size() == count, "practice key count changed");
                    for (auto &[key, x] : now) {
                        auto found = before.find(key);
                        require(found != before.end(), "practice key changed");
                        double lost = .25 * (found->second - x);
                        gain += lost;
                        squares += lost * lost;
                    }
                    double mean = gain / n;
                    // Penalize a regression estimate by one paired standard error.
                    // A scheduling heuristic only, never a significance test.
                    double se = std::sqrt(std::max(0., (squares - n * mean * mean) / (n * (n - 1))));
                    v.drop = std::max(v.drop, mean - se);
                    v.past = std::max(v.past, v.rate + mean);
                }
                v.priority = v.uncertainty + v.drop;
                updated[id] = v;
            }
        history.emplace(step, std::move(next));
        cells.swap(updated);
    }
    const auto &measurements() const { return cells; }
    // Every opponent receives one protected slot in each roster traversal.
    // The other slots can prioritize places where a change is informative
    // or an earlier ability may have been lost. Ties use the rotation order.
    std::vector<Ticket> schedule(std::size_t wave, std::size_t slots, std::size_t coverage,
                                 bool adaptive) const {
        require(slots && slots <= roster.size() && coverage && coverage <= slots, "invalid exposure budget");
        require(!adaptive || !cells.empty(), "missing probe");
        std::size_t n = roster.size();
        std::size_t begin = (wave % n) * coverage % n;
        std::vector<Ticket> result;
        std::vector<std::pair<double, int>> pool;
        for (std::size_t i = 0; i < n; ++i) {
            int id = roster[(begin + i) % n];
            if (i < coverage)
                result.push_back({id, true});
            else {
                double w = 0;
                if (adaptive)
                    for (int s = 0; s < int(situations); s++)
                        w += cells.at({id, s}).priority;
                pool.emplace_back(w, id);
            }
        }
        std::stable_sort(pool.begin(), pool.end(), [](auto &a, auto &b) { return a.first > b.first; });
        for (std::size_t i = 0; i < slots - coverage; i++)
            result.push_back({pool[i].second, false});
        return result;
    }
};
} // namespace sb
