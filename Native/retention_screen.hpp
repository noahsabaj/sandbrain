#pragma once
#include "competitive.hpp"
#include <tuple>

namespace sb {
// Compare predeclared candidates on the same immutable selection panel.
// Each family has one vote, even when it supplies several checkpoints.
// All games sharing one starting key contribute to the same random sign.
class RetentionScreen {
  public:
    using Match = Competitive::Match;
    struct Opponent {
        int id, family, group;
    };
    struct Scores {
        int parent = 0, child = 0, total = 0;
        double delta() const { return total ? double(child - parent) / total : 0.; }
        void record(int p, int q, int weight) {
            parent += p * weight;
            child += q * weight;
            total += 2 * weight;
        }
    };
    struct Comparison {
        std::map<int, Scores> family, group;
        Scores all;
        int keys = 0;
        double probability = 1;
        bool eligible = false;
    };
    struct Selection {
        vector<Comparison> results;
        std::optional<size_t> best;
        double threshold;
    };

  private:
    struct Member {
        int family, group, weight;
    };
    std::map<int, Member> roster;
    int maxWeight = 0;
    using Row = std::tuple<uint64_t, int, int, int>;
    using Panel = std::map<Row, int>;
    Panel organize(span<const Match> games) const {
        require(!games.empty() && games.size() <= size_t(std::numeric_limits<int>::max()) / 2 / maxWeight,
                "invalid panel size");
        Panel panel;
        std::map<std::pair<uint64_t, int>, size_t> fills;
        for (auto &g : games) {
            require(g.valid() && roster.contains(g.opponent), "unrecognized result");
            require(panel.emplace(Row{g.key, g.layout, g.opponent, g.seat}, g.points).second,
                    "repeated game");
            ++fills[{g.key, g.layout}];
        }
        for (auto &[_, count] : fills)
            require(count == 2 * roster.size(), "missing opponent or seat");
        return panel;
    }
    Comparison evaluate(const Panel &parent, const Panel &child) const {
        require(parent.size() == child.size(), "unpaired panel");
        std::map<uint64_t, int> signedTotals;
        Comparison c;
        for (const auto &[row, p] : parent) {
            auto [key, layout, id, seat] = row;
            auto it = child.find(row);
            require(it != child.end(), "mismatched starts");
            auto [family, group, w] = roster.at(id);
            int q = it->second;
            c.family[family].record(p, q, w);
            c.group[group].record(p, q, w);
            c.all.record(p, q, w);
            signedTotals[key] += (q - p) * w;
        }
        vector<int> scores;
        for (auto &[_, score] : signedTotals)
            scores.push_back(score);
        c.keys = int(scores.size());
        c.probability = Competitive::clusterTail(scores);
        return c;
    }

  public:
    explicit RetentionScreen(span<const Opponent> opponents) {
        require(!opponents.empty() && opponents.size() <= size_t(std::numeric_limits<int>::max()),
                "empty or excessive roster");
        std::map<int, int> groups, members;
        for (auto [id, f, g] : opponents) {
            require(id >= 0 && f >= 0 && g >= 0 && roster.emplace(id, Member{f, g, 0}).second,
                    "invalid opponent");
            require(groups.emplace(f, g).first->second == g, "family assigned to multiple groups");
            ++members[f];
        }
        int denominator = 1;
        for (auto &[_, n] : members) {
            int m = n / std::gcd(denominator, n);
            require(denominator <= std::numeric_limits<int>::max() / m, "family weights too large");
            denominator *= m;
        }
        for (auto &[_, x] : roster) {
            x.weight = denominator / members.at(x.family);
            maxWeight = std::max(maxWeight, x.weight);
        }
    }
    // A group cannot decline. Within a group, bound the allowed decline
    // of any one family as a fraction of its attainable score.
    Selection select(span<const Match> original, span<const span<const Match>> candidates, int minKeys,
                     double familyTolerance, double risk = .05) const {
        require(!candidates.empty() && minKeys > 0 && familyTolerance >= 0 && familyTolerance <= 1 &&
                    risk > 0 && risk < 1,
                "invalid screening plan");
        auto parent = organize(original);
        Selection out{{}, std::nullopt, risk / candidates.size()};
        for (auto games : candidates) {
            auto c = evaluate(parent, organize(games));
            require(c.keys >= minKeys, "insufficient independent starts");
            c.eligible = c.all.child > c.all.parent && c.probability <= out.threshold;
            for (auto &[_, s] : c.group)
                c.eligible &= s.child >= s.parent;
            for (auto &[_, s] : c.family)
                c.eligible &= s.delta() >= -familyTolerance;
            if (c.eligible && (!out.best || c.all.child > out.results[*out.best].all.child))
                out.best = out.results.size();
            out.results.push_back(std::move(c));
        }
        return out;
    }
};
} // namespace sb
