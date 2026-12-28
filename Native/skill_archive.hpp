#pragma once
#include "package.hpp"
#include <map>

namespace sb {
// Score snapshots on a common panel with higher values indicating better performance.
// Keep each family's leaders independently. The caller owns the immutable model files.
template <size_t Skills> class SkillArchive {
    static_assert(Skills > 0);

  public:
    using Scores = array<double, Skills>;
    struct Entry {
        int family, step;
        Scores scores;
        bool operator==(const Entry &) const = default;
    };

  private:
    struct Family {
        // Keep measurements even for displaced steps to detect a changed checkpoint ID.
        std::map<int, Scores> measured;
        array<int, Skills> leaders{};

        auto distinct() const {
            auto ids = leaders;
            std::sort(ids.begin(), ids.end());
            auto last = std::unique(ids.begin(), ids.end());
            return std::pair{ids, size_t(last - ids.begin())};
        }
    };
    std::map<int, Family> families;

    const Family &known(int family) const {
        auto it = families.find(family);
        require(it != families.end(), "unknown skill archive family");
        return it->second;
    }

    static void append(vector<Entry> &result, int family, const Family &group) {
        auto [ids, count] = group.distinct();
        for (size_t i = 0; i < count; ++i)
            result.push_back({family, ids[i], group.measured.at(ids[i])});
    }

  public:
    // Returns true when a leader changes. Ties go to the earlier training step
    // regardless of the order in which the measurements arrive.
    bool add(int family, int step, const Scores &scores) {
        require(family >= 0 && step >= 0, "negative checkpoint identity");
        require(std::all_of(scores.begin(), scores.end(), [](double v) { return std::isfinite(v); }),
                "invalid skill measurement");
        auto &group = families[family];
        auto [row, inserted] = group.measured.emplace(step, scores);
        if (!inserted) {
            require(row->second == scores, "conflicting scores for one checkpoint");
            return false;
        }
        if (group.measured.size() == 1) {
            group.leaders.fill(step);
            return true;
        }
        bool changed = false;
        for (size_t k = 0; k < Skills; ++k) {
            int &id = group.leaders[k];
            double previous = group.measured.at(id)[k];
            if (scores[k] > previous || (scores[k] == previous && step < id)) {
                id = step;
                changed = true;
            }
        }
        return changed;
    }

    Entry best(int family, size_t skill) const {
        require(skill < Skills, "invalid skill index");
        const Family &group = known(family);
        int id = group.leaders[skill];
        return {family, id, group.measured.at(id)};
    }

    // Canonical order by (family, step), once per retained checkpoint.
    vector<Entry> retained(int family) const {
        require(family >= 0, "negative family ID");
        vector<Entry> result;
        auto it = families.find(family);
        if (it != families.end())
            append(result, family, it->second);
        return result;
    }
    vector<Entry> retained() const {
        vector<Entry> result;
        for (const auto &[family, group] : families)
            append(result, family, group);
        return result;
    }

    // Sampling is uniform over models. Leading multiple skills earns one ticket.
    template <class Generator> Entry sample(int family, Generator &rng) const {
        const Family &group = known(family);
        auto [ids, count] = group.distinct();
        int id = ids[std::uniform_int_distribution<size_t>(0, count - 1)(rng)];
        return {family, id, group.measured.at(id)};
    }
};
} // namespace sb
