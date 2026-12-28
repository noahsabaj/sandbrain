#pragma once
#include "skill_archive.hpp"
#include <set>

namespace sb {
// Freeze all peers at a common generation boundary. Each live learner
// meets the same mix of current opponents and archived skill leaders.
// Only Self fixtures are allowed to train on both seats.
template <size_t Skills> class Ecosystem {
  public:
    struct Id {
        int family, step;
        auto operator<=>(const Id &) const = default;
    };
    enum Source { Self, Contemporary, Retained };
    struct Fixture {
        Id rival;
        Source source;
        int learnerSeat;
    };

  private:
    std::map<int, int> latest;
    SkillArchive<Skills> archive;

  public:
    using Scores = typename SkillArchive<Skills>::Scores;
    // A partial wave must never leak a future opponent to a lagging learner.
    struct Snapshot {
        Id id;
        Scores metrics;
    };
    void publish(span<const Snapshot> wave) {
        require(!wave.empty() && (latest.empty() || latest.size() == wave.size()),
                "incomplete population wave");
        std::set<int> seen;
        for (const auto &item : wave) {
            auto [family, step] = item.id;
            require(family >= 0 && step >= 0 && seen.insert(family).second &&
                        (latest.empty() || (latest.contains(family) && latest.at(family) < step)),
                    "invalid population identity");
            for (double v : item.metrics)
                if (!std::isfinite(v))
                    throw std::invalid_argument("invalid skill");
        }
        for (const auto &item : wave) {
            auto [family, step] = item.id;
            latest[family] = step;
            archive.add(family, step, item.metrics);
        }
    }
    const auto &skills() const { return archive; }
    int current(int id) const { return latest.at(id); }
    // Each pair is played from opposite seats. Use the same random
    // opening (including its map) for those two entries.
    template <class RNG> vector<Fixture> schedule(int learner, int selfPairs, int repeats, RNG &rng) const {
        require(latest.contains(learner) && selfPairs >= 0 && repeats > 0, "invalid league request");
        vector<Fixture> pairs;
        for (int k = 0; k < selfPairs; k++)
            pairs.push_back({{learner, current(learner)}, Self, 0});
        for (int k = 0; k < repeats; k++)
            for (auto [family, step] : latest) {
                pairs.push_back({{family, step}, Contemporary, 0});
                auto pool = archive.retained(family);
                // Prefer a specialist distinct from the current player, if available.
                if (pool.size() > 1)
                    std::erase_if(pool, [&](const auto &e) { return e.step == step; });
                auto j = std::uniform_int_distribution<size_t>(0, pool.size() - 1)(rng);
                pairs.push_back({{family, pool[j].step}, Retained, 0});
            }
        std::shuffle(pairs.begin(), pairs.end(), rng);
        vector<Fixture> result;
        result.reserve(2 * pairs.size());
        for (auto m : pairs) {
            result.push_back(m);
            m.learnerSeat = 1;
            result.push_back(m);
        }
        return result;
    }
};
} // namespace sb
