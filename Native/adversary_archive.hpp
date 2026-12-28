#pragma once
#include "skill_archive.hpp"

namespace sb {
// Preserve policies by what they beat. Evaluate the whole population
// before changing its sparring partners. Fixed opponents keep their
// identities over time. Peer measurements refer only to the latest wave.
template <size_t Players, size_t Targets> class AdversaryArchive {
    static_assert(Players >= 3 && Targets > 0);

  public:
    struct Performance {
        std::array<double, Targets> againstFixed;
        std::array<double, Players> againstPeers;
    };
    using Wave = std::array<Performance, Players>;
    struct Policy {
        size_t player;
        int step;
        bool operator==(const Policy &) const = default;
    };
    struct Opponents {
        Policy counter, specialist, former;
        size_t weakest;
        bool operator==(const Opponents &) const = default;
    };

  private:
    SkillArchive<Targets + 1> archive;
    int latest = -1;
    Wave current{};
    static void checkRate(double x) { require(x >= 0. && x <= 1., "invalid competition score"); }

  public:
    void publish(int step, const Wave &wave) {
        require(step > latest, "publish generations in order");
        // Validate the whole roster before changing any historical best.
        for (const auto &policy : wave) {
            for (double x : policy.againstFixed)
                checkRate(x);
            for (double x : policy.againstPeers)
                checkRate(x);
        }
        for (size_t i = 0; i < Players; i++) {
            const auto &rates = wave[i].againstFixed;
            typename SkillArchive<Targets + 1>::Scores scores{};
            std::copy(rates.begin(), rates.end(), scores.begin());
            scores.back() = std::accumulate(rates.begin(), rates.end(), 0.) / Targets;
            archive.add(int(i), step, scores);
        }
        latest = step;
        current = wave;
    }
    // The counter is the peer with the lowest learner score in direct
    // matches. The specialist is a different lineage's best saved player
    // against the fixed opponent where the learner scored lowest. The
    // learner also meets its own strongest recorded all-around version.
    Opponents choose(size_t learner) const {
        require(learner < Players && latest >= 0, "unknown learner or empty archive");
        const auto &row = current[learner];
        const auto &fixed = row.againstFixed;
        size_t weakness = size_t(std::min_element(fixed.begin(), fixed.end()) - fixed.begin());
        auto rotated = [&](size_t offset) { return (learner + offset) % Players; };
        size_t counter = rotated(1);
        for (size_t j = 2; j < Players; j++) {
            size_t peer = rotated(j);
            if (row.againstPeers[peer] < row.againstPeers[counter])
                counter = peer;
        }
        Policy rival{};
        double score = -1.;
        for (size_t j = 1; j < Players; j++) {
            size_t peer = rotated(j);
            if (peer == counter)
                continue;
            auto candidate = archive.best(int(peer), weakness);
            if (candidate.scores[weakness] > score) {
                score = candidate.scores[weakness];
                rival = {peer, candidate.step};
            }
        }
        return {{counter, latest}, rival, {learner, archive.best(int(learner), Targets).step}, weakness};
    }
};
} // namespace sb
