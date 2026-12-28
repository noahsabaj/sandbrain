#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sb {

// Within one position, a draw names a pair of matched futures. Its identity
// is local to that position. Draws may change the future, never the fork.
class PairedOutcomes {
    std::uint64_t streams = 0;
    int left = 0, right = 0, squares = 0;
    double units() const {
        if (!streams)
            throw std::invalid_argument("missing paired outcomes");
        return 2. * count();
    }

  public:
    void add(unsigned draw, int parent, int proposal) {
        if (draw >= 64 || parent < 0 || parent > 2 || proposal < 0 || proposal > 2)
            throw std::invalid_argument("invalid paired replay");
        auto bit = std::uint64_t(1) << draw;
        if (streams & bit)
            throw std::invalid_argument("reused paired replay");
        streams |= bit;
        left += parent;
        right += proposal;
        squares += (proposal - parent) * (proposal - parent);
    }
    unsigned count() const noexcept { return std::popcount(streams); }
    bool overlaps(const PairedOutcomes &other) const noexcept { return (streams & other.streams) != 0; }
    // Expected game scores in parent, proposal order, counting a draw as half a win.
    std::array<double, 2> expectedScores() const {
        const double scale = units();
        return {left / scale, right / scale};
    }
    double mean() const { return (right - left) / units(); }
    // Unbiased when different draw IDs use independent future streams.
    double variance() const {
        double n = count();
        if (n < 2)
            throw std::invalid_argument("variance requires two futures");
        double sum = right - left;
        return (n * squares - sum * sum) / (4 * n * (n - 1));
    }
    double crossProduct() const {
        double m = mean();
        return m * m - variance() / count();
    }
};

// Scope identifies an intervention, never an action-hold period. The host
// supplies segment boundaries, e.g. a state transition or end of an episode.
enum class Scope : unsigned { Decision, Segment, Remainder };

struct ReplayPilot {
    std::uint64_t key; // Both seats and all scopes of one start share this key.
    Scope scope;
    PairedOutcomes outcomes;
};

// Learn the second moment of the true paired effect from independent pilots.
// Each key is predicted using pilots only from other folds. Confirmations
// must be sampled after allocation and kept out of this calibration.
class ReplayEvidence {
    static constexpr std::size_t folds = 3;
    struct Moments {
        double signal = 0, noise = 0;
        std::size_t positions = 0;
        void observe(const PairedOutcomes &x) {
            signal += x.crossProduct();
            noise += x.variance();
            ++positions;
        }
    };
    std::array<std::array<Moments, folds>, 3> training{};
    static std::size_t index(Scope scope) {
        auto i = std::size_t(scope);
        if (i > 2)
            throw std::invalid_argument("unknown intervention scope");
        return i;
    }

  public:
    struct Estimate {
        double mean, variance, reliability;
        double effect() const { return mean * reliability; }
    };

    explicit ReplayEvidence(std::span<const ReplayPilot> pilots) {
        for (const auto &p : pilots) {
            auto &scope = training[index(p.scope)];
            for (std::size_t f = 0; f < folds; ++f)
                if (f != p.key % folds)
                    scope[f].observe(p.outcomes);
        }
    }
    Estimate estimate(const ReplayPilot &pilot, const PairedOutcomes &labels) const {
        if (pilot.outcomes.count() < 2 || labels.count() < 2 || pilot.outcomes.overlaps(labels))
            throw std::invalid_argument("need disjoint pilot and confirmation pairs");
        auto &m = training[index(pilot.scope)][pilot.key % folds];
        if (!m.positions)
            return {labels.mean(), labels.variance(), 0};
        double signal = std::max(0., m.signal / m.positions);
        // Two residual degrees of freedom from the other keys damp unstable
        // variances at a position with few draws. Keep exact zero noise.
        double df = labels.count() - 1;
        double variance = (2 * m.noise / m.positions + df * labels.variance()) / (2 + df);
        double reliability = signal > 0 ? signal / (signal + variance / labels.count()) : 0;
        return {labels.mean(), variance, reliability};
    }

    // Fixed number of confirmations, separate from pilot costs. A high
    // conditional variance and a plausible effect increase the value of a
    // draw. The reduction in variance of the mean falls as 1 / (n * (n+1)).
    static std::vector<unsigned> allocate(std::span<const PairedOutcomes> pilots, std::size_t budget,
                                          unsigned minimum, unsigned maximum) {
        if (pilots.empty() || minimum < 2 || maximum < minimum || maximum > 62 ||
            budget / pilots.size() < minimum || (budget - 1) / pilots.size() >= maximum)
            throw std::invalid_argument("impossible confirmation budget");
        std::vector<unsigned> counts(pilots.size(), minimum);
        std::vector<double> priority;
        using Bid = std::pair<double, std::size_t>;
        std::priority_queue<Bid> bids;
        auto bid = [&](std::size_t i) {
            double n = counts[i];
            if (n < maximum)
                bids.emplace(priority[i] / (n * (n + 1)), pilots.size() - 1 - i);
        };
        for (const auto &p : pilots) {
            if (p.count() > 64 - maximum)
                throw std::invalid_argument("insufficient distinct future streams");
            double variance = p.variance();
            // A small exploration term keeps an observed tie from implying
            // certainty. This acquisition rule never uses a confirmation.
            double uncertainty = (variance * (p.count() - 1) + .5) / (p.count() + 1);
            priority.push_back(uncertainty * (.25 + std::abs(p.mean())));
            bid(priority.size() - 1);
        }
        for (auto remaining = budget - minimum * pilots.size(); remaining > 0; --remaining) {
            std::size_t i = pilots.size() - 1 - bids.top().second;
            bids.pop();
            ++counts[i];
            bid(i);
        }
        return counts;
    }
};

// Each path gets equal mass, regardless of duration or number of saved
// samples. A host may use reservoir samples of actual disagreements. Use
// pilot paths only when outcome labels come from independent confirmations.
template <class Sample, class Visit>
void sequenceCredit(std::span<const std::span<const Sample>> paths, double effect, Visit visit) {
    if (paths.empty() || !(std::abs(effect) <= 1) ||
        std::any_of(paths.begin(), paths.end(), [](auto path) { return path.empty(); }))
        throw std::invalid_argument("invalid behavioral comparison");
    if (effect == 0)
        return;
    for (auto path : paths) {
        double share = effect / paths.size() / path.size();
        for (const auto &sample : path)
            visit(sample, share);
    }
}
} // namespace sb
