#pragma once
#include "package.hpp"
#include <map>
#include <optional>
#include <limits>
#include <numeric>
#include <set>
namespace sb {
// A training example is one genuine intervention and two terminal
// payoffs. Both players continue with the same frozen policies.
template <int H, int O> struct CounterfactualReadout {
    using Features = array<float, H>;
    using Logits = array<float, O>;
    array<double, H * O> direction{};
    int comparisons = 0, decisive = 0;
    // Input and output use hidden-major layout. A preference updates only
    // the compared columns. A tied result supplies no preference gradient.
    void learn(const Features &h, const Logits &scores, int begin, int end, int original, int alternative,
               int primaryPoints, int branchPoints) {
        require(0 <= begin && begin < end && end <= O && original >= begin && original < end &&
                    alternative >= begin && alternative < end && original != alternative,
                "invalid categorical fork");
        require(primaryPoints >= 0 && primaryPoints <= 2 && branchPoints >= 0 && branchPoints <= 2,
                "invalid half-points");
        require(std::all_of(h.begin(), h.end(), [](float v) { return std::isfinite(v); }) &&
                    std::isfinite(scores[original]) && std::isfinite(scores[alternative]),
                "nonfinite comparison");
        ++comparisons;
        if (primaryPoints == branchPoints)
            return;
        ++decisive;
        float sign = primaryPoints > branchPoints ? 1.f : -1.f;
        float weight =
            .5f * (primaryPoints - branchPoints) * logistic(sign * (scores[alternative] - scores[original]));
        for (int i = 0; i < H; i++) {
            direction[i * O + original] += weight * h[i];
            direction[i * O + alternative] -= weight * h[i];
        }
    }
    // The requested amount is the L2 length of the step in weight space.
    void propose(span<const float> parent, span<float> trial, float amount) const {
        require(parent.size() == direction.size() && trial.size() == direction.size() &&
                    parent.data() != trial.data() && std::isfinite(amount) && amount >= 0,
                "invalid readout step");
        double norm = std::inner_product(direction.begin(), direction.end(), direction.begin(), 0.);
        require(decisive > 0 && norm > 0 && std::isfinite(norm), "no evidence for an update");
        double scale = amount / std::sqrt(norm);
        for (size_t j = 0; j < direction.size(); ++j)
            trial[j] = float(parent[j] + scale * direction[j]);
    }
};

struct Competitive {
    // Scores in half-points, in the learner's perspective. Each start
    // includes both seats. Include the RNG stream in the start identity.
    struct Match {
        uint64_t key;
        int layout, opponent, seat, points;
        bool valid() const {
            return opponent >= 0 && layout >= 0 && (seat == 0 || seat == 1) && points >= 0 && points <= 2;
        }
    };
    struct Verdict {
        int keys = 0, gains = 0, losses = 0, parent = 0, child = 0;
        double probability = 1;
        bool accepted = false;
        double delta() const { return keys ? (child - parent) * 25. / keys : 0; }
    };
    // Under exchangeability of the two players within a start, each
    // nonzero paired difference has an equally likely opposite. Convolve
    // the exact signs by whole key, never independently by seat.
    // The observed sign sum or better is equivalent to selecting a
    // subset of negative signs with at most the observed negative mass.
    // Keep the lower tail only. A zero score contributes no random sign.
    static double clusterTail(span<const int> deltas) {
        int unit = 0;
        for (int d : deltas) {
            require(d != std::numeric_limits<int>::min(), "cluster score overflow");
            unit = std::gcd(unit, std::abs(d));
        }
        if (!unit)
            return 1.;
        size_t limit = 0;
        for (int d : deltas)
            if (d < 0) {
                size_t w = size_t(-d / unit);
                require(w < std::numeric_limits<size_t>::max() - limit, "sign distribution too large");
                limit += w;
            }
        vector<double> mass(limit + 1);
        mass[0] = 1.;
        size_t used = 0;
        for (int d : deltas) {
            if (d == 0)
                continue;
            size_t w = size_t(std::abs(d) / unit);
            used += std::min(w, limit - used);
            for (size_t j = used + 1; j-- > 0;)
                mass[j] = .5 * (mass[j] + (j >= w ? mass[j - w] : 0.));
        }
        return std::min(1., std::accumulate(mass.begin(), mass.end(), 0.));
    }
    static double tail(span<const int> deltas) {
        for (int d : deltas)
            require(d >= -4 && d <= 4, "invalid cluster score");
        return clusterTail(deltas);
    }
    static Verdict compare(span<const Match> a, span<const Match> b) {
        require(a.size() == b.size() && !a.empty() && a.size() % 2 == 0, "incomplete fixtures");
        struct Pair {
            int layout = 0, opponent = 0, mask = 0, delta = 0;
        };
        std::map<uint64_t, Pair> joined;
        Verdict v;
        for (size_t i = 0; i < a.size(); i++) {
            const auto &p = a[i], &q = b[i];
            require(p.key == q.key && p.layout == q.layout && p.opponent == q.opponent && p.seat == q.seat &&
                        p.points >= 0 && q.points >= 0 && p.points <= 2 && q.points <= 2 &&
                        (p.seat == 0 || p.seat == 1),
                    "mismatched contest");
            Pair &k = joined[p.key];
            if (!k.mask) {
                k.layout = p.layout;
                k.opponent = p.opponent;
            }
            require(k.layout == p.layout && k.opponent == p.opponent && !(k.mask & (1 << p.seat)),
                    "reused or inconsistent fixture");
            k.mask |= 1 << p.seat;
            k.delta += q.points - p.points;
            v.parent += p.points;
            v.child += q.points;
            v.gains += p.points < q.points;
            v.losses += p.points > q.points;
        }
        vector<int> d;
        for (const auto &[key, k] : joined) {
            require(k.mask == 3, "missing opposite seat");
            d.push_back(k.delta);
        }
        v.keys = int(d.size());
        v.probability = tail(d);
        return v;
    }
    struct Selection {
        std::optional<size_t> winner; // Empty means keep the parent.
        vector<Verdict> comparisons;
        double cutoff;
    };
    // All alternatives must be frozen before opening the same fresh panel.
    // Test each against the original parent. Only the winner is accepted.
    // The caller supplies alternatives in tie preference order.
    static Selection select(span<const Match> parent, span<const span<const Match>> alternatives,
                            int minKeys, double risk = .05) {
        require(!alternatives.empty() && minKeys > 0 && risk > 0 && risk < 1, "invalid selection budget");
        Selection result{std::nullopt, {}, risk / alternatives.size()};
        result.comparisons.reserve(alternatives.size());
        for (auto trial : alternatives) {
            auto v = compare(parent, trial);
            require(v.keys >= minKeys, "too few selection starts");
            if (v.child > v.parent && v.probability <= result.cutoff &&
                (!result.winner || v.child > result.comparisons[*result.winner].child))
                result.winner = result.comparisons.size();
            result.comparisons.push_back(v);
        }
        if (result.winner)
            result.comparisons[*result.winner].accepted = true;
        return result;
    }
    // Allocate the family-wise error budget before seeing any matches.
    // Each challenge gets one fresh validation set and one frozen proposal.
    class Gate {
        int remaining, minimum;
        double threshold;
        std::set<uint64_t> used;
        string champion;

      public:
        Gate(string initial, int attempts, int minKeys, double risk = .05)
            : remaining(attempts), minimum(minKeys), threshold(risk / std::max(1, attempts)),
              champion(std::move(initial)) {
            require(minimum > 0 && attempts > 0 && risk > 0 && risk < 1 && !champion.empty(),
                    "invalid promotion budget");
        }
        const string &current() const { return champion; }
        double cutoff() const { return threshold; }
        void exclude(uint64_t key) { used.insert(key); }
        bool passes(const Verdict &v) const { return v.child > v.parent && v.probability <= threshold; }
        // A veto still spends a trial and reserves its validation keys.
        Verdict challenge(const string &parent, const string &child, span<const Match> a,
                          span<const Match> b, bool eligible = true) {
            require(remaining > 0 && parent == champion && parent != child && !child.empty(),
                    "stale proposal or exhausted budget");
            auto v = compare(a, b);
            require(v.keys >= minimum, "insufficient paired starts");
            for (const auto &m : a)
                if (used.contains(m.key))
                    throw std::invalid_argument("validation start already used");
            for (const auto &m : a)
                used.insert(m.key);
            --remaining;
            v.accepted = eligible && passes(v);
            if (v.accepted)
                champion = child;
            return v;
        }
    };
};
} // namespace sb
