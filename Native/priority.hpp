#pragma once
#include "package.hpp"
namespace sb {
// Estimate where another independent paired rollout is worth collecting.
// Inputs are forecasts made before the first match, never its winner.
// Equal proposals are verified once. The extra capacity above two draws
// supports a matched-budget comparison with uniform replication.
struct Priority {
    float score = 0;
    bool same = false;
    template <class Action>
    static Priority assess(const Action &a, const Action &b, float pa, float pb, float va, float vb) {
        require(!a.empty() && a.size() == b.size(), "incompatible control widths");
        for (float v : {pa, pb, va, vb})
            require(v >= 0 && v <= 1, "invalid outcome probability");
        float sq = 0;
        for (size_t i = 0; i < a.size(); i++) {
            float d = a[i] - b[i];
            sq += d * d;
        }
        require(std::isfinite(sq), "invalid intervention");
        float disagreement = std::sqrt(sq) / (1 + std::sqrt(sq));
        float uncertainty = 2 * (pa * (1 - pa) + pb * (1 - pb));
        float conflict = std::min(1.f, std::abs((pa - pb) - (va - vb)) * 8);
        return {disagreement * (.25f + .5f * uncertainty + .25f * conflict), sq == 0};
    }
    int capacity() const { return same ? 1 : 2 + int(score >= .28f) + int(score >= .44f); }
    // Redistribute a fixed number of pairs from low to high priority.
    // Each marginal draw reduces the next marginal value at the same state.
    static vector<int> allocate(span<const Priority> states, int budget) {
        vector<int> count(states.size(), 1);
        vector<std::pair<float, size_t>> bids;
        for (size_t i = 0; i < states.size(); ++i) {
            require(states[i].score >= 0 && states[i].score <= 1, "bad priority");
            for (int k = 1; k < states[i].capacity(); ++k)
                bids.emplace_back(states[i].score / std::sqrt(float(k)), i);
        }
        require(budget >= int(states.size()) && budget <= int(states.size() + bids.size()),
                "impossible replication budget");
        std::stable_sort(bids.begin(), bids.end(), [](auto &a, auto &b) { return a.first > b.first; });
        for (int i = 0; i < budget - int(states.size()); ++i)
            count[bids[i].second]++;
        return count;
    }
};
} // namespace sb
