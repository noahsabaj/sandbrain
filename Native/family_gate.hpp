#pragma once
#include "competitive.hpp"

namespace sb {
// A validation key identifies one independent start against one opponent
// family. The caller pairs both seats, uses Match::opponent to label that
// family, and reserves an equal number of keys for each registered family.
class FamilyGate : private Competitive::Gate {
  public:
    using Match = Competitive::Match;
    struct Verdict : Competitive::Verdict {
        std::map<int, Competitive::Verdict> byFamily;
        int improved = 0, regressed = 0;
        bool pooledPass = false;
    };

    FamilyGate(string initial, int attempts, int minKeysPerFamily, vector<int> expectedFamilies,
               double risk = .05)
        : Gate(std::move(initial), attempts, minKeysPerFamily, risk),
          families(expectedFamilies.begin(), expectedFamilies.end()), minimum(minKeysPerFamily) {
        require(families.size() >= 2 && families.size() == expectedFamilies.size(),
                "need distinct validation families");
    }
    using Gate::current;
    using Gate::cutoff;
    using Gate::exclude;

    // Only the pooled exact sign-flip probability is tested. Per-family
    // signs constrain promotion without claiming separate significance.
    // A valid rejection consumes its keys and one of the planned trials.
    Verdict challenge(const string &parent, const string &child, span<const Match> original,
                      span<const Match> proposed) {
        require(original.size() == proposed.size() && original.size() % (2 * families.size()) == 0 &&
                    original.size() / (2 * families.size()) >= size_t(minimum) &&
                    original.size() <= size_t(std::numeric_limits<int>::max() / 2),
                "invalid size for family panel");

        struct Slice {
            vector<Match> before, after;
        };
        std::map<int, Slice> slices;
        for (size_t i = 0; i < original.size(); ++i) {
            const Match &m = original[i];
            if (!families.contains(m.opponent))
                throw std::invalid_argument("unexpected validation family");
            auto &s = slices[m.opponent];
            s.before.push_back(m);
            s.after.push_back(proposed[i]);
        }

        Verdict result;
        for (int family : families) {
            const auto &s = slices[family];
            require(s.before.size() == original.size() / families.size(), "unequal family exposure");
            auto v = Competitive::compare(s.before, s.after);
            result.byFamily.emplace(family, v);
            result.improved += v.child > v.parent;
            result.regressed += v.child < v.parent;
        }
        bool eligible = result.regressed == 0 && size_t(result.improved) > families.size() / 2;
        // The pooled check also rejects a key assigned to more than one family.
        static_cast<Competitive::Verdict &>(result) =
            Gate::challenge(parent, child, original, proposed, eligible);
        result.pooledPass = passes(result);
        return result;
    }

  private:
    std::set<int> families;
    int minimum;
};
} // namespace sb
