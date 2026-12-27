#pragma once
#include <array>
#include <cstddef>
namespace sb {
struct AlternativesCount {
    int unique{}, refilled{}, attempts{};
};
// Classify the entire initial population first. Resampling must not steal a
// distinct later slot or advance the actor's own action or simulation streams.
template <class Command, std::size_t N, class Key, class Sample>
AlternativesCount distinctAlternatives(std::array<Command, N> &moves, Key key, Sample sample, int retries) {
    static_assert(N > 0);
    auto signatures = moves;
    std::array<int, N> first{};
    AlternativesCount counts{};
    for (std::size_t i = 0; i < N; ++i) {
        signatures[i] = key(moves[i]);
        std::size_t j = 0;
        while (j < i && signatures[j] != signatures[i])
            ++j;
        first[i] = int(j);
        counts.unique += i == j;
    }
    for (std::size_t i = 1; i < N; ++i) {
        if (int(i) == first[i])
            continue;
        // The standard planner reuses exact duplicates and selects the first
        // maximum. Alias exhausted slots to the existing representative.
        moves[i] = moves[first[i]];
        for (int t = 0; t < retries; ++t) {
            ++counts.attempts;
            auto candidate = sample();
            auto s = key(candidate);
            std::size_t j = 0;
            while (j < N && signatures[j] != s)
                ++j;
            if (j != N)
                continue;
            signatures[i] = s;
            moves[i] = candidate;
            ++counts.refilled;
            break;
        }
    }
    return counts;
}
} // namespace sb
