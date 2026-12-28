#include "live_league.hpp"
#include "test_helpers.hpp"
using namespace sb;
namespace {
void check(unsigned population, unsigned pairs, unsigned width, unsigned visits) {
    std::mt19937 a(1301), b(a);
    auto order = LiveLeague::arrange(population, pairs, width, visits, a);
    auto same = LiveLeague::arrange(population, pairs, width, visits, b);
    require(same.seats == order.seats && order.games() == 2 * width * pairs * population,
            "bad fixture count or randomization");
    unsigned n = order.games(), m = order.gamesPerSide;
    vector<unsigned> owners(n * 2, population);
    for (unsigned i = 0; i < 2 * n; i++) {
        auto row = order.seats.at(i);
        require(row.physical < 2 * n && owners.at(row.physical) == population, "not a permutation");
        owners[row.physical] = order.owner(i);
        require(row.physical / n == i / m % 2 && row.physical % m == i % m, "side or column changed");
    }
    for (unsigned player = 0; player < population; player++) {
        vector<unsigned> counts(population);
        for (unsigned col = 0; col < 2 * m; col++) {
            unsigned i = player * 2 * m + col;
            auto [p, rival, key] = order.seats.at(i);
            require(rival == owners.at((p + n) % (n * 2)) && key < pairs * width, "wrong opponent or start");
            counts.at(rival)++;
            int other =
                int(i) + (col < m ? int(m) : -int(m)) + ((col / width) % 2 ? -int(width) : int(width));
            auto reverse = order.seats.at(other);
            require(reverse.rival == rival && reverse.opening == key && reverse.physical / n != p / n,
                    "missing paired reversal");
        }
        for (unsigned other = 0; other < population; other++) {
            unsigned expected = other == player ? pairs - (population - 1) * visits : visits;
            require(counts[other] == 4 * width * expected, "unbalanced gradient opportunities");
        }
    }
}
} // namespace
int main() {
    for (unsigned n : {2, 3, 5, 6, 7})
        for (unsigned width : {1, 5, 32})
            for (unsigned k : {0, 1, 2})
                check(n, 2 * n, width, k);
    check(6, 8, 32, 1);
    check(6, 8, 32, 0);
    check(4, 3, 32, 1);
    std::mt19937 random(1);
    test::rejects([&] { LiveLeague::arrange(6, 4, 32, 1, random); }, "too few places");
    test::rejects([&] { LiveLeague::arrange(2, 4, 0, 1, random); }, "no games");
    test::rejects([&] { LiveLeague::arrange(6, 8, ~0u, 1, random); }, "overflow");
}
