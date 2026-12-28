#include "league.hpp"
#include "test_helpers.hpp"

using namespace sb;
using test::rejects;
using Circuit = Evolving<6, 8, 2, 4>;
int main() try {
    rejects([] { League<Circuit> bad(7, 1, 10); }, "unmatched player");
    rejects([] { League<Circuit> bad(8, 0, 10); }, "zero parents");
    League<Circuit> league(8, 2, 1661), restored(8, 2, 1661);
    rejects([&] { league.reproduce(); }, "reproduction without results");
    rejects([&] { league.schedule(7); }, "unbalanced games");
    for (int generation = 0; generation < 8; ++generation) {
        auto a = league.schedule(32), b = restored.schedule(32);
        require(std::equal(a.begin(), a.end(), b.begin()), "schedule replay");
        rejects([&] { league.schedule(32); }, "replaced pending fixture");
        rejects([&] { league.elite(); }, "ranks without results");
        vector<uint8_t> seat;
        for (int i = 0; i < 32; i += 2) {
            require(a[i] == a[i + 33] && a[i + 1] == a[i + 32] && a[i] != a[i + 1], "asymmetric pairing");
            uint8_t x = a[i] > a[i + 1];
            seat.push_back(x);
            seat.push_back(1 - x);
        }
        rejects([&] { league.score(span(seat).first(31)); }, "partial outcomes");
        seat[17] += 2;
        rejects([&] { league.score(seat); }, "unknown winner");
        seat[17] -= 2;
        auto wins = league.score(seat);
        require(wins[0] == 8 && wins[7] == 0 && std::accumulate(wins.begin(), wins.end(), 0) == 32,
                "wrong winner");
        rejects([&] { league.score(seat); }, "double counting");
        auto bad = wins;
        ++bad[0];
        --bad[7];
        rejects([&] { restored.restoreStandings(bad); }, "invalid wins");
        restored.restoreStandings(wins);
        auto before = league.players();
        auto order = league.elite();
        vector<int> selected(order.begin(), order.end());
        league.reproduce();
        restored.reproduce();
        for (int k = 0; k < 8; ++k) {
            auto &current = league.players()[k];
            require(league.lineage()[k] == selected[k % 2], "wrong parent");
            if (k < 2)
                require(!std::memcmp(&current, &before[selected[k]], sizeof(current)), "elite mutation");
            require(!std::memcmp(&current, &restored.players()[k], sizeof(current)), "reproduction changed");
            current.validate();
        }
    }
    std::cout << "paired selection and replay passed\n";
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
