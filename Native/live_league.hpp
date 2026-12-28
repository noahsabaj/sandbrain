#pragma once
#include "package.hpp"
#include <limits>
#include <random>
namespace sb {
// Give each concurrently trained policy a contiguous input and gradient
// region while pairing physical seats from different policies. One block
// is a group of parallel games. Adjacent blocks reverse the matchup.
class LiveLeague {
  public:
    struct Seat {
        unsigned physical, rival, opening;
        bool operator==(const Seat &) const = default;
    };
    struct Layout {
        unsigned players, gamesPerSide;
        vector<Seat> seats;
        unsigned owner(unsigned logical) const {
            require(logical < seats.size(), "unknown logical seat");
            return logical / (2 * gamesPerSide);
        }
        unsigned games() const { return players * gamesPerSide; }
    };
    template <class RNG>
    static Layout arrange(unsigned players, unsigned pairs, unsigned width, unsigned visits, RNG &rng) {
        require(players >= 2 && pairs > 0 && width > 0 && visits <= pairs / (players - 1),
                "invalid league dimensions");
        constexpr auto limit = std::numeric_limits<unsigned>::max();
        require(width <= limit / 4 / players / pairs, "league too large");
        unsigned local = 2 * pairs * width;
        Layout layout{players, local, vector<Seat>(size_t(players) * 2 * local)};
        vector<unsigned> offsets(pairs);
        for (unsigned i = 1; i < players; i++)
            for (unsigned j = 0; j < visits; j++)
                offsets[(i - 1) * visits + j] = i;
        std::shuffle(offsets.begin(), offsets.end(), rng);
        for (unsigned player = 0; player < players; player++)
            for (unsigned column = 0; column < local; column++) {
                unsigned block = column / width;
                unsigned delta = offsets[block / 2];
                if (block % 2 && delta)
                    delta = players - delta;
                unsigned left = (player + players - delta) % players;
                unsigned right = (player + delta) % players;
                unsigned start = (block / 2) * width + column % width;
                unsigned base = player * local * 2 + column;
                layout.seats[base] = {player * local + column, right, start};
                layout.seats[base + local] = {layout.games() + left * local + column, left, start};
            }
        return layout;
    }
};
} // namespace sb
