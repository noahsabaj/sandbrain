#include "arena_starts.hpp"
#include "test_helpers.hpp"
namespace {
using namespace sb;
using test::rejects;
using Map = ArenaStarts;
constexpr Map::Box world{{-100, -100}, {100, 100}};
constexpr std::array block{Map::Box{{-7, -10}, {8, 10}, true}, Map::Box{{20, -50}, {26, 50}, false}};
void bounds() {
    Map map(world, block, 2);
    require(map.free({-98, 0}) && !map.free({-98.1f, 0}), "wrong wall margin");
    require(!map.free({10, 0}) && map.free({10.5f, 0}), "wrong obstacle margin");
    require(!map.free({NAN, 0}), "nonfinite start");
    require(!map.visible({-40, 0}, {40, 0}) && !map.visible({0, 60}, {0, -60}), "missed crossing");
    require(!map.visible({40, 10}, {-30, 10}) && map.visible({-45, 11}, {30, 11}), "grazing");
    require(map.visible({16, 4}, {40, 4}) && !map.traversable({16, 4}, {40, 4}), "low obstacle");
    require(!map.traversable({-60, 11}, {0, 11}) && map.traversable({-60, 13}, {0, 13}),
            "movement clearance");
}
void sampling() {
    Map map(world, block, 2);
    std::mt19937 a(87), b(a);
    auto connected = [](Map::Point p) { return p.x < 50.f; };
    for (int k = 0; k < 300; k++) {
        float d = 45.f + k % 30;
        auto pair = map.draw(a, d, k % 2, 5000, connected);
        require(pair && pair == map.draw(b, d, k % 2, 5000, connected), "non-reproducible placement");
        auto [x, y] = *pair;
        require(map.free(x) && map.free(y) && connected(x) && connected(y) &&
                    map.visible(x, y) == bool(k % 2),
                "invalid start");
        test::closeEnough(std::hypot(x.x - y.x, x.y - y.y), d, "wrong distance");
    }
    require(!Map(world, {}, 1).draw(a, 20, false, 30, connected), "impossible concealment");
    require(!map.draw(a, 20, true, 100, [](auto) { return false; }), "disconnected spawn");
    rejects([&] { map.draw(a, 2, true, 10, connected); }, "overlap");
    rejects([&] { map.draw(a, 90, true, 0, connected); }, "no search");
    rejects([] { Map x(world, block, 100); }, "empty map");
    rejects([] { Map x(world, std::array{Map::Box{{1, 1}, {0, 2}}}, 0); }, "reversed box");
}
} // namespace
int main() {
    bounds();
    sampling();
}
