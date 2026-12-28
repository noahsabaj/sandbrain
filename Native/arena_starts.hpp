#pragma once
#include "package.hpp"
#include <optional>
#include <random>
#include <numbers>

namespace sb {
// Sample starts in the actual arena. A low obstacle can stop movement
// without blocking sight. Any reachability criterion belongs to the host.
class ArenaStarts {
  public:
    struct Point {
        float x, y;
        bool operator==(const Point &) const = default;
    };
    struct Box {
        Point lo, hi;
        bool opaque = true;
    };
    struct Pair {
        Point first, second;
        bool operator==(const Pair &) const = default;
    };

  private:
    Box limits;
    std::vector<Box> obstacles;
    float margin;
    static bool valid(Point p) { return std::isfinite(p.x) && std::isfinite(p.y); }
    static bool valid(const Box &b) {
        return valid(b.lo) && valid(b.hi) && b.lo.x < b.hi.x && b.lo.y < b.hi.y;
    }
    // Clip the segment to the rectangle. Count grazing contact as blocked.
    static bool hits(Point a, Point b, const Box &box, float clearance) {
        double lower = 0, upper = 1;
        auto clip = [&](double from, double to, double lo, double hi) {
            lo -= clearance;
            hi += clearance;
            if (to == from)
                return lo <= from && from <= hi;
            double t = (lo - from) / (to - from), u = (hi - from) / (to - from);
            lower = std::max(lower, std::min(t, u));
            upper = std::min(upper, std::max(t, u));
            return lower <= upper;
        };
        return clip(a.x, b.x, box.lo.x, box.hi.x) && clip(a.y, b.y, box.lo.y, box.hi.y);
    }

  public:
    ArenaStarts(Box bounds, std::span<const Box> blocks, float clearance)
        : limits(bounds), obstacles(blocks.begin(), blocks.end()), margin(clearance) {
        require(valid(limits) && std::isfinite(margin) && margin >= 0 &&
                    double(limits.hi.x) - limits.lo.x > 2. * margin &&
                    double(limits.hi.y) - limits.lo.y > 2. * margin,
                "invalid arena bounds or clearance");
        for (auto &b : obstacles)
            require(valid(b), "invalid obstacle");
    }
    bool free(Point p) const {
        if (!valid(p) || p.x < limits.lo.x + margin || p.x > limits.hi.x - margin ||
            p.y < limits.lo.y + margin || p.y > limits.hi.y - margin)
            return false;
        return std::none_of(obstacles.begin(), obstacles.end(), [&](const auto &b) {
            return p.x >= b.lo.x - margin && p.x <= b.hi.x + margin && p.y >= b.lo.y - margin &&
                   p.y <= b.hi.y + margin;
        });
    }
    bool visible(Point a, Point b) const {
        require(valid(a) && valid(b), "nonfinite sight line");
        return std::none_of(obstacles.begin(), obstacles.end(),
                            [&](const auto &box) { return box.opaque && hits(a, b, box, 0); });
    }
    bool traversable(Point a, Point b) const {
        if (!free(a) || !free(b))
            return false;
        return std::none_of(obstacles.begin(), obstacles.end(),
                            [&](const auto &box) { return hits(a, b, box, margin); });
    }

    // A failed search is explicit. Do not silently substitute an easier
    // situation or a colliding placement. Conditioning the sampler is not
    // necessary for inference and supplies no extra observation to the actor.
    template <class RNG, class Accept>
    std::optional<Pair> draw(RNG &rng, float distance, bool sight, unsigned budget, Accept reachable) const {
        require(budget && std::isfinite(distance) && distance > 0 && distance >= 2 * margin,
                "bad initial separation");
        auto unit = [&] { return std::generate_canonical<double, 32>(rng); };
        for (unsigned i = 0; i < budget; i++) {
            double angle = unit() * 2 * std::numbers::pi;
            Point a{float(std::lerp(double(limits.lo.x) + margin, double(limits.hi.x) - margin, unit())),
                    float(std::lerp(double(limits.lo.y) + margin, double(limits.hi.y) - margin, unit()))};
            if (!free(a))
                continue;
            Point b{float(a.x + distance * std::cos(angle)), float(a.y + distance * std::sin(angle))};
            if (!free(b) || visible(a, b) != sight)
                continue;
            double achieved = std::hypot(double(b.x) - a.x, double(b.y) - a.y);
            if (achieved < 2 * margin || std::abs(achieved - distance) > 1.e-5 * distance)
                continue;
            if (reachable(a) && reachable(b))
                return Pair{a, b};
        }
        return std::nullopt;
    }
};
} // namespace sb
