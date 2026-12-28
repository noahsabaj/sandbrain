#include "routed_marginals.hpp"
#include "test_helpers.hpp"
namespace {
using Gate = sb::RoutedMarginals<3, 7, 64>;
using sb::test::closeEnough;
using sb::test::rejects;
constexpr Gate::Edges boundaries{0, 2, 5, 7};
constexpr Gate::Prob p{.75, .25, .25, .25, .5, 0., 1.}, q{.5, .5, .125, .875, 0., 1., 0.},
    w{1., -1., .125, .25, -.75, -1.25, 0.};
Gate::Quantiles points() {
    Gate::Quantiles qs;
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            qs[8 * i + j] = {(i + .5) / 8., (j + .5) / 8., ((i + j) % 8 + .5) / 8.};
    return qs;
}
void exhaustive() {
    auto sampler = [](const Gate::Prob &dist, unsigned h, int sample) {
        double threshold = (sample + .5) / 8;
        for (unsigned i = boundaries[h]; i < boundaries[h + 1]; i++)
            if ((threshold -= dist[i]) < 0.)
                return i;
        throw std::logic_error("incomplete test distribution");
    };
    for (double bias : {-10., -.875, 0., .25, 1.25, 1.375, 1.5, 2., 10.}) {
        auto est = Gate::project(boundaries, p, q, w, bias, points());
        Gate::Prob truth{};
        for (int i = 0; i < 512; i++) {
            double score = bias;
            unsigned a[3], b[3];
            for (int h = 0; h < 3; h++) {
                int s = (i >> (3 * h)) % 8;
                a[h] = sampler(p, h, s);
                b[h] = sampler(q, h, s);
                score += w[b[h]] - w[a[h]];
            }
            for (int h = 0; h < 3; h++)
                truth[score > 0 ? b[h] : a[h]] += 1. / 512;
        }
        for (unsigned j = 0; j < truth.size(); j++)
            closeEnough(est[j], truth[j], "different routed probabilities", 1.e-12);
    }
}
void checks() {
    auto u = points();
    auto tie = Gate::project(boundaries, p, q, Gate::Prob{}, 0, u);
    sb::require(tie == p, "a tied gate replaced the parent");
    using Binary = sb::RoutedMarginals<1, 2, 3>;
    auto unbalanced = Binary::project({0, 2}, {.3, .7}, {.1, .9}, {0, 1}, -.001, {});
    closeEnough(unbalanced[0], .1, "single head exact integration");
    closeEnough(unbalanced[1], .9, "binary normalization");
    auto original = Gate::project(boundaries, p, p, w, .25, u);
    for (int i = 0; i < 7; i++)
        closeEnough(original[i], p[i], "unexpected mass transfer");
    auto bad = p;
    bad[0] = 0;
    rejects([&] { Gate::project(boundaries, bad, q, w, -1, u); }, "bad normalization");
    rejects([&] { Gate::project({0, 2, 2, 7}, p, q, w, 0, u); }, "empty action");
    rejects([&] { Gate::project({0, 8, 3, 7}, p, q, w, 0, u); }, "out-of-range action");
    bad = p;
    bad[4] = NAN;
    rejects([&] { Gate::project(boundaries, bad, q, w, 0, u); }, "invalid input");
    rejects([&] { Gate::project(boundaries, p, q, w, NAN, u); }, "invalid offset");
    u[32][1] = 1;
    rejects([&] { Gate::project(boundaries, p, q, w, 0, u); }, "endpoint quantile");
}
} // namespace
int main() {
    exhaustive();
    checks();
}
