#include "adversary_archive.hpp"
#include "test_helpers.hpp"
namespace {
using namespace sb;
using test::rejects;
using Pool = AdversaryArchive<4, 3>;
void changes() {
    Pool league;
    rejects([&] { league.choose(0); }, "scheduled an empty population");
    Pool::Wave wave{};
    for (auto &r : wave) {
        r.againstFixed.fill(.5);
        r.againstPeers.fill(.6);
    }
    wave[0].againstFixed = {.4, .9, .7};
    wave[0].againstPeers = {0., .7, .2, .8};
    wave[1].againstFixed = {.81, .41, .5};
    wave[2].againstFixed = {1., 1., .25};
    wave[3].againstFixed = {.55, .93, .6};
    league.publish(2, wave);
    require(league.choose(0) == Pool::Opponents{{2, 2}, {1, 2}, {0, 2}, 0}, "failed to diversify");
    wave[0].againstFixed = {.42, .33, .8};
    wave[0].againstPeers = {.1, .2, .3, .4};
    wave[2].againstFixed[1] = .2;
    wave[3].againstFixed[1] = .2;
    league.publish(3, wave);
    require(league.choose(0) == Pool::Opponents{{1, 3}, {2, 2}, {0, 2}, 1}, "lost retained skill");
    wave[0].againstFixed = {.9, .85, .95};
    wave[0].againstPeers[3] = .1;
    league.publish(4, wave);
    require(league.choose(0) == Pool::Opponents{{3, 4}, {2, 2}, {0, 4}, 1}, "stale current strength");
    rejects([&] { league.publish(4, wave); }, "reused a step");
    rejects([&] { league.choose(4); }, "unknown family");
}
void validation() {
    Pool::Wave wave{};
    Pool p;
    p.publish(0, wave);
    for (size_t i = 0; i < wave.size(); i++) {
        auto out = p.choose(i);
        require(out.counter.player == (i + 1) % 4 && out.specialist.player == (i + 2) % 4, "unstable ties");
    }
    auto old = p.choose(0);
    wave[1].againstFixed.fill(1.);
    wave.back().againstPeers[0] = NAN;
    rejects([&] { p.publish(1, wave); }, "accepted an unfinished measurement");
    require(p.choose(0) == old, "partial changes escaped failed publication");
    wave.back().againstPeers[0] = 0;
    wave.back().againstFixed[0] = 1.25;
    rejects([&] { p.publish(1, wave); }, "score outside unit interval");
    wave.back().againstFixed[0] = .25;
    p.publish(1, wave);
    require(p.choose(1).former.step == 1 && p.choose(0).former.step == 0, "per-family best");
}
} // namespace
int main() {
    changes();
    validation();
}
