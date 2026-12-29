#pragma once
#include "layout.h"
#include "../package.hpp"
#include <utility>
#include <algorithm>

namespace sbx {
static_assert(Inputs == 320 && Sensory == 256 && sizeof(Weights) == sizeof(float) * Parameters);
using sb::require;
using std::span;
struct Code {
    unsigned char index[Echo];
};
struct HeadLayout {
    int groups;
    int offset[Echo + 1];
    unsigned mask;
    static HeadLayout make(span<const int> starts) {
        require(starts.size() > 1 && starts.size() <= 32 && starts[0] == 0 && starts.back() <= ActionCount,
                "invalid action layout");
        HeadLayout l{};
        l.groups = int(starts.size() - 1);
        l.mask = (1u << l.groups) - 1;
        for (int i = 0; i <= l.groups; i++) {
            if (i > 0)
                require(starts[i] > starts[i - 1], "empty action group");
            l.offset[i] = starts[i];
        }
        return l;
    }
};
inline float normal(U key, U id) {
    float a = randPair(key, id * 2u);
    float t = randPair(key, id * 2u + 1u);
    return root(-2.f * fastLog(hi(a, 1.e-7f))) * std::cos(t * 6.28318530718f);
}
inline void initialize(Weights &w, U seed) {
    std::fill_n(w.data, Parameters, 0.f);
    auto init = [&](int start, int end, float scale) {
        for (int i = start; i < end; i++)
            w.data[i] = normal(seed, i) * scale;
    };
    init(OffsetPicture, OffsetSound, 1.5f / root(Words));
    init(OffsetSound, OffsetInput, 3.5f / root(AudioSpan));
    init(OffsetInput, OffsetAction, 1.5f / root(Joined));
    init(OffsetAction, OffsetForecast, .45f / root(Readout));
    init(OffsetForecast, OffsetBias, .65f / root(ForecastIn));
    // A range of initial time constants. No activation has a prescribed role.
    for (int h = 0; h < Hidden; h++)
        w.data[OffsetBias + h] = bound(-3.f + 2.f * normal(seed, Parameters + h), -8.5f, 2.f);
    // Exchangeable initialization across commands. No special treatment
    // for weapons, steering or any individual action.
    for (int j = 0; j < Heads - Write; j++)
        w.data[OffsetY + Write + j] = -3.f + .45f * normal(seed, Parameters + Hidden + j);
    for (int j = 0; j < Readout; j++)
        w.data[OffsetAction + j * Heads + Mix] = 0;
}
inline void dense(const float *in, const float *matrix, float *out, int rows, int cols) {
    cblas_sgemv(CblasRowMajor, CblasTrans, rows, cols, 1, matrix, cols, in, 1, 0, out, 1);
}
inline void encode(const Weights &w, const Frame &frame, float *x) {
    for (int t = 0; t < Tiles; t++)
        for (int f = 0; f < Filters; f++)
            x[t * Filters + f] = visualFilter(frame.pix + t * (Words / 4), w.data + OffsetPicture, f);
    for (int a = 0; a < AudioWindows; a++)
        for (int f = 0; f < AudioFilters; f++)
            x[Visual + a * AudioFilters + f] = audioFilter(frame.pcm + a * AudioSpan, w.data + OffsetSound, f);
    std::copy_n(frame.hud, Aux, x + Visual + Auditory);
    std::copy_n(frame.last, Echo, x + Sensory);
}
inline void recurrent(const Weights &w, const float *x, float *z, float *projection) {
    dense(x, w.data + OffsetInput, z, Joined, GateRows);
    for (int j = 0; j < Hidden; j++) {
        float prior = x[Inputs + j], gate, value, h;
        gateUpdate(z[j] + w.data[OffsetBias + j], z[j + Hidden] + w.data[OffsetBias + j + Hidden], prior, gate,
                   value, h);
        z[j] = gate;
        z[j + Hidden] = value;
        projection[j] = h;
        projection[Hidden + j] = value;
    }
}
inline void readout(const Weights &w, const float *projection, float *y) {
    dense(projection, w.data + OffsetAction, y, Readout, Heads);
    for (int i = 0; i < Heads; i++)
        y[i] += w.data[OffsetY + i];
}
inline void step(const Weights &w, const Frame &frame, History &memory, Scores &scores) {
    Features feats;
    Gates gates;
    Projection proj;
    encode(w, frame, feats.x);
    std::copy_n(memory.h, Hidden, feats.x + Inputs);
    recurrent(w, feats.x, gates.p, proj.p);
    std::copy_n(proj.p, Hidden, memory.h);
    readout(w, proj.p, scores.y);
}
inline int priorCode(const HeadLayout &layout, const Frame &frame, int i) {
    for (int k = layout.offset[i]; k < layout.offset[i + 1]; k++)
        if (frame.last[k] > .5f)
            return k - layout.offset[i];
    return -1;
}
inline void choose(const HeadLayout &layout, const Scores &s, int objective, U key, unsigned char *act,
                   const Frame &frame) {
    float m = roundShare(objective, s.y[Mix]);
    for (int i = 0; i < layout.groups; i++) {
        auto start = layout.offset[i];
        act[i] = (unsigned char)selectCode(s.y, start, layout.offset[i + 1] - start, i,
                                           priorCode(layout, frame, i), m, key);
    }
}
struct Outcome {
    float roundResult, matchResult;
    float factor = 1;
    unsigned valid = ~0u;
    // Nonzero only for an intervention. Base-vs-alternative differences were
    // measured in a separate paired rollout using the permitted outcomes.
    int group = -1, alternative = 0;
    float roundDiff = 0, matchDiff = 0;
};
struct LearnOptions {
    int objective = MatchOnly;
    float valueScale = .2f, forecastScale = .1f, branchScale = 1;
};
inline void supervise(const float *y, float *dy, const unsigned char *action, const Outcome &t,
                      const HeadLayout &layout, LearnOptions opt, const Frame &frame) {
    std::fill_n(dy, Heads, 0.f);
    float m = roundShare(opt.objective, y[Mix]);
    float vr = fastTanh(y[Value]), vm = fastTanh(y[BranchWidth + Value]);
    Credit a{opt.objective == MatchOnly ? 0.f : (t.roundResult - vr) * t.factor,
             opt.objective == RoundOnly ? 0.f : (t.matchResult - vm) * t.factor};
    float gateSum = 0;
    for (int g = 0; g < layout.groups; g++) {
        if (!(t.valid & (1u << g)))
            continue;
        int l = layout.offset[g], n = layout.offset[g + 1] - l;
        Comparison cf{-1, 0, 0};
        if (t.group == g) {
            float scale = t.factor * opt.branchScale;
            cf = {t.alternative, opt.objective == MatchOnly ? 0.f : t.roundDiff * scale,
                  opt.objective == RoundOnly ? 0.f : t.matchDiff * scale};
        }
        gateSum += groupLoss(y, dy, l, n, g, action[g], priorCode(layout, frame, g), m, a, cf);
    }
    if (opt.objective == Adaptive)
        dy[Mix] = gateSum * m * (1.f - m);
    dy[Value] = -opt.valueScale * a.roundAdv * derive(vr);
    dy[BranchWidth + Value] = -opt.valueScale * a.matchAdv * derive(vm);
}
// Full-batch row-major contractions. Functions take the pitch of the leading
// operand so recurrent and observation weights can share one device layout.
inline void accumulate(const float *x, const float *grad, float *weightGrad, int n, int rows, int cols) {
    cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, rows, cols, n, 1.f, x, rows, grad, cols, 1.f,
                weightGrad, cols);
}
inline void backprop(const float *dy, const float *weights, float *dx, int n, int rows, int cols) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, n, rows, cols, 1.f, dy, cols, weights, cols, 0.f, dx,
                rows);
}
inline void outer(const float *in, const float *d, float *param, int n, int k) {
    for (int j = 0; j < n; j++)
        for (int i = 0; i < k; i++)
            param[j * k + i] += in[j] * d[i];
}
inline void encodeGrad(const Frame &frame, const float *x, const float *dx, Weights &g) {
    for (int i = 0; i < Tiles; i++) {
        float d[Filters];
        for (int j = 0; j < Filters; j++)
            d[j] = dx[i * Filters + j] * derive(x[i * Filters + j]);
        for (int k = 0; k < Words; k++) {
            float v = normalizePixel(frame.pix[i * (Words / 4) + k / 4], k % 4);
            for (int j = 0; j < Filters; j++)
                g.data[OffsetPicture + k * Filters + j] += v * d[j];
        }
    }
    for (int i = 0; i < AudioWindows; i++) {
        float d[AudioFilters];
        int index = Visual + i * AudioFilters;
        for (int j = 0; j < AudioFilters; j++)
            d[j] = dx[index + j] * derive(x[index + j]);
        outer(frame.pcm + i * AudioSpan, d, g.data + OffsetSound, AudioSpan, AudioFilters);
    }
}
} // namespace sbx
