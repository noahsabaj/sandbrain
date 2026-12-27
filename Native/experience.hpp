#pragma once
#include <array>
#include <cmath>
#include <algorithm>
#include <stdexcept>
namespace sb {
template <int width> struct Segment {
    int arm, outcome, turns;
    std::array<float, 4 * width> signal;
    bool valid() const {
        return (arm == 0 || arm == 1) && turns > 0 && outcome >= -1 && outcome <= 1;
    }
};
// Treat all channels identically. No game-specific field selection.
template <int width> struct Summarizer {
    static_assert(width > 0);
    using Vector = std::array<float, width>;
    Vector sum{}, energy{}, variation{}, peak{}, previous{};
    int turns = 0;
    void observe(const float *input, int stride) {
        if (!input || stride <= 0)
            throw std::invalid_argument("invalid observation");
        for (int i = 0; i < width; ++i) {
            float v = input[stride * i];
            sum[i] += v;
            energy[i] += v * v;
            if (turns)
                variation[i] += std::abs(v - previous[i]);
            previous[i] = v;
            if (!turns || v > peak[i])
                peak[i] = v;
        }
        ++turns;
    }
    Segment<width> finish(int arm, int result) const {
        if (turns == 0)
            throw std::logic_error("no data in experience segment");
        Segment<width> r{arm, result, turns};
        for (int i = 0; i < width; ++i) {
            float mean = sum[i] / turns;
            r.signal[i] = mean;
            r.signal[i + width] = std::sqrt(std::max(0.f, energy[i] / turns - mean * mean));
            r.signal[i + width * 2] = variation[i] / turns;
            r.signal[i + width * 3] = peak[i];
        }
        return r;
    }
};
} // namespace sb
