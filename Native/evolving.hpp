#pragma once
#include "package.hpp"

namespace sb {
// A flat population of interchangeable cells. A source can be any sensor
// or any cell's previous value. Both the graph and its coefficients evolve.
// No clock, unit roles, masks by age, or resets within an episode.
template <int I, int H, int O, int Fan> struct Evolving {
    static_assert(I > 0 && H > 0 && O > 0 && Fan > 0);
    static constexpr int links = Fan * H, parameters = 2 * (links + H) + O * (H + 1);
    using State = array<float, H>;
    using Output = array<float, O>;
    array<uint32_t, links> source{};
    array<float, links> write{}, gate{};
    State bias{}, open{};
    array<float, O * H> readout{};
    Output intercept{};

    void init(std::mt19937 &rng) {
        std::normal_distribution<float> noise;
        std::uniform_int_distribution<int> from(0, I + H - 1);
        for (int i = 0; i < links; ++i) {
            source[i] = from(rng);
            write[i] = noise(rng) * std::sqrt(2.f / Fan);
            gate[i] = noise(rng) * std::sqrt(2.f / Fan);
        }
        for (int i = 0; i < H; ++i) {
            bias[i] = noise(rng) * .15f;
            open[i] = noise(rng);
        }
        for (auto &w : readout)
            w = noise(rng) / std::sqrt(float(H));
        for (auto &b : intercept)
            b = noise(rng) * .05f;
    }

    // A mutation can change just a few edges, a cell, or the entire
    // policy. It never needs action semantics or a list of useful inputs.
    void mutate(std::mt19937 &rng, float probability, float magnitude, float reroute) {
        require(probability >= 0 && probability <= 1 && std::isfinite(magnitude) && magnitude >= 0 &&
                    reroute >= 0 && reroute <= 1,
                "invalid mutation");
        std::normal_distribution<float> z;
        std::uniform_real_distribution<float> u;
        std::uniform_int_distribution<int> from(0, I + H - 1);
        for (auto &i : source)
            if (u(rng) < reroute)
                i = from(rng);
        auto edit = [&](auto &w, float scale) {
            for (auto &x : w)
                if (u(rng) < probability)
                    x = std::clamp(x + scale * magnitude * z(rng), -12.f, 12.f);
        };
        edit(write, std::sqrt(2.f / Fan));
        edit(gate, 2 * std::sqrt(2.f / Fan));
        edit(bias, .3f);
        edit(open, 2.f);
        edit(readout, 1 / std::sqrt(float(H)));
        edit(intercept, .15f);
    }

    Output step(span<const float, I> x, State &h, State *writes = nullptr,
                State *candidates = nullptr) const {
        if (writes == &h || candidates == &h || (writes && candidates == writes))
            throw std::invalid_argument("overlapping recurrent state and traces");
        State next;
        for (int j = 0; j < H; ++j) {
            float a = bias[j], b = open[j];
            for (int k = j; k < links; k += H) {
                auto i = source[k];
                if (i >= I + H)
                    throw std::invalid_argument("invalid source");
                float v = i < I ? x[i] : h[i - I];
                a += v * write[k];
                b += v * gate[k];
            }
            float alpha = logistic(b);
            if (writes)
                (*writes)[j] = alpha;
            float value = std::tanh(a);
            if (candidates)
                (*candidates)[j] = value;
            next[j] = h[j] + alpha * (value - h[j]);
        }
        h = next;
        auto out = intercept;
        for (int j = 0; j < H; ++j)
            for (int k = 0; k < O; ++k)
                out[k] += h[j] * readout[j * O + k];
        return out;
    }

    static string header() {
        return "sb-evolving-1 " + std::to_string(I) + " " + std::to_string(H) + " " + std::to_string(O) +
               " " + std::to_string(Fan) + "\n";
    }
    void validate() const {
        for (auto i : source)
            require(i < I + H, "invalid source");
        auto check = [](const auto &v) {
            require(std::all_of(v.begin(), v.end(), [](float x) { return std::isfinite(x); }),
                    "nonfinite parameter");
        };
        check(write);
        check(gate);
        check(bias);
        check(open);
        check(readout);
        check(intercept);
    }
    void save(const fs::path &path) const {
        static_assert(std::is_trivially_copyable_v<Evolving> && sizeof(Evolving) == 4 * (parameters + links));
        validate();
        string data = header();
        data.append(reinterpret_cast<const char *>(this), sizeof(*this));
        sb::write(path, data + hash(data));
    }
    static Evolving load(const fs::path &path) {
        string data = read(path), head = header();
        size_t n = head.size() + sizeof(Evolving);
        require(data.size() == n + 64 && data.starts_with(head) &&
                    hash(std::string_view(data).substr(0, n)) == data.substr(n),
                "bad circuit checkpoint");
        Evolving net;
        std::memcpy(&net, data.data() + head.size(), sizeof(net));
        net.validate();
        return net;
    }
};
} // namespace sb
