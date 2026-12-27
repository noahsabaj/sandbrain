#pragma once
#include "package.hpp"
#include <thread>
#include <atomic>
#include <mutex>

namespace sb {
constexpr int latent = 32, pairdim = 64, groups = 13, actions = 81, common = 145, effect = 128, limit = 24;
constexpr int bins[groups] = {9, 11, 7, 32, 1, 1, 1, 6, 2, 1, 2, 5, 3};
using Command = array<uint8_t, groups>;
using Forecast = array<float, effect>;
using Context = array<float, common>;
inline void soft(const float *scores, float *p) {
    for (int n : bins) {
        const float best = *std::max_element(scores, scores + n);
        float sum = 0;
        for (int i = 0; i < n; i++)
            sum += p[i] = std::exp(scores[i] - best);
        for (int i = 0; i < n; i++)
            p[i] /= sum;
        p += n;
        scores += n;
    }
}
inline void categorical(const Command &c, float *x) {
    std::fill_n(x, actions, 0.f);
    for (int i = 0; i < groups; i++) {
        if (c[i] >= bins[i])
            throw std::runtime_error("invalid command group " + std::to_string(i));
        x[c[i]] = 1;
        x += bins[i];
    }
}
inline float logistic(float x) {
    return 1.f / (1.f + std::exp(-x));
}
inline void nonlinearity(float *x, int n) {
#ifdef __APPLE__
    vvtanhf(x, x, &n);
#else
    for (int i = 0; i < n; i++)
        x[i] = std::tanh(x[i]);
#endif
}
using Matrix = vector<float>;
inline void module(const Network &net, const float *x, float *y, int count, float *temp) {
    net.layers[0].run(x, temp, count, true);
    net.layers[1].run(temp, y, count);
}
struct Model {
    Network actor, encoder, belief, dynamics, response, proposal, value, gate;
    explicit Model(const fs::path &p)
        : actor(p / "actor.safetensors"), encoder(p / "encoder.safetensors"),
          belief(p / "belief.safetensors"), dynamics(p / "dynamics.safetensors"),
          response(p / "response.safetensors"), proposal(p / "proposal.safetensors"),
          value(p / "value.safetensors"), gate(p / "continue.safetensors") {
        actor.shape({{159, 384}, {512, 320}, {448, 256}, {320, 128}, {576, 81}});
        encoder.shape({{576, 32}});
        belief.shape({{32, 64}, {64, 32}});
        dynamics.shape({{226, 96}, {96, 64}});
        response.shape({{64, 64}, {64, 81}});
        proposal.shape({{97, 64}, {64, 82}});
        value.shape({{65, 48}, {48, 1}});
        gate.shape({{132, 32}, {32, 1}});
        auto j = parse(read(p / "deliberation.json"));
        require(actor.middle.empty() && actor.id == "482782c7454c" && text(j.get(), "actor") == actor.id &&
                    text(j.get(), "encoder") == encoder.id && text(j.get(), "belief") == belief.id &&
                    text(j.get(), "dynamics") == dynamics.id && text(j.get(), "response") == response.id &&
                    text(j.get(), "proposal") == proposal.id && text(j.get(), "value") == value.id &&
                    text(j.get(), "gate") == gate.id && json_object_get_int(field(j.get(), "limit")) == 24,
                "unexpected model");
    }
};
constexpr int siblings = 8;
struct Start {
    array<half, 287> seen;
    array<Command, siblings> cmd;
    float label[siblings][5];
};
struct Encoded {
    Context context;
    array<Command, siblings> cmd;
    float label[siblings][5];
    half forecast[siblings][effect];
};
struct CacheInfo {
    uint32_t format = 0x56414c31, rows = 0;
    int32_t seed = 0, steps = 0;
    char world[12]{};
    char gate[12]{};
};
inline float draw(uint32_t &state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return float(state >> 8) * 0x1p-24f;
}
inline void sampled(const float *scores, const float *dice, float *output) {
    std::fill_n(output, actions, 0.f);
    for (int n : bins) {
        int selected = 0;
        if (n > 1) {
            float high = *std::max_element(scores, scores + n), q[32], sum = 0;
            for (int k = 0; k < n; k++)
                sum += q[k] = std::exp(scores[k] - high);
            float x = *dice * sum;
            while (selected + 1 < n && (x -= q[selected]) > 0)
                selected++;
        }
        output[selected] = 1;
        scores += n;
        output += n;
        dice++;
    }
}
// Blocked matrix products and a compact list of still active paths. Every
// candidate at a position gets identical per-depth samples of external noise.
class Rollouts {
    const Model &net;
    static constexpr int block = 128, max = block * siblings;
    vector<float> work, tmp, h, state, x, replies, moves, values, stops, noise, features;
    array<int, max> live{}, alias{};
    array<float, block> initial{};

  public:
    Rollouts(const Model &m)
        : net(m), work(max * 132), tmp(max * 128), h(block * 576), state(max * 64),
          x(max * 226), replies(max * 81), moves(max * 82), values(max), stops(max),
          noise(block * limit * 27), features(max * effect) {}
    void encode(const Start *rows, Encoded *out, int size, uint32_t seed) {
        if (size < 1 || size > block)
            throw std::runtime_error("invalid rollout batch size");
        const auto &a = net.actor.layers;
        for (int i = 0; i < size; i++)
            std::copy_n(rows[i].seen.begin(), 159, x.data() + i * 159);
        for (int layer : {0, 1}) {
            const int width = a[layer].out;
            a[layer].run(x.data(), tmp.data(), size, true);
            for (int i = 0; i < size; ++i) {
                auto dst = x.data() + (width + 128) * i;
                std::copy_n(tmp.data() + width * i, width, dst);
                std::copy_n(rows[i].seen.data() + 159, 128, dst + width);
            }
        }
        a[2].run(x.data(), work.data(), size);
        a[3].run(tmp.data(), replies.data(), size);
        for (int i = 0; i < size; i++) {
            float *dst = h.data() + i * 576;
            std::copy_n(tmp.data() + 320 * i, 320, dst);
            auto p = work.data() + i * 256;
            for (int j = 0; j < 128; j++) {
                float before = rows[i].seen[159 + j];
                dst[320 + j] = before + logistic(p[j]) * (std::tanh(p[128 + j]) - before);
                dst[448 + j] = dst[320 + j] * replies[128 * i + j];
            }
        }
        a[4].run(h.data(), replies.data(), size);
        net.encoder.layers[0].run(h.data(), x.data(), size, true);
        module(net.belief, x.data(), moves.data(), size, tmp.data());
        for (int i = 0; i < size; i++) {
            auto &row = out[i];
            std::copy_n(x.data() + i * 32, 32, row.context.data());
            for (int j = 0; j < 32; j++)
                row.context[32 + j] = std::clamp(moves[i * 32 + j], -1.f, 1.f);
            soft(replies.data() + 81 * i, row.context.data() + 64);
            std::copy_n(row.context.data(), 64, work.data() + 65 * i);
            work[65 * i + 64] = 0;
            row.cmd = rows[i].cmd;
            std::memcpy(row.label, rows[i].label, sizeof(row.label));
        }
        module(net.value, work.data(), initial.data(), size, tmp.data());
        if (!seed)
            seed = 513;
        for (int i = 0; i < size * limit * 27; i++)
            noise[i] = draw(seed);
        int count = 0;
        for (int t = 0; t < size * siblings; t++) {
            int j = t / siblings, b = t % siblings, k = 0;
            while (k < b && rows[j].cmd[k] != rows[j].cmd[b])
                k++;
            alias[t] = siblings * j + k;
            if (k < b)
                continue;
            live[count++] = t;
            std::copy_n(out[j].context.data(), 64, state.data() + 64 * t);
            std::fill_n(features.data() + effect * t, effect, 0.f);
        }
        for (int d = 0; d < limit && count; d++) {
            for (int l = 0; l < count; l++) {
                const auto *z = state.data() + 64 * live[l];
                std::copy_n(z, 64, work.data() + l * 64);
                if (d) {
                    std::copy_n(z, 64, x.data() + 97 * l);
                    std::fill_n(x.data() + 97 * l + 64, 33, 0.f);
                }
            }
            module(net.response, work.data(), replies.data(), count, tmp.data());
            if (d)
                module(net.proposal, x.data(), moves.data(), count, tmp.data());
            auto eachActive = [&](int width, auto &&fill) {
                for (int lane = 0; lane < count; ++lane) {
                    int t = live[lane];
                    fill(lane, t, t / siblings, x.data() + lane * width);
                }
            };
            eachActive(226, [&](int l, int t, int j, float *f) {
                auto dice = noise.data() + (limit * j + d) * 27;
                std::copy_n(state.data() + t * 64, 64, f);
                if (d == 0)
                    categorical(rows[j].cmd[t % siblings], f + 64);
                else
                    sampled(moves.data() + l * 82, dice, f + 64);
                sampled(replies.data() + l * 81, dice + groups, f + 145);
            });
            module(net.dynamics, x.data(), work.data(), count, tmp.data());
            eachActive(65, [&](int l, int t, int j, float *f) {
                for (int k = 0; k < 64; k++) {
                    float &z = state[t * 64 + k];
                    f[k] = z = std::clamp(z + work[l * 64 + k], -1.f, 1.f);
                    float delta = z - out[j].context[k];
                    if (d == 0)
                        features[effect * t + k] = delta;
                    features[effect * t + 64 + k] += delta;
                }
                f[64] = float(d + 1) / limit;
            });
            if (d + 1 < limit) {
                module(net.value, x.data(), values.data(), count, tmp.data());
                for (int l = 0; l < count; l++) {
                    int j = live[l] / siblings;
                    float *f = work.data() + 132 * l;
                    std::copy_n(out[j].context.data(), 64, f);
                    f[64] = 0;
                    std::copy_n(x.data() + 65 * l, 65, f + 65);
                    f[130] = std::clamp(initial[j], -1.f, 1.f);
                    f[131] = std::clamp(values[l], -1.f, 1.f);
                }
                module(net.gate, work.data(), stops.data(), count, tmp.data());
            }
            int keep = 0;
            for (int l = 0; l < count; l++) {
                int t = live[l], j = t / siblings;
                if (d + 1 < limit && noise[(limit * j + d) * 27 + 26] < logistic(stops[l]))
                    live[keep++] = t;
                else
                    for (int k = 64; k < 128; k++)
                        features[t * effect + k] /= float(d + 1);
            }
            count = keep;
        }
        for (int t = 0; t < size * siblings; t++)
            std::copy_n(features.data() + effect * alias[t], effect,
                        out[t / siblings].forecast[t % siblings]);
    }
};
} // namespace sb
