#pragma once
#include "dispatch.hpp"
#include "checkpoint.hpp"
#include "device_types.h"
namespace sbx::compute {
#ifdef __APPLE__
using Scalar = sb::half;
constexpr size_t TileGroup = 32;
#else
using Scalar = float;
constexpr size_t TileGroup = 256;
#endif
static_assert(Parameters % 32 == 0 && (OffsetInput + GateRows + Heads) % 32 == 0);
inline std::string librarySource(const fs::path &dir) {
    std::string all;
    for (auto name : {"portable.h", "observation.h", "layout.h", "device_types.h", "entry.h", "products.gpu",
                      "forward.gpu", "backward.gpu", "experience.gpu"})
        all += readSource(dir / name);
    return all;
}
struct Network {
    Device &gpu;
    const U n, t, full, count, banks;
    U updates = 0;
    Buffer<Settings> settings;
    Buffer<float> w, mean, square, rates, gradient, norms, factors, parts, lastGrad;
    Buffer<U> assignment, zero, alive, streams;
    Buffer<int> objectives, views;
    Buffer<Playback> states;
    Buffer<Frame> frames;
    Buffer<Sample> records;
    Buffer<float> scores, delta;
    Buffer<Scalar> halfBank, x, z, r, dy, dr, dx, dz, q, dq, predicted;
    template <class T> Buffer<T> memory(size_t length) {
        auto a = gpu.allocate<T>(length);
        std::memset(a.data, 0, length * sizeof(T));
        return a;
    }
    Network(Device &d, U worlds, U agents, U steps, U policies, const HeadLayout &layout)
        : gpu(d), n(worlds), t(steps), full(n * agents), count(n * t), banks(policies) {
        require(n > 0 && n % 32 == 0 && agents && t && count % Chunk == 0 && banks &&
                    layout.groups <= int(MaxGroups),
                "invalid batch shape");
        const size_t rows = count + full;
        auto slots = size_t(Parameters) * banks;
        settings = memory<Settings>(1);
        auto &c = settings[0];
        c.n = n;
        c.players = agents;
        c.steps = t;
        c.groups = layout.groups;
        std::copy_n(layout.offset, layout.groups + 1, c.starts);
        c.valueScale = .2f;
        c.forecastScale = .1f;
        c.branchScale = 1;
        c.lr = .001f;
        c.decay = 1;
        w = memory<float>(slots);
        halfBank = memory<Scalar>(slots);
        mean = memory<float>(Parameters);
        square = memory<float>(Parameters);
        rates = memory<float>(2);
        gradient = memory<float>(Parameters);
        norms = memory<float>(Parameters / 32);
        factors = memory<float>(3);
        parts = memory<float>(size_t(Parameters) * (count / Chunk));
        lastGrad = memory<float>(size_t(n) * Hidden);
        assignment = memory<U>(full / 32);
        zero = memory<U>(count / 32);
        alive = memory<U>(full);
        streams = memory<U>(full);
        objectives = memory<int>(banks);
        views = memory<int>(banks);
        states = memory<Playback>(full);
        frames = memory<Frame>(rows);
        records = memory<Sample>(count);
        scores = memory<float>(rows * Heads);
        delta = memory<float>(size_t(count) * Heads);
        x = memory<Scalar>(rows * Joined);
        z = memory<Scalar>(rows * GateRows);
        r = memory<Scalar>(rows * Readout);
        dy = memory<Scalar>(size_t(count) * Heads);
        dr = memory<Scalar>(size_t(count) * Readout);
        dx = memory<Scalar>(size_t(count) * Joined);
        dz = memory<Scalar>(size_t(count) * GateRows);
        q = memory<Scalar>(size_t(count) * ForecastIn);
        dq = memory<Scalar>(size_t(count) * ForecastIn);
        predicted = memory<Scalar>(size_t(count) * Hidden);
    }
    void load(U bank, PolicyId id, const Weights &source) {
        require(bank < banks, "policy index out of range");
        id.validate();
        std::copy_n(source.data, Parameters, w.data + bank * Parameters);
        views[bank] = int(id.view);
        objectives[bank] = int(id.objective);
        if (bank == 0) {
            settings[0].objective = int(id.objective);
            settings[0].view = int(id.view);
        }
    }
    void pack() { gpu.run("packWeights", w.size, 32, w, halfBank); }
    void transport(Optimizer &opt, bool saving) {
        auto copy = [&](float *host, float *device) {
            if (saving)
                std::copy_n(device, Parameters, host);
            else
                std::copy_n(host, Parameters, device);
        };
        copy(opt.mean.data, mean.data);
        copy(opt.square.data, square.data);
        if (saving)
            opt.stepNo = updates;
        else
            updates = opt.stepNo;
    }
    void retrieve(Weights &dest) const {
        std::copy_n(w.data, Parameters, dest.data);
        for (float x : dest.data)
            if (!std::isfinite(x))
                throw std::runtime_error("non-finite model");
    }
    // Only serialize between updates. Recreate the transient activations,
    // lower-precision mirrors and gradients on the receiving device.
    template <class Visitor> void arrays(Visitor visit) {
        visit("settings", settings);
        visit("weights.bank", w);
        visit("optimizer.mean", mean);
        visit("optimizer.square", square);
        visit("assignment", assignment);
        visit("objectives", objectives);
        visit("views", views);
        visit("playback", states);
    }
    void persist(Archive &data) {
        data.put("updates", updates);
        arrays([&](const char *name, auto b) { data.putArray(name, b.span()); });
    }
    void resume(const Archive &data) {
        auto prev = settings[0];
        data.read("updates", updates);
        arrays([&](const char *name, auto b) { data.readArray(name, b.span()); });
        auto &c = settings[0];
        require(c.n == n && c.steps == t && c.players * n == full && c.groups == prev.groups &&
                    std::equal(c.starts, c.starts + c.groups + 1, prev.starts),
                "incompatible input contract");
        for (U v : assignment.span())
            require(v < banks, "invalid assignment");
        for (float a : w.span())
            require(std::isfinite(a), "invalid network");
        for (float a : mean.span())
            require(std::isfinite(a), "invalid optimizer mean");
        for (float a : square.span())
            require(std::isfinite(a) && a >= 0, "invalid optimizer variance");
        gpu.begin();
        pack();
        gpu.finish();
    }
    static size_t tiles(U a, U b) { return size_t(a / 32) * (b / 32) * TileGroup; }
    void forward(U at, bool draw = true, U width = 0) {
        U rows = width ? width : full;
        gpu.run("embed", rows * 64, 64, frames, states, w, assignment, x, at, 1u, 0u);
        gpu.run("encodeState", tiles(rows, GateRows), TileGroup, x, halfBank, z, assignment, at);
        gpu.run("rememberState", rows * Hidden, 64, w, assignment, x, z, r, states, alive, at, U(draw));
        gpu.run("projectAction", tiles(rows, Heads), TileGroup, r, halfBank, scores, assignment, at);
        gpu.run("addBias", rows * Heads, 64, w, assignment, scores, at);
        if (draw)
            gpu.run("chooseActions", rows * MaxGroups, 32, settings, scores, states, records, alive, assignment,
                    objectives, streams, at);
    }
    void setRate() {
        settings[0].update = updates;
        rates[0] = settings[0].lr / (1.f - std::pow(.9f, float(updates + 1)));
        rates[1] = 1.f / (1.f - std::pow(.999f, float(updates + 1)));
    }
    void backward(bool assign = true, bool update = true, Buffer<Frame> *observed = nullptr, U base = 0) {
        if (assign)
            gpu.run("assignCredit", n, 32, settings, records, scores);
        gpu.run("prepareLoss", count * 32, 32, settings, records, scores, delta, q);
        gpu.run("packLoss", count * Hidden, 64, settings, records, delta, dy, r, q);
        gpu.run("predictNext", tiles(count, Hidden), TileGroup, q, halfBank, predicted, zero, 0u);
        gpu.run("predictionLoss", count * Hidden, 64, settings, records, r, q, predicted);
        gpu.run("fromAction", tiles(count, Readout), TileGroup, dy, halfBank, dr);
        gpu.run("fromLatent", tiles(count, ForecastIn), TileGroup, predicted, halfBank, dq);
        gpu.run("reverseTime", n * Hidden, 64, settings, records, x, z, dr, dq, halfBank, dz, lastGrad);
        gpu.run("fromGates", tiles(count, Joined), TileGroup, dz, halfBank, dx);
        size_t chunks = count / Chunk;
        gpu.run("gradAction", chunks * tiles(Readout, Heads), TileGroup, r, dy, parts);
        gpu.run("gradLatent", chunks * tiles(ForecastIn, Hidden), TileGroup, q, predicted, parts);
        gpu.run("gradGates", chunks * tiles(Joined, GateRows), TileGroup, x, dz, parts);
        gpu.run("gradSmall", chunks * (OffsetInput + GateRows + Heads), 32, observed ? *observed : frames, x,
                dx, dz, dy, parts, base);
        gpu.run("sums", Parameters, 32, settings, parts, gradient, norms);
        gpu.run("factor", 1, 1, settings, norms, factors, records);
        if (update) {
            gpu.run("adamStep", Parameters, 32, w, halfBank, mean, square, gradient, factors, rates);
            updates++;
        }
    }
};
} // namespace sbx::compute
