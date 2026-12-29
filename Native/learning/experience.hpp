#pragma once
#include "trainer.hpp"
namespace sbx::compute {
// Reservoir contents and delayed credit are consumed before checkpointing.
// Each pass uses only actions sampled by this actor and the outcomes of its
// own live or cloned episodes. Frozen opponents never contribute gradients.
struct Reservoir {
    Network &model;
    const U windows;
    Buffer<Episode> history;
    Buffer<Segment> blocks;
    Buffer<History> initial;
    Buffer<Frame> pictures;
    Buffer<Sample> samples;
    Reservoir(Network &m, U capacity, Buffer<Episode> log) : model(m), windows(capacity) {
        require(capacity >= 2 && size_t(capacity) * m.count < (1u << 30), "invalid replay capacity");
        history = log;
        require(log.size == m.n, "mismatched live episode buffers");
        blocks = m.memory<Segment>(m.n * capacity);
        initial = m.memory<History>(m.n);
        pictures = m.memory<Frame>(size_t(m.count) * capacity);
        samples = m.memory<Sample>(size_t(m.count) * capacity);
        m.settings[0].replayWindows = capacity;
        m.settings[0].replayClip = .2f;
    }
    void reset(U seed) {
        for (auto &x : blocks.span())
            x.start = -1;
        for (auto &e : history.span()) {
            e = {};
            e.weight = 1;
        }
        model.settings[0].blockSeed = seed;
    }
    void capture() {
        auto &m = model;
        m.gpu.run("collectSample", m.n * Hidden, Hidden, m.settings, history, m.frames, m.records, m.scores,
                  m.x, blocks, pictures, samples);
    }
    void present(U segment) {
        auto &m = model;
        require(segment < windows, "invalid memory window");
        auto &d = m.gpu;
        U offset = segment * m.count;
        d.run("recall", m.count, 64, m.settings, history, blocks, samples, m.records, initial, segment);
        d.run("embed", m.count * Hidden, Hidden, pictures, m.states, m.w, m.zero, m.x, 0u, 0u, offset);
        d.run("encodeState", m.tiles(m.count, GateRows), TileGroup, m.x, m.halfBank, m.z, m.zero, 0u);
        d.run("recurrentReplay", m.n * Hidden, Hidden, m.settings, initial, m.records, m.w, m.halfBank, m.x,
              m.z, m.r);
        d.run("projectAction", m.tiles(m.count, Heads), TileGroup, m.r, m.halfBank, m.scores, m.zero, 0u);
        d.run("addBias", m.count * Heads, 64, m.w, m.zero, m.scores, 0u);
    }
    void fit(U segment, bool update = true) {
        auto &m = model;
        m.setRate();
        m.gpu.begin();
        present(segment);
        m.backward(false, update, &pictures, segment * m.count);
        m.gpu.finish();
        require(std::isfinite(m.factors[1]), "non-finite gradient");
    }
};
} // namespace sbx::compute
