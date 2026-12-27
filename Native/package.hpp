#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iomanip>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <json-c/json.h>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <CommonCrypto/CommonDigest.h>
#else
#include <cblas.h>
#include <openssl/sha.h>
#endif
namespace sb {
namespace fs = std::filesystem;
using std::array;
using std::span;
using std::string;
using std::vector;
using half = _Float16;
inline float logistic(float x) { return 1.f / (1.f + std::exp(-x)); }
static_assert(sizeof(half) == 2 && sizeof(float) == 4 && std::endian::native == std::endian::little);
inline void require(bool ok, const string &msg) {
    if (!ok)
        throw std::runtime_error(msg);
}
inline string read(const fs::path &p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    require(f.good(), "open " + p.string());
    auto len = f.tellg();
    require(len >= 0, "length");
    string out((size_t)len, 0);
    f.seekg(0);
    f.read(out.data(), len);
    require(f.good(), "short read " + p.string());
    return out;
}
inline void write(const fs::path &p, std::string_view data) {
    std::ofstream f(p, std::ios::binary);
    f.write(data.data(), data.size());
    f.close();
    require(f.good(), "write " + p.string());
}
inline string hash(std::string_view s) {
    unsigned char bytes[32];
    require(s.size() < UINT32_MAX, "oversize checksum buffer");
#ifdef __APPLE__
    CC_SHA256(s.data(), (CC_LONG)s.size(), bytes);
#else
    SHA256(reinterpret_cast<const unsigned char *>(s.data()), s.size(), bytes);
#endif
    static const char *digits = "0123456789abcdef";
    string out;
    for (unsigned char v : bytes) {
        out += digits[v >> 4];
        out += digits[v & 15];
    }
    return out;
}
using Json = std::unique_ptr<json_object, decltype(&json_object_put)>;
inline Json parse(const string &src) {
    Json j(json_tokener_parse(src.c_str()), json_object_put);
    require(bool(j), "invalid json");
    return j;
}
inline json_object *field(json_object *obj, const string &name) {
    json_object *val = nullptr;
    require(json_object_object_get_ex(obj, name.c_str(), &val), "missing " + name);
    return val;
}
inline string text(json_object *o, const string &name) {
    return json_object_get_string(field(o, name));
}
inline void substitute(string &s, const string &a, const string &b) {
    auto i = s.find(a);
    require(i != string::npos, "missing metadata for " + a);
    s.replace(i, a.size(), b);
}
inline void appendLabel(string &bytes, const string &s) {
    size_t n = s.size();
    while (n >= 128) {
        bytes += char(128 | (n & 127));
        n >>= 7;
    }
    bytes += char(n);
    bytes += s;
}
struct Layer {
    int in = 0, out = 0;
    vector<float> w, b;
    Layer() = default;
    Layer(int x, int y) : in(x), out(y), w(size_t(x) * y), b(y) {}
    void run(const float *x, float *y, int batch, bool tanhOutput = false) const {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, batch, out, in, 1, x, in, w.data(), in, 0, y,
                    out);
        for (int i = 0; i < batch; i++)
            for (int j = 0; j < out; j++)
                y[i * out + j] += b[j];
        if (tanhOutput) {
#ifdef __APPLE__
            int count = batch * out;
            vvtanhf(y, y, &count);
#else
            for (int i = 0; i < batch * out; i++)
                y[i] = std::tanh(y[i]);
#endif
        }
    }
};
// Reader for the dense tensors used in Duel. Verify the original bytes before
// decoding. Export reuses a verified plan template so older game loaders work.
struct Network {
    vector<Layer> layers;
    string header, id, plan, decides, sees;
    vector<float> middle, spread;
    Network() = default;
    explicit Network(const fs::path &file) {
        string all = read(file);
        uint64_t n = 0;
        require(all.size() >= 8, "truncated header");
        std::memcpy(&n, all.data(), 8);
        require(n < 10000000 && n <= all.size() - 8, "invalid header length");
        header = all.substr(8, n);
        while (!header.empty() && header.back() == ' ')
            header.pop_back();
        auto data = std::string_view(all).substr(8 + n);
        auto root = parse(header);
        auto j = root.get();
        auto m = field(j, "__metadata__");
        require(text(m, "format") == "s&brain 1", "unexpected archive format");
        auto check = text(m, "check");
        id = text(m, "id");
        plan = text(m, "plan");
        sees = text(m, "sees");
        decides = text(m, "decides");
        substitute(header, "\"check\":\"" + check + "\"", "\"check\":\"\"");
        require(hash(header + string(data)).substr(0, 12) == check, "wrong checksum " + file.string());
        auto tensor = [&](const string &key) {
            auto t = field(j, key);
            auto offsets = field(t, "data_offsets");
            auto type = text(t, "dtype");
            size_t begin = json_object_get_uint64(json_object_array_get_idx(offsets, 0));
            size_t end = json_object_get_uint64(json_object_array_get_idx(offsets, 1));
            size_t width = type == "F32" ? 4 : 2;
            require((type == "F32" || type == "F16") && end <= data.size() && begin < end &&
                        (end - begin) % width == 0,
                    "bad tensor");
            vector<float> samples((end - begin) / width);
            if (width == 4)
                std::memcpy(samples.data(), data.data() + begin, end - begin);
            else
                for (size_t i = 0; i < samples.size(); ++i) {
                    half v;
                    std::memcpy(&v, data.data() + begin + 2 * i, 2);
                    samples[i] = v;
                }
            for (float v : samples)
                if (!std::isfinite(v))
                    throw std::runtime_error("nonfinite tensor");
            return samples;
        };
        for (int i = 0;; ++i) {
            auto key = "player." + std::to_string(i) + ".";
            if (!json_object_object_get(j, (key + "weight").c_str()))
                break;
            Layer l;
            l.w = tensor(key + "weight");
            l.b = tensor(key + "bias");
            l.out = int(l.b.size());
            l.in = int(l.w.size() / l.out);
            require(l.w.size() == size_t(l.in) * l.out, "bad width");
            layers.push_back(std::move(l));
        }
        require(!layers.empty(), "missing player");
        if (json_object_object_get(j, "player.middle")) {
            middle = tensor("player.middle");
            spread = tensor("player.spread");
        }
    }
    void shape(std::initializer_list<std::pair<int, int>> layout) const {
        require(layers.size() == layout.size(), "unexpected layer count");
        int i = 0;
        for (auto [x, y] : layout) {
            const auto &l = layers[i++];
            require(l.in == x && l.out == y, "unexpected layer dimensions");
        }
    }
    string saveEvaluator(const fs::path &file) const {
        shape({{145, 64}, {128, 64}, {128, 1}});
        require(middle.empty() && plan.find("Times 64") != string::npos, "wrong scoring template");
        string fingerprint, body;
        appendLabel(fingerprint, sees + "; " + decides + "; " + plan);
        for (size_t i = 0; i < layers.size(); i++) {
            const Layer &l = layers[i];
            string base = "player." + std::to_string(i) + ".";
            for (bool bias : {false, true}) {
                auto &v = bias ? l.b : l.w;
                appendLabel(fingerprint, base + (bias ? "bias " : "weight ") + std::to_string(l.out) +
                                             (bias ? "" : " by " + std::to_string(l.in)));
                for (float x : v) {
                    require(std::isfinite(x) && std::abs(x) < 65000, "invalid weight");
                    half h = x;
                    fingerprint.append(reinterpret_cast<const char *>(&h), 2);
                }
                body.append(reinterpret_cast<const char *>(v.data()), v.size() * 4);
            }
        }
        auto name = hash(fingerprint).substr(0, 12);
        string json = header;
        substitute(json, "\"id\":\"" + id + "\"", "\"id\":\"" + name + "\"");
        auto check = hash(json + body).substr(0, 12);
        substitute(json, "\"check\":\"\"", "\"check\":\"" + check + "\"");
        json.resize((json.size() + 7) & ~size_t(7), ' ');
        uint64_t size = json.size();
        write(file, string(reinterpret_cast<const char *>(&size), 8) + json + body);
        return name;
    }
};
} // namespace sb
