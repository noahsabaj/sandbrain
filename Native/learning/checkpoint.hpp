#pragma once
#include "trajectory.hpp"
#include <chrono>
#include <map>
#include <fstream>
#include <filesystem>
#include <limits>
namespace sbx {
namespace fs = std::filesystem;
// Named typed blocks with checksums. Store complete updates only, after
// counterfactual work has joined. No device addresses or ABI-sized integers.
class Archive {
    std::map<std::string, std::string> sections;
    static constexpr std::string_view tag = "s&brain native learning v1\n";
    static void append(std::string &out, U n) { out.append(reinterpret_cast<const char *>(&n), 4); }
    void putRaw(const std::string &key, const void *values, size_t bytes) {
        require(!key.empty() && key.size() <= 128 && bytes < UINT32_MAX && !sections.contains(key),
                "invalid or duplicate record " + key);
        sections.emplace(key, std::string(static_cast<const char *>(values), bytes));
    }

  public:
    template <class T> void put(const std::string &name, const T &v) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        putRaw(name, &v, sizeof v);
    }
    template <class T> void putArray(const std::string &name, std::span<T> values) {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        putRaw(name, values.data(), values.size_bytes());
    }
    template <class T> void readArray(const std::string &name, std::span<T> out) const {
        static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>);
        auto &v = getText(name);
        require(v.size() == out.size_bytes(), "incompatible array " + name);
        std::memcpy(out.data(), v.data(), v.size());
    }
    void putText(const std::string &name, const std::string &v) { putRaw(name, v.data(), v.size()); }
    const std::string &getText(const std::string &name) const {
        auto i = sections.find(name);
        require(i != sections.end(), "missing record " + name);
        return i->second;
    }
    template <class T> void read(const std::string &name, T &out) const {
        readArray(name, std::span<T>(&out, 1));
    }
    bool contains(const std::string &name) const { return sections.contains(name); }
    void save(const fs::path &file) const {
        std::string data(tag);
        append(data, U(sections.size()));
        for (auto &[key, bytes] : sections) {
            append(data, U(key.size()));
            append(data, U(bytes.size()));
            data.append(key);
            data.append(bytes);
        }
        data.append(sb::hash(data));
        auto tmp = file;
        tmp +=
            std::string(".new-") + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        if (file.has_parent_path())
            fs::create_directories(file.parent_path());
        sb::write(tmp, data);
        require(sb::read(tmp) == data, "checkpoint readback failed");
        fs::rename(tmp, file);
    }
    static Archive load(const fs::path &file) {
        auto raw = sb::read(file);
        std::string_view v(raw);
        require(v.size() >= tag.size() + 68 && v.starts_with(tag) &&
                    sb::hash(v.substr(0, v.size() - 64)) == v.substr(v.size() - 64),
                "invalid file checksum/version " + file.string());
        v.remove_prefix(tag.size());
        v.remove_suffix(64);
        auto take = [&]() {
            U n;
            require(v.size() >= 4, "truncated size");
            std::memcpy(&n, v.data(), 4);
            v.remove_prefix(4);
            return n;
        };
        Archive a;
        U n = take();
        while (n--) {
            size_t l = take(), bytes = take();
            require(l + bytes <= v.size(), "truncated checkpoint data");
            a.putRaw(std::string(v.substr(0, l)), v.data() + l, bytes);
            v.remove_prefix(l + bytes);
        }
        require(v.empty(), "trailing bytes");
        return a;
    }
};
struct PolicyId {
    U version, inputs, hidden, outputs, weights, seed, view, objective;
    bool operator==(const PolicyId &) const = default;
    static PolicyId make(U seed, U view, U objective) {
        return {1, Inputs, Hidden, Heads, Parameters, seed, view, objective};
    }
    void validate() const {
        require(*this == make(seed, view, objective) && view < 4 && objective <= Adaptive,
                "unknown policy shape/semantics");
    }
};
inline void storeNetwork(Archive &ar, PolicyId id, const Weights &w, const Optimizer *opt = nullptr) {
    id.validate();
    ar.put("policy", id);
    ar.put("weights", w);
    if (opt) {
        ar.put("adam.mean", opt->mean);
        ar.put("adam.square", opt->square);
        ar.put("adam.step", opt->stepNo);
    }
}
inline PolicyId restore(const Archive &ar, Weights &w, Optimizer *opt = nullptr) {
    PolicyId id;
    ar.read("policy", id);
    id.validate();
    ar.read("weights", w);
    for (float v : w.data)
        if (!std::isfinite(v))
            throw std::runtime_error("invalid parameter");
    if (opt) {
        ar.read("adam.mean", opt->mean);
        ar.read("adam.square", opt->square);
        ar.read("adam.step", opt->stepNo);
        for (int j = 0; j < Parameters; j++)
            if (!std::isfinite(opt->mean.data[j]) || !(opt->square.data[j] >= 0) ||
                !std::isfinite(opt->square.data[j]))
                throw std::runtime_error("invalid optimizer state");
    }
    return id;
}
} // namespace sbx
