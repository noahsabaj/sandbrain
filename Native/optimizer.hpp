#pragma once
#include "package.hpp"
namespace sb {
struct Adam {
    vector<float> m, v, grad;
    int step = 0;
    explicit Adam(size_t n) : m(n), v(n), grad(n) {}
    void update(vector<float> &w, float lr, float regularize) {
        ++step;
        float rate = lr / (1 - std::pow(.9f, step)), scale = 1.f / (1 - std::pow(.999f, step));
        for (size_t j = 0; j < w.size(); j++) {
            float g = grad[j];
            m[j] = .9f * m[j] + .1f * g;
            v[j] = .999f * v[j] + .001f * g * g;
            w[j] = (1.f - lr * regularize) * w[j] - rate * m[j] / (std::sqrt(v[j] * scale) + 1e-6f);
            grad[j] = 0;
        }
    }
};
} // namespace sb
