#pragma once
#include "conditioning.hpp"
namespace sb {
// Learn a local policy improvement from randomized changes to the action scores.
// A scalar outcome is regressed on history, standardized exploration noise and
// their interactions. Only the derivatives wrt the noise are deployed.
template <int N, int F, int P> struct ResponseFit {
    using Model = ConditionalHead<N, F, P>;
    using Output = typename Model::Output;
    static constexpr int width = (P + 1) * (F + 1);
    vector<float> x, target;
    void add(const Model &model, const typename Model::Memory &history, const Output &noise, float value) {
        require(std::isfinite(value) &&
                    std::all_of(noise.begin(), noise.end(), [](float f) { return std::isfinite(f); }),
                "invalid response sample");
        auto z = model.encode(history);
        auto n = x.size();
        x.resize(n + width);
        float *row = x.data() + n;
        for (int j = 0; j <= F; j++) {
            float feature = j ? z[j - 1] : 1.f;
            *row++ = feature;
            for (auto v : noise)
                *row++ = feature * v;
        }
        target.push_back(value);
    }
    void improve(Model &model, const Output &rates, float shrink) const {
        const int n = int(target.size());
        require(n > 0 && x.size() == size_t(n) * width && shrink > 0 && std::isfinite(shrink) &&
                    std::all_of(rates.begin(), rates.end(), [](float f) { return std::isfinite(f); }),
                "invalid policy data");
        vector<float> matrix(width * width), rhs(width);
        cblas_ssyrk(CblasRowMajor, CblasLower, CblasTrans, width, n, 1.f / n, x.data(), width, 0,
                    matrix.data(), width);
        cblas_sgemv(CblasRowMajor, CblasTrans, n, width, 1.f / n, x.data(), width, target.data(), 1, 0,
                    rhs.data(), 1);
        // Positive diagonal regularization stabilizes weak history interactions.
        for (int i = 0; i < width; i++) {
            float *r = matrix.data() + i * width;
            r[i] += i % (P + 1) == 0 ? .001f : i <= P ? .025f : shrink;
            for (int j = 0; j <= i; j++) {
                const auto p = matrix.data() + j * width;
                const float q = r[j] - cblas_sdot(j, r, 1, p, 1);
                if (i == j) {
                    require(q > 0, "singular response data");
                    r[i] = std::sqrt(q);
                } else
                    r[j] = q / p[j];
            }
        }
        for (auto op : {CblasNoTrans, CblasTrans})
            cblas_strsv(CblasRowMajor, CblasLower, op, CblasNonUnit, width, matrix.data(), width, rhs.data(),
                        1);
        for (int j = 0; j <= F; j++) {
            auto &dst = j ? model.weights[j - 1] : model.bias;
            for (int k = 0; k < P; k++)
                dst[k] += rates[k] * rhs[j * (P + 1) + k + 1];
        }
    }
};
} // namespace sb
