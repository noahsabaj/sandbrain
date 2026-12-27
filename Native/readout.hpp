#pragma once
#include "value_net.hpp"
#include <map>

namespace sb {
// Fit the linear output alone. Each row in a group corresponds to a distinct
// alternative. Return differences in a group discard the shared position value.
struct Readout {
    static constexpr int width = 2 * units;
    using Features = array<double, width>;
    struct Option {
        Features x{};
        double outcome{};
    };
    using Position = vector<Option>;
    static Features features(const Scoring &scorer, int row, int path) {
        require(row >= 0 && row < scorer.capacity && path >= 0 && path < scorer.width, "bad feature address");
        Features values{};
        for (int k = 0; k < units; ++k) {
            double r = scorer.right[(row * scorer.width + path) * units + k];
            values[k] = r;
            values[k + units] = r * scorer.left[row * units + k];
        }
        return values;
    }
    struct Moments {
        vector<double> gram = vector<double>(width * width);
        Features rhs{};
        double energy = 0;
        size_t count = 0;
        void add(span<const Option> group) {
            require(group.size() >= 2, "need distinct alternatives");
            const double weight = 1. / group.size();
            Features mean{};
            double baseline = 0;
            for (const auto &option : group) {
                require(std::isfinite(option.outcome), "nonfinite return");
                for (int j = 0; j < width; ++j)
                    mean[j] += weight * option.x[j];
                baseline += weight * option.outcome;
            }
            Features delta;
            for (const auto &option : group) {
                double dy = option.outcome - baseline;
                for (int j = 0; j < width; ++j) {
                    delta[j] = option.x[j] - mean[j];
                    rhs[j] += weight * dy * delta[j];
                }
                cblas_dsyr(CblasRowMajor, CblasLower, width, weight, delta.data(), 1, gram.data(), width);
                energy += weight * dy * dy;
            }
            ++count;
        }
        void accumulate(const Moments &other, double factor = 1.) {
            cblas_daxpy(width * width, factor, other.gram.data(), 1, gram.data(), 1);
            cblas_daxpy(width, factor, other.rhs.data(), 1, rhs.data(), 1);
            energy += factor * other.energy;
            if (factor < 0)
                count -= other.count;
            else
                count += other.count;
        }
        double loss(const Features &w) const {
            Features predicted{};
            cblas_dsymv(CblasRowMajor, CblasLower, width, 1., gram.data(), width, w.data(), 1, 0.,
                        predicted.data(), 1);
            return energy + cblas_ddot(width, w.data(), 1, predicted.data(), 1) -
                   2. * cblas_ddot(width, w.data(), 1, rhs.data(), 1);
        }
        Features solve(double relative) const {
            require(relative > 0 && std::isfinite(relative) && count, "empty or unregularized fit");
            double trace = 0;
            for (int i = 0; i < width; i++)
                trace += gram[i * width + i];
            require(trace > 0 && std::isfinite(trace), "no measurable forecast variation");
            vector<double> L = gram;
            for (int i = 0; i < width; i++) {
                auto row = L.data() + i * width;
                row[i] += relative * trace;
                for (int j = 0; j <= i; j++) {
                    auto prior = L.data() + j * width;
                    double residual = row[j] - std::inner_product(row, row + j, prior, 0.);
                    if (i == j) {
                        require(residual > 0, "singular readout system");
                        row[j] = std::sqrt(residual);
                    } else
                        row[j] = residual / prior[j];
                }
            }
            auto w = rhs;
            for (auto transpose : {CblasNoTrans, CblasTrans})
                cblas_dtrsv(CblasRowMajor, CblasLower, transpose, CblasNonUnit, width, L.data(), width,
                            w.data(), 1);
            return w;
        }
    };

    // Entire matches stay together. The chosen penalty and margin use the
    // training partition only. Validation of the exported player needs new games.
    static constexpr int folds = 5;
    array<Moments, folds> held;
    std::map<int, int> keys;
    vector<std::pair<int, Position>> rows;
    void add(int key, Position position) {
        auto it = keys.emplace(key, int(keys.size() % folds)).first;
        int fold = it->second;
        held[fold].add(position);
        rows.emplace_back(fold, std::move(position));
    }
    struct Result {
        double penalty, cvLoss, nullLoss, margin;
    };
    Result refit(Network &model) const {
        model.shape({{common, units}, {effect, units}, {2 * units, 1}});
        require(keys.size() >= folds, "insufficient independent start keys");
        Moments full;
        for (const auto &part : held)
            full.accumulate(part);
        Result result{0, std::numeric_limits<double>::infinity(), full.energy / full.count, 0};
        array<Features, folds> best{};
        for (double penalty : {.0001, .001, .01, .1, 1., 10.}) {
            array<Features, folds> w{};
            double error = 0;
            for (int f = 0; f < folds; ++f) {
                auto train = full;
                train.accumulate(held[f], -1);
                w[f] = train.solve(penalty);
                error += held[f].loss(w[f]);
            }
            if (error / full.count < result.cvLoss) {
                result.cvLoss = error / full.count;
                result.penalty = penalty;
                best = w;
            }
        }
        vector<double> margins;
        for (const auto &[fold, options] : rows) {
            auto score = [&](const Option &x) {
                return cblas_ddot(width, x.x.data(), 1, best[fold].data(), 1);
            };
            double initial = score(options.front()), high = initial;
            for (size_t i = 1; i < options.size(); i++)
                high = std::max(high, score(options[i]));
            margins.push_back(high - initial);
        }
        auto p = margins.begin() + 9 * margins.size() / 10;
        std::nth_element(margins.begin(), p, margins.end());
        result.margin = *p;
        auto weights = full.solve(result.penalty);
        auto &head = model.layers.back();
        std::copy(weights.begin(), weights.end(), head.w.begin());
        head.b.front() = 0;
        return result;
    }
};
} // namespace sb
