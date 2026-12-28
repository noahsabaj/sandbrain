#pragma once
#include "package.hpp"

namespace sb {
// One gate per categorical group. For a padded batch, pass subspans starting at
// row * stride + groupOffset. The input logits must still be available for backward.
struct PolicyBlend {
  private:
    static void check(span<const float> input, span<float> output) {
        if (input.empty() || input.size() != output.size())
            throw std::invalid_argument("invalid policy blend width");
        // Exact in-place writes are safe, partial overlap would corrupt later rows.
        const auto less = std::less<const float *>{};
        auto a = input.data();
        auto b = output.data();
        if (a != b && less(a, b + output.size()) && less(b, a + input.size()))
            throw std::invalid_argument("shifted policy blend overlap");
        if (!std::all_of(input.begin(), input.end(), [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("nonfinite policy blend input");
    }

  public:
    // Interpolate before softmax. lerp also handles finite endpoints of opposite
    // sign whose difference overflows a float.
    static float forward(span<const float> anchor, span<const float> proposal, float gateLogit,
                         span<float> blended) {
        if (!std::isfinite(gateLogit))
            throw std::invalid_argument("nonfinite gate logit");
        check(anchor, blended);
        check(proposal, blended);
        float e = std::exp(-std::abs(gateLogit));
        float gate = (gateLogit < 0 ? e : 1.f) / (1.f + e);
        for (size_t i = 0; i < blended.size(); ++i)
            blended[i] = std::lerp(anchor[i], proposal[i], gate);
        return gate;
    }

    // Add weight * d KL(anchor || blended) / d blended to an existing
    // loss gradient. Include any common sampling bias in both inputs.
    // Return the unweighted divergence in nats for the feedback loop.
    static double regularize(span<const float> anchor, span<const float> blended, float weight,
                             span<float> upstream) {
        check(anchor, upstream);
        check(blended, upstream);
        if (upstream.data() == anchor.data() || upstream.data() == blended.data() ||
            !(std::isfinite(weight) && weight >= 0) ||
            !std::all_of(upstream.begin(), upstream.end(), [](float x) { return std::isfinite(x); }))
            throw std::invalid_argument("invalid KL penalty or gradient");
        // Center separately to preserve small differences even with large
        // common offsets. Never take log of an underflowed probability.
        auto center = [](span<const float> scores) {
            double peak = *std::max_element(scores.begin(), scores.end());
            double total = 0;
            for (float x : scores)
                total += std::exp(double(x) - peak);
            return [peak, normalizer = std::log(total)](double x) { return (x - peak) - normalizer; };
        };
        auto ref = center(anchor), now = center(blended);
        // The KL derivative has magnitude at most one. Only a near-limit
        // gradient can overflow, so keep the common case to a single update.
        if (std::any_of(upstream.begin(), upstream.end(), [weight](float x) {
                return std::abs(double(x)) + weight > std::numeric_limits<float>::max();
            })) {
            for (size_t i = 0; i < upstream.size(); ++i) {
                double update = upstream[i] + weight * (std::exp(now(blended[i])) - std::exp(ref(anchor[i])));
                if (std::abs(update) > std::numeric_limits<float>::max())
                    throw std::overflow_error("KL gradient exceeds float range");
            }
        }
        double kl = 0;
        for (size_t i = 0; i < upstream.size(); ++i) {
            double a = ref(anchor[i]), b = now(blended[i]), q = std::exp(a);
            kl += q * (a - b);
            upstream[i] += weight * (std::exp(b) - q);
        }
        return std::max(0., kl);
    }

    // upstream is dL/d(blended logits). Return dL/d(gate logit), with no
    // gradient to the frozen anchor. Use the gate returned by forward.
    static float backward(span<const float> anchor, span<const float> proposal, float gate,
                          span<const float> upstream, span<float> proposalGradient) {
        if (!(gate >= 0 && gate <= 1))
            throw std::invalid_argument("invalid blend gate");
        check(anchor, proposalGradient);
        check(proposal, proposalGradient);
        check(upstream, proposalGradient);
        double dot = 0;
        for (size_t i = 0; i < upstream.size(); ++i)
            dot += (double(proposal[i]) - anchor[i]) * upstream[i];
        double derivative = dot * gate * (1. - gate);
        if (std::abs(derivative) > std::numeric_limits<float>::max())
            throw std::overflow_error("gate gradient exceeds float range");
        for (size_t i = 0; i < upstream.size(); ++i)
            proposalGradient[i] = gate * upstream[i];
        return float(derivative);
    }
};

// One controller per categorical group. The trainer calls observe once per
// window, e.g. with mean KL in nats over 32 optimizer steps. Each observation
// multiplies the weight by 1.5 ^ clamp(KL / target - 1, -1, 1). There is no
// momentum. A value at the target leaves the current coefficient unchanged.
class DivergencePenalty {
    float target, coefficient;
    static float bounded(float x) { return std::clamp(x, .001f, 8.f); }

  public:
    DivergencePenalty(float targetNats, float initialWeight)
        : target(targetNats), coefficient(bounded(initialWeight)) {
        if (!(std::isfinite(targetNats) && targetNats > 0 && std::isfinite(initialWeight) &&
              initialWeight > 0))
            throw std::invalid_argument("expected a finite positive KL target and penalty weight");
    }
    float weight() const noexcept { return coefficient; }
    void observe(float klNats) {
        if (!std::isfinite(klNats) || klNats < 0)
            throw std::invalid_argument("expected finite nonnegative divergence in nats");
        double drift = std::clamp(double(klNats) / target - 1., -1., 1.);
        coefficient = bounded(float(coefficient * std::pow(1.5, drift)));
    }
};
} // namespace sb
