#pragma once

#include "num/core/error.hpp"
#include "num/core/vector.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <expected>
#include <limits>
#include <stdexcept>

namespace num::stats {

/// @defgroup descriptive Descriptive statistics
/// @ingroup stats
/// @{

/// @note NaN and infinity follow floating-point arithmetic. The sum can overflow.
/// @return The arithmetic mean of the observations.
/// @throws std::invalid_argument If there are no observations.
template <std::floating_point T>
[[nodiscard]] T mean(const Vector<T>& observations) {
    const auto n = observations.size();
    if (n == 0) {
        throw std::invalid_argument("mean requires at least one observation");
    }

    T sum = 0;
    for (const T x : observations) {
        sum += x;
    }
    return sum / static_cast<T>(n);
}

/// @note NaN and infinity follow floating-point arithmetic. Shifted values and
/// intermediate sums can overflow.
/// @return The sample variance with denominator n - 1.
/// @throws std::invalid_argument If there are fewer than two observations.
template <std::floating_point T>
[[nodiscard]] T variance(const Vector<T>& observations) {
    const auto n = observations.size();
    if (n < 2) {
        throw std::invalid_argument("variance requires at least two observations");
    }

    // Variance is invariant under translation. Shifting before taking the mean
    // preserves small deviations when observations have a large common offset.
    const T shift = observations[0];
    T shifted_sum = 0;
    for (const T x : observations) {
        shifted_sum += x - shift;
    }
    const T shifted_mean = shifted_sum / static_cast<T>(n);

    T squared_deviation_sum = 0;
    for (const T x : observations) {
        const T deviation = (x - shift) - shifted_mean;
        squared_deviation_sum += deviation * deviation;
    }
    return squared_deviation_sum / static_cast<T>(n - 1);
}

/// @note Inherits the floating-point behavior and overflow limits of variance().
/// @return The sample standard deviation, the square root of the sample variance
/// with denominator n - 1.
/// @throws std::invalid_argument If there are fewer than two observations.
template <std::floating_point T>
[[nodiscard]] T standard_deviation(const Vector<T>& observations) {
    return std::sqrt(variance(observations));
}

/// @note Returns NaN if any observation is non-finite.
/// @return The sample quantile by linear interpolation at zero-based index
/// (n - 1) * probability in the sorted observations (R type 7).
/// @throws std::invalid_argument If there are no observations
/// or the probability is outside the finite interval [0, 1].
template <std::floating_point T>
[[nodiscard]] T quantile(const Vector<T>& observations, T probability) {
    if (!std::isfinite(probability) || probability < T{0} || probability > T{1}) {
        throw std::invalid_argument("quantile requires a finite probability in [0, 1]");
    }
    if (observations.empty()) {
        throw std::invalid_argument("quantile requires at least one observation");
    }

    // NaN breaks the ordering required by the sort.
    if (std::ranges::any_of(observations, [](T x) { return !std::isfinite(x); })) {
        return std::numeric_limits<T>::quiet_NaN();
    }

    auto sorted = observations;
    std::ranges::sort(sorted);

    const auto last = sorted.size() - 1;
    const T h = static_cast<T>(last) * probability;
    const auto i = static_cast<std::size_t>(h);

    if (probability == T{1} || i >= last) {
        return sorted[last];
    }

    const T t = h - static_cast<T>(i);
    return std::lerp(sorted[i], sorted[i + 1], t);
}

/// @note Returns NaN if any observation is non-finite.
/// @return The sample median, the sample quantile at probability 0.5.
/// @throws std::invalid_argument If there are no observations.
template <std::floating_point T>
[[nodiscard]] T median(const Vector<T>& observations) {
    constexpr T median_probability = T{0.5};
    return quantile(observations, median_probability);
}

/// @note Observations are paired by index.
/// NaN and infinity follow floating-point arithmetic.
/// Shifted values and intermediate sums can overflow.
/// @return The sample covariance with denominator n - 1.
/// @throws std::invalid_argument If the inputs differ in size or contain fewer than two pairs.
template <std::floating_point T>
[[nodiscard]] T covariance(const Vector<T>& x, const Vector<T>& y) {
    const auto n = x.size();
    if (n != y.size() || n < 2) {
        throw std::invalid_argument("covariance requires equal sizes and at least two pairs");
    }

    // As in variance(), shifting preserves small deviations at large offsets.
    const T shift_x = x[0];
    const T shift_y = y[0];
    T shifted_sum_x = 0;
    T shifted_sum_y = 0;
    for (std::size_t i = 0; i < n; ++i) {
        shifted_sum_x += x[i] - shift_x;
        shifted_sum_y += y[i] - shift_y;
    }
    const T shifted_mean_x = shifted_sum_x / static_cast<T>(n);
    const T shifted_mean_y = shifted_sum_y / static_cast<T>(n);

    T deviation_product_sum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const T deviation_x = (x[i] - shift_x) - shifted_mean_x;
        const T deviation_y = (y[i] - shift_y) - shifted_mean_y;
        deviation_product_sum += deviation_x * deviation_y;
    }
    return deviation_product_sum / static_cast<T>(n - 1);
}

/// @note Inherits the floating-point behavior and overflow limits of covariance() and variance().
/// Finite results are clamped to [-1, 1] to correct roundoff.
/// @return Pearson's correlation coefficient, the sample covariance divided by
/// the product of the sample standard deviations, or Error::zero_variance if
/// either computed sample variance is exactly zero.
/// @throws std::invalid_argument If the inputs differ in size or contain fewer than two pairs.
template <std::floating_point T>
[[nodiscard]] std::expected<T, Error> correlation(const Vector<T>& x, const Vector<T>& y) {
    const T sample_covariance = covariance(x, y);
    const T variance_x = variance(x);
    const T variance_y = variance(y);
    if (variance_x == T{0} || variance_y == T{0}) {
        return std::unexpected(Error::zero_variance);
    }

    const T r = sample_covariance / (std::sqrt(variance_x) * std::sqrt(variance_y));
    return std::isfinite(r) ? std::clamp(r, T{-1}, T{1}) : r;
}

/// @}

} // namespace num::stats
