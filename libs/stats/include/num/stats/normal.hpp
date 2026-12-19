#pragma once

#include "num/stats/detail/validation.hpp"

#include <cmath>
#include <concepts>
#include <format>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace num::stats {

namespace detail::normal {

template <std::floating_point T>
void require_valid_normal_parameters(T mean, T standard_deviation) {
    if (!std::isfinite(mean)) {
        throw std::invalid_argument(std::format("mean must be finite: got {}", mean));
    }
    if (!std::isfinite(standard_deviation) || standard_deviation <= T{0}) {
        throw std::invalid_argument(std::format(
            "standard deviation must be finite and positive: got {}", standard_deviation));
    }
}

} // namespace detail::normal

/// @defgroup normal Normal distribution
/// @ingroup stats
/// @{

/// @return The normal probability density at @p x. The default is the standard normal.
/// @throws std::invalid_argument If the mean is non-finite or the standard deviation
/// is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T normal_pdf(T x, T mean = T{0}, T standard_deviation = T{1}) {
    detail::normal::require_valid_normal_parameters(mean, standard_deviation);

    const T z = (x - mean) / standard_deviation;
    const T standard_density = std::exp(-(z * z) / T{2}) / std::sqrt(T{2} * std::numbers::pi_v<T>);
    return standard_density / standard_deviation;
}

/// @return The normal cumulative probability at @p x. The default is the standard normal.
/// @throws std::invalid_argument If the mean is non-finite or the standard deviation
/// is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T normal_cdf(T x, T mean = T{0}, T standard_deviation = T{1}) {
    detail::normal::require_valid_normal_parameters(mean, standard_deviation);

    const T z = (x - mean) / standard_deviation;
    return std::erfc(-z / std::numbers::sqrt2_v<T>) / T{2};
}

/// @return The normal quantile at @p probability, found by bisecting the CDF.
/// The default is the standard normal.
/// Probabilities 0 and 1 give negative and positive infinity, respectively.
/// @throws std::invalid_argument If the probability is outside the finite interval [0, 1],
/// the mean is non-finite, or the standard deviation is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T normal_quantile(T probability, T mean = T{0}, T standard_deviation = T{1}) {
    detail::normal::require_valid_normal_parameters(mean, standard_deviation);
    detail::require_valid_probability(probability);

    constexpr T probability_at_median = T{1} / T{2};
    if (probability == T{0}) {
        return -std::numeric_limits<T>::infinity();
    }
    if (probability == T{1}) {
        return std::numeric_limits<T>::infinity();
    }
    if (probability == probability_at_median) {
        return mean;
    }

    T z_lower = T{-1};
    T z_upper = T{1};
    while (normal_cdf(z_lower) > probability) {
        z_upper = z_lower;
        z_lower *= T{2};
    }
    while (normal_cdf(z_upper) < probability) {
        z_lower = z_upper;
        z_upper *= T{2};
    }

    T z = std::midpoint(z_lower, z_upper);
    while (z_lower < z && z < z_upper) {
        if (normal_cdf(z) < probability) {
            z_lower = z;
        } else {
            z_upper = z;
        }
        z = std::midpoint(z_lower, z_upper);
    }

    return mean + (standard_deviation * z);
}

/// @}

} // namespace num::stats
