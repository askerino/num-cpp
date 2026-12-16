#pragma once

#include <cmath>
#include <concepts>
#include <format>
#include <numbers>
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

/// @note NaN propagates and the density at either infinity is zero.
/// Extreme finite inputs can overflow during standardization or underflow in the exponential.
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

/// @note NaN propagates. The cumulative probability is zero at negative infinity and
/// one at positive infinity. Extreme finite inputs can overflow during standardization.
/// @return The normal cumulative probability at @p x. The default is the standard normal.
/// @throws std::invalid_argument If the mean is non-finite or the standard deviation
/// is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T normal_cdf(T x, T mean = T{0}, T standard_deviation = T{1}) {
    detail::normal::require_valid_normal_parameters(mean, standard_deviation);

    const T z = (x - mean) / standard_deviation;
    return std::erfc(-z / std::numbers::sqrt2_v<T>) / T{2};
}

/// @}

} // namespace num::stats
