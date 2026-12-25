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
void require_valid_parameters(T mu, T sigma) {
    if (!std::isfinite(mu)) {
        throw std::invalid_argument(std::format("mu must be finite: got {}", mu));
    }
    if (!std::isfinite(sigma) || sigma <= T{0}) {
        throw std::invalid_argument(
            std::format("sigma must be finite and positive: got {}", sigma));
    }
}

} // namespace detail::normal

/// @defgroup normal Normal distribution
/// @ingroup stats
/// @{

/// @return The normal density at @p x with mean @p mu and standard deviation @p sigma.
/// @throws std::invalid_argument If @p mu is non-finite or @p sigma is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T normal_pdf(T x, T mu = T{0}, T sigma = T{1}) {
    detail::normal::require_valid_parameters(mu, sigma);

    const T z = (x - mu) / sigma;
    const T standard_density = std::exp(-(z * z) / T{2}) / std::sqrt(T{2} * std::numbers::pi_v<T>);
    return standard_density / sigma;
}

/// @return The cumulative probability at @p x with mean @p mu and standard deviation @p sigma.
/// @throws std::invalid_argument If @p mu is non-finite or @p sigma is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T normal_cdf(T x, T mu = T{0}, T sigma = T{1}) {
    detail::normal::require_valid_parameters(mu, sigma);

    const T z = (x - mu) / sigma;
    return std::erfc(-z / std::numbers::sqrt2_v<T>) / T{2};
}

/// @return The quantile at probability @p p for mean @p mu and standard deviation @p sigma.
/// Returns negative infinity at 0 and positive infinity at 1.
/// @throws std::invalid_argument If @p p is outside the finite interval [0, 1],
/// @p mu is non-finite, or @p sigma is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T normal_quantile(T p, T mu = T{0}, T sigma = T{1}) {
    detail::normal::require_valid_parameters(mu, sigma);
    detail::require_valid_probability(p);

    constexpr T probability_at_median = T{1} / T{2};
    if (p == T{0}) {
        return -std::numeric_limits<T>::infinity();
    }
    if (p == T{1}) {
        return std::numeric_limits<T>::infinity();
    }
    if (p == probability_at_median) {
        return mu;
    }

    T z_lower = T{-1};
    T z_upper = T{1};
    while (normal_cdf(z_lower) > p) {
        z_upper = z_lower;
        z_lower *= T{2};
    }
    while (normal_cdf(z_upper) < p) {
        z_lower = z_upper;
        z_upper *= T{2};
    }

    T z = std::midpoint(z_lower, z_upper);
    while (z_lower < z && z < z_upper) {
        if (normal_cdf(z) < p) {
            z_lower = z;
        } else {
            z_upper = z;
        }
        z = std::midpoint(z_lower, z_upper);
    }

    return mu + (sigma * z);
}

/// @}

} // namespace num::stats
