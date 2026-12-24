#pragma once

#include <algorithm>
#include <cmath>
#include <concepts>
#include <format>
#include <stdexcept>
#include <type_traits>

namespace num::stats {

namespace detail::poisson {

template <std::floating_point T>
void require_valid_parameters(T lambda) {
    if (!std::isfinite(lambda) || lambda < T{0}) {
        throw std::invalid_argument(
            std::format("lambda must be finite and non-negative: got {}", lambda));
    }
}

template <std::floating_point T>
T probability_mass(int count, T lambda) {
    const T k = static_cast<T>(count);
    // Work in log space to avoid forming lambda^k and k! separately.
    return std::exp((k * std::log(lambda)) - lambda - std::lgamma(k + T{1}));
}

} // namespace detail::poisson

/// @defgroup poisson Poisson distribution
/// @ingroup stats
/// @{

/// @return The probability of exactly @p k events for mean event count @p lambda.
/// Returns 0 for negative @p k.
/// @throws std::invalid_argument If @p lambda is negative or non-finite.
template <std::floating_point T>
[[nodiscard]] T poisson_pmf(int k, T lambda) {
    detail::poisson::require_valid_parameters(lambda);

    if (k < 0) {
        return T{0};
    }
    if (lambda == T{0}) {
        return k == 0 ? T{1} : T{0};
    }

    using Compute = std::common_type_t<T, double>;
    return static_cast<T>(detail::poisson::probability_mass(k, static_cast<Compute>(lambda)));
}

/// @note For positive @p lambda and non-negative @p k, the sum uses k + 1 terms.
/// @return The probability of at most @p k events for mean event count @p lambda.
/// Returns 0 for negative @p k.
/// @throws std::invalid_argument If @p lambda is negative or non-finite.
template <std::floating_point T>
[[nodiscard]] T poisson_cdf(int k, T lambda) {
    detail::poisson::require_valid_parameters(lambda);

    if (k < 0) {
        return T{0};
    }
    if (lambda == T{0}) {
        return T{1};
    }

    using Compute = std::common_type_t<T, double>;
    Compute sum = 0;
    for (int j = 0; j < k; ++j) {
        sum += detail::poisson::probability_mass(j, static_cast<Compute>(lambda));
    }
    // Add the last term separately to avoid incrementing past the largest int.
    sum += detail::poisson::probability_mass(k, static_cast<Compute>(lambda));
    return static_cast<T>(std::min(sum, Compute{1}));
}

/// @}

} // namespace num::stats
