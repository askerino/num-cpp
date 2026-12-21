#pragma once

#include "num/stats/detail/validation.hpp"

#include <algorithm>
#include <cmath>
#include <concepts>
#include <format>
#include <stdexcept>
#include <type_traits>

namespace num::stats {

namespace detail::binomial {

template <std::floating_point T>
void require_valid_parameters(int trials, T probability) {
    if (trials < 0) {
        throw std::invalid_argument(std::format("trials must be non-negative: got {}", trials));
    }
    require_valid_probability(probability);
}

template <std::floating_point T>
T probability_mass(int successes, int trials, T probability) {
    const T k = static_cast<T>(successes);
    const T n = static_cast<T>(trials);
    const T failures = static_cast<T>(trials - successes);
    // P(X = k) = (n choose k) * p^k * (1 - p)^(n - k).
    // Work in log space to avoid forming the binomial coefficient and powers separately.
    // lgamma(n + 1) = log(n!).
    const T log_coefficient =
        std::lgamma(n + T{1}) - std::lgamma(k + T{1}) - std::lgamma(failures + T{1});
    return std::exp(log_coefficient + (k * std::log(probability)) +
                    (failures * std::log1p(-probability)));
}

} // namespace detail::binomial

/// @defgroup binomial Binomial distribution
/// @ingroup stats
/// @{

/// @return The probability of exactly @p k successes in @p trials independent trials,
/// each with the given success @p probability. Returns 0 outside [0, trials].
/// @throws std::invalid_argument If trials is negative or probability is outside
/// the finite interval [0, 1].
template <std::floating_point T>
[[nodiscard]] T binomial_pmf(int k, int trials, T probability) {
    detail::binomial::require_valid_parameters(trials, probability);

    if (k < 0 || k > trials) {
        return T{0};
    }
    if (probability == T{0}) {
        return k == 0 ? T{1} : T{0};
    }
    if (probability == T{1}) {
        return k == trials ? T{1} : T{0};
    }

    using Compute = std::common_type_t<T, double>;
    return static_cast<T>(
        detail::binomial::probability_mass(k, trials, static_cast<Compute>(probability)));
}

/// @return The probability of at most @p k successes, computed by summing the
/// probability masses from 0 through @p k. Returns 0 below 0 and 1 at or above @p trials.
/// @throws std::invalid_argument If trials is negative or probability is outside
/// the finite interval [0, 1].
template <std::floating_point T>
[[nodiscard]] T binomial_cdf(int k, int trials, T probability) {
    detail::binomial::require_valid_parameters(trials, probability);

    if (k < 0) {
        return T{0};
    }
    if (k >= trials || probability == T{0}) {
        return T{1};
    }
    if (probability == T{1}) {
        return T{0};
    }

    using Compute = std::common_type_t<T, double>;
    Compute sum = 0;
    for (int j = 0; j <= k; ++j) {
        sum += detail::binomial::probability_mass(j, trials, static_cast<Compute>(probability));
    }
    return static_cast<T>(std::min(sum, Compute{1}));
}

/// @}

} // namespace num::stats
