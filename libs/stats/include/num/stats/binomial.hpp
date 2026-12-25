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
void require_valid_parameters(int n, T p) {
    if (n < 0) {
        throw std::invalid_argument(std::format("n must be non-negative: got {}", n));
    }
    require_valid_probability(p);
}

template <std::floating_point T>
T probability_mass(int k, int n, T p) {
    const T failures = static_cast<T>(n - k);
    // P(X = k) = (n choose k) * p^k * (1 - p)^(n - k).
    // Work in log space to avoid forming the binomial coefficient and powers separately.
    // lgamma(n + 1) = log(n!).
    const T log_coefficient = std::lgamma(static_cast<T>(n) + T{1}) -
                              std::lgamma(static_cast<T>(k) + T{1}) - std::lgamma(failures + T{1});
    return std::exp(log_coefficient + (static_cast<T>(k) * std::log(p)) +
                    (failures * std::log1p(-p)));
}

} // namespace detail::binomial

/// @defgroup binomial Binomial distribution
/// @ingroup stats
/// @{

/// @return The probability of exactly @p k successes in @p n independent trials,
/// each with success probability @p p. Returns 0 outside [0, n].
/// @throws std::invalid_argument If @p n is negative or @p p is outside
/// the finite interval [0, 1].
template <std::floating_point T>
[[nodiscard]] T binomial_pmf(int k, int n, T p) {
    detail::binomial::require_valid_parameters(n, p);

    if (k < 0 || k > n) {
        return T{0};
    }
    if (p == T{0}) {
        return k == 0 ? T{1} : T{0};
    }
    if (p == T{1}) {
        return k == n ? T{1} : T{0};
    }

    using Compute = std::common_type_t<T, double>;
    return static_cast<T>(detail::binomial::probability_mass(k, n, static_cast<Compute>(p)));
}

/// @return The probability of at most @p k successes in @p n independent trials,
/// each with success probability @p p. Returns 0 below 0 and 1 at or above @p n.
/// @throws std::invalid_argument If @p n is negative or @p p is outside
/// the finite interval [0, 1].
template <std::floating_point T>
[[nodiscard]] T binomial_cdf(int k, int n, T p) {
    detail::binomial::require_valid_parameters(n, p);

    if (k < 0) {
        return T{0};
    }
    if (k >= n || p == T{0}) {
        return T{1};
    }
    if (p == T{1}) {
        return T{0};
    }

    using Compute = std::common_type_t<T, double>;
    Compute sum = 0;
    for (int j = 0; j <= k; ++j) {
        sum += detail::binomial::probability_mass(j, n, static_cast<Compute>(p));
    }
    return static_cast<T>(std::min(sum, Compute{1}));
}

/// @}

} // namespace num::stats
