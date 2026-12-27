#pragma once

#include <cmath>
#include <concepts>
#include <format>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace num::stats {

namespace detail::chi_squared {

template <std::floating_point T>
void require_valid_parameters(T df) {
    if (!std::isfinite(df) || df <= T{0}) {
        throw std::invalid_argument(std::format("df must be finite and positive: got {}", df));
    }
}

constexpr int max_iterations = 1000;

template <std::floating_point T>
T gamma_factor(T a, T z) {
    return std::exp((a * std::log(z)) - z - std::lgamma(a));
}

// Series for the regularized lower incomplete gamma function P(a, z).
// P(a, z) = gamma_factor(a, z) * (1/a + z/(a*(a+1)) + z^2/(a*(a+1)*(a+2)) + ...).
template <std::floating_point T>
T lower_gamma_series(T a, T z) {
    T term = T{1} / a;
    T sum = term;
    for (int k = 1; k <= max_iterations; ++k) {
        term *= z / (a + static_cast<T>(k));
        sum += term;
        if (term <= std::numeric_limits<T>::epsilon() * sum) {
            return gamma_factor(a, z) * sum;
        }
    }
    return std::numeric_limits<T>::quiet_NaN();
}

template <std::floating_point T>
T clamp_denominator(T denominator) {
    constexpr T tiny = std::numeric_limits<T>::min() / std::numeric_limits<T>::epsilon();
    return std::abs(denominator) < tiny ? std::copysign(tiny, denominator) : denominator;
}

// Continued fraction for the regularized upper incomplete gamma function Q(a, z).
// Q(a, z) = gamma_factor(a, z) / (b_0 + a_1/(b_1 + a_2/(b_2 + ...))).
// a_k = k * (a - k), b_k = z - a + 1 + 2 * k.
template <std::floating_point T>
T upper_gamma_fraction(T a, T z) {
    T b = z - a + T{1};
    T c = b;
    T d = T{0};
    T fraction = T{1} / b;
    for (int k = 1; k <= max_iterations; ++k) {
        const T numerator = static_cast<T>(k) * (a - static_cast<T>(k));
        b += T{2};
        c = clamp_denominator(b + (numerator / c));
        d = T{1} / clamp_denominator(b + (numerator * d));
        const T delta = c * d;
        fraction /= delta;
        if (std::abs(delta - T{1}) <= std::numeric_limits<T>::epsilon()) {
            return gamma_factor(a, z) * fraction;
        }
    }
    return std::numeric_limits<T>::quiet_NaN();
}

} // namespace detail::chi_squared

/// @defgroup chi_squared Chi-squared distribution
/// @ingroup stats
/// @{

/// @return The chi-squared density at @p x with @p df degrees of freedom.
/// Returns 0 for negative @p x and for positive infinity.
/// At @p x = 0, returns positive infinity for @p df below 2, 0.5 for 2, and 0 above 2.
/// @throws std::invalid_argument If @p df is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T chi_squared_pdf(T x, T df) {
    detail::chi_squared::require_valid_parameters(df);

    if (x < T{0} || std::isinf(x)) {
        return T{0};
    }
    if (x == T{0}) {
        if (df < T{2}) {
            return std::numeric_limits<T>::infinity();
        }
        return df == T{2} ? T{1} / T{2} : T{0};
    }

    using Compute = std::common_type_t<T, double>;
    const Compute a = static_cast<Compute>(df) / Compute{2};
    const Compute z = static_cast<Compute>(x) / Compute{2};
    const Compute log_gamma_density = ((a - Compute{1}) * std::log(z)) - z - std::lgamma(a);
    return static_cast<T>(std::exp(log_gamma_density) / Compute{2});
}

/// @return The probability that a chi-squared random variable with @p df degrees of freedom
/// is at most @p x. Returns 0 for non-positive @p x and 1 for positive infinity.
/// Returns NaN if @p x is NaN or the incomplete gamma function fails to converge.
/// @throws std::invalid_argument If @p df is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T chi_squared_cdf(T x, T df) {
    detail::chi_squared::require_valid_parameters(df);

    if (x <= T{0}) {
        return T{0};
    }
    if (std::isinf(x)) {
        return T{1};
    }
    if (std::isnan(x)) {
        return x;
    }

    using Compute = std::common_type_t<T, double>;
    const Compute a = static_cast<Compute>(df) / Compute{2};
    const Compute z = static_cast<Compute>(x) / Compute{2};
    if (z < a + Compute{1}) {
        return static_cast<T>(detail::chi_squared::lower_gamma_series(a, z));
    }
    return static_cast<T>(Compute{1} - detail::chi_squared::upper_gamma_fraction(a, z));
}

/// @}

} // namespace num::stats
