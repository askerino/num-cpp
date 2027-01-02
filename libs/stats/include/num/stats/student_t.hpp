#pragma once

#include "num/stats/detail/modified_lentz.hpp"
#include "num/stats/detail/validation.hpp"

#include <cmath>
#include <concepts>
#include <numbers>
#include <type_traits>
#include <utility>

namespace num::stats {

namespace detail::student_t {

// Continued fraction for the regularized incomplete beta function I_z(a, b).
template <std::floating_point T>
T beta_fraction(T a, T b, T z) {
    const auto coefficients = [a, b, z](int k) {
        const T m = std::floor(static_cast<T>(k) / T{2});
        const T a_plus_2m = a + (T{2} * m);
        if (k % 2 == 0) {
            const T numerator = m * (b - m) * z;
            return std::pair{numerator / ((a_plus_2m - T{1}) * a_plus_2m), T{1}};
        }
        const T numerator = -(a + m) * (a + b + m) * z;
        return std::pair{numerator / (a_plus_2m * (a_plus_2m + T{1})), T{1}};
    };

    const T log_beta = std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
    const T log_factor = (a * std::log(z)) + (b * std::log1p(-z)) - log_beta;
    return (std::exp(log_factor) / a) * reciprocal_continued_fraction(T{1}, coefficients);
}

} // namespace detail::student_t

/// @defgroup student_t Student's t distribution
/// @ingroup stats
/// @{

/// @return The Student's t density at @p x with @p df degrees of freedom.
/// Returns 0 for positive or negative infinity and NaN if @p x is NaN.
/// @throws std::invalid_argument If @p df is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T student_t_pdf(T x, T df) {
    detail::require_valid_degrees_of_freedom(df);

    if (std::isinf(x)) {
        return T{0};
    }

    using Compute = std::common_type_t<T, double>;
    const auto df_value = static_cast<Compute>(df);
    const auto x_value = static_cast<Compute>(x);
    const Compute a = df_value / Compute{2};
    const Compute b = (df_value + Compute{1}) / Compute{2};
    const Compute log_normalization_constant =
        std::lgamma(b) - std::lgamma(a) -
        (std::log(df_value * std::numbers::pi_v<Compute>) / Compute{2});
    const Compute log_density =
        log_normalization_constant - (b * std::log1p((x_value * x_value) / df_value));
    return static_cast<T>(std::exp(log_density));
}

/// @return The probability that a Student's t random variable with @p df degrees of freedom
/// is at most @p x. Returns 0 at negative infinity and 1 at positive infinity.
/// Returns NaN if @p x is NaN or the incomplete beta function fails to converge.
/// @throws std::invalid_argument If @p df is non-finite or non-positive.
template <std::floating_point T>
[[nodiscard]] T student_t_cdf(T x, T df) {
    detail::require_valid_degrees_of_freedom(df);

    if (std::isnan(x)) {
        return x;
    }
    if (std::isinf(x)) {
        return x < T{0} ? T{0} : T{1};
    }
    if (x == T{0}) {
        return T{1} / T{2};
    }

    using Compute = std::common_type_t<T, double>;
    const auto df_value = static_cast<Compute>(df);
    const auto x_value = static_cast<Compute>(x);
    const Compute a = df_value / Compute{2};
    const Compute b = Compute{1} / Compute{2};
    const Compute x_squared = x_value * x_value;
    const Compute z = df_value / (df_value + x_squared);

    // Use I_z(a, b) = 1 - I_(1-z)(b, a) for faster convergence near z = 1.
    Compute beta{};
    if (z < (a + Compute{1}) / (a + b + Compute{2})) {
        beta = detail::student_t::beta_fraction(a, b, z);
    } else {
        // Compute 1 - z directly because z can round to 1 near x = 0.
        const Compute complement = x_squared / (df_value + x_squared);
        beta = Compute{1} - detail::student_t::beta_fraction(b, a, complement);
    }
    const Compute tail = beta / Compute{2};
    return static_cast<T>(x < T{0} ? tail : Compute{1} - tail);
}

/// @}

} // namespace num::stats
