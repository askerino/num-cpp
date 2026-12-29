#pragma once

#include "num/stats/detail/validation.hpp"

#include <cmath>
#include <concepts>
#include <numbers>
#include <type_traits>

namespace num::stats {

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

/// @}

} // namespace num::stats
