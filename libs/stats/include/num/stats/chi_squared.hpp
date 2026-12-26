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

/// @}

} // namespace num::stats
