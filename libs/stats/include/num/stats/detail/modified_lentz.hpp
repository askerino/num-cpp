#pragma once

#include <cmath>
#include <concepts>
#include <limits>

namespace num::stats::detail {

template <std::floating_point T>
T clamp_denominator(T denominator) {
    constexpr T tiny = std::numeric_limits<T>::min() / std::numeric_limits<T>::epsilon();
    return std::abs(denominator) < tiny ? std::copysign(tiny, denominator) : denominator;
}

// Evaluate 1 / (b_0 + a_1/(b_1 + a_2/(b_2 + ...))) by the modified Lentz method.
template <std::floating_point T, typename Coefficients>
T reciprocal_continued_fraction(T b_0, Coefficients coefficients) {
    constexpr int max_iterations = 1000;

    T c = clamp_denominator(b_0);
    T d = T{0};
    T fraction = T{1} / c;
    for (int k = 1; k <= max_iterations; ++k) {
        const auto [a_k, b_k] = coefficients(k);
        c = clamp_denominator(b_k + (a_k / c));
        d = T{1} / clamp_denominator(b_k + (a_k * d));
        const T delta = c * d;
        fraction /= delta;
        if (std::abs(delta - T{1}) <= std::numeric_limits<T>::epsilon()) {
            return fraction;
        }
    }
    return std::numeric_limits<T>::quiet_NaN();
}

} // namespace num::stats::detail
