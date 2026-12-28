#pragma once

#include <cmath>
#include <concepts>
#include <numeric>

namespace num::stats::detail {

// Solve cdf(x) = p by bisection, starting with cdf(lower) <= p <= cdf(upper).
template <std::floating_point T, typename Cdf>
T inverse_cdf(T p, T lower, T upper, Cdf cdf) {
    T x = std::midpoint(lower, upper);
    while (lower < x && x < upper) {
        const T probability = cdf(x);
        if (std::isnan(probability)) {
            return probability;
        }
        if (probability < p) {
            lower = x;
        } else {
            upper = x;
        }
        x = std::midpoint(lower, upper);
    }
    return x;
}

} // namespace num::stats::detail
