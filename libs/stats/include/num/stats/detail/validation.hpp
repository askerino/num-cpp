#pragma once

#include <cmath>
#include <concepts>
#include <format>
#include <stdexcept>

namespace num::stats::detail {

template <std::floating_point T>
void require_valid_degrees_of_freedom(T df) {
    if (!std::isfinite(df) || df <= T{0}) {
        throw std::invalid_argument(std::format("df must be finite and positive: got {}", df));
    }
}

template <std::floating_point T>
void require_valid_probability(T probability) {
    if (!std::isfinite(probability) || probability < T{0} || probability > T{1}) {
        throw std::invalid_argument(
            std::format("probability must be finite and in [0, 1]: got {}", probability));
    }
}

} // namespace num::stats::detail
