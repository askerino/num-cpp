#include "num/core/error.hpp"
#include "num/core/matrix.hpp"
#include "num/core/vector.hpp"
#include "num/linalg/svd.hpp"
#include "num/stats/descriptive.hpp"

#include <cstddef>
#include <cstdio>
#include <print>

int main() {
    num::Matrix<double> x{
        {1.0, 2.0},
        {3.0, 6.0},
        {5.0, 4.0},
        {7.0, 8.0},
    };

    // Center each variable, keeping it on its original scale.
    for (std::size_t j = 0; j < x.cols(); ++j) {
        const double column_mean = num::stats::mean(x.column(j));
        for (std::size_t i = 0; i < x.rows(); ++i) {
            x(i, j) -= column_mean;
        }
    }

    const auto decomposition = num::linalg::svd_decompose(x);
    if (!decomposition) {
        std::println(stderr, "error: {}", num::error_message(decomposition.error()));
        return 1;
    }

    const auto direction = decomposition->v.column(0);
    const auto scores = x * direction;

    // The factor 1 / (n - 1) cancels in the explained variance ratio.
    const double s_0 = decomposition->s[0];
    const double s_1 = decomposition->s[1];
    const double explained_variance_ratio = s_0 * s_0 / ((s_0 * s_0) + (s_1 * s_1));

    std::println("First principal component direction: {::.3f}", direction);
    std::println("First principal component scores: {::.3f}", scores);
    std::println("Explained variance ratio: {:.1f}%", 100.0 * explained_variance_ratio);
    return 0;
}
