#include "num/core/error.hpp"

#include <gtest/gtest.h>

TEST(ErrorMessage, ReturnsMessages) {
    EXPECT_EQ(num::error_message(num::Error::non_finite_input),
              "input contains a non-finite value");
    EXPECT_EQ(num::error_message(num::Error::singular_matrix), "matrix is singular");
    EXPECT_EQ(num::error_message(num::Error::non_positive_definite),
              "matrix is not positive definite");
    EXPECT_EQ(num::error_message(num::Error::rank_deficient), "matrix is rank deficient");
    EXPECT_EQ(num::error_message(num::Error::non_symmetric), "matrix is not symmetric");
    EXPECT_EQ(num::error_message(num::Error::no_convergence), "iteration did not converge");
    EXPECT_EQ(num::error_message(num::Error::zero_variance), "sample variance is zero");
}

TEST(ErrorMessage, ReturnsFallbackForUnknownValue) {
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    EXPECT_EQ(num::error_message(static_cast<num::Error>(255)), "unknown error");
}
