#include "num/stats/poisson.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

TEST(PoissonPmf, ComputesKnownProbabilityMass) {
    EXPECT_NEAR(num::stats::poisson_pmf(2, 2.0), 2.0 * std::exp(-2.0), 1e-15);
}

TEST(PoissonPmf, ReturnsZeroForNegativeCounts) {
    EXPECT_EQ(num::stats::poisson_pmf(-1, 2.0), 0.0);
    EXPECT_EQ(num::stats::poisson_pmf(-1, 0.0), 0.0);
}

TEST(PoissonPmf, HandlesZeroMean) {
    EXPECT_EQ(num::stats::poisson_pmf(0, 0.0), 1.0);
    EXPECT_EQ(num::stats::poisson_pmf(1, 0.0), 0.0);
}

TEST(PoissonPmf, ThrowsOnNegativeLambda) {
    EXPECT_THROW(static_cast<void>(num::stats::poisson_pmf(0, -1.0)), std::invalid_argument);
}

TEST(PoissonPmf, ThrowsOnNonFiniteLambda) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::poisson_pmf(0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::poisson_pmf(0, inf)), std::invalid_argument);
}

TEST(PoissonPmf, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::poisson_pmf(2, 2.0F), 2.0F * std::exp(-2.0F));
}

TEST(PoissonCdf, ComputesKnownCumulativeProbability) {
    EXPECT_NEAR(num::stats::poisson_cdf(2, 2.0), 5.0 * std::exp(-2.0), 1e-15);
}

TEST(PoissonCdf, ReturnsZeroForNegativeCounts) {
    EXPECT_EQ(num::stats::poisson_cdf(-1, 2.0), 0.0);
    EXPECT_EQ(num::stats::poisson_cdf(-1, 0.0), 0.0);
}

TEST(PoissonCdf, HandlesZeroMean) {
    EXPECT_EQ(num::stats::poisson_cdf(0, 0.0), 1.0);
    EXPECT_EQ(num::stats::poisson_cdf(1, 0.0), 1.0);
}

TEST(PoissonCdf, ThrowsOnNegativeLambda) {
    EXPECT_THROW(static_cast<void>(num::stats::poisson_cdf(0, -1.0)), std::invalid_argument);
}

TEST(PoissonCdf, ThrowsOnNonFiniteLambda) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::poisson_cdf(0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::poisson_cdf(0, inf)), std::invalid_argument);
}

TEST(PoissonCdf, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::poisson_cdf(2, 2.0F), 5.0F * std::exp(-2.0F));
}
