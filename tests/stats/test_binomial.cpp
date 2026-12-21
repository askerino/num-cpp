#include "num/stats/binomial.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <stdexcept>

TEST(BinomialPmf, ComputesKnownProbabilityMass) {
    EXPECT_NEAR(num::stats::binomial_pmf(2, 3, 0.5), 3.0 / 8.0, 1e-15);
    // scipy.stats.binom.pmf(4, 10, 0.3)
    EXPECT_NEAR(num::stats::binomial_pmf(4, 10, 0.3), 0.20012094899999988, 1e-15);
}

TEST(BinomialPmf, ReturnsZeroOutsideSupport) {
    EXPECT_EQ(num::stats::binomial_pmf(-1, 3, 0.5), 0.0);
    EXPECT_EQ(num::stats::binomial_pmf(4, 3, 0.5), 0.0);
}

TEST(BinomialPmf, HandlesZeroTrials) { EXPECT_EQ(num::stats::binomial_pmf(0, 0, 0.5), 1.0); }

TEST(BinomialPmf, HandlesBoundaryProbabilities) {
    EXPECT_EQ(num::stats::binomial_pmf(0, 3, 0.0), 1.0);
    EXPECT_EQ(num::stats::binomial_pmf(1, 3, 0.0), 0.0);
    EXPECT_EQ(num::stats::binomial_pmf(3, 3, 1.0), 1.0);
    EXPECT_EQ(num::stats::binomial_pmf(2, 3, 1.0), 0.0);
}

TEST(BinomialPmf, ThrowsOnNegativeTrials) {
    EXPECT_THROW(static_cast<void>(num::stats::binomial_pmf(0, -1, 0.5)), std::invalid_argument);
}

TEST(BinomialPmf, ThrowsOnOutOfRangeProbability) {
    EXPECT_THROW(static_cast<void>(num::stats::binomial_pmf(0, 3, -0.1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::binomial_pmf(0, 3, 1.1)), std::invalid_argument);
}

TEST(BinomialPmf, ThrowsOnNonFiniteProbability) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::binomial_pmf(0, 3, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::binomial_pmf(0, 3, inf)), std::invalid_argument);
}

TEST(BinomialPmf, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::binomial_pmf(2, 3, 0.5F), 3.0F / 8.0F);
}

TEST(BinomialCdf, ComputesKnownCumulativeProbability) {
    EXPECT_NEAR(num::stats::binomial_cdf(2, 3, 0.5), 7.0 / 8.0, 1e-15);
    // scipy.stats.binom.cdf(4, 10, 0.3)
    EXPECT_NEAR(num::stats::binomial_cdf(4, 10, 0.3), 0.8497316674000001, 1e-14);
}

TEST(BinomialCdf, ReturnsBoundaryValues) {
    EXPECT_EQ(num::stats::binomial_cdf(-1, 3, 0.5), 0.0);
    EXPECT_EQ(num::stats::binomial_cdf(3, 3, 0.5), 1.0);
    EXPECT_EQ(num::stats::binomial_cdf(4, 3, 0.5), 1.0);
}

TEST(BinomialCdf, HandlesZeroTrials) { EXPECT_EQ(num::stats::binomial_cdf(0, 0, 0.5), 1.0); }

TEST(BinomialCdf, HandlesBoundaryProbabilities) {
    EXPECT_EQ(num::stats::binomial_cdf(0, 3, 0.0), 1.0);
    EXPECT_EQ(num::stats::binomial_cdf(2, 3, 1.0), 0.0);
    EXPECT_EQ(num::stats::binomial_cdf(3, 3, 1.0), 1.0);
}

TEST(BinomialCdf, ThrowsOnNegativeTrials) {
    EXPECT_THROW(static_cast<void>(num::stats::binomial_cdf(0, -1, 0.5)), std::invalid_argument);
}

TEST(BinomialCdf, ThrowsOnOutOfRangeProbability) {
    EXPECT_THROW(static_cast<void>(num::stats::binomial_cdf(0, 3, -0.1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::binomial_cdf(0, 3, 1.1)), std::invalid_argument);
}

TEST(BinomialCdf, ThrowsOnNonFiniteProbability) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::binomial_cdf(0, 3, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::binomial_cdf(0, 3, inf)), std::invalid_argument);
}

TEST(BinomialCdf, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::binomial_cdf(2, 3, 0.5F), 7.0F / 8.0F);
}
