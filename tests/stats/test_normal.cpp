#include "num/stats/normal.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

TEST(NormalPdf, ComputesKnownDensity) {
    // scipy.stats.norm.pdf(5.0, loc=3.0, scale=2.0)
    EXPECT_NEAR(num::stats::normal_pdf(5.0, 3.0, 2.0), 0.12098536225957168, 1e-15);
}

TEST(NormalPdf, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::normal_pdf(nan)));
    EXPECT_EQ(num::stats::normal_pdf(-inf), 0.0);
    EXPECT_EQ(num::stats::normal_pdf(inf), 0.0);
}

TEST(NormalPdf, ThrowsOnNonPositiveStandardDeviation) {
    EXPECT_THROW(static_cast<void>(num::stats::normal_pdf(0.0, 0.0, -1.0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_pdf(0.0, 0.0, 0.0)), std::invalid_argument);
}

TEST(NormalPdf, ThrowsOnNonFiniteMean) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::normal_pdf(0.0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_pdf(0.0, inf)), std::invalid_argument);
}

TEST(NormalPdf, ThrowsOnNonFiniteStandardDeviation) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::normal_pdf(0.0, 0.0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_pdf(0.0, 0.0, inf)), std::invalid_argument);
}

TEST(NormalPdf, SupportsFloat) { EXPECT_FLOAT_EQ(num::stats::normal_pdf(0.0F), 0.39894228F); }

TEST(NormalCdf, ComputesKnownCumulativeProbability) {
    // scipy.stats.norm.cdf(5.0, loc=3.0, scale=2.0)
    EXPECT_NEAR(num::stats::normal_cdf(5.0, 3.0, 2.0), 0.8413447460685429, 1e-15);
}

TEST(NormalCdf, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::normal_cdf(nan)));
    EXPECT_EQ(num::stats::normal_cdf(-inf), 0.0);
    EXPECT_EQ(num::stats::normal_cdf(inf), 1.0);
}

TEST(NormalCdf, HandlesSmallLowerTailProbability) {
    // scipy.stats.norm.cdf(-10.0)
    EXPECT_NEAR(num::stats::normal_cdf(-10.0), 7.61985302416047e-24, 1e-36);
}

TEST(NormalCdf, ThrowsOnNonPositiveStandardDeviation) {
    EXPECT_THROW(static_cast<void>(num::stats::normal_cdf(0.0, 0.0, -1.0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_cdf(0.0, 0.0, 0.0)), std::invalid_argument);
}

TEST(NormalCdf, ThrowsOnNonFiniteMean) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::normal_cdf(0.0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_cdf(0.0, inf)), std::invalid_argument);
}

TEST(NormalCdf, ThrowsOnNonFiniteStandardDeviation) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::normal_cdf(0.0, 0.0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_cdf(0.0, 0.0, inf)), std::invalid_argument);
}

TEST(NormalCdf, SupportsFloat) { EXPECT_FLOAT_EQ(num::stats::normal_cdf(0.0F), 0.5F); }

TEST(NormalQuantile, ComputesKnownStandardNormalQuantile) {
    // scipy.stats.norm.ppf(0.975)
    EXPECT_NEAR(num::stats::normal_quantile(0.975), 1.959963984540054, 1e-14);
}

TEST(NormalQuantile, ComputesKnownQuantileWithMeanAndStandardDeviation) {
    // scipy.stats.norm.ppf(0.975, loc=3.0, scale=2.0)
    EXPECT_NEAR(num::stats::normal_quantile(0.975, 3.0, 2.0), 6.919927969080108, 1e-14);
}

TEST(NormalQuantile, ReturnsMeanAtMedianProbability) {
    EXPECT_EQ(num::stats::normal_quantile(0.5, 3.0, 2.0), 3.0);
}

TEST(NormalQuantile, ReturnsInfinitiesAtBoundaryProbabilities) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_EQ(num::stats::normal_quantile(0.0), -inf);
    EXPECT_EQ(num::stats::normal_quantile(1.0), inf);
}

TEST(NormalQuantile, HandlesSmallLowerTailProbability) {
    // scipy.stats.norm.ppf(0.005)
    EXPECT_NEAR(num::stats::normal_quantile(0.005), -2.575829303548901, 1e-14);
}

TEST(NormalQuantile, ThrowsOnOutOfRangeProbability) {
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(-0.1)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(1.1)), std::invalid_argument);
}

TEST(NormalQuantile, ThrowsOnNonPositiveStandardDeviation) {
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(0.5, 0.0, -1.0)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(0.5, 0.0, 0.0)),
                 std::invalid_argument);
}

TEST(NormalQuantile, ThrowsOnNonFiniteProbability) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(inf)), std::invalid_argument);
}

TEST(NormalQuantile, ThrowsOnNonFiniteMean) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(0.5, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(0.5, inf)), std::invalid_argument);
}

TEST(NormalQuantile, ThrowsOnNonFiniteStandardDeviation) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(0.5, 0.0, nan)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::normal_quantile(0.5, 0.0, inf)),
                 std::invalid_argument);
}

TEST(NormalQuantile, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::normal_quantile(0.975F), 1.959964F);
}
