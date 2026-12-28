#include "num/stats/chi_squared.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

TEST(ChiSquaredPdf, ComputesKnownDensities) {
    // scipy.stats.chi2.pdf(3.0, 5.0)
    EXPECT_NEAR(num::stats::chi_squared_pdf(3.0, 5.0), 0.15418032980376928, 1e-15);
    // scipy.stats.chi2.pdf(8.0, 2.5)
    EXPECT_NEAR(num::stats::chi_squared_pdf(8.0, 2.5), 0.014288478670160669, 1e-15);
}

TEST(ChiSquaredPdf, ReturnsZeroForNegativeObservations) {
    EXPECT_EQ(num::stats::chi_squared_pdf(-1.0, 1.0), 0.0);
}

TEST(ChiSquaredPdf, HandlesZeroObservation) {
    EXPECT_EQ(num::stats::chi_squared_pdf(0.0, 1.0), std::numeric_limits<double>::infinity());
    EXPECT_EQ(num::stats::chi_squared_pdf(0.0, 2.0), 0.5);
    EXPECT_EQ(num::stats::chi_squared_pdf(0.0, 3.0), 0.0);
}

TEST(ChiSquaredPdf, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::chi_squared_pdf(nan, 2.0)));
    EXPECT_EQ(num::stats::chi_squared_pdf(-inf, 2.0), 0.0);
    EXPECT_EQ(num::stats::chi_squared_pdf(inf, 2.0), 0.0);
}

TEST(ChiSquaredPdf, ThrowsOnNonPositiveDegreesOfFreedom) {
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_pdf(0.0, -1.0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_pdf(0.0, 0.0)), std::invalid_argument);
}

TEST(ChiSquaredPdf, ThrowsOnNonFiniteDegreesOfFreedom) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_pdf(1.0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_pdf(1.0, inf)), std::invalid_argument);
}

TEST(ChiSquaredPdf, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::chi_squared_pdf(3.0F, 5.0F), 0.15418033F);
}

TEST(ChiSquaredCdf, ComputesKnownCumulativeProbabilities) {
    // scipy.stats.chi2.cdf(3.0, 5.0)
    EXPECT_NEAR(num::stats::chi_squared_cdf(3.0, 5.0), 0.3000141641213724, 1e-15);
    // scipy.stats.chi2.cdf(8.0, 2.5)
    EXPECT_NEAR(num::stats::chi_squared_cdf(8.0, 2.5), 0.9698803604630395, 1e-15);
}

TEST(ChiSquaredCdf, MatchesClosedFormForTwoDegreesOfFreedom) {
    // For df = 2, the CDF switches from the series to the continued fraction at x = 4.
    for (const double x : {3.0, 4.0, 5.0}) {
        EXPECT_NEAR(num::stats::chi_squared_cdf(x, 2.0), 1.0 - std::exp(-x / 2.0), 1e-15);
    }
}

TEST(ChiSquaredCdf, ReturnsNaNWhenSeriesDoesNotConverge) {
    // At x = df, this large df makes the series exceed the iteration limit.
    const double df = 1e8;
    EXPECT_TRUE(std::isnan(num::stats::chi_squared_cdf(df, df)));
}

TEST(ChiSquaredCdf, ReturnsZeroForNonPositiveObservations) {
    EXPECT_EQ(num::stats::chi_squared_cdf(-1.0, 1.0), 0.0);
    EXPECT_EQ(num::stats::chi_squared_cdf(0.0, 1.0), 0.0);
}

TEST(ChiSquaredCdf, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::chi_squared_cdf(nan, 2.0)));
    EXPECT_EQ(num::stats::chi_squared_cdf(-inf, 2.0), 0.0);
    EXPECT_EQ(num::stats::chi_squared_cdf(inf, 2.0), 1.0);
}

TEST(ChiSquaredCdf, HandlesSmallLowerTailProbability) {
    // scipy.stats.chi2.cdf(0.0001, 5.0)
    EXPECT_NEAR(num::stats::chi_squared_cdf(0.0001, 5.0), 5.319040436531812e-12, 1e-25);
}

TEST(ChiSquaredCdf, ThrowsOnNonPositiveDegreesOfFreedom) {
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_cdf(0.0, -1.0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_cdf(0.0, 0.0)), std::invalid_argument);
}

TEST(ChiSquaredCdf, ThrowsOnNonFiniteDegreesOfFreedom) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_cdf(1.0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_cdf(1.0, inf)), std::invalid_argument);
}

TEST(ChiSquaredCdf, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::chi_squared_cdf(8.0F, 2.5F), 0.96988036F);
}

TEST(ChiSquaredQuantile, ComputesKnownQuantiles) {
    // scipy.stats.chi2.ppf(0.95, 5.0)
    EXPECT_NEAR(num::stats::chi_squared_quantile(0.95, 5.0), 11.070497693516351, 1e-14);
    // scipy.stats.chi2.ppf(0.5, 2.5)
    EXPECT_NEAR(num::stats::chi_squared_quantile(0.5, 2.5), 1.8738477677808791, 1e-14);
}

TEST(ChiSquaredQuantile, MatchesClosedFormForTwoDegreesOfFreedom) {
    // Invert p = 1 - exp(-x/2).
    const double p = 0.75;
    EXPECT_NEAR(num::stats::chi_squared_quantile(p, 2.0), -2.0 * std::log(1.0 - p), 1e-14);
}

TEST(ChiSquaredQuantile, RecoversProbabilityWithCdf) {
    for (const double p : {0.1, 0.5, 0.9}) {
        const double x = num::stats::chi_squared_quantile(p, 1.0);
        EXPECT_NEAR(num::stats::chi_squared_cdf(x, 1.0), p, 1e-14);
    }
}

TEST(ChiSquaredQuantile, ReturnsBoundaryQuantiles) {
    EXPECT_EQ(num::stats::chi_squared_quantile(0.0, 5.0), 0.0);
    EXPECT_EQ(num::stats::chi_squared_quantile(1.0, 5.0), std::numeric_limits<double>::infinity());
}

TEST(ChiSquaredQuantile, ReturnsNaNWhenCdfDoesNotConverge) {
    EXPECT_TRUE(std::isnan(num::stats::chi_squared_quantile(0.5, 1e8)));
}

TEST(ChiSquaredQuantile, HandlesSmallLowerTailProbability) {
    // scipy.stats.chi2.ppf(0.005, 5.0)
    EXPECT_NEAR(num::stats::chi_squared_quantile(0.005, 5.0), 0.41174190383249887, 1e-14);
}

TEST(ChiSquaredQuantile, ThrowsOnOutOfRangeProbability) {
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_quantile(-0.1, 5.0)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_quantile(1.1, 5.0)),
                 std::invalid_argument);
}

TEST(ChiSquaredQuantile, ThrowsOnNonPositiveDegreesOfFreedom) {
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_quantile(0.5, -1.0)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_quantile(0.0, 0.0)),
                 std::invalid_argument);
}

TEST(ChiSquaredQuantile, ThrowsOnNonFiniteProbability) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_quantile(nan, 5.0)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_quantile(inf, 5.0)),
                 std::invalid_argument);
}

TEST(ChiSquaredQuantile, ThrowsOnNonFiniteDegreesOfFreedom) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_quantile(0.5, nan)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::chi_squared_quantile(0.5, inf)),
                 std::invalid_argument);
}

TEST(ChiSquaredQuantile, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::chi_squared_quantile(0.95F, 5.0F), 11.070498F);
}
