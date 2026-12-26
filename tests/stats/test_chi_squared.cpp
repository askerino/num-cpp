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
