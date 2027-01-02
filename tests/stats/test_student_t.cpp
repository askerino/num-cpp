#include "num/stats/student_t.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

TEST(StudentTPdf, ComputesKnownDensities) {
    // scipy.stats.t.pdf(2.0, 5.0)
    EXPECT_NEAR(num::stats::student_t_pdf(2.0, 5.0), 0.06509031032621647, 1e-15);
    // scipy.stats.t.pdf(-1.5, 2.5)
    EXPECT_NEAR(num::stats::student_t_pdf(-1.5, 2.5), 0.11766850421719717, 1e-15);
}

TEST(StudentTPdf, IsSymmetricAboutZero) {
    EXPECT_EQ(num::stats::student_t_pdf(-2.0, 5.0), num::stats::student_t_pdf(2.0, 5.0));
}

TEST(StudentTPdf, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::student_t_pdf(nan, 5.0)));
    EXPECT_EQ(num::stats::student_t_pdf(-inf, 5.0), 0.0);
    EXPECT_EQ(num::stats::student_t_pdf(inf, 5.0), 0.0);
}

TEST(StudentTPdf, ThrowsOnNonPositiveDegreesOfFreedom) {
    EXPECT_THROW(static_cast<void>(num::stats::student_t_pdf(0.0, -1.0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::student_t_pdf(0.0, 0.0)), std::invalid_argument);
}

TEST(StudentTPdf, ThrowsOnNonFiniteDegreesOfFreedom) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::student_t_pdf(1.0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::student_t_pdf(1.0, inf)), std::invalid_argument);
}

TEST(StudentTPdf, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::student_t_pdf(2.0F, 5.0F), 0.06509031F);
}

TEST(StudentTCdf, ComputesKnownCumulativeProbabilities) {
    // scipy.stats.t.cdf(2.0, 5.0)
    EXPECT_NEAR(num::stats::student_t_cdf(2.0, 5.0), 0.9490302605850708, 1e-15);
    // scipy.stats.t.cdf(-1.0, 2.5)
    EXPECT_NEAR(num::stats::student_t_cdf(-1.0, 2.5), 0.20203051363913682, 1e-15);
}

TEST(StudentTCdf, ReturnsHalfAtZero) { EXPECT_EQ(num::stats::student_t_cdf(0.0, 5.0), 0.5); }

TEST(StudentTCdf, SatisfiesSymmetryAboutZero) {
    EXPECT_NEAR(num::stats::student_t_cdf(-2.0, 5.0), 1.0 - num::stats::student_t_cdf(2.0, 5.0),
                1e-15);
}

TEST(StudentTCdf, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::student_t_cdf(nan, 5.0)));
    EXPECT_EQ(num::stats::student_t_cdf(-inf, 5.0), 0.0);
    EXPECT_EQ(num::stats::student_t_cdf(inf, 5.0), 1.0);
}

TEST(StudentTCdf, ThrowsOnNonPositiveDegreesOfFreedom) {
    EXPECT_THROW(static_cast<void>(num::stats::student_t_cdf(0.0, -1.0)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::student_t_cdf(0.0, 0.0)), std::invalid_argument);
}

TEST(StudentTCdf, ThrowsOnNonFiniteDegreesOfFreedom) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::student_t_cdf(1.0, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::student_t_cdf(1.0, inf)), std::invalid_argument);
}

TEST(StudentTCdf, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::student_t_cdf(2.0F, 5.0F), 0.94903026F);
}
