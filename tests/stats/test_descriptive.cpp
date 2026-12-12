#include "num/core/error.hpp"
#include "num/core/vector.hpp"
#include "num/stats/descriptive.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

TEST(Mean, ComputesKnownMean) {
    EXPECT_DOUBLE_EQ(num::stats::mean(num::Vector<double>{1.0, 2.0, 3.0}), 2.0);
}

TEST(Mean, HandlesOneObservation) {
    EXPECT_DOUBLE_EQ(num::stats::mean(num::Vector<double>{4.0}), 4.0);
}

TEST(Mean, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::mean(num::Vector<double>{1.0, nan})));
    EXPECT_EQ(num::stats::mean(num::Vector<double>{1.0, inf}), inf);
}

TEST(Mean, ThrowsOnEmptyInput) {
    EXPECT_THROW(static_cast<void>(num::stats::mean(num::Vector<double>{})), std::invalid_argument);
}

TEST(Mean, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::mean(num::Vector<float>{1.0F, 2.0F, 3.0F}), 2.0F);
}

TEST(Variance, ComputesKnownSampleVariance) {
    EXPECT_DOUBLE_EQ(num::stats::variance(num::Vector<double>{1.0, 5.0}), 8.0);
}

TEST(Variance, HandlesConstantObservations) {
    EXPECT_EQ(num::stats::variance(num::Vector<double>{0.1, 0.1, 0.1}), 0.0);
}

TEST(Variance, HandlesAdjacentObservations) {
    const double next = std::nextafter(1.0, 2.0);
    const double difference = next - 1.0;
    EXPECT_DOUBLE_EQ(num::stats::variance(num::Vector<double>{1.0, next}),
                     difference * difference / 2.0);
}

TEST(Variance, HandlesObservationsWithLargeOffset) {
    EXPECT_DOUBLE_EQ(num::stats::variance(num::Vector<double>{1e12 - 1.0, 1e12, 1e12 + 1.0}), 1.0);
}

TEST(Variance, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::variance(num::Vector<double>{1.0, nan})));
    EXPECT_TRUE(std::isnan(num::stats::variance(num::Vector<double>{1.0, inf})));
}

TEST(Variance, ThrowsOnFewerThanTwoObservations) {
    EXPECT_THROW(static_cast<void>(num::stats::variance(num::Vector<double>{})),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::variance(num::Vector<double>{1.0})),
                 std::invalid_argument);
}

TEST(Variance, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::variance(num::Vector<float>{1.0F, 2.0F, 3.0F}), 1.0F);
}

TEST(StandardDeviation, ComputesKnownSampleStandardDeviation) {
    EXPECT_DOUBLE_EQ(num::stats::standard_deviation(num::Vector<double>{1.0, 5.0}), std::sqrt(8.0));
}

TEST(StandardDeviation, ThrowsOnFewerThanTwoObservations) {
    EXPECT_THROW(static_cast<void>(num::stats::standard_deviation(num::Vector<double>{})),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::standard_deviation(num::Vector<double>{1.0})),
                 std::invalid_argument);
}

TEST(StandardDeviation, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::standard_deviation(num::Vector<float>{2.0F, 4.0F, 6.0F}), 2.0F);
}

TEST(Quantile, ComputesKnownSampleQuantile) {
    EXPECT_DOUBLE_EQ(num::stats::quantile(num::Vector<double>{9.0, 1.0, 5.0, 3.0}, 0.25), 2.5);
}

TEST(Quantile, ReturnsExtremaAtBoundaryProbabilities) {
    const num::Vector<double> observations{9.0, 1.0, 5.0, 3.0};
    EXPECT_DOUBLE_EQ(num::stats::quantile(observations, 0.0), 1.0);
    EXPECT_DOUBLE_EQ(num::stats::quantile(observations, 1.0), 9.0);
}

TEST(Quantile, HandlesOneObservation) {
    EXPECT_DOUBLE_EQ(num::stats::quantile(num::Vector<double>{4.0}, 0.25), 4.0);
}

TEST(Quantile, HandlesExtremeFiniteObservations) {
    const double max = std::numeric_limits<double>::max();
    EXPECT_DOUBLE_EQ(num::stats::quantile(num::Vector<double>{-max, max}, 0.5), 0.0);
}

TEST(Quantile, HandlesNonFiniteObservations) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::quantile(num::Vector<double>{1.0, nan}, 0.0)));
    EXPECT_TRUE(std::isnan(num::stats::quantile(num::Vector<double>{1.0, inf}, 0.0)));
    EXPECT_TRUE(std::isnan(num::stats::quantile(num::Vector<double>{-inf, 1.0}, 1.0)));
}

TEST(Quantile, ThrowsOnOutOfRangeProbability) {
    const num::Vector<double> observations{1.0};
    EXPECT_THROW(static_cast<void>(num::stats::quantile(observations, -0.1)),
                 std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::quantile(observations, 1.1)), std::invalid_argument);
}

TEST(Quantile, ThrowsOnNonFiniteProbability) {
    const num::Vector<double> observations{1.0};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW(static_cast<void>(num::stats::quantile(observations, nan)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::quantile(observations, inf)), std::invalid_argument);
}

TEST(Quantile, ThrowsOnEmptyInput) {
    EXPECT_THROW(static_cast<void>(num::stats::quantile(num::Vector<double>{}, 0.5)),
                 std::invalid_argument);
}

TEST(Quantile, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::quantile(num::Vector<float>{1.0F, 3.0F}, 0.25F), 1.5F);
}

TEST(Median, ComputesKnownMedians) {
    EXPECT_DOUBLE_EQ(num::stats::median(num::Vector<double>{4.0}), 4.0);
    EXPECT_DOUBLE_EQ(num::stats::median(num::Vector<double>{9.0, 1.0, 3.0}), 3.0);
    EXPECT_DOUBLE_EQ(num::stats::median(num::Vector<double>{9.0, 1.0, 5.0, 3.0}), 4.0);
}

TEST(Median, HandlesNonFiniteObservations) {
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::median(num::Vector<double>{1.0, inf})));
}

TEST(Median, ThrowsOnEmptyInput) {
    EXPECT_THROW(static_cast<void>(num::stats::median(num::Vector<double>{})),
                 std::invalid_argument);
}

TEST(Median, SupportsFloat) {
    EXPECT_FLOAT_EQ(num::stats::median(num::Vector<float>{1.0F, 3.0F}), 2.0F);
}

TEST(Covariance, ComputesKnownSampleCovariance) {
    const num::Vector<double> x{1.0, 2.0, 3.0};
    const num::Vector<double> y{2.0, 4.0, 3.0};
    EXPECT_DOUBLE_EQ(num::stats::covariance(x, y), 0.5);
}

TEST(Covariance, HandlesTwoPairs) {
    const num::Vector<double> x{1.0, 3.0};
    const num::Vector<double> y{4.0, 2.0};
    EXPECT_DOUBLE_EQ(num::stats::covariance(x, y), -2.0);
}

TEST(Covariance, HandlesConstantObservations) {
    const num::Vector<double> x{0.1, 0.1, 0.1};
    const num::Vector<double> y{1.0, 2.0, 3.0};
    EXPECT_EQ(num::stats::covariance(x, y), 0.0);
}

TEST(Covariance, HandlesObservationsWithLargeOffsets) {
    const num::Vector<double> x{1e16, 1e16 + 2.0, 1e16 + 2.0};
    const num::Vector<double> y{-1e16, -1e16 + 2.0, -1e16 + 2.0};
    EXPECT_DOUBLE_EQ(num::stats::covariance(x, y), 4.0 / 3.0);
}

TEST(Covariance, HandlesNonFiniteObservations) {
    const num::Vector<double> observations{1.0, 2.0};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    EXPECT_TRUE(std::isnan(num::stats::covariance(observations, num::Vector<double>{1.0, nan})));
    EXPECT_TRUE(std::isnan(num::stats::covariance(num::Vector<double>{inf, 1.0}, observations)));
}

TEST(Covariance, ThrowsOnMismatchedSizes) {
    const num::Vector<double> x{1.0, 2.0};
    const num::Vector<double> y{1.0, 2.0, 3.0};
    EXPECT_THROW(static_cast<void>(num::stats::covariance(x, y)), std::invalid_argument);
}

TEST(Covariance, ThrowsOnFewerThanTwoPairs) {
    const num::Vector<double> empty{};
    const num::Vector<double> single{1.0};
    EXPECT_THROW(static_cast<void>(num::stats::covariance(empty, empty)), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(num::stats::covariance(single, single)), std::invalid_argument);
}

TEST(Covariance, SupportsFloat) {
    const num::Vector<float> x{1.0F, 3.0F};
    const num::Vector<float> y{1.0F, 5.0F};
    EXPECT_FLOAT_EQ(num::stats::covariance(x, y), 4.0F);
}

TEST(Correlation, ComputesKnownPearsonCorrelation) {
    const num::Vector<double> x{1.0, 2.0, 3.0};
    const num::Vector<double> y{2.0, 6.0, 4.0};
    const auto result = num::stats::correlation(x, y);
    ASSERT_TRUE(result.has_value());
    EXPECT_DOUBLE_EQ(*result, 0.5);
}

TEST(Correlation, KeepsPerfectCorrelationsWithinBounds) {
    const num::Vector<double> x{1.0, 4.0};
    const num::Vector<double> y{4.0, 1.0};
    const auto positive = num::stats::correlation(x, x);
    const auto negative = num::stats::correlation(x, y);
    ASSERT_TRUE(positive.has_value());
    ASSERT_TRUE(negative.has_value());
    EXPECT_LE(*positive, 1.0);
    EXPECT_GE(*negative, -1.0);
}

TEST(Correlation, HandlesTwoPairs) {
    const num::Vector<double> x{1.0, 3.0};
    const auto positive = num::stats::correlation(x, num::Vector<double>{2.0, 6.0});
    const auto negative = num::stats::correlation(x, num::Vector<double>{6.0, 2.0});
    ASSERT_TRUE(positive.has_value());
    ASSERT_TRUE(negative.has_value());
    EXPECT_DOUBLE_EQ(*positive, 1.0);
    EXPECT_DOUBLE_EQ(*negative, -1.0);
}

TEST(Correlation, HandlesAdjacentObservations) {
    const num::Vector<double> observations{1.0, std::nextafter(1.0, 2.0)};
    const auto result = num::stats::correlation(observations, observations);
    ASSERT_TRUE(result.has_value());
    EXPECT_DOUBLE_EQ(*result, 1.0);
}

TEST(Correlation, HandlesObservationsWithLargeOffsets) {
    const num::Vector<double> x{1e16, 1e16 + 2.0, 1e16 + 2.0};
    const num::Vector<double> y{-1e16, -1e16, -1e16 + 2.0};
    const auto result = num::stats::correlation(x, y);
    ASSERT_TRUE(result.has_value());
    EXPECT_DOUBLE_EQ(*result, 0.5);
}

TEST(Correlation, HandlesNonFiniteObservations) {
    const num::Vector<double> finite_observations{1.0, 2.0};
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    const auto from_nan =
        num::stats::correlation(finite_observations, num::Vector<double>{1.0, nan});
    const auto from_inf =
        num::stats::correlation(num::Vector<double>{inf, 1.0}, finite_observations);
    ASSERT_TRUE(from_nan.has_value());
    ASSERT_TRUE(from_inf.has_value());
    EXPECT_TRUE(std::isnan(*from_nan));
    EXPECT_TRUE(std::isnan(*from_inf));
}

TEST(Correlation, ReportsZeroVariance) {
    const num::Vector<double> constant{0.1, 0.1, 0.1};
    const num::Vector<double> varying{1.0, 2.0, 3.0};
    const auto constant_x_result = num::stats::correlation(constant, varying);
    const auto constant_y_result = num::stats::correlation(varying, constant);
    ASSERT_FALSE(constant_x_result.has_value());
    ASSERT_FALSE(constant_y_result.has_value());
    EXPECT_EQ(constant_x_result.error(), num::Error::zero_variance);
    EXPECT_EQ(constant_y_result.error(), num::Error::zero_variance);
}

TEST(Correlation, ThrowsOnMismatchedSizes) {
    const num::Vector<double> x{1.0, 2.0};
    const num::Vector<double> y{1.0, 2.0, 3.0};
    EXPECT_THROW(static_cast<void>(num::stats::correlation(x, y)), std::invalid_argument);
}

TEST(Correlation, ThrowsOnFewerThanTwoPairs) {
    const num::Vector<double> single{1.0};
    EXPECT_THROW(static_cast<void>(num::stats::correlation(single, single)), std::invalid_argument);
}

TEST(Correlation, SupportsFloat) {
    const num::Vector<float> x{1.0F, 2.0F, 3.0F};
    const num::Vector<float> y{2.0F, 6.0F, 4.0F};
    const auto result = num::stats::correlation(x, y);
    ASSERT_TRUE(result.has_value());
    EXPECT_FLOAT_EQ(*result, 0.5F);
}
