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
