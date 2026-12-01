#include "num/core/matrix.hpp"
#include "num/core/vector.hpp"
#include "support/comparison.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>

template <typename T>
concept MatrixElement = requires { typename num::Matrix<T>; };

static_assert(MatrixElement<float>);
static_assert(MatrixElement<double>);
static_assert(MatrixElement<long double>);

static_assert(!MatrixElement<int>);
static_assert(!MatrixElement<bool>);

TEST(MatrixConstruction, ConstructsWithSize) {
    const num::Matrix<double> matrix(2, 3);

    EXPECT_EQ(matrix.rows(), 2);
    EXPECT_EQ(matrix.cols(), 3);
    EXPECT_EQ(matrix.size(), 6);
    for (const auto value : matrix) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }
}

TEST(MatrixConstruction, ConstructsFromInitializerList) {
    const num::Matrix<double> matrix{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};

    EXPECT_EQ(matrix.rows(), 2);
    EXPECT_EQ(matrix.cols(), 3);
    EXPECT_EQ(matrix.size(), 6);
    EXPECT_DOUBLE_EQ(matrix(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(matrix(1, 2), 6.0);
}

TEST(MatrixConstruction, CreatesZeros) {
    const auto zeros = num::Matrix<double>::zeros(2, 3);

    EXPECT_EQ(zeros.rows(), 2);
    EXPECT_EQ(zeros.cols(), 3);
    EXPECT_EQ(zeros.size(), 6);
    for (const auto value : zeros) {
        EXPECT_DOUBLE_EQ(value, 0.0);
    }
}

TEST(MatrixConstruction, CreatesIdentity) {
    const auto identity = num::Matrix<double>::identity(3);

    EXPECT_EQ(identity.rows(), 3);
    EXPECT_EQ(identity.cols(), 3);
    EXPECT_EQ(identity.size(), 9);
    for (std::size_t i = 0; i < identity.rows(); ++i) {
        for (std::size_t j = 0; j < identity.cols(); ++j) {
            EXPECT_DOUBLE_EQ(identity(i, j), i == j ? 1.0 : 0.0);
        }
    }
}

TEST(MatrixConstruction, CreatesFromDiagonal) {
    const num::Vector<double> diagonal{1.0, -2.0, 3.0};
    const auto matrix = num::Matrix<double>::from_diagonal(diagonal);

    EXPECT_EQ(matrix.rows(), 3);
    EXPECT_EQ(matrix.cols(), 3);
    EXPECT_EQ(matrix.size(), 9);
    for (std::size_t i = 0; i < matrix.rows(); ++i) {
        for (std::size_t j = 0; j < matrix.cols(); ++j) {
            EXPECT_DOUBLE_EQ(matrix(i, j), i == j ? diagonal[i] : 0.0);
        }
    }
}

TEST(MatrixConstruction, CreatesFromEmptyDiagonal) {
    const auto matrix = num::Matrix<double>::from_diagonal(num::Vector<double>{});

    EXPECT_EQ(matrix.rows(), 0);
    EXPECT_EQ(matrix.cols(), 0);
    EXPECT_TRUE(matrix.empty());
}

TEST(MatrixConstruction, ThrowsOnRaggedRows) {
    EXPECT_THROW((num::Matrix<double>{{1.0, 2.0}, {3.0}}), std::invalid_argument);
    EXPECT_THROW((num::Matrix<double>{{1.0}, {2.0, 3.0}}), std::invalid_argument);
}

TEST(MatrixConstruction, ThrowsOnSizeOverflow) {
    constexpr std::size_t maximum_size = std::numeric_limits<std::size_t>::max();

    EXPECT_THROW((num::Matrix<double>(maximum_size, 2)), std::length_error);
}

TEST(MatrixAccess, AccessesElements) {
    num::Matrix<double> matrix{{1.0, 2.0}, {3.0, 4.0}};

    EXPECT_DOUBLE_EQ(matrix.at(1, 0), 3.0);
    matrix.at(1, 1) = 9.0;
    EXPECT_DOUBLE_EQ(matrix.at(1, 1), 9.0);

    const num::Matrix<double> const_matrix{{1.0, 2.0}, {3.0, 4.0}};

    EXPECT_DOUBLE_EQ(const_matrix.at(0, 1), 2.0);
}

TEST(MatrixAccess, ExtractsRowsAndColumns) {
    const num::Matrix<double> matrix{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};

    const auto extracted_row = matrix.row(1);
    ASSERT_EQ(extracted_row.size(), 3);
    EXPECT_DOUBLE_EQ(extracted_row[0], 4.0);
    EXPECT_DOUBLE_EQ(extracted_row[1], 5.0);
    EXPECT_DOUBLE_EQ(extracted_row[2], 6.0);

    const auto extracted_column = matrix.column(2);
    ASSERT_EQ(extracted_column.size(), 2);
    EXPECT_DOUBLE_EQ(extracted_column[0], 3.0);
    EXPECT_DOUBLE_EQ(extracted_column[1], 6.0);

    const num::Matrix<double> single{{7.0}};
    EXPECT_DOUBLE_EQ(single.row(0)[0], 7.0);
    EXPECT_DOUBLE_EQ(single.column(0)[0], 7.0);
}

TEST(MatrixAccess, ProvidesContainerInterface) {
    num::Matrix<double> matrix{{1.0, 2.0}, {3.0, 4.0}};
    const num::Matrix<double>& const_matrix = matrix;

    auto* data = matrix.data();
    data[0] = 5.0;
    EXPECT_DOUBLE_EQ(matrix(0, 0), 5.0);

    const auto* const_data = const_matrix.data();
    EXPECT_DOUBLE_EQ(const_data[0], 5.0);

    EXPECT_EQ(matrix.size(), 4);
    EXPECT_FALSE(matrix.empty());
    EXPECT_TRUE(num::Matrix<double>{}.empty());
    EXPECT_TRUE(num::Matrix<double>(0, 3).empty());
    EXPECT_TRUE(num::Matrix<double>(3, 0).empty());

    std::ranges::transform(matrix, matrix.begin(), [](double value) { return value * 2.0; });
    EXPECT_DOUBLE_EQ(matrix(0, 0), 10.0);
    EXPECT_DOUBLE_EQ(matrix(0, 1), 4.0);
    EXPECT_DOUBLE_EQ(matrix(1, 0), 6.0);
    EXPECT_DOUBLE_EQ(matrix(1, 1), 8.0);
}

TEST(MatrixAccess, ExtractsEmptyRowsAndColumns) {
    const num::Matrix<double> no_rows(0, 3);
    EXPECT_TRUE(no_rows.column(2).empty());

    const num::Matrix<double> no_columns(3, 0);
    EXPECT_TRUE(no_columns.row(2).empty());
}

TEST(MatrixAccess, ThrowsOnOutOfRangeIndex) {
    num::Matrix<double> matrix{{1.0, 2.0}, {3.0, 4.0}};
    const num::Matrix<double> const_matrix{{1.0, 2.0}, {3.0, 4.0}};

    EXPECT_THROW(static_cast<void>(matrix.at(2, 0)), std::out_of_range);
    EXPECT_THROW(static_cast<void>(matrix.at(0, 2)), std::out_of_range);
    EXPECT_THROW(static_cast<void>(const_matrix.at(2, 2)), std::out_of_range);
}

TEST(MatrixAccess, ThrowsOnOutOfRangeRowOrColumn) {
    const num::Matrix<double> matrix(2, 3);
    EXPECT_THROW(static_cast<void>(matrix.row(2)), std::out_of_range);
    EXPECT_THROW(static_cast<void>(matrix.column(3)), std::out_of_range);

    const num::Matrix<double> no_rows(0, 3);
    EXPECT_THROW(static_cast<void>(no_rows.row(0)), std::out_of_range);

    const num::Matrix<double> no_columns(3, 0);
    EXPECT_THROW(static_cast<void>(no_columns.column(0)), std::out_of_range);
}

TEST(MatrixArithmetic, Adds) {
    const num::Matrix<double> lhs{{1.0, 2.0}, {3.0, 4.0}};
    const num::Matrix<double> rhs{{5.0, 6.0}, {7.0, 8.0}};
    const auto sum = lhs + rhs;

    EXPECT_DOUBLE_EQ(sum(0, 0), 6.0);
    EXPECT_DOUBLE_EQ(sum(0, 1), 8.0);
    EXPECT_DOUBLE_EQ(sum(1, 0), 10.0);
    EXPECT_DOUBLE_EQ(sum(1, 1), 12.0);
}

TEST(MatrixArithmetic, Subtracts) {
    const num::Matrix<double> lhs{{5.0, 6.0}, {7.0, 8.0}};
    const num::Matrix<double> rhs{{1.0, 2.0}, {3.0, 4.0}};
    const auto difference = lhs - rhs;

    EXPECT_DOUBLE_EQ(difference(0, 0), 4.0);
    EXPECT_DOUBLE_EQ(difference(0, 1), 4.0);
    EXPECT_DOUBLE_EQ(difference(1, 0), 4.0);
    EXPECT_DOUBLE_EQ(difference(1, 1), 4.0);
}

TEST(MatrixArithmetic, Scales) {
    const num::Matrix<double> matrix{{1.0, 2.0}, {3.0, 4.0}};
    const auto left_scaled = 2.0 * matrix;
    const auto right_scaled = matrix * 2.0;

    EXPECT_DOUBLE_EQ(left_scaled(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(left_scaled(0, 1), 4.0);
    EXPECT_DOUBLE_EQ(left_scaled(1, 0), 6.0);
    EXPECT_DOUBLE_EQ(left_scaled(1, 1), 8.0);
    EXPECT_DOUBLE_EQ(right_scaled(0, 0), 2.0);
    EXPECT_DOUBLE_EQ(right_scaled(0, 1), 4.0);
    EXPECT_DOUBLE_EQ(right_scaled(1, 0), 6.0);
    EXPECT_DOUBLE_EQ(right_scaled(1, 1), 8.0);
}

TEST(MatrixArithmetic, Divides) {
    const num::Matrix<double> matrix{{5.0, 6.0}, {7.0, 8.0}};
    const auto divided = matrix / 2.0;

    EXPECT_DOUBLE_EQ(divided(0, 0), 2.5);
    EXPECT_DOUBLE_EQ(divided(0, 1), 3.0);
    EXPECT_DOUBLE_EQ(divided(1, 0), 3.5);
    EXPECT_DOUBLE_EQ(divided(1, 1), 4.0);
}

TEST(MatrixArithmetic, Negates) {
    const num::Matrix<double> matrix{{1.0, -2.0}, {3.0, -4.0}};
    const auto negated = -matrix;

    EXPECT_DOUBLE_EQ(negated(0, 0), -1.0);
    EXPECT_DOUBLE_EQ(negated(0, 1), 2.0);
    EXPECT_DOUBLE_EQ(negated(1, 0), -3.0);
    EXPECT_DOUBLE_EQ(negated(1, 1), 4.0);
}

TEST(MatrixArithmetic, MultipliesMatrices) {
    const num::Matrix<double> lhs{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    const num::Matrix<double> rhs{{7.0, 8.0}, {9.0, 10.0}, {11.0, 12.0}};
    const auto result = lhs * rhs;

    EXPECT_EQ(result.rows(), 2);
    EXPECT_EQ(result.cols(), 2);
    EXPECT_EQ(result.size(), 4);
    EXPECT_DOUBLE_EQ(result(0, 0), 58.0);
    EXPECT_DOUBLE_EQ(result(0, 1), 64.0);
    EXPECT_DOUBLE_EQ(result(1, 0), 139.0);
    EXPECT_DOUBLE_EQ(result(1, 1), 154.0);
}

TEST(MatrixArithmetic, MultipliesVector) {
    const num::Matrix<double> matrix{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    const num::Vector<double> vector{1.0, 0.0, -1.0};
    const auto result = matrix * vector;

    EXPECT_EQ(result.size(), 2);
    EXPECT_DOUBLE_EQ(result[0], -2.0);
    EXPECT_DOUBLE_EQ(result[1], -2.0);
}

TEST(MatrixArithmetic, ThrowsOnDimensionMismatch) {
    const num::Matrix<double> matrix{{1.0, 2.0}, {3.0, 4.0}};
    const num::Matrix<double> different_cols{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    const num::Matrix<double> different_dimension{{1.0, 2.0, 3.0}};
    const num::Vector<double> vector{1.0, 2.0, 3.0};

    EXPECT_THROW(static_cast<void>(matrix + different_cols), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(matrix - different_cols), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(matrix + different_dimension), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(matrix - different_dimension), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(matrix * different_dimension), std::invalid_argument);
    EXPECT_THROW(static_cast<void>(matrix * vector), std::invalid_argument);
}

TEST(MatrixNorms, ComputesNorms) {
    const num::Matrix<double> matrix{{1.0, -2.0, 3.0}, {-4.0, 5.0, -6.0}};

    EXPECT_DOUBLE_EQ(matrix.norm_l1(), 9.0);
    EXPECT_DOUBLE_EQ(matrix.norm_infinity(), 15.0);
    EXPECT_NEAR(matrix.norm_frobenius(), std::sqrt(91.0), num::test::tolerance);
}

TEST(MatrixNorms, PropagatesNaN) {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const num::Matrix<double> nan_first{{nan, 1.0}, {1.0, 1.0}};
    const num::Matrix<double> nan_last{{1.0, 1.0}, {1.0, nan}};

    EXPECT_TRUE(std::isnan(nan_first.norm_l1()));
    EXPECT_TRUE(std::isnan(nan_last.norm_l1()));
    EXPECT_TRUE(std::isnan(nan_first.norm_infinity()));
    EXPECT_TRUE(std::isnan(nan_last.norm_infinity()));
}

TEST(MatrixNorms, HandlesEmptyMatrix) {
    const num::Matrix<double> empty;
    const num::Matrix<double> no_rows(0, 3);
    const num::Matrix<double> no_columns(3, 0);

    EXPECT_DOUBLE_EQ(empty.norm_l1(), 0.0);
    EXPECT_DOUBLE_EQ(no_rows.norm_infinity(), 0.0);
    EXPECT_DOUBLE_EQ(no_columns.norm_frobenius(), 0.0);
}

TEST(MatrixNorms, HandlesExtremeScales) {
    const num::Matrix<double> huge_matrix{{1e200, 1e200}};
    const num::Matrix<double> tiny_matrix{{1e-200, 1e-200}};

    EXPECT_NEAR(huge_matrix.norm_frobenius(), 1e200 * std::numbers::sqrt2, 1e190);
    EXPECT_NEAR(tiny_matrix.norm_frobenius(), 1e-200 * std::numbers::sqrt2, 1e-210);
}

TEST(MatrixTransformations, Transposes) {
    const num::Matrix<double> matrix{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}};
    const auto transposed = matrix.transpose();

    EXPECT_EQ(transposed.rows(), 3);
    EXPECT_EQ(transposed.cols(), 2);
    EXPECT_EQ(transposed.size(), 6);
    EXPECT_DOUBLE_EQ(transposed(0, 0), 1.0);
    EXPECT_DOUBLE_EQ(transposed(0, 1), 4.0);
    EXPECT_DOUBLE_EQ(transposed(1, 0), 2.0);
    EXPECT_DOUBLE_EQ(transposed(1, 1), 5.0);
    EXPECT_DOUBLE_EQ(transposed(2, 0), 3.0);
    EXPECT_DOUBLE_EQ(transposed(2, 1), 6.0);
}

TEST(MatrixSymmetry, DetectsSymmetricMatrices) {
    const num::Matrix<double> symmetric{{1.0, 2.0, 3.0}, {2.0, 4.0, 5.0}, {3.0, 5.0, 6.0}};
    const num::Matrix<double> asymmetric{{1.0, 2.0}, {3.0, 4.0}};
    const num::Matrix<double> non_square{{1.0, 2.0, 3.0}, {2.0, 4.0, 5.0}};

    EXPECT_TRUE(symmetric.is_symmetric());
    EXPECT_TRUE(num::Matrix<double>::identity(3).is_symmetric());
    EXPECT_TRUE(num::Matrix<double>{}.is_symmetric());
    EXPECT_FALSE(asymmetric.is_symmetric());
    EXPECT_FALSE(non_square.is_symmetric());
}
