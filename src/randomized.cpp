#include "ssd/randomized.hpp"

#include "gaussian.hpp"

#include <algorithm>
#include <stdexcept>

namespace ssd {
namespace {

void validateBases(const Matrix& qx, const Matrix& qy) {
    if (qx.rows() != qy.rows() || qx.cols() == 0 || qy.cols() == 0 ||
        qx.rows() < qx.cols() || qy.rows() < qy.cols() || !qx.allFinite() || !qy.allFinite()) {
        throw std::invalid_argument("CCA products require compatible finite thin bases");
    }
}

Matrix crossProduct(const Matrix& left_basis, const Matrix& right_basis, const Matrix& rhs) {
    const Matrix intermediate = right_basis * rhs;
    return left_basis.transpose() * intermediate;
}

template<class Forward, class Transpose>
SVDResult approximate(Eigen::Index rows, Eigen::Index columns, const RandomizedOptions& options,
                      Forward forward, Transpose transpose) {
    const auto [rank, oversampling, iterations, seed] = options;
    const auto dimension = std::min(rows, columns);
    if (rank <= 0 || rank > dimension || oversampling < 0 || iterations < 0) {
        throw std::invalid_argument("Invalid randomized SVD rank, oversampling or iteration count");
    }
    const auto width = rank + std::min(oversampling, dimension - rank);
    std::mt19937_64 rng(seed);
    Matrix q = thinQR(forward(detail::gaussian(columns, width, rng))).Q;
    for (Eigen::Index i = 0; i < iterations; ++i) {
        const Matrix z = thinQR(transpose(q)).Q;
        q = thinQR(forward(z)).Q;
    }
    // Factor B^T, which is tall or square. Its left vectors are the right
    // vectors of the approximation in the original matrix coordinates.
    const SVDResult bt = thinSVD(transpose(q));
    return {q * bt.V.leftCols(rank), bt.s.head(rank), bt.U.leftCols(rank)};
}

} // namespace

SVDResult randomizedSVD(const Matrix& matrix, const RandomizedOptions& options) {
    if (matrix.size() == 0 || !matrix.allFinite()) {
        throw std::invalid_argument("Randomized SVD requires a nonempty finite matrix");
    }
    return approximate(matrix.rows(), matrix.cols(), options,
                       [&](const Matrix& rhs) -> Matrix { return matrix * rhs; },
                       [&](const Matrix& rhs) -> Matrix { return matrix.transpose() * rhs; });
}

Matrix ccaCrossMultiply(const Matrix& qx, const Matrix& qy, const Matrix& right) {
    validateBases(qx, qy);
    if (right.rows() != qy.cols() || !right.allFinite()) {
        throw std::invalid_argument("Incompatible right operand for CCA product");
    }
    return crossProduct(qx, qy, right);
}

SVDResult randomizedCcaSVD(const Matrix& qx, const Matrix& qy, const RandomizedOptions& options) {
    validateBases(qx, qy);
    return approximate(qx.cols(), qy.cols(), options,
                       [&](const Matrix& rhs) { return crossProduct(qx, qy, rhs); },
                       [&](const Matrix& rhs) { return crossProduct(qy, qx, rhs); });
}

CcaFit fitCcaRandomized(const Matrix& x, const Matrix& y, const RandomizedOptions& options,
                        double pivot_tolerance) {
    if (x.rows() != y.rows()) {
        throw std::invalid_argument("CCA panels must have equal observations");
    }
    const auto bx = factorCcaPanel(x, pivot_tolerance);
    const auto by = factorCcaPanel(y, pivot_tolerance);
    return recoverCca(bx, by, randomizedCcaSVD(bx.q, by.q, options));
}

} // namespace ssd
