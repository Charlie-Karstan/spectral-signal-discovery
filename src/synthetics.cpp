#include "ssd/synthetics.hpp"

#include "gaussian.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ssd {
namespace {

Matrix orthonormalBasis(const Matrix& a) {
    if (a.cols() == 0) {
        return a;
    }
    Eigen::ColPivHouseholderQR<Matrix> qr(a);
    if (qr.rank() != a.cols()) {
        throw std::invalid_argument("Subspace basis must have independent columns");
    }
    return qr.householderQ() * Matrix::Identity(a.rows(), a.cols());
}

} // namespace

SyntheticPanels syntheticPanels(Eigen::Index t, Eigen::Index p, Eigen::Index q,
                                const Vector& strengths, std::uint64_t seed) {
    const auto rank = strengths.size();
    if (t <= 0 || p <= 0 || q <= 0 || rank > std::min(p, q) || !strengths.allFinite() ||
        (strengths.array() <= 0.0).any() || (strengths.array() >= 1.0).any() ||
        (rank > 1 && (strengths.tail(rank - 1).array() > strengths.head(rank - 1).array()).any())) {
        throw std::invalid_argument("Invalid synthetic dimensions or population correlations");
    }

    std::mt19937_64 rng(seed);
    Matrix x = detail::gaussian(t, p, rng);
    Matrix y = detail::gaussian(t, q, rng);
    Matrix u(p, rank), v(q, rank);
    if (rank != 0) {
        u = thinQR(detail::gaussian(p, rank, rng)).Q;
        v = thinQR(detail::gaussian(q, rank, rng)).Q;
        const Vector rho2 = strengths.array().square();
        const Vector root_adjustment = -rho2.array() / (1.0 + (1.0 - rho2.array()).sqrt());
        // The noise root is I + V diag(root_adjustment) V^T.
        const Matrix update = (x * u) * strengths.asDiagonal() +
                              (y * v) * root_adjustment.asDiagonal();
        y.noalias() += update * v.transpose();
    }
    return {std::move(x), std::move(y), std::move(u), std::move(v)};
}

double projectionDistance(const Matrix& a, const Matrix& b) {
    if (a.rows() != b.rows() || a.rows() == 0 || a.cols() > a.rows() || b.cols() > b.rows() ||
        !a.allFinite() || !b.allFinite()) {
        throw std::invalid_argument("Subspaces must occupy the same finite feature space");
    }
    const Matrix qa = orthonormalBasis(a);
    const Matrix qb = orthonormalBasis(b);
    const Matrix overlap = qb.transpose() * qa;
    return std::sqrt((qa - qb * overlap).squaredNorm() +
                     (qb - qa * overlap.transpose()).squaredNorm());
}

} // namespace ssd
