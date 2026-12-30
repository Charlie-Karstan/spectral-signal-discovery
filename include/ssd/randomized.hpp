#pragma once

#include "ssd/cca.hpp"

#include <cstdint>

namespace ssd {

struct RandomizedOptions {
    Eigen::Index target_rank;
    Eigen::Index oversampling = 8;
    Eigen::Index power_iterations = 0;
    std::uint64_t seed = 1729;
};

SVDResult randomizedSVD(const Matrix& matrix, const RandomizedOptions& options);

// Products for K = Qx^T Qy. Swap the bases to apply K^T.
Matrix ccaCrossMultiply(const Matrix& qx, const Matrix& qy, const Matrix& right);
SVDResult randomizedCcaSVD(const Matrix& qx, const Matrix& qy,
                           const RandomizedOptions& options);
CcaFit fitCcaRandomized(const Matrix& x, const Matrix& y, const RandomizedOptions& options,
                        double pivot_tolerance = 1e-10);

} // namespace ssd
