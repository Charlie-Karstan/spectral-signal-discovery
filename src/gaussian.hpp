#pragma once

#include "ssd/linalg.hpp"

#include <random>

namespace ssd::detail {

inline Matrix gaussian(Eigen::Index rows, Eigen::Index cols, std::mt19937_64& rng) {
    Matrix result(rows, cols);
    std::normal_distribution<double> normal;
    for (Eigen::Index i = 0; i < result.size(); ++i) {
        result.data()[i] = normal(rng);
    }
    return result;
}

} // namespace ssd::detail
