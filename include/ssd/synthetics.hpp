#pragma once

#include "ssd/linalg.hpp"

#include <cstdint>

namespace ssd {

struct SyntheticPanels {
    Matrix x;
    Matrix y;
    Matrix x_population_directions;
    Matrix y_population_directions;
};

// Strengths are descending in (0, 1). An empty vector generates the null.
SyntheticPanels syntheticPanels(Eigen::Index observations, Eigen::Index p, Eigen::Index q,
                                const Vector& strengths, std::uint64_t seed);

// Frobenius distance between orthogonal projectors in a shared feature space.
// Both bases may be non-orthonormal and either basis may have zero columns.
double projectionDistance(const Matrix& a, const Matrix& b);

} // namespace ssd
