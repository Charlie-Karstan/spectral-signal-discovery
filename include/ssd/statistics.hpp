#pragma once

#include "ssd/linalg.hpp"

#include <cstdint>

namespace ssd {

struct NullSimulation {
    Eigen::Index observations;
    Eigen::Index p;
    Eigen::Index q;
    Eigen::Index draws = 399;
    std::uint64_t seed = 1729;
    bool keep_spectra = false;
};

struct NullCalibration {
    Vector maxima;
    Matrix spectra; // Optional. Each row holds unsquared canonical correlations.
};

NullCalibration gaussianNull(const NullSimulation& config);
double monteCarloP(double observed, const Vector& null_maxima);

// Strict exceedance of this order statistic is equivalent to p <= alpha.
// Returns 1 when the simulation count cannot resolve alpha.
double maxCriticalValue(const Vector& null_maxima, double alpha);

} // namespace ssd
