#include "ssd/statistics.hpp"

#include "gaussian.hpp"
#include "ssd/cca.hpp"
#include "ssd/spectral.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ssd {
namespace {

void validateMaxima(const Vector& maxima) {
    if (maxima.size() == 0 || !maxima.allFinite() ||
        (maxima.array() < 0).any() || (maxima.array() > 1).any()) {
        throw std::invalid_argument("Null maxima must be a nonempty vector in [0, 1]");
    }
}

} // namespace

NullCalibration gaussianNull(const NullSimulation& config) {
    const auto [t, p, q, draws, seed, keep_spectra] = config;
    (void)WachterLaw(t, p, q);
    if (draws <= 0) {
        throw std::invalid_argument("Gaussian null requires a positive simulation count");
    }
    NullCalibration result{Vector(draws), Matrix()};
    if (keep_spectra) {
        result.spectra.resize(draws, std::min(p, q));
    }
    std::mt19937_64 rng(seed);
    for (Eigen::Index draw = 0; draw < draws; ++draw) {
        const Matrix x = detail::gaussian(t, p, rng);
        const Matrix y = detail::gaussian(t, q, rng);
        const Vector s = ccaSpectrum(x, y);
        result.maxima(draw) = s(0);
        if (keep_spectra) {
            result.spectra.row(draw) = s.transpose();
        }
    }
    return result;
}

double monteCarloP(double observed, const Vector& null_maxima) {
    validateMaxima(null_maxima);
    if (!std::isfinite(observed) || observed < 0 || observed > 1) {
        throw std::invalid_argument("Observed correlation must be in [0, 1]");
    }
    return (1.0 + (null_maxima.array() >= observed).count()) / (1.0 + null_maxima.size());
}

double maxCriticalValue(const Vector& null_maxima, double alpha) {
    validateMaxima(null_maxima);
    if (!std::isfinite(alpha) || alpha <= 0 || alpha >= 1) {
        throw std::invalid_argument("Alpha must be strictly between zero and one");
    }
    const double denominator = 1.0 + null_maxima.size();
    auto allowed = static_cast<Eigen::Index>(std::floor(alpha * denominator));
    // Match the comparison used for the reported double-precision p-value.
    if (allowed / denominator > alpha) {
        --allowed;
    } else if (allowed < null_maxima.size() && (allowed + 1) / denominator <= alpha) {
        ++allowed;
    }
    if (allowed == 0) {
        return 1.0;
    }
    Vector ordered = null_maxima;
    double* critical = ordered.data() + ordered.size() - allowed;
    std::nth_element(ordered.data(), critical, ordered.data() + ordered.size());
    return *critical;
}

} // namespace ssd
