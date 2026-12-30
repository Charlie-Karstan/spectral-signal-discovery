#include "ssd/spectral.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ssd {

WachterLaw::WachterLaw(Eigen::Index observations, Eigen::Index p, Eigen::Index q) {
    if (observations < 3 || p <= 0 || q <= 0 || q >= observations - 1 ||
        p >= observations - 1 - q) {
        throw std::invalid_argument("Wachter law requires positive p and q with p + q < T - 1");
    }
    const double n = static_cast<double>(observations - 1);
    const double cx = p / n;
    const double cy = q / n;
    min_ratio_ = std::min(cx, cy);
    const double a = std::sqrt(cx * (1.0 - cy));
    const double b = std::sqrt(cy * (1.0 - cx));
    lower_ = (a - b) * (a - b);
    upper_ = std::min(1.0, (a + b) * (a + b));
}

double WachterLaw::singularEdge() const {
    return std::sqrt(upper_);
}

double WachterLaw::density(double lambda) const {
    if (!std::isfinite(lambda)) {
        throw std::invalid_argument("Squared correlation must be finite");
    }
    if (lambda <= lower_ || lambda >= upper_) {
        return 0.0;
    }
    return std::sqrt((upper_ - lambda) * (lambda - lower_)) /
           (2.0 * std::numbers::pi * min_ratio_ * lambda * (1.0 - lambda));
}

Eigen::Index retainedRank(const Vector& correlations, double threshold) {
    if (!std::isfinite(threshold) || threshold < 0.0 || threshold > 1.0 ||
        !correlations.allFinite() || (correlations.array() < 0.0).any() ||
        (correlations.array() > 1.0).any()) {
        throw std::invalid_argument("Correlations and threshold must be in [0, 1]");
    }
    return (correlations.array() > threshold).count();
}

CcaModel filterCca(const CcaModel& model, double threshold) {
    const auto components = model.correlations.size();
    if (model.x_directions.cols() != components || model.y_directions.cols() != components ||
        model.x_directions.rows() != model.x_mean.size() ||
        model.y_directions.rows() != model.y_mean.size()) {
        throw std::invalid_argument("Incompatible fitted CCA dimensions");
    }
    if (components > 1 && (model.correlations.tail(components - 1).array() >
                           model.correlations.head(components - 1).array()).any()) {
        throw std::invalid_argument("Fitted canonical correlations must be descending");
    }
    const auto rank = retainedRank(model.correlations, threshold);
    return {model.correlations.head(rank), model.x_directions.leftCols(rank),
            model.y_directions.leftCols(rank), model.x_mean, model.y_mean};
}

} // namespace ssd
