#pragma once

#include "ssd/cca.hpp"

namespace ssd {

class WachterLaw {
public:
    // The sample size is the number of observations before centering.
    WachterLaw(Eigen::Index observations, Eigen::Index p, Eigen::Index q);

    double lambdaMinus() const { return lower_; }
    double lambdaPlus() const { return upper_; }
    double singularEdge() const;
    double density(double squared_correlation) const;

private:
    double lower_;
    double upper_;
    double min_ratio_;
};

// Count correlations strictly above a singular-value threshold.
Eigen::Index retainedRank(const Vector& correlations, double singular_threshold);

// Keep the fitted directions strictly above the threshold and preserve centering.
CcaModel filterCca(const CcaModel& model, double singular_threshold);

} // namespace ssd
