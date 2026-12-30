#include "check.hpp"
#include "ssd/spectral.hpp"
#include "ssd/statistics.hpp"
#include "ssd/synthetics.hpp"

#include <numbers>

using namespace ssd;

int main() try {
    const WachterLaw w(501, 100, 100);
    near(w.lambdaMinus(), 0.0, 1e-14, "Symmetric lower Wachter edge");
    near(w.lambdaPlus(), 0.64, 1e-14, "Squared upper Wachter edge");
    near(w.singularEdge(), 0.8, 1e-14, "Singular upper Wachter edge");
    near(w.density(0.9), 0.0, 0.0, "Density outside support");
    const WachterLaw asymmetric(101, 10, 30);
    double mass = 0;
    for (int i = 0; i < 1000; ++i) {
        const double theta = (i + 0.5) * std::numbers::pi / 1000;
        const double half = (asymmetric.lambdaPlus() - asymmetric.lambdaMinus()) / 2;
        const double midpoint = (asymmetric.lambdaPlus() + asymmetric.lambdaMinus()) / 2;
        mass += asymmetric.density(midpoint + half * std::cos(theta)) *
                half * std::sin(theta) * std::numbers::pi / 1000;
    }
    near(mass, 1.0, 1e-8, "Wachter density normalization");
    rejects([] { WachterLaw(501, 200, 300); }, "Wachter boundary dimension");
    rejects([] { WachterLaw(501, 0, 100); }, "Zero dimension");

    const Vector maxima = (Vector(4) << 0.5, 0.3, 0.5, 0.7).finished();
    near(monteCarloP(0.5, maxima), 0.8, 1e-14, "Ties in Monte Carlo p-value");
    near(monteCarloP(0.8, maxima), 0.2, 1e-14, "Plus-one correction");
    near(maxCriticalValue(maxima, 0.4), 0.5, 1e-14, "Critical order statistic");
    near(maxCriticalValue(maxima, 0.1), 1.0, 0.0, "Unresolvable alpha");
    check(retainedRank(maxima, 0.5) == 1, "Strict screening threshold");
    rejects([&] { maxCriticalValue(maxima, 1); }, "Invalid alpha");
    const auto a = gaussianNull({40, 4, 3, 12, 123, true});
    const auto b = gaussianNull({40, 4, 3, 12, 123, false});
    check(a.maxima == b.maxima && a.maxima == a.spectra.col(0), "Reproducible maxima");
    check(a.spectra.cols() == 3 && b.spectra.size() == 0, "Optional full spectra");

    const Vector rho = (Vector(2) << 0.8, 0.35).finished();
    const auto panels = syntheticPanels(40000, 4, 3, rho, 1901);
    const auto& u = panels.x_population_directions;
    const auto& v = panels.y_population_directions;
    const Matrix truth = u * rho.asDiagonal() * v.transpose();
    check((u.transpose() * u).isApprox(Matrix::Identity(2, 2)), "True X basis");
    check((v.transpose() * v).isApprox(Matrix::Identity(2, 2)), "True Y basis");
    check((sampleCovariance(panels.x) - Matrix::Identity(4, 4)).norm() < 0.06, "Population X covariance");
    check((sampleCovariance(panels.y) - Matrix::Identity(3, 3)).norm() < 0.06, "Population Y covariance");
    check((sampleCrossCovariance(panels.x, panels.y) - truth).norm() < 0.05, "Population cross-covariance");
    rejects([&] { syntheticPanels(10, 4, 3, rho.reverse(), 3); }, "Unordered population correlations");
    near(projectionDistance(u, -2 * u.rowwise().reverse()), 0.0, 1e-12, "Basis and sign ambiguity");
    near(projectionDistance(u, Matrix(4, 0)), std::sqrt(2.0), 1e-12, "Empty selected subspace");
    near(projectionDistance(u, u.leftCols(1)), 1.0, 1e-12, "Nested subspace");
    const auto fit = fitCcaQr(panels.x.topRows(1000), panels.y.topRows(1000));
    const Matrix held_out = panels.x.bottomRows(20);
    const auto filtered = filterCca(fit.model, fit.model.correlations(1));
    check(filtered.correlations.size() == 1, "Filtering drops equality at the threshold");
    check(filtered.transformX(held_out).isApprox(fit.model.transformX(held_out).leftCols(1)),
          "Filtered directions preserve fitted centering");
    check(filterCca(fit.model, 1.0).transformX(held_out).cols() == 0, "Empty filtered transformation");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
