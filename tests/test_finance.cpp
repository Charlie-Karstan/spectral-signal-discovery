#include "check.hpp"
#include "ssd/finance.hpp"
#include "ssd/synthetics.hpp"

using namespace ssd;

int main() try {
    std::vector<int> dates;
    Matrix returns(40, 2);
    for (int i = 0; i < 40; ++i) {
        dates.push_back(1 + i);
        returns(i, 0) = i / 1000.0;
        returns(i, 1) = -i / 1000.0;
    }
    const auto panel = makeForecastPanel(dates, returns, 3, 2, 4);
    check(panel.origin.front() == 4 && panel.target_end.front() == 7, "Forward session indexing");
    near(panel.x(0, 0), std::log1p(returns(3, 0)), 1e-15, "Feature uses known current return");
    near(panel.x(0, 2), std::log1p(returns(3, 0)) + std::log1p(returns(2, 0)), 1e-15,
         "Momentum uses trailing rather than future returns");
    near(panel.y(0, 0), returns.col(0).segment(4, 3).array().log1p().sum(), 1e-15,
         "Target uses only subsequent returns");
    const auto split = splitForecastPanel(panel, 5, 15, 25, 41);
    check(panel.target_end[split.train.start + split.train.size - 1] == 14, "Train label purge");
    check(panel.origin[split.validation.start] == 15, "Validation origin");
    check(panel.target_end[split.validation.start + split.validation.size - 1] == 24,
          "Validation label purge");
    check(panel.origin[split.test.start] == 25, "Test origin");
    returns.bottomRows(26).array() += 0.04;
    const auto changed = makeForecastPanel(dates, returns, 3, 2, 4);
    check(changed.x.middleRows(split.train.start, split.train.size) ==
          panel.x.middleRows(split.train.start, split.train.size), "Validation data cannot alter training X");
    check(changed.y.middleRows(split.train.start, split.train.size) ==
          panel.y.middleRows(split.train.start, split.train.size), "Validation data cannot alter training Y");
    rejects([&] { splitForecastPanel(panel, 5, 6, 25, 41); }, "Empty purged partition");

    const auto sample = syntheticPanels(180, 6, 3, (Vector(2) << 0.8, 0.65).finished(), 31);
    const Matrix train_x = sample.x.topRows(130);
    const Matrix train_y = sample.y.topRows(130);
    const auto fit = fitCcaQr(train_x, train_y);
    const auto baseline = fitCcaForecast(fit, train_y, 0);
    const auto cca = fitCcaForecast(fit, train_y, 3);
    const auto ridge = fitRidgeForecast(train_x, train_y, 1e-8);
    const Matrix test_x = sample.x.bottomRows(50);
    const Matrix test_y = sample.y.bottomRows(50);
    check(baseline.predict(test_x).row(0).isApprox(train_y.colwise().mean()), "Frozen training mean");
    check(cca.predict(test_x).isApprox(ridge.predict(test_x), 1e-7), "Full CCA forecast equals OLS");
    check(meanSquaredError(test_y, cca.predict(test_x)) < meanSquaredError(test_y, baseline.predict(test_x)),
          "Known signal improves held-out forecasts");
    check(pairedCorrelations(test_y, baseline.predict(test_x)).array().isNaN().all(),
          "Constant forecasts have undefined Pearson correlations");
    const auto bx = factorCcaPanel(train_x);
    const auto by = factorCcaPanel(train_y);
    check(circularShiftMaxima(bx, by, 10, 4) == circularShiftMaxima(bx, by, 10, 4),
          "Reproducible dependence-aware maxima");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
