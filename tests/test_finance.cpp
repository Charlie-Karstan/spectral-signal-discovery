#include "check.hpp"
#include "ssd/finance.hpp"
#include "ssd/synthetics.hpp"

using namespace ssd;

namespace {

void checkVolatilityWindows() {
  std::vector<int> dates;
  Matrix returns(62, 2);
  for (Eigen::Index i = 0; i < returns.rows(); ++i) {
    dates.push_back(static_cast<int>(i + 1));
    const double r = (i / 5 + 1) * 0.01;
    returns(i, 0) = std::expm1(r);
    returns(i, 1) = 0;
  }
  const auto panel = makeVolatilityPanel(dates, returns);
  check(panel.x.rows() == 8 && panel.x.cols() == 4 && panel.y.cols() == 2,
        "Two predictors per industry and only complete blocks");
  check(panel.origin.front() == 20 && panel.target_end.front() == 25 &&
        panel.target_end.back() == 60, "Close of current and next complete block");
  near(panel.x(0, 0), 2 * std::log(0.04), 1e-12, "Most recent block log variance");
  near(panel.x(0, 2), 0.5 * (std::log(0.01) + std::log(0.02) + std::log(0.03) + std::log(0.04)),
       1e-12, "Four-block mean of log variances");
  near(panel.y(0, 0), 2 * std::log(0.05), 1e-12, "Next block log variance");
  near(panel.x(0, 1), std::log(1e-12), 1e-12, "Floor zero variance before taking the log");
  check(panel.x.bottomRows(7).leftCols(2) == panel.y.topRows(7), "Advance by one disjoint block");

  const auto [train, validation, test] = splitForecastPanel(panel, 20, 32, 47, 61);
  check(train.start == 0 && train.size == 2, "Remove target crossing validation boundary");
  check(validation.start == 3 && validation.size == 2, "Remove target crossing test boundary");
  check(test.start == 6 && test.size == 2, "Keep complete test targets");

  returns.bottomRows(31).array() += 0.2;
  const auto changed = makeVolatilityPanel(dates, returns);
  check(changed.x.topRows(train.size) == panel.x.topRows(train.size) &&
        changed.y.topRows(train.size) == panel.y.topRows(train.size),
        "Future observations cannot alter the training panels");
}

void checkIndustryAr() {
  Matrix x(6, 4);
  x << 1, 3, 0, 2,
       2, 1, 1, 0,
       3, 0, 2, 1,
       4, 2, 1, 4,
       5, 3, 1, 2,
       6, 1, 0, 2;
  Matrix y(6, 2);
  y.col(0) = (4 + 0.4 * x.col(0).array() + 0.2 * x.col(2).array()).matrix();
  y.col(1) = (3 + 0.1 * x.col(1).array() - 0.3 * x.col(3).array()).matrix();
  const auto fit = fitIndustryAr(x, y);
  check(fit.predict(x).isApprox(y, 1e-12), "Recover known own-industry regressions");
  x.col(1).array() += 10;
  x.col(3).array() -= 10;
  check(fit.predict(x).col(0).isApprox(y.col(0), 1e-12), "Other industries do not enter the AR fit");
}

}

int main() try {
  checkVolatilityWindows();
  checkIndustryAr();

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
  check(
    panel.target_end[split.validation.start + split.validation.size - 1] == 24, "Validation label purge");
  check(panel.origin[split.test.start] == 25, "Test origin");
  returns.bottomRows(26).array() += 0.04;
  const auto changed = makeForecastPanel(dates, returns, 3, 2, 4);
  check(changed.x.middleRows(split.train.start, split.train.size) ==
      panel.x.middleRows(split.train.start, split.train.size),
    "Validation data cannot alter training X");
  check(changed.y.middleRows(split.train.start, split.train.size) ==
      panel.y.middleRows(split.train.start, split.train.size),
    "Validation data cannot alter training Y");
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
