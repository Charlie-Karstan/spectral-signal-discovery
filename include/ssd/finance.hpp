#pragma once

#include "ssd/cca.hpp"

#include <cstdint>
#include <vector>

namespace ssd {

struct ForecastPanel {
  Matrix x;
  Matrix y;
  std::vector<int> origin;
  std::vector<int> target_end;
};

// Daily simple returns in decimal units. Features are the current log
// return, momentum sum, and trailing log-return RMS for each portfolio.
ForecastPanel makeForecastPanel(const std::vector<int>& dates, const Matrix& returns, Eigen::Index horizon,
  Eigen::Index momentum, Eigen::Index volatility);

// Five-session blocks. Predict the next log variance from two completed
// histories per industry: the last block and the mean of the last four.
ForecastPanel makeVolatilityPanel(const std::vector<int>& dates, const Matrix& returns);

struct RowSlice {
  Eigen::Index start;
  Eigen::Index size;
};

struct ForecastSplit {
  RowSlice train;
  RowSlice validation;
  RowSlice test;
};

// Boundaries are exclusive on the right, including for label end dates.
ForecastSplit splitForecastPanel(
  const ForecastPanel& panel, int train_start, int validation_start, int test_start, int test_end);

struct LinearForecast {
  Eigen::RowVectorXd x_mean;
  Eigen::RowVectorXd intercept;
  Matrix slopes;

  Matrix predict(const Matrix& x) const;
};

LinearForecast fitCcaForecast(const CcaFit& training, const Matrix& y, Eigen::Index rank);
LinearForecast fitRidgeForecast(const Matrix& x, const Matrix& y, double penalty);

// Regress each target on its own two predictors in the volatility panel.
LinearForecast fitIndustryAr(const Matrix& x, const Matrix& y);

// Pearson correlations between corresponding columns. Constant columns yield NaN.
Vector pairedCorrelations(const Matrix& x, const Matrix& y);
double meanSquaredError(const Matrix& actual, const Matrix& predicted);

// Shift the outcome basis as a panel, drawing distinct nonidentity rotations.
Vector circularShiftMaxima(const CcaBasis& x, const CcaBasis& y, Eigen::Index draws, std::uint64_t seed);

} // namespace ssd
