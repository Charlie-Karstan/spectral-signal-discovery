#include "ssd/finance.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace ssd {
namespace {

bool strictlyIncreasing(const std::vector<int>& dates) {
  return std::adjacent_find(dates.begin(), dates.end(), std::greater_equal<int>()) == dates.end();
}

void validateRegression(const Matrix& x, const Matrix& y) {
  if (x.rows() != y.rows() || x.rows() < 2 || x.cols() == 0 || y.cols() == 0 || !x.allFinite() ||
    !y.allFinite()) {
    throw std::invalid_argument("Regression requires finite aligned training panels");
  }
}

}

ForecastPanel makeForecastPanel(const std::vector<int>& dates, const Matrix& returns, Eigen::Index horizon,
  Eigen::Index momentum, Eigen::Index volatility) {
  const auto sessions = returns.rows();
  const auto assets = returns.cols();
  const auto lookback = std::max(momentum, volatility);
  if (dates.size() != static_cast<std::size_t>(sessions) || !strictlyIncreasing(dates) || assets == 0 ||
    horizon <= 0 || horizon >= sessions || momentum <= 0 || volatility <= 0 || lookback > sessions - horizon ||
    !returns.allFinite() || (returns.array() <= -1.0).any()) {
    throw std::invalid_argument("Invalid dates, returns or forecast windows");
  }

  const Matrix log_returns = returns.array().log1p();
  const auto rows = sessions - horizon - lookback + 1;
  ForecastPanel panel{Matrix(rows, 3 * assets), Matrix(rows, assets), {}, {}};
  panel.origin.reserve(rows);
  panel.target_end.reserve(rows);
  for (Eigen::Index row = 0; row < rows; ++row) {
    const auto day = lookback - 1 + row;
    const auto momentum_window = log_returns.middleRows(day - momentum + 1, momentum);
    const auto volatility_window = log_returns.middleRows(day - volatility + 1, volatility);
    const auto forward_returns = log_returns.middleRows(day + 1, horizon);

    panel.x.row(row).segment(0, assets) = log_returns.row(day);
    panel.x.row(row).segment(assets, assets) = momentum_window.colwise().sum();
    panel.x.row(row).segment(2 * assets, assets) =
      volatility_window.array().square().colwise().mean().sqrt();
    panel.y.row(row) = forward_returns.colwise().sum();

    panel.origin.push_back(dates[day]);
    panel.target_end.push_back(dates[day + horizon]);
  }
  return panel;
}

ForecastPanel makeVolatilityPanel(const std::vector<int>& dates, const Matrix& returns) {
  constexpr Eigen::Index sessions_per_block = 5;
  constexpr Eigen::Index lookback_blocks = 4;
  constexpr double variance_floor = 1e-12;

  const auto blocks = returns.rows() / sessions_per_block;
  const auto industries = returns.cols();
  if (blocks <= lookback_blocks || industries == 0 ||
      dates.size() != static_cast<std::size_t>(returns.rows()) || !strictlyIncreasing(dates) ||
      !returns.allFinite() || (returns.array() <= -1.0).any()) {
    throw std::invalid_argument("Volatility panel requires aligned daily returns and five complete blocks");
  }

  const Matrix log_returns = returns.array().log1p();
  Matrix log_variance(blocks, industries);
  for (Eigen::Index block = 0; block < blocks; ++block) {
    const auto daily = log_returns.middleRows(block * sessions_per_block, sessions_per_block);
    log_variance.row(block) = daily.array().square().colwise().mean().max(variance_floor).log();
  }

  const auto rows = blocks - lookback_blocks;
  ForecastPanel panel{Matrix(rows, 2 * industries), Matrix(rows, industries), {}, {}};
  panel.origin.reserve(rows);
  panel.target_end.reserve(rows);

  for (Eigen::Index row = 0; row < rows; ++row) {
    const auto block = row + lookback_blocks - 1;
    panel.x.row(row).head(industries) = log_variance.row(block);
    panel.x.row(row).tail(industries) = log_variance.middleRows(row, lookback_blocks).colwise().mean();
    panel.y.row(row) = log_variance.row(block + 1);
    panel.origin.push_back(dates[(block + 1) * sessions_per_block - 1]);
    panel.target_end.push_back(dates[(block + 2) * sessions_per_block - 1]);
  }
  return panel;
}

ForecastSplit splitForecastPanel(
  const ForecastPanel& panel, int train_start, int validation_start, int test_start, int test_end) {
  const bool ordered_boundaries = train_start < validation_start && validation_start < test_start
                               && test_start < test_end;
  const auto rows = static_cast<Eigen::Index>(panel.origin.size());
  const bool aligned_panel = panel.origin.size() == panel.target_end.size()
                          && panel.x.rows() == rows && panel.y.rows() == rows;
  if (!ordered_boundaries || !aligned_panel ||
      !strictlyIncreasing(panel.origin) || !strictlyIncreasing(panel.target_end)) {
    throw std::invalid_argument("Invalid chronological split or unaligned forecast panel");
  }
  for (std::size_t i = 0; i < panel.origin.size(); ++i) {
    if (panel.origin[i] >= panel.target_end[i]) {
      throw std::invalid_argument("Forward target must end after its forecast origin");
    }
  }
  const auto purgedSlice = [&](int start, int end) -> RowSlice {
    const auto first_origin = std::lower_bound(panel.origin.begin(), panel.origin.end(), start);
    // An origin near the end of the window may have a target in the next window.
    const auto first_excluded = std::lower_bound(panel.target_end.begin(), panel.target_end.end(), end);
    const auto first = first_origin - panel.origin.begin();
    const auto last = first_excluded - panel.target_end.begin();
    if (last <= first) {
      throw std::invalid_argument("A chronological partition is empty after purging targets");
    }
    return {first, last - first};
  };
  return {purgedSlice(train_start, validation_start), purgedSlice(validation_start, test_start),
          purgedSlice(test_start, test_end)};
}

Matrix LinearForecast::predict(const Matrix& x) const {
  if (x.cols() != x_mean.size() || x.cols() != slopes.rows() || !x.allFinite()) {
    throw std::invalid_argument("Forecast requires the fitted feature count and finite values");
  }
  const auto centered = x.rowwise() - x_mean;
  return (centered * slopes).rowwise() + intercept;
}

LinearForecast fitCcaForecast(const CcaFit& training, const Matrix& y, Eigen::Index rank) {
  validateRegression(training.x_scores, y);
  const auto& model = training.model;
  if (rank < 0 || rank > training.x_scores.cols() || rank > model.x_directions.cols() ||
    y.cols() != model.y_mean.size()) {
    throw std::invalid_argument("Invalid CCA forecast rank or response dimensions");
  }
  const Matrix centered_y = y.rowwise() - model.y_mean;
  const Matrix loadings =
    training.x_scores.leftCols(rank).transpose() * centered_y / static_cast<double>(y.rows() - 1);
  return {model.x_mean, model.y_mean, model.x_directions.leftCols(rank) * loadings};
}

LinearForecast fitRidgeForecast(const Matrix& x, const Matrix& y, double penalty) {
  validateRegression(x, y);
  if (penalty <= 0.0 || !std::isfinite(penalty)) {
    throw std::invalid_argument("Ridge penalty must be positive and finite");
  }
  const Eigen::RowVectorXd x_mean = x.colwise().mean();
  const Eigen::RowVectorXd y_mean = y.colwise().mean();
  const Matrix centered = x.rowwise() - x_mean;
  const double n = static_cast<double>(x.rows() - 1);
  const Eigen::RowVectorXd scale = (centered.colwise().squaredNorm() / n).array().sqrt();
  if (!scale.allFinite() || (scale.array() <= 0).any()) {
    throw std::invalid_argument("Ridge standardization requires positive feature variance");
  }
  const Matrix z = centered.array().rowwise() / scale.array();
  Matrix system = z.transpose() * z / n;
  system.diagonal().array() += penalty;
  Eigen::LDLT<Matrix> solver(system);
  if (solver.info() != Eigen::Success || !solver.isPositive()) {
    throw std::runtime_error("Ridge factorization failed");
  }
  const Matrix coefficients = solver.solve(z.transpose() * (y.rowwise() - y_mean) / n);
  if (!coefficients.allFinite()) {
    throw std::runtime_error("Ridge solve failed");
  }
  return {x_mean, y_mean, scale.cwiseInverse().asDiagonal() * coefficients};
}

LinearForecast fitIndustryAr(const Matrix& x, const Matrix& y) {
  validateRegression(x, y);
  const auto industries = y.cols();
  if (x.rows() < 3 || x.cols() % 2 != 0 || x.cols() / 2 != industries) {
    throw std::invalid_argument("Industry AR requires two predictors per outcome");
  }

  const Eigen::RowVectorXd x_mean = x.colwise().mean();
  const Eigen::RowVectorXd y_mean = y.colwise().mean();
  Matrix slopes = Matrix::Zero(x.cols(), industries);
  Matrix own_history(x.rows(), 2);

  for (Eigen::Index j = 0; j < industries; ++j) {
    own_history.col(0) = x.col(j).array() - x_mean(j);
    own_history.col(1) = x.col(j + industries).array() - x_mean(j + industries);

    Eigen::ColPivHouseholderQR<Matrix> qr(own_history);
    if (qr.rank() != 2) {
      throw std::invalid_argument("Industry AR predictors are rank deficient");
    }
    const Vector centered_y = y.col(j).array() - y_mean(j);
    const Vector beta = qr.solve(centered_y);
    slopes(j, j) = beta(0);
    slopes(j + industries, j) = beta(1);
  }
  return {x_mean, y_mean, std::move(slopes)};
}

Vector pairedCorrelations(const Matrix& x, const Matrix& y) {
  if (x.rows() < 2 || x.rows() != y.rows() || x.cols() != y.cols() || !x.allFinite() || !y.allFinite()) {
    throw std::invalid_argument("Pearson correlation requires aligned finite columns");
  }
  Vector result(x.cols());
  for (Eigen::Index j = 0; j < x.cols(); ++j) {
    if (x.col(j).minCoeff() == x.col(j).maxCoeff() || y.col(j).minCoeff() == y.col(j).maxCoeff()) {
      result(j) = std::numeric_limits<double>::quiet_NaN();
    } else {
      const Vector a = x.col(j).array() - x.col(j).mean();
      const Vector b = y.col(j).array() - y.col(j).mean();
      result(j) = std::clamp(a.normalized().dot(b.normalized()), -1.0, 1.0);
    }
  }
  return result;
}

double meanSquaredError(const Matrix& actual, const Matrix& predicted) {
  if (actual.size() == 0 || actual.rows() != predicted.rows() || actual.cols() != predicted.cols() ||
    !actual.allFinite() || !predicted.allFinite()) {
    throw std::invalid_argument("MSE requires aligned finite forecast and response panels");
  }
  return (actual - predicted).squaredNorm() / static_cast<double>(actual.size());
}

Vector circularShiftMaxima(const CcaBasis& x, const CcaBasis& y, Eigen::Index draws, std::uint64_t seed) {
  const auto t = x.q.rows();
  if (t != y.q.rows() || x.q.cols() == 0 || y.q.cols() == 0 || draws <= 0 || draws >= t ||
    !x.q.allFinite() || !y.q.allFinite()) {
    throw std::invalid_argument("Circular shift requires aligned bases and 0 < draws < rows");
  }
  std::vector<Eigen::Index> offsets(t - 1);
  std::iota(offsets.begin(), offsets.end(), 1);
  std::mt19937_64 rng(seed);
  std::shuffle(offsets.begin(), offsets.end(), rng);

  Vector maxima(draws);
  Matrix rotated(t, y.q.cols());
  for (Eigen::Index draw = 0; draw < draws; ++draw) {
    const auto shift = offsets[draw];
    rotated.topRows(t - shift) = y.q.bottomRows(t - shift);
    rotated.bottomRows(shift) = y.q.topRows(shift);
    const Matrix cross = x.q.transpose() * rotated;
    Eigen::JacobiSVD<Matrix> svd(cross);
    if (svd.info() != Eigen::Success || svd.singularValues()(0) > 1.0 + 1e-7) {
      throw std::runtime_error("Circular shift canonical spectrum failed");
    }
    maxima(draw) = std::min(1.0, svd.singularValues()(0));
  }
  return maxima;
}

}
