#include "research_io.hpp"
#include "ssd/finance.hpp"
#include "ssd/spectral.hpp"
#include "ssd/statistics.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>
#include <vector>

using namespace ssd;
using Eigen::Index;

namespace {

struct DailyReturns {
  std::vector<std::string> names;
  std::vector<int> dates;
  Matrix returns;
};

DailyReturns readDailyReturns(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Unable to read " + path.string());
  }
  std::string line, field;
  if (!std::getline(input, line)) {
    throw std::runtime_error("Empty returns CSV");
  }
  std::istringstream header(line);
  if (!std::getline(header, field, ',') || field != "date") {
    throw std::runtime_error("Returns CSV must begin with a date column");
  }
  DailyReturns data;
  constexpr auto valid_name_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
  while (std::getline(header, field, ',')) {
    if (field.empty() || field.find_first_not_of(valid_name_chars) != std::string::npos) {
      throw std::runtime_error("Returns CSV contains an invalid industry name");
    }
    data.names.push_back(field);
  }
  if (data.names.empty()) {
    throw std::runtime_error("Returns CSV must have industry columns");
  }
  std::vector<double> values;
  while (std::getline(input, line)) {
    std::istringstream row(line);
    std::getline(row, field, ',');
    data.dates.push_back(research::integer<int>(field));
    const auto start = values.size();
    while (std::getline(row, field, ',')) {
      values.push_back(research::real(field));
    }
    if (values.size() - start != data.names.size() || line.back() == ',') {
      throw std::runtime_error("Jagged returns CSV on date " + std::to_string(data.dates.back()));
    }
  }
  if (input.bad() || values.empty()) {
    throw std::runtime_error("Incomplete returns CSV");
  }
  using RowMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  data.returns = Eigen::Map<const RowMajorMatrix>(values.data(), data.dates.size(), data.names.size());
  return data;
}

struct Fold {
  const char* name;
  int validation_start;
  int test_start;
  int test_end;
};

constexpr int first_training_date = 20000101;
constexpr Index forecast_days = 5;
constexpr Index momentum_days = 5;
constexpr Index volatility_days = 20;

constexpr Fold folds[] = {
  {"2013-2016", 20100101, 20130101, 20170101},
  {"2017-2020", 20140101, 20170101, 20210101},
  {"2021-2025", 20180101, 20210101, 20260101}
};

struct Spec {
  const char* name;
  Index rank;
  double threshold;
  double p_value;
};

constexpr double missing = std::numeric_limits<double>::quiet_NaN();

struct Outputs {
  std::ofstream metrics;
  std::ofstream components;
  std::ofstream industries;
  std::ofstream splits;
};

struct Partition {
  Matrix x;
  Matrix y;
};

Partition takeRows(const ForecastPanel& panel, RowSlice rows) {
  return {panel.x.middleRows(rows.start, rows.size), panel.y.middleRows(rows.start, rows.size)};
}

void writeSplit(std::ostream& out, const char* fold, const char* partition,
                const ForecastPanel& panel, RowSlice rows) {
  const auto last = rows.start + rows.size - 1;
  out << fold << ',' << partition << ',' << rows.size << ',' << panel.origin[rows.start]
      << ',' << panel.origin[last] << ',' << panel.target_end[last] << '\n';
}

struct RidgeChoice {
  LinearForecast model;
  double penalty;
};

RidgeChoice selectRidge(const Partition& train, const Partition& validation) {
  double best_mse = std::numeric_limits<double>::infinity();
  RidgeChoice best{{}, 0.0};
  for (double penalty : {0.001, 0.01, 0.1, 1.0, 10.0, 100.0}) {
    auto model = fitRidgeForecast(train.x, train.y, penalty);
    const double mse = meanSquaredError(validation.y, model.predict(validation.x));
    if (mse < best_mse) {
      best_mse = mse;
      best = {std::move(model), penalty};
    }
  }
  return best;
}

double writeIndustryScores(std::ostream& out, const char* fold, const char* model,
                           const std::vector<std::string>& names, const Matrix& actual,
                           const Matrix& prediction, const Eigen::RowVectorXd& training_mean) {
  const Vector correlations = pairedCorrelations(actual, prediction);
  double sum = 0.0;
  Index count = 0;
  for (Index j = 0; j < actual.cols(); ++j) {
    const auto returns = actual.col(j);
    const double error = (returns - prediction.col(j)).squaredNorm();
    const double mean_error = (returns.array() - training_mean(j)).matrix().squaredNorm();
    const double correlation = correlations(j);

    out << fold << ',' << model << ',' << names[j] << ',' << error / actual.rows() << ',';
    research::optionalNumber(out, 1.0 - error / mean_error);
    out << ',';
    research::optionalNumber(out, correlation);
    out << '\n';
    if (std::isfinite(correlation)) {
      sum += correlation;
      ++count;
    }
  }
  return count > 0 ? sum / count : missing;
}

void runFold(const Fold& fold, const ForecastPanel& panel, const std::vector<std::string>& names,
             Index draws, std::uint64_t seed, double alpha, Outputs& out) {
  const auto split = splitForecastPanel(panel, first_training_date, fold.validation_start,
                                        fold.test_start, fold.test_end);
  writeSplit(out.splits, fold.name, "train", panel, split.train);
  writeSplit(out.splits, fold.name, "validation", panel, split.validation);
  writeSplit(out.splits, fold.name, "test", panel, split.test);

  const auto train = takeRows(panel, split.train);
  const auto validation = takeRows(panel, split.validation);
  const auto test = takeRows(panel, split.test);

  const auto bx = factorCcaPanel(train.x);
  const auto by = factorCcaPanel(train.y);
  const Matrix cross = bx.q.transpose() * by.q;
  const auto fit = recoverCca(bx, by, thinSVD(cross));
  const auto& s = fit.model.correlations;
  const auto p = train.x.cols();
  const auto q = train.y.cols();
  const double edge = WachterLaw(split.train.size, p, q).singularEdge();
  const auto gaussian = gaussianNull({split.train.size, p, q, draws, seed}).maxima;
  const auto shifts = circularShiftMaxima(bx, by, draws, seed + 1);
  const double gaussian_critical = maxCriticalValue(gaussian, alpha);
  const double shift_critical = maxCriticalValue(shifts, alpha);
  const std::array specs{
    Spec{"mean", 0, missing, missing},
    Spec{"unfiltered", s.size(), missing, missing},
    Spec{"wachter", retainedRank(s, edge), edge, missing},
    Spec{"gaussian_mc", retainedRank(s, gaussian_critical), gaussian_critical, monteCarloP(s(0), gaussian)},
    Spec{"shift_mc", retainedRank(s, shift_critical), shift_critical, monteCarloP(s(0), shifts)}
  };

  const auto& model = fit.model;
  const Vector validation_s = pairedCorrelations(model.transformX(validation.x),
                                                  model.transformY(validation.y));
  const Vector test_s = pairedCorrelations(model.transformX(test.x), model.transformY(test.y));
  for (Index i = 0; i < s.size(); ++i) {
    out.components << fold.name << ',' << i + 1 << ',' << s(i) << ',';
    research::optionalNumber(out.components, validation_s(i));
    out.components << ',';
    research::optionalNumber(out.components, test_s(i));
    out.components << ',' << (s(i) > edge) << ',' << (s(i) > gaussian_critical) << ','
                   << (s(i) > shift_critical) << '\n';
  }

  const auto baseline = fitCcaForecast(fit, train.y, 0);
  const double baseline_mse = meanSquaredError(test.y, baseline.predict(test.x));
  const auto report = [&](const Spec& spec, const LinearForecast& forecast, double penalty) {
    const Matrix prediction = forecast.predict(test.x);
    const double mse = meanSquaredError(test.y, prediction);
    const double mean_correlation = writeIndustryScores(out.industries, fold.name, spec.name, names,
                                                        test.y, prediction, baseline.intercept);
    const double validation_mse = meanSquaredError(validation.y, forecast.predict(validation.x));
    out.metrics << fold.name << ',' << spec.name << ',';
    if (spec.rank >= 0) {
      out.metrics << spec.rank;
    }
    out.metrics << ',' << s(0) << ',';
    research::optionalNumber(out.metrics, spec.threshold);
    out.metrics << ',';
    research::optionalNumber(out.metrics, spec.p_value);
    out.metrics << ',';
    research::optionalNumber(out.metrics, penalty);
    out.metrics << ',' << validation_mse << ',' << mse << ',' << 1.0 - mse / baseline_mse << ',';
    research::optionalNumber(out.metrics, mean_correlation);
    out.metrics << '\n';
  };
  for (const auto& spec : specs) {
    report(spec, fitCcaForecast(fit, train.y, spec.rank), missing);
  }

  const auto ridge = selectRidge(train, validation);
  report({"ridge", -1, missing, missing}, ridge.model, ridge.penalty);
  std::cout << fold.name << " complete (" << split.train.size << " training origins)\n" << std::flush;
}

} // namespace

int main(int argc, char** argv) try {
  if (argc < 3 || argc > 6) {
    std::cerr << "Usage: ssd_finance RETURNS.csv OUTPUT_DIR [DRAWS=199] [SEED=719] [ALPHA=0.05]\n";
    return 2;
  }
  const auto draws = argc > 3 ? research::integer<Index>(argv[3]) : 199;
  const auto seed = argc > 4 ? research::integer<std::uint64_t>(argv[4]) : 719;
  const auto alpha = argc > 5 ? research::real(argv[5]) : 0.05;
  if (draws <= 0 || alpha <= 0.0 || alpha >= 1.0) {
    throw std::invalid_argument("Use positive draws and alpha strictly between zero and one");
  }
  const DailyReturns data = readDailyReturns(argv[1]);
  const auto panel = makeForecastPanel(data.dates, data.returns, forecast_days, momentum_days,
                                       volatility_days);
  const std::filesystem::path directory(argv[2]);
  Outputs out{research::csv(directory, "finance_metrics.csv"),
    research::csv(directory, "finance_components.csv"), research::csv(directory, "finance_industries.csv"),
    research::csv(directory, "finance_splits.csv")};
  out.metrics << "fold,model,retained_rank,training_top_s,threshold_s,global_p,ridge_penalty,"
                 "validation_mse,test_mse,test_oos_r2,mean_test_forecast_correlation\n";
  out.components << "fold,component,training_s,validation_correlation,test_correlation,"
                     "wachter_retained,gaussian_mc_retained,shift_mc_retained\n";
  out.industries << "fold,model,industry,test_mse,test_oos_r2,test_forecast_correlation\n";
  out.splits << "fold,partition,rows,first_origin,last_origin,last_target_end\n";
  auto fold_seed = seed;
  for (const auto& fold : folds) {
    runFold(fold, panel, data.names, draws, fold_seed, alpha, out);
    fold_seed += 2;  // One seed for Gaussian draws and one for shifts in each fold.
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Finance experiment failed: " << e.what() << '\n';
  return 1;
}
