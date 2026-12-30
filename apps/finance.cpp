#include "research_io.hpp"
#include "ssd/finance.hpp"
#include "ssd/spectral.hpp"

#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <vector>

using namespace ssd;
using Eigen::Index;

namespace {

struct DailyReturns {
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
  std::size_t industries = 0;
  while (std::getline(header, field, ',')) {
    if (field.empty() || field.find_first_not_of(valid_name_chars) != std::string::npos) {
      throw std::runtime_error("Returns CSV contains an invalid industry name");
    }
    ++industries;
  }
  if (industries == 0) {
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
    if (values.size() - start != industries || line.back() == ',') {
      throw std::runtime_error("Jagged returns CSV on date " + std::to_string(data.dates.back()));
    }
  }
  if (input.bad() || values.empty()) {
    throw std::runtime_error("Incomplete returns CSV");
  }
  using RowMajorMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  data.returns = Eigen::Map<const RowMajorMatrix>(values.data(), data.dates.size(), industries);
  return data;
}

struct Fold {
  const char* name;
  int validation_start;
  int test_start;
  int end;
};

constexpr int first_training_date = 20000101;
constexpr Fold folds[] = {
  {"2013-2016", 20100101, 20130101, 20170101},
  {"2017-2020", 20140101, 20170101, 20210101},
  {"2021-2025", 20180101, 20210101, 20260101}
};
constexpr Index candidate_ranks[] = {0, 1, 2, 4, 8, 16, 24, 32};

struct Panel {
  Matrix x;
  Matrix y;
};

Panel takeRows(const ForecastPanel& panel, RowSlice rows) {
  return {panel.x.middleRows(rows.start, rows.size), panel.y.middleRows(rows.start, rows.size)};
}

void writeSplit(std::ostream& out, const char* fold, const char* partition,
                const ForecastPanel& panel, RowSlice rows) {
  const auto last = rows.start + rows.size - 1;
  out << fold << ',' << partition << ',' << rows.size << ',' << panel.origin[rows.start]
      << ',' << panel.origin[last] << ',' << panel.target_end[last] << '\n';
}

Index chooseRank(const CcaFit& fit, const Matrix& train_y, const Panel& validation) {
  Index best_rank = 0;
  double best_mse = std::numeric_limits<double>::infinity();
  for (Index rank : candidate_ranks) {
    if (rank > fit.model.correlations.size()) {
      break;
    }
    const auto model = fitCcaForecast(fit, train_y, rank);
    const double mse = meanSquaredError(validation.y, model.predict(validation.x));
    if (mse < best_mse) {
      best_mse = mse;
      best_rank = rank;
    }
  }
  return best_rank;
}

void runFold(const Fold& fold, const ForecastPanel& panel, std::ostream& metrics, std::ostream& splits) {
  const auto split = splitForecastPanel(panel, first_training_date, fold.validation_start,
                                        fold.test_start, fold.end);
  writeSplit(splits, fold.name, "train", panel, split.train);
  writeSplit(splits, fold.name, "validation", panel, split.validation);
  writeSplit(splits, fold.name, "test", panel, split.test);

  const auto train = takeRows(panel, split.train);
  const auto validation = takeRows(panel, split.validation);
  const auto test = takeRows(panel, split.test);

  const auto fit = fitCcaQr(train.x, train.y);
  const Index full_rank = fit.model.correlations.size();
  const Index industries = train.y.cols();
  const WachterLaw null_law(train.x.rows(), train.x.cols(), industries);
  const Index wachter_rank = retainedRank(fit.model.correlations, null_law.singularEdge());
  const Index validation_rank = chooseRank(fit, train.y, validation);

  const auto mean = fitCcaForecast(fit, train.y, 0);
  const double baseline_mse = meanSquaredError(test.y, mean.predict(test.x));
  const auto report = [&](const char* name, const Matrix& val_pred, const Matrix& test_pred,
                          std::optional<Index> rank) {
    const double val_mse = meanSquaredError(validation.y, val_pred);
    const double test_mse = meanSquaredError(test.y, test_pred);
    metrics << fold.name << ',' << name << ',';
    if (rank) {
      metrics << *rank;
    }
    metrics << ',' << val_mse << ',' << test_mse << ',';
    if (baseline_mse > 0) {
      metrics << 1.0 - test_mse / baseline_mse;
    }
    metrics << '\n';
  };
  const auto reportFit = [&](const char* name, const LinearForecast& model,
                              std::optional<Index> rank = std::nullopt) {
    report(name, model.predict(validation.x), model.predict(test.x), rank);
  };

  reportFit("mean", mean);
  report("persistence", validation.x.leftCols(industries), test.x.leftCols(industries), std::nullopt);
  reportFit("industry_ar", fitIndustryAr(train.x, train.y));
  reportFit("cca_full", fitCcaForecast(fit, train.y, full_rank), full_rank);
  reportFit("cca_wachter", fitCcaForecast(fit, train.y, wachter_rank), wachter_rank);
  reportFit("cca_validation", fitCcaForecast(fit, train.y, validation_rank), validation_rank);
}

} // namespace

int main(int argc, char** argv) try {
  if (argc != 3) {
    std::cerr << "Usage: ssd_finance RETURNS.csv OUTPUT_DIR\n";
    return 2;
  }
  const auto data = readDailyReturns(argv[1]);
  const auto panel = makeVolatilityPanel(data.dates, data.returns);
  const std::filesystem::path directory(argv[2]);
  auto metrics = research::csv(directory, "volatility_metrics.csv");
  auto splits = research::csv(directory, "volatility_splits.csv");
  metrics << "fold,model,retained_rank,validation_mse,test_mse,test_oos_r2\n";
  splits << "fold,partition,rows,first_origin,last_origin,last_target_end\n";

  for (const auto& fold : folds) {
    runFold(fold, panel, metrics, splits);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Volatility experiment failed: " << e.what() << '\n';
  return 1;
}
