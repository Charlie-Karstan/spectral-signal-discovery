#include "ssd/report.hpp"
#include "ssd/spectral.hpp"

#include <algorithm>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iterator>
#include <limits>
#include <locale>
#include <stdexcept>
#include <string_view>

namespace ssd {
namespace {

using Eigen::Index;

std::ofstream csvFile(const std::filesystem::path& path) {
  std::ofstream out;
  out.exceptions(std::ios::failbit | std::ios::badbit);
  out.open(path);
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  return out;
}

std::string_view methodName(SelectionMethod method) {
  switch (method) {
    case SelectionMethod::none: return "none";
    case SelectionMethod::wachter: return "wachter";
    case SelectionMethod::monte_carlo: return "monte-carlo";
  }
  throw std::invalid_argument("Unknown selection method");
}

void field(std::ostream& out, std::optional<double> value) {
  if (value) {
    out << *value;
  }
}

void writeName(std::ostream& out, std::string_view name) {
  if (name.find_first_of(",\"\r\n") == name.npos) {
    out << name;
    return;
  }
  out << '"';
  for (char c : name) {
    if (c == '"') {
      out << '"';
    }
    out << c;
  }
  out << '"';
}

void writeMatrix(const std::filesystem::path& path, const Matrix& values, Index components,
                 std::span<const std::string> names, bool features) {
  auto out = csvFile(path);
  out << (features ? "feature" : "observation");
  for (Index j = 0; j < components; ++j) {
    out << ",component_" << j + 1;
  }
  out << '\n';

  for (Index i = 0; i < values.rows(); ++i) {
    if (!names.empty()) {
      writeName(out, names[i]);
    } else {
      if (features) {
        out << "feature_";
      }
      out << i + 1;
    }
    for (Index j = 0; j < components; ++j) {
      out << ',' << values(i, j);
    }
    out << '\n';
  }
  out.close();
}

void checkPanel(const Matrix* panel, Index rows, Index cols, const char* message) {
  if (!panel || panel->rows() != rows || panel->cols() != cols) {
    throw std::invalid_argument(message);
  }
}

} // namespace

void writeReport(const std::filesystem::path& directory, const ReportData& data, ReportOptions options) {
  if (!options.summary && !options.spectrum && !options.directions && !options.scores) {
    return;
  }

  const Vector& s = data.correlations;
  const auto full_size = std::min(data.x.features, data.y.features);
  if (data.observations <= 0 || s.size() == 0 || s.size() > full_size ||
      !std::is_sorted(s.data(), s.data() + s.size(), std::greater<double>())) {
    throw std::invalid_argument("Report needs a nonempty descending spectrum and matching dimensions");
  }
  const Index selected = retainedRank(s, data.threshold.value_or(0.0));
  const Index rank = data.threshold ? selected : s.size();

  const bool make_x_scores = options.scores && rank > 0 && !data.x.scores;
  const bool make_y_scores = options.scores && rank > 0 && !data.y.scores;
  if (options.directions || make_x_scores || make_y_scores) {
    if (!data.model || data.model->correlations.size() != s.size() || data.model->correlations != s) {
      throw std::invalid_argument("Report requires a fitted model matching the spectrum");
    }
    checkPanel(&data.model->x_directions, data.x.features, s.size(), "Invalid predictor directions");
    checkPanel(&data.model->y_directions, data.y.features, s.size(), "Invalid response directions");
  }
  if (options.directions &&
      ((!data.x.names.empty() && std::ssize(data.x.names) != data.x.features) ||
       (!data.y.names.empty() && std::ssize(data.y.names) != data.y.features))) {
    throw std::invalid_argument("Feature name count must match the direction rows");
  }

  Matrix xs, ys;
  const Matrix* x_scores = data.x.scores;
  const Matrix* y_scores = data.y.scores;
  if (options.scores) {
    if (rank == 0) {
      xs.resize(data.observations, 0);
      x_scores = y_scores = &xs;
    } else {
      if (x_scores) {
        checkPanel(x_scores, data.observations, s.size(), "Invalid precomputed predictor scores");
      }
      if (y_scores) {
        checkPanel(y_scores, data.observations, s.size(), "Invalid precomputed response scores");
      }
      if (make_x_scores || make_y_scores) {
        if (make_x_scores) {
          checkPanel(data.x.observations, data.observations, data.x.features, "Missing or misaligned predictors");
        }
        if (make_y_scores) {
          checkPanel(data.y.observations, data.observations, data.y.features, "Missing or misaligned responses");
        }

        // Reuse the model's transforms and multiply only by the retained directions.
        std::optional<CcaModel> filtered;
        if (rank < s.size()) {
          filtered = filterCca(*data.model, *data.threshold);
        }
        const CcaModel& model = filtered ? *filtered : *data.model;
        if (make_x_scores) {
          xs = model.transformX(*data.x.observations);
          x_scores = &xs;
        }
        if (make_y_scores) {
          ys = model.transformY(*data.y.observations);
          y_scores = &ys;
        }
      }
    }
  }

  std::filesystem::create_directories(directory);
  if (options.summary) {
    auto out = csvFile(directory / "summary.csv");
    out << "observations,x_features,y_features,selection,components,threshold,retained_rank,"
           "largest_correlation,global_mc_p,fit_ms\n";
    out << data.observations << ',' << data.x.features << ',' << data.y.features << ','
        << methodName(data.method) << ',' << s.size() << ',';
    field(out, data.threshold);
    out << ',' << rank << ',' << s(0) << ',';
    field(out, data.global_p);
    out << ',';
    field(out, data.fit_ms);
    out << '\n';
    out.close();
  }
  if (options.spectrum) {
    auto out = csvFile(directory / "spectrum.csv");
    out << "component,correlation,squared_correlation,retained,spectrum_type\n";
    const auto kind = data.randomized ? "randomized" : "exact";
    const auto extent = s.size() == full_size ? "_full" : "_truncated";
    for (Index i = 0; i < s.size(); ++i) {
      out << i + 1 << ',' << s(i) << ',' << s(i) * s(i) << ',' << (i < rank)
          << ',' << kind << extent << '\n';
    }
    out.close();
  }
  if (options.directions) {
    writeMatrix(directory / "x_directions.csv", data.model->x_directions, s.size(), data.x.names, true);
    writeMatrix(directory / "y_directions.csv", data.model->y_directions, s.size(), data.y.names, true);
  }
  if (options.scores) {
    writeMatrix(directory / "x_scores.csv", *x_scores, rank, {}, false);
    writeMatrix(directory / "y_scores.csv", *y_scores, rank, {}, false);
  }
}

} // namespace ssd
