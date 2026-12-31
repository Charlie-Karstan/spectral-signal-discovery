#include "research_io.hpp"
#include "ssd/report.hpp"
#include "ssd/spectral.hpp"
#include "ssd/statistics.hpp"

#include <chrono>
#include <iostream>
#include <vector>

using ssd::Matrix;
using ssd::SelectionMethod;
using Eigen::Index;

namespace {

constexpr std::string_view usage =
  "Usage: ssd_analyze X.csv Y.csv [--header] [--method wachter|monte-carlo]\n"
  "       [--report summary,spectrum,directions,scores] [--output DIRECTORY] [--terminal]\n";

struct Options {
  bool header = false;
  bool terminal = false;
  SelectionMethod method = SelectionMethod::wachter;
  ssd::ReportOptions report;
  std::filesystem::path output = ".";
};

void selectReports(std::string_view list, ssd::ReportOptions& report) {
  while (true) {
    const auto comma = list.find(',');
    const auto name = list.substr(0, comma);
    if (name == "summary") {
      report.summary = true;
    } else if (name == "spectrum") {
      report.spectrum = true;
    } else if (name == "directions") {
      report.directions = true;
    } else if (name == "scores") {
      report.scores = true;
    } else {
      throw std::invalid_argument("Unknown report name: " + std::string(name));
    }
    if (comma == list.npos) {
      return;
    }
    list.remove_prefix(comma + 1);
  }
}

Options parseOptions(int argc, char** argv) {
  Options options;
  for (int i = 3; i < argc; ++i) {
    const std::string_view flag = argv[i];
    if (flag == "--header") {
      options.header = true;
    } else if (flag == "--terminal") {
      options.terminal = true;
    } else if (flag == "--method" || flag == "--report" || flag == "--output") {
      if (++i == argc || std::string_view(argv[i]).starts_with("--")) {
        throw std::invalid_argument("Missing value for " + std::string(flag));
      }
      const std::string_view value = argv[i];
      if (flag == "--output") {
        options.output = value;
      } else if (flag == "--report") {
        selectReports(value, options.report);
      } else if (value == "monte-carlo") {
        options.method = SelectionMethod::monte_carlo;
      } else if (value == "wachter") {
        options.method = SelectionMethod::wachter;
      } else {
        throw std::invalid_argument("Unknown selection method: " + std::string(value));
      }
    } else {
      throw std::invalid_argument("Unknown option: " + std::string(flag));
    }
  }
  return options;
}

struct Panel {
  Matrix values;
  std::vector<std::string> names;
};

Panel readCsv(const std::filesystem::path& path, bool header) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("Cannot open " + path.string());
  }

  Panel panel;
  std::vector<double> values;
  std::string line;
  Index rows = 0, columns = 0;
  std::size_t line_number = 0;
  while (std::getline(input, line)) {
    ++line_number;
    const bool names_row = header && line_number == 1;
    auto error = [&](std::string_view reason) {
      return std::invalid_argument(path.string() + ":" + std::to_string(line_number) + ": " +
                                   std::string(reason));
    };

    std::string_view rest = line;
    Index fields = 0;
    while (true) {
      const auto comma = rest.find(',');
      auto cell = rest.substr(0, comma);
      const auto start = cell.find_first_not_of(" \t\r");
      if (start == cell.npos || cell.find('"') != cell.npos) {
        throw error("Empty or quoted CSV field");
      }
      cell = cell.substr(start, cell.find_last_not_of(" \t\r") - start + 1);
      if (names_row) {
        panel.names.emplace_back(cell);
      } else {
        try {
          values.push_back(research::real(std::string(cell)));
        } catch (const std::invalid_argument&) {
          throw error("Expected a finite number");
        } catch (const std::out_of_range&) {
          throw error("Number is out of range");
        }
      }
      ++fields;
      if (comma == rest.npos) {
        break;
      }
      rest.remove_prefix(comma + 1);
    }
    if (line_number == 1) {
      columns = fields;
    } else if (fields != columns) {
      throw error("Inconsistent column count");
    }
    rows += !names_row;
  }
  if (input.bad() || rows == 0) {
    throw std::invalid_argument("Cannot read numerical rows from " + path.string());
  }

  using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  panel.values = Eigen::Map<const RowMatrix>(values.data(), rows, columns);
  return panel;
}

void printSummary(const ssd::ReportData& data) {
  const auto& s = data.correlations;
  std::cout << std::fixed << std::setprecision(3)
            << "Observations:        " << data.observations << '\n'
            << "Predictor features:  " << data.x.features << '\n'
            << "Response features:   " << data.y.features << '\n'
            << "Selection method:    "
            << (data.method == SelectionMethod::wachter ? "Wachter" : "Monte Carlo") << '\n'
            << "Largest correlation: " << s(0) << '\n'
            << "Noise threshold:     " << *data.threshold << '\n'
            << "Retained components: " << ssd::retainedRank(s, *data.threshold) << " / " << s.size() << '\n';
  if (data.global_p) {
    std::cout << std::setprecision(4) << "Global MC p-value:   " << *data.global_p << '\n';
  }
}

} // namespace

int main(int argc, char** argv) try {
  if (argc == 2 && std::string_view(argv[1]) == "--help") {
    std::cout << usage;
    return 0;
  }
  if (argc < 3) {
    std::cerr << usage;
    return 2;
  }
  const auto options = parseOptions(argc, argv);
  const auto x = readCsv(argv[1], options.header);
  const auto y = readCsv(argv[2], options.header);
  if (x.values.rows() != y.values.rows()) {
    throw std::invalid_argument("CSV panels must have equal numbers of aligned observations");
  }

  const Index t = x.values.rows();
  const Index p = x.values.cols();
  const Index q = y.values.cols();
  const ssd::WachterLaw law(t, p, q);

  using Clock = std::chrono::steady_clock;
  const auto start = options.report.summary ? Clock::now() : Clock::time_point{};
  std::optional<ssd::CcaModel> model;
  ssd::Vector spectrum;
  if (options.report.directions || options.report.scores) {
    model = ssd::fitCcaQrModel(x.values, y.values);
  } else {
    spectrum = ssd::ccaSpectrum(x.values, y.values);
  }
  const auto& s = model ? model->correlations : spectrum;
  ssd::ReportData data{s, t, {p, x.names, &x.values}, {q, y.names, &y.values}};
  if (options.report.summary) {
    data.fit_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  data.model = model ? &*model : nullptr;
  data.method = options.method;
  if (options.method == SelectionMethod::wachter) {
    data.threshold = law.singularEdge();
  } else {
    const auto calibration = ssd::gaussianNull({t, p, q});
    data.threshold = ssd::maxCriticalValue(calibration.maxima, 0.05);
    if (options.report.summary || options.terminal) {
      data.global_p = ssd::monteCarloP(s(0), calibration.maxima);
    }
  }

  ssd::writeReport(options.output, data, options.report);
  if (options.terminal) {
    printSummary(data);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Analysis failed: " << e.what() << '\n';
  return 1;
}
