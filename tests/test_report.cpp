#include "check.hpp"
#include "ssd/report.hpp"

#include <fstream>
#include <iterator>

using namespace ssd;

namespace {

std::string read(const std::filesystem::path& path) {
  std::ifstream in(path);
  check(in.is_open(), "Expected report file");
  return {std::istreambuf_iterator<char>(in), {}};
}

} // namespace

int main() try {
  const std::filesystem::path dir = "report-test";
  std::filesystem::remove_all(dir);

  Matrix x(8, 2), y(8, 2);
  x << 1, 1, 1, 1, 1, -1, 1, -1, -1, 1, -1, 1, -1, -1, -1, -1;
  y.col(0) = x.col(0);
  y.col(1) << 1, -1, 1, -1, 1, -1, 1, -1;
  const auto fit = fitCcaQr(x, y);
  const auto model = fitCcaQrModel(x, y);
  check(model.correlations.isApprox(fit.model.correlations), "Model-only spectrum agrees with full fit");
  check(model.x_directions.isApprox(fit.model.x_directions), "Model-only directions agree with full fit");

  ReportData data{model.correlations, 8, {2}, {2}};
  writeReport(dir, data);
  check(!std::filesystem::exists(dir), "Default reporting is silent");

  data.method = SelectionMethod::wachter;
  data.threshold = 0.5;
  writeReport(dir, data, {.summary = true, .spectrum = true});
  check(std::distance(std::filesystem::directory_iterator(dir), {}) == 2, "Only requested CSVs exist");
  check(read(dir / "summary.csv").ends_with(",,\n"), "Unavailable summary fields are empty");
  check(read(dir / "spectrum.csv").ends_with("0,exact_full\n"), "Second component was screened out");

  const std::vector<std::string> names{"input, A", "input B"};
  data.model = &model;
  data.x.names = names;
  data.x.observations = &x;
  data.y.observations = &y;
  writeReport(dir / "derived", data, {.directions = true, .scores = true});
  check(read(dir / "derived/x_directions.csv").starts_with(
        "feature,component_1,component_2\n\"input, A\","), "Original feature names are escaped");
  const auto derived = read(dir / "derived/x_scores.csv");
  check(derived.starts_with("observation,component_1\n"), "Only retained scores are exported");
  near(std::stod(derived.substr(derived.find("\n1,") + 3)), fit.x_scores(0, 0), 1e-12,
       "Transformed score agrees with training fit");

  data.x = {2, {}, nullptr, &fit.x_scores};
  data.y = {2, {}, nullptr, &fit.y_scores};
  data.model = nullptr;
  writeReport(dir / "cached", data, {.scores = true});
  const auto cached = read(dir / "cached/x_scores.csv");
  near(std::stod(cached.substr(cached.find("\n1,") + 3)), fit.x_scores(0, 0), 1e-12,
       "Precomputed scores need no original panels");

  data.threshold = 1.0;
  writeReport(dir / "empty", data, {.scores = true});
  check(read(dir / "empty/x_scores.csv") == "observation\n1\n2\n3\n4\n5\n6\n7\n8\n",
        "Zero retained components preserve observation identifiers");

  const Vector leading = model.correlations.head(1);
  ReportData truncated{leading, 8, {2}, {2}};
  truncated.randomized = true;
  writeReport(dir / "truncated", truncated, {.spectrum = true});
  check(read(dir / "truncated/spectrum.csv").ends_with("1,randomized_truncated\n"),
        "Truncated randomized spectra are labelled");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
