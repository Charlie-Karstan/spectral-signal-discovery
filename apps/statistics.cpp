#include "research_io.hpp"
#include "ssd/cca.hpp"
#include "ssd/spectral.hpp"
#include "ssd/statistics.hpp"
#include "ssd/synthetics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string_view>

using namespace ssd;
using Eigen::Index;

namespace {

struct Scenario {
  Index t;
  Index p;
  Index q;
};

struct Totals {
  Index detections = 0;
  Index excesses = 0;
  Index estimable = 0;
  double sum_rank = 0.0;
  double sum_rank_error = 0.0;
  double sum_selected_mae = 0.0;
  double sum_x_distance = 0.0;
  double sum_y_distance = 0.0;

  void add(const CcaModel& model, const SyntheticPanels& sample, const Vector& truth, Index rank) {
    const auto true_rank = truth.size();
    const auto matched = std::min(rank, true_rank);
    detections += rank > 0;
    excesses += rank > true_rank;
    sum_rank += rank;
    sum_rank_error += std::abs(rank - true_rank);
    if (matched > 0) {
      ++estimable;
      const auto error = model.correlations.head(matched) - truth.head(matched);
      sum_selected_mae += error.cwiseAbs().mean();
    }
    sum_x_distance += projectionDistance(model.x_directions.leftCols(rank), sample.x_population_directions);
    sum_y_distance += projectionDistance(model.y_directions.leftCols(rank), sample.y_population_directions);
  }
};

struct Outputs {
  std::ofstream selection;
  std::ofstream spectra;
  std::ofstream maxima;
  std::ofstream density;
};

void writeNullSpectrum(Outputs& out, const NullCalibration& calibration, const WachterLaw& law) {
  for (Index draw = 0; draw < calibration.spectra.rows(); ++draw) {
    out.maxima << "calibration," << draw << ',' << calibration.maxima(draw) << ",\n";
    for (Index component = 0; component < calibration.spectra.cols(); ++component) {
      const double s = calibration.spectra(draw, component);
      out.spectra << draw << ',' << component + 1 << ',' << s << ',' << s * s << '\n';
    }
  }

  constexpr int points = 500;
  constexpr double margin_past_edge = 0.08;
  const double plot_end = law.lambdaPlus() + margin_past_edge;
  for (int i = 0; i < points; ++i) {
    const double lambda = (i + 0.5) * plot_end / points;
    out.density << lambda << ',' << law.density(lambda) << '\n';
  }
}

void writeSelectionMetrics(std::ostream& out, const Totals& values, Index trials, double leading_mae) {
  out << values.detections << ',' << values.excesses << ',' << values.sum_rank / trials << ','
      << values.sum_rank_error / trials << ',' << values.estimable << ',';
  if (values.estimable > 0) {
    out << values.sum_selected_mae / values.estimable;
  }
  out << ',';
  research::optionalNumber(out, leading_mae);
  out << ',' << values.sum_x_distance / trials << ',' << values.sum_y_distance / trials << '\n';
}

void runScenario(Scenario c, Index draws, Index repetitions, double alpha, std::mt19937_64& rng,
                 bool density_example, Outputs& out) {
  const WachterLaw law(c.t, c.p, c.q);
  const double edge = law.singularEdge();
  const auto calibration = gaussianNull({c.t, c.p, c.q, draws, rng(), density_example});
  const double critical = maxCriticalValue(calibration.maxima, alpha);
  if (density_example) {
    writeNullSpectrum(out, calibration, law);
  }

  const std::array methods{"unfiltered", "wachter", "gaussian_mc"};
  const auto runTrials = [&](Index true_rank, double rho) {
    const Vector truth = Vector::Constant(true_rank, rho);
    std::array<Totals, methods.size()> totals{};
    double sum_leading_mae = 0.0;
    for (Index trial = 0; trial < repetitions; ++trial) {
      const auto sample = syntheticPanels(c.t, c.p, c.q, truth, rng());
      const auto fit = fitCcaQr(sample.x, sample.y);
      const auto& s = fit.model.correlations;
      if (true_rank > 0) {
        sum_leading_mae += (s.head(true_rank) - truth).cwiseAbs().mean();
      }
      const std::array ranks{s.size(), retainedRank(s, edge), retainedRank(s, critical)};
      for (std::size_t method = 0; method < methods.size(); ++method) {
        totals[method].add(fit.model, sample, truth, ranks[method]);
      }
      if (density_example && true_rank == 0) {
        out.maxima << "heldout_null," << trial << ',' << s(0) << ','
                   << monteCarloP(s(0), calibration.maxima) << '\n';
      }
    }
    const double leading_mae = true_rank > 0 ? sum_leading_mae / repetitions
                                             : std::numeric_limits<double>::quiet_NaN();
    for (std::size_t method = 0; method < methods.size(); ++method) {
      out.selection << c.t << ',' << c.p << ',' << c.q << ',' << true_rank << ',' << rho << ','
                    << methods[method] << ',' << repetitions << ',' << draws << ','
                    << alpha << ',' << edge << ',' << critical << ',';
      writeSelectionMetrics(out.selection, totals[method], repetitions, leading_mae);
    }
  };

  runTrials(0, 0.0);
  for (Index rank : {1, 3}) {
    for (double strength : {0.15, 0.30, 0.45, 0.60, 0.75}) {
      runTrials(rank, strength);
    }
  }
  std::cout << "T=" << c.t << ", p=" << c.p << ", q=" << c.q << " complete\n" << std::flush;
}

} // namespace

int main(int argc, char** argv) try {
  if (argc < 2 || argc > 7) {
    std::cerr
      << "Usage: ssd_statistics OUTPUT_DIR [default|large] [SEED=1729] [DRAWS] [REPETITIONS] [ALPHA]\n";
    return 2;
  }
  const std::string_view profile = argc > 2 ? argv[2] : "default";
  if (profile != "default" && profile != "large") {
    throw std::invalid_argument("Unknown statistical profile");
  }
  const bool large = profile == "large";
  const auto seed = argc > 3 ? research::integer<std::uint64_t>(argv[3]) : 1729;
  const auto draws = argc > 4 ? research::integer<Index>(argv[4]) : (large ? 999 : 399);
  const auto repetitions = argc > 5 ? research::integer<Index>(argv[5]) : (large ? 500 : 160);
  const auto alpha = argc > 6 ? research::real(argv[6]) : 0.05;
  if (draws <= 0 || repetitions <= 0 || alpha <= 0 || alpha >= 1) {
    throw std::invalid_argument("Draws and repetitions must be positive and alpha between zero and one");
  }
  const std::filesystem::path directory(argv[1]);
  Outputs out{research::csv(directory, "selection.csv"), research::csv(directory, "null_spectrum.csv"),
    research::csv(directory, "null_maxima.csv"), research::csv(directory, "wachter_density.csv")};
  out.selection << "observations,p,q,true_rank,rho,method,repetitions,calibration_draws,alpha,"
                   "wachter_threshold_s,mc_threshold_s,detections,excess_rank_count,mean_rank,"
                   "mean_absolute_rank_error,estimable_trials,matched_strength_mae,leading_strength_mae,"
                   "x_projection_distance,y_projection_distance\n";
  out.spectra << "draw,component,canonical_correlation,squared_canonical_correlation\n";
  out.maxima << "sample,trial,largest_canonical_correlation,global_mc_p\n";
  out.density << "squared_canonical_correlation,wachter_density\n";

  std::mt19937_64 rng(seed);
  runScenario({241, 18, 14}, draws, repetitions, alpha, rng, false, out);
  runScenario({481, 18, 14}, draws, repetitions, alpha, rng, false, out);
  runScenario({241, 38, 28}, draws, repetitions, alpha, rng, true, out);
  runScenario({481, 38, 28}, draws, repetitions, alpha, rng, false, out);
  if (large) {
    runScenario({961, 76, 56}, draws, repetitions, alpha, rng, false, out);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Statistical experiment failed: " << e.what() << '\n';
  return 1;
}
