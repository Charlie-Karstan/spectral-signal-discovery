#include "research_io.hpp"
#include "ssd/cca.hpp"
#include "ssd/spectral.hpp"
#include "ssd/statistics.hpp"
#include "ssd/synthetics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <random>
#include <string_view>

using namespace ssd;
using Eigen::Index;

namespace {

struct Scenario {
  Index t;
  Index p;
  Index q;
  bool save_null_spectrum = false;
};

struct Totals {
  Index detections = 0;
  double rank = 0.0;
  double rank_error = 0.0;
  double x_error = 0.0;
  double y_error = 0.0;

  void add(const CcaModel& model, const SyntheticPanels& sample, Index retained) {
    const auto true_rank = sample.x_population_directions.cols();
    detections += retained > 0;
    rank += retained;
    rank_error += std::abs(retained - true_rank);
    x_error += projectionDistance(model.x_directions.leftCols(retained), sample.x_population_directions);
    y_error += projectionDistance(model.y_directions.leftCols(retained), sample.y_population_directions);
  }
};

struct Outputs {
  std::ofstream selection;
  std::ofstream histogram;
  std::ofstream density;
};

void writeNullSpectrum(Outputs& out, const Matrix& spectrum, const WachterLaw& law) {
  constexpr int bins = 80;
  std::array<Index, bins> counts{};
  for (Index j = 0; j < spectrum.size(); ++j) {
    const double s = spectrum.data()[j];
    const int bin = std::min(bins - 1, static_cast<int>(s * s * bins));
    ++counts[bin];
  }
  for (int i = 0; i < bins; ++i) {
    out.histogram << static_cast<double>(i) / bins << ',' << static_cast<double>(i + 1) / bins
                  << ',' << counts[i] << ',' << static_cast<double>(counts[i]) * bins / spectrum.size()
                  << '\n';
  }

  constexpr int points = 500;
  for (int i = 0; i < points; ++i) {
    const double lambda = (i + 0.5) / points;
    out.density << lambda << ',' << law.density(lambda) << '\n';
  }
}

void runScenario(Scenario c, Index draws, Index trials, double alpha, std::mt19937_64& rng, Outputs& out) {
  const WachterLaw law(c.t, c.p, c.q);
  const double edge = law.singularEdge();
  const auto calibration = gaussianNull({c.t, c.p, c.q, draws, rng(), c.save_null_spectrum});
  const double critical = maxCriticalValue(calibration.maxima, alpha);
  if (c.save_null_spectrum) {
    writeNullSpectrum(out, calibration.spectra, law);
  }

  constexpr Index fixed_rank = 2;
  constexpr std::array methods{"unfiltered", "wachter", "gaussian_mc", "fixed", "oracle"};

  const auto runTrials = [&](Index true_rank, double rho) {
    const Vector truth = Vector::Constant(true_rank, rho);
    std::array<Totals, methods.size()> totals{};
    for (Index trial = 0; trial < trials; ++trial) {
      const auto sample = syntheticPanels(c.t, c.p, c.q, truth, rng());
      const auto fit = fitCcaQr(sample.x, sample.y);
      const auto& s = fit.model.correlations;
      const std::array ranks{s.size(), retainedRank(s, edge), retainedRank(s, critical),
                             std::min(fixed_rank, s.size()), true_rank};
      for (std::size_t method = 0; method < methods.size(); ++method) {
        totals[method].add(fit.model, sample, ranks[method]);
      }
    }

    for (std::size_t method = 0; method < methods.size(); ++method) {
      const auto& m = totals[method];
      out.selection << c.t << ',' << c.p << ',' << c.q << ',' << true_rank << ',' << rho << ','
                    << methods[method] << ',' << trials << ',' << draws << ',' << alpha << ','
                    << edge << ',' << critical << ',' << m.detections << ',' << m.rank / trials << ','
                    << m.rank_error / trials << ',' << m.x_error / trials << ',' << m.y_error / trials << '\n';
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
    std::cerr << "Usage: ssd_statistics OUTPUT_DIR [default|large] [SEED=1729] [DRAWS] [REPETITIONS] [ALPHA]\n";
    return 2;
  }
  const std::string_view profile = argc > 2 ? argv[2] : "default";
  if (profile != "default" && profile != "large") {
    throw std::invalid_argument("Unknown statistical profile");
  }
  const bool large = profile == "large";
  const auto seed = argc > 3 ? research::integer<std::uint64_t>(argv[3]) : 1729;
  const auto draws = argc > 4 ? research::integer<Index>(argv[4]) : (large ? 999 : 399);
  const auto trials = argc > 5 ? research::integer<Index>(argv[5]) : (large ? 500 : 160);
  const auto alpha = argc > 6 ? research::real(argv[6]) : 0.05;
  if (draws <= 0 || trials <= 0 || alpha <= 0 || alpha >= 1) {
    throw std::invalid_argument("Draws and repetitions must be positive and alpha between zero and one");
  }

  const std::filesystem::path directory(argv[1]);
  Outputs out{research::csv(directory, "selection.csv"), research::csv(directory, "null_histogram.csv"),
              research::csv(directory, "wachter_density.csv")};
  out.selection << "observations,p,q,true_rank,rho,method,repetitions,calibration_draws,alpha,"
                   "wachter_threshold_s,mc_threshold_s,detections,mean_rank,mean_absolute_rank_error,"
                   "x_projection_distance,y_projection_distance\n";
  out.histogram << "left,right,count,density\n";
  out.density << "squared_canonical_correlation,wachter_density\n";

  std::mt19937_64 rng(seed);
  constexpr Scenario scenarios[] = {{241, 18, 14}, {481, 18, 14}, {241, 38, 28, true}, {481, 38, 28}};
  for (const auto& scenario : scenarios) {
    runScenario(scenario, draws, trials, alpha, rng, out);
  }
  if (large) {
    runScenario({961, 76, 56}, draws, trials, alpha, rng, out);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Statistical experiment failed: " << e.what() << '\n';
  return 1;
}
