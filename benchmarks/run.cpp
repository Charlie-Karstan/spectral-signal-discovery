#include "research_io.hpp"
#include "ssd/randomized.hpp"
#include "ssd/spectral.hpp"
#include "ssd/synthetics.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string_view>
#include <vector>

using namespace ssd;
using Eigen::Index;

namespace {

using Clock = std::chrono::steady_clock;
// Keep each timed result observable so the optimizer can't discard the work.
volatile double result_sink = 0.0;

struct Timing {
  double median;
  double minimum;
  double maximum;
};

template <class Operation> Timing measure(Index repetitions, Operation operation) {
  result_sink = operation();
  std::vector<double> samples;
  samples.reserve(repetitions);
  for (Index rep = 0; rep < repetitions; ++rep) {
    const auto start = Clock::now();
    const double result = operation();
    const auto stop = Clock::now();
    result_sink = result;
    samples.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
  }
  std::sort(samples.begin(), samples.end());
  const auto middle = samples.size() / 2;
  const double median = (samples[(samples.size() - 1) / 2] + samples[middle]) / 2.0;
  return {median, samples.front(), samples.back()};
}

std::ostream& operator<<(std::ostream& out, Timing timing) {
  return out << timing.median << ',' << timing.minimum << ',' << timing.maximum;
}

struct Outputs {
  std::ofstream exact;
  std::ofstream approximation;
  std::ofstream products;
};

void runCase(Index p, bool separated, Index repetitions, std::uint64_t seed, Outputs& out) {
  const Index t = 4 * p + 1;
  const Index q = 3 * p / 4;
  Vector rho;
  if (separated) {
    rho = (Vector(8) << 0.995, 0.989, 0.978, 0.96, 0.94, 0.91, 0.88, 0.82).finished();
  }
  const auto sample = syntheticPanels(t, p, q, rho, seed);
  const auto bx = factorCcaPanel(sample.x);
  const auto by = factorCcaPanel(sample.y);
  const auto& qx = bx.q;
  const auto& qy = by.q;
  const Matrix cross = qx.transpose() * qy;
  const auto exact = thinSVD(cross);
  const double threshold = WachterLaw(t, p, q).singularEdge();
  const auto exact_selected = retainedRank(exact.s, threshold);
  const char* regime = separated ? "spikes" : "null_bulk";

  const Timing qr = measure(repetitions, [&] {
    const auto x = factorCcaPanel(sample.x);
    const auto y = factorCcaPanel(sample.y);
    return x.q(0, 0) + y.q(0, 0);
  });
  const Timing construction = measure(repetitions, [&] {
    const Matrix product = qx.transpose() * qy;
    return product(0, 0);
  });
  const Timing full = measure(repetitions, [&] { return thinSVD(cross).s(0); });
  const Timing pipeline =
    measure(repetitions, [&] { return fitCcaQr(sample.x, sample.y).model.correlations(0); });
  out.exact << regime << ',' << t << ',' << p << ',' << q << ',' << repetitions << ',' << qr << ','
            << construction << ',' << full << ',' << pipeline << ',' << threshold << ',' << exact_selected
            << ',' << static_cast<double>(p) * q * sizeof(double) << ','
            << static_cast<double>(t) * (p + q) * sizeof(double) << '\n';

  const auto sketch_seed = seed + 1;
  const std::array settings{
    RandomizedOptions{4, 4, 0, sketch_seed},
    RandomizedOptions{8, 4, 0, sketch_seed},
    RandomizedOptions{8, 16, 0, sketch_seed},
    RandomizedOptions{8, 16, 1, sketch_seed},
    RandomizedOptions{8, 16, 2, sketch_seed}
  };
  for (const auto& options : settings) {
    const auto rank = options.target_rank;
    const auto width = std::min(rank + options.oversampling, q);
    const double optimal_error = exact.s.tail(exact.s.size() - rank).norm();
    for (const bool implicit : {false, true}) {
      const auto from_prepared = [&] {
        return implicit ? randomizedCcaSVD(qx, qy, options) : randomizedSVD(cross, options);
      };
      const auto result = from_prepared();
      const Timing decomposition = measure(repetitions, [&] { return from_prepared().s(0); });
      const Timing randomized_pipeline = measure(repetitions, [&] {
        if (implicit) {
          return fitCcaRandomized(sample.x, sample.y, options).model.correlations(0);
        }
        const auto x = factorCcaPanel(sample.x);
        const auto y = factorCcaPanel(sample.y);
        const Matrix explicit_cross = x.q.transpose() * y.q;
        const auto svd = randomizedSVD(explicit_cross, options);
        return recoverCca(x, y, svd).model.correlations(0);
      });

      const double error = (cross - result.U * result.s.asDiagonal() * result.V.transpose()).norm();
      const Vector delta = exact.s.head(rank) - result.s;
      const double left_distance = projectionDistance(result.U, exact.U.leftCols(rank));
      const double right_distance = projectionDistance(result.V, exact.V.leftCols(rank));
      const auto selected = retainedRank(result.s, threshold);
      const auto exact_prefix = std::min(rank, exact_selected);
      const char* algorithm = implicit ? "matrix_free" : "explicit";
      out.approximation << regime << ',' << t << ',' << p << ',' << q << ','
                        << algorithm << ',' << rank << ','
                        << options.oversampling << ',' << options.power_iterations << ',' << width << ','
                        << repetitions << ',' << decomposition << ',' << randomized_pipeline << ','
                        << delta.cwiseAbs().maxCoeff() << ',' << delta.norm() << ','
                        << left_distance << ',' << right_distance << ',' << error << ','
                        << optimal_error << ',' << error / optimal_error << ',' << selected << ','
                        << exact_prefix << ',' << exact_selected << ',' << (selected == exact_prefix) << ','
                        << (selected == exact_selected) << ','
                        << static_cast<double>(q) * width * sizeof(double) << '\n';
    }
  }

  for (const auto width : {8, 24}) {
    // Fixed dense input shared by all three product timings.
    const Matrix rhs =
      Matrix::NullaryExpr(q, width, [](Index i, Index j) { return std::sin(0.13 * (i + 1) * (j + 1)); });
    const Timing explicit_product = measure(repetitions, [&] {
      const Matrix result = cross * rhs;
      return result(0, 0);
    });
    const Timing build_and_apply = measure(repetitions, [&] {
      const Matrix k = qx.transpose() * qy;
      const Matrix result = k * rhs;
      return result(0, 0);
    });
    const Timing implicit_product =
      measure(repetitions, [&] { return ccaCrossMultiply(qx, qy, rhs)(0, 0); });
    const auto product_error = (ccaCrossMultiply(qx, qy, rhs) - cross * rhs).norm();
    out.products << regime << ',' << t << ',' << p << ',' << q << ',' << width << ',' << repetitions << ','
                 << explicit_product << ',' << build_and_apply << ',' << implicit_product << ','
                 << product_error << ',' << static_cast<double>(p) * q * sizeof(double) << ','
                 << static_cast<double>(t) * width * sizeof(double) << '\n';
  }
  std::cout << regime << ", p=" << p << " complete\n" << std::flush;
}

} // namespace

int main(int argc, char** argv) try {
  if (argc < 2 || argc > 5) {
    std::cerr << "Usage: ssd_benchmark OUTPUT_DIR [default|large] [REPETITIONS=5] [SEED=411]\n";
    return 2;
  }
  const std::string_view profile = argc > 2 ? argv[2] : "default";
  const auto repetitions = argc > 3 ? research::integer<Index>(argv[3]) : 5;
  const auto seed = argc > 4 ? research::integer<std::uint64_t>(argv[4]) : 411;
  if ((profile != "default" && profile != "large") || repetitions < 3) {
    throw std::invalid_argument("Use a known benchmark profile and at least three repetitions");
  }
  Eigen::setNbThreads(1);
  const std::filesystem::path directory(argv[1]);
  Outputs out{research::csv(directory, "benchmark_exact.csv"),
    research::csv(directory, "benchmark_randomized.csv"),
    research::csv(directory, "benchmark_products.csv")};
  out.exact << "regime,observations,p,q,repetitions,qr_ms,qr_min_ms,qr_max_ms,"
               "construct_ms,construct_min_ms,construct_max_ms,decomposition_ms,decomposition_min_ms,"
               "decomposition_max_ms,pipeline_ms,pipeline_min_ms,pipeline_max_ms,wachter_threshold_s,"
               "exact_selected,explicit_cross_bytes,shared_q_bytes\n";
  out.approximation << "regime,observations,p,q,algorithm,target_rank,oversampling,power_iterations,width,"
                       "repetitions,decomposition_ms,decomposition_min_ms,decomposition_max_ms,"
                       "pipeline_ms,pipeline_min_ms,pipeline_max_ms,max_abs_s_error,l2_s_error,"
                       "left_projection_distance,right_projection_distance,reconstruction_frobenius,"
                       "optimal_truncation_frobenius,reconstruction_ratio,selected,reference_prefix_selected,"
                       "reference_full_selected,prefix_agreement,full_rank_agreement,projected_matrix_bytes\n";
  out.products << "regime,observations,p,q,width,repetitions,prebuilt_product_ms,prebuilt_min_ms,prebuilt_max_ms,"
                  "construct_apply_ms,construct_apply_min_ms,construct_apply_max_ms,matrix_free_product_ms,"
                  "matrix_free_min_ms,matrix_free_max_ms,product_frobenius_error,cross_bytes,implicit_intermediate_bytes\n";

  auto metadata = research::csv(directory, "benchmark_environment.csv");
  metadata << "compiler,eigen,build_type,eigen_threads,seed,repetitions,profile\n"
           << '"' << SSD_COMPILER << "\"," << SSD_EIGEN_VERSION << ',' << SSD_BUILD_TYPE << ','
           << Eigen::nbThreads() << ',' << seed << ',' << repetitions << ',' << profile << '\n';
  for (Index p : {40, 80, 160, 320}) {
    runCase(p, false, repetitions, seed + 2 * p, out);
    runCase(p, true, repetitions, seed + 2 * p, out);
  }
  if (profile == "large") {
    runCase(640, false, repetitions, seed + 1280, out);
    runCase(640, true, repetitions, seed + 1280, out);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Computational benchmark failed: " << e.what() << '\n';
  return 1;
}
