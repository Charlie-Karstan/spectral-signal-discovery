#include "check.hpp"
#include "ssd/linalg.hpp"

using ssd::Matrix;

int main() try {
  constexpr double tol = 1e-12;

  Matrix x(3, 2);
  x << 1, 2,
       2, 0,
       3, 4;

  Matrix y(3, 1);
  y << 1, 3, 2;

  Matrix centered(3, 2);
  centered << -1,  0,
               0, -2,
               1,  2;

  Matrix covariance(2, 2);
  covariance << 1, 1,
                1, 4;

  Matrix cross_covariance(2, 1);
  cross_covariance << 0.5, -1.0;

  check(ssd::centerColumns(x).isApprox(centered, tol), "Centering failed");
  check(ssd::sampleCovariance(x).isApprox(covariance, tol), "Covariance failed");
  check(ssd::sampleCrossCovariance(x, y).isApprox(cross_covariance, tol), "Cross-covariance failed");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
