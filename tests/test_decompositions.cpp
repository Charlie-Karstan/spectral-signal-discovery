#include "check.hpp"
#include "ssd/linalg.hpp"

using ssd::Matrix;
using ssd::Vector;

int main() try {
  constexpr double tol = 1e-10;

  Matrix spd(2, 2);
  spd << 5, 4,
         4, 5;

  Matrix root(2, 2);
  root << 2, 1,
          1, 2;

  Matrix inverse_root(2, 2);
  inverse_root <<  2, -1,
                  -1,  2;
  inverse_root /= 3.0;

  check(ssd::symmetricPowerSPD(spd, 0.5).isApprox(root, tol), "Matrix square root failed");
  check(ssd::symmetricPowerSPD(spd, -0.5).isApprox(inverse_root, tol), "Inverse square root failed");

  Matrix x(3, 2);
  x << 1, 0,
       1, 1,
       0, 1;

  const auto qr = ssd::thinQR(x);
  check((qr.Q * qr.R).isApprox(x, tol), "QR reconstruction failed");
  check((qr.Q.transpose() * qr.Q).isApprox(Matrix::Identity(2, 2), tol), "QR orthonormality failed");

  Matrix diagonal(3, 2);
  diagonal << 3, 0,
              0, 2,
              0, 0;

  const auto svd = ssd::thinSVD(diagonal);
  Vector singular_values(2);
  singular_values << 3, 2;

  const Matrix reconstructed = svd.U * svd.s.asDiagonal() * svd.V.transpose();
  check(svd.s.isApprox(singular_values, tol), "Singular values incorrect");
  check(reconstructed.isApprox(diagonal, tol), "SVD reconstruction failed");
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
