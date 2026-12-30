#pragma once

#include <Eigen/Dense>

namespace ssd {
using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

Matrix centerColumns(const Matrix& X);

Matrix sampleCovariance(const Matrix& X);

Matrix sampleCrossCovariance(const Matrix& X, const Matrix& Y);

struct QRResult {
  Matrix Q;
  Matrix R;
};

struct SVDResult {
  Matrix U;
  Vector s;
  Matrix V;
};

Matrix symmetricPowerSPD(const Matrix& A, double exponent);

QRResult thinQR(const Matrix& A);

SVDResult thinSVD(const Matrix& A);

} // namespace ssd


