#include "ssd/linalg.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace ssd {
namespace {

constexpr double symmetry_tolerance = 1e-12;
constexpr double min_relative_eigenvalue = 1e-12;

}

Matrix centerColumns(const Matrix& X) {
  if (X.size() == 0) {
    throw std::invalid_argument("Centering requires a nonempty matrix");
  }

  if (!X.allFinite()) {
    throw std::invalid_argument("Input matrix contains nonfinite values");
  }

  Eigen::RowVectorXd mean = X.colwise().mean();

  return X.rowwise() - mean;
}

Matrix sampleCovariance(const Matrix& X) {
  if (X.rows() < 2) {
    throw std::invalid_argument("Covariance requires at least two observations");
  }

  Matrix Xc = centerColumns(X);
  return (Xc.transpose() * Xc) / static_cast<double>(X.rows() - 1);
}

Matrix sampleCrossCovariance(const Matrix& X, const Matrix& Y) {
  if (X.rows() != Y.rows()) {
    throw std::invalid_argument("Matrices must have equal numbers of observations");
  }

  if (X.rows() < 2) {
    throw std::invalid_argument("Cross-covariance requires at least two observations");
  }

  Matrix Xc = centerColumns(X);
  Matrix Yc = centerColumns(Y);

  return (Xc.transpose() * Yc) / static_cast<double>(X.rows() - 1);
}

Matrix symmetricPowerSPD(const Matrix& A, double exponent) {
  if (A.size() == 0) {
    throw std::invalid_argument("Matrix power requires a nonempty matrix");
  }
  if (A.rows() != A.cols()) {
    throw std::invalid_argument("Matrix power requires a square matrix");
  }
  if (!A.allFinite() || !std::isfinite(exponent)) {
    throw std::invalid_argument("Matrix and exponent must be finite");
  }
  if (!A.isApprox(A.transpose(), symmetry_tolerance)) {
    throw std::invalid_argument("Matrix must be symmetric");
  }

  Eigen::SelfAdjointEigenSolver<Matrix> solver(A);

  if (solver.info() != Eigen::Success) {
    throw std::runtime_error("Eigendecomposition failed");
  }

  const Vector& eigenvalues = solver.eigenvalues();
  const Matrix& Q = solver.eigenvectors();

  const double lambda_min = eigenvalues.minCoeff();
  const double lambda_max = eigenvalues.maxCoeff();

  if (lambda_min <= 0.0) {
    throw std::invalid_argument("Matrix must be positive definite");
  }

  if (exponent < 0.0 && lambda_min <= min_relative_eigenvalue * lambda_max) {
    throw std::invalid_argument("Matrix is too ill conditioned for negative powers");
  }

  Vector powered = eigenvalues.array().pow(exponent);
  if (!powered.allFinite()) {
    throw std::overflow_error("Matrix power exceeds the representable range");
  }

  return Q * powered.asDiagonal() * Q.transpose();
}

SVDResult thinSVD(const Matrix& A) {
  if (A.size() == 0 || !A.allFinite()) {
    throw std::invalid_argument("Thin SVD requires a nonempty finite matrix");
  }

  Eigen::JacobiSVD<Matrix> svd(A, Eigen::ComputeThinU | Eigen::ComputeThinV);
  if (svd.info() != Eigen::Success) {
    throw std::runtime_error("Singular value decomposition failed");
  }
  return {svd.matrixU(), svd.singularValues(), svd.matrixV()};
}

QRResult thinQR(const Matrix& A) {
  if (A.size() == 0) {
    throw std::invalid_argument("Input matrix cannot be empty");
  }
  if (!A.allFinite()) {
    throw std::invalid_argument("Input matrix contains nonfinite values");
  }
  if (A.rows() < A.cols()) {
    throw std::invalid_argument("Thin QR requires rows >= columns");
  }

  Eigen::HouseholderQR<Matrix> qr(A);

  Matrix Q = qr.householderQ() * Matrix::Identity(A.rows(), A.cols());

  Matrix R = qr.matrixQR().topRows(A.cols()).triangularView<Eigen::Upper>();

  return {std::move(Q), std::move(R)};
}

}
