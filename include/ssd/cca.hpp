#pragma once

#include "ssd/linalg.hpp"

namespace ssd {

struct CcaModel {
  Vector correlations;
  Matrix x_directions;
  Matrix y_directions;
  Eigen::RowVectorXd x_mean;
  Eigen::RowVectorXd y_mean;

  Matrix transformX(const Matrix& x) const;
  Matrix transformY(const Matrix& y) const;
};

struct CcaFit {
  CcaModel model;
  Matrix x_scores;
  Matrix y_scores;
};

struct CcaBasis {
  Matrix q;
  Matrix r;
  Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic> permutation;
  Eigen::RowVectorXd mean;
};

// Centered X times permutation equals q * r. Each panel must have full
// column rank. A relative pivot tolerance screens numerically singular panels.
CcaBasis factorCcaPanel(const Matrix& panel, double pivot_tolerance = 1e-10);
CcaFit fitCcaQr(const Matrix& x, const Matrix& y, double pivot_tolerance = 1e-10);
// Fit correlations and directions without forming training scores.
CcaModel fitCcaQrModel(const Matrix& x, const Matrix& y, double pivot_tolerance = 1e-10);
CcaFit fitCcaWhitening(const Matrix& x, const Matrix& y);
Vector ccaSpectrum(const Matrix& x, const Matrix& y, double pivot_tolerance = 1e-10);

// Map an SVD in the two QR bases to fitted feature directions and training scores.
CcaFit recoverCca(const CcaBasis& x, const CcaBasis& y, const SVDResult& svd);

} // namespace ssd
