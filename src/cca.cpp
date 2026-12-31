#include "ssd/cca.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace ssd {
namespace {

void validatePanel(const Matrix& panel) {
  if (panel.rows() < 2 || panel.cols() == 0 || panel.cols() >= panel.rows() || !panel.allFinite()) {
    throw std::invalid_argument("CCA panels must be finite with 0 < features < observations");
  }
}

void validatePair(const Matrix& x, const Matrix& y) {
  if (x.rows() != y.rows()) {
    throw std::invalid_argument("CCA panels must have equal observations");
  }
}

bool validBasisDimensions(const CcaBasis& basis) {
  const auto cols = basis.q.cols();
  return cols > 0 && basis.q.rows() > cols
      && basis.r.rows() == cols && basis.r.cols() == cols
      && basis.permutation.size() == cols && basis.mean.size() == cols;
}

Matrix transform(const Matrix& panel, const Eigen::RowVectorXd& mean, const Matrix& directions) {
  if (panel.cols() != mean.size() || !panel.allFinite()) {
    throw std::invalid_argument("Transform requires the fitted feature count and finite data");
  }
  Matrix scores = (panel.rowwise() - mean) * directions;
  if (!scores.allFinite()) {
    throw std::overflow_error("CCA scores exceed the representable range");
  }
  return scores;
}

Vector clampCorrelations(const Vector& values) {
  // Whitening can put a unit correlation just above one.
  constexpr double upper_slack = 1e-7;
  constexpr double lower_slack = 1e-10;
  if (!values.allFinite() || values.minCoeff() < -lower_slack || values.maxCoeff() > 1.0 + upper_slack) {
    throw std::runtime_error("Canonical correlations fall outside the numerical tolerance");
  }
  return values.cwiseMax(0.0).cwiseMin(1.0);
}

}

Matrix CcaModel::transformX(const Matrix& x) const {
  return transform(x, x_mean, x_directions);
}

Matrix CcaModel::transformY(const Matrix& y) const {
  return transform(y, y_mean, y_directions);
}

CcaBasis factorCcaPanel(const Matrix& panel, double pivot_tolerance) {
  validatePanel(panel);
  if (!std::isfinite(pivot_tolerance) || pivot_tolerance <= 0.0 || pivot_tolerance >= 1.0) {
    throw std::invalid_argument("CCA pivot tolerance must be between zero and one");
  }

  Eigen::RowVectorXd mean = panel.colwise().mean();
  Matrix centered = panel.rowwise() - mean;
  const double scale = centered.cwiseAbs().maxCoeff();
  if (!std::isfinite(scale) || scale == 0.0) {
    throw std::invalid_argument("CCA panel could not be centered or has zero variance");
  }
  // Factor at a safe scale, then restore R to the original units.
  centered /= scale;

  Eigen::ColPivHouseholderQR<Matrix> qr(centered);
  qr.setThreshold(pivot_tolerance);
  if (qr.rank() != panel.cols()) {
    throw std::invalid_argument("CCA panel is rank deficient at the requested pivot tolerance");
  }

  Matrix q = qr.householderQ() * Matrix::Identity(panel.rows(), panel.cols());
  Matrix r = qr.matrixR().topRows(panel.cols()).triangularView<Eigen::Upper>();
  r *= scale;
  if (!r.allFinite() || (r.diagonal().array() == 0.0).any()) {
    throw std::invalid_argument("CCA triangular factor exceeds the representable range");
  }
  return {std::move(q), std::move(r), qr.colsPermutation(), std::move(mean)};
}

namespace {

CcaFit recover(const CcaBasis& x, const CcaBasis& y, const SVDResult& svd, bool scores) {
  const auto rank = svd.s.size();
  const bool aligned_bases = validBasisDimensions(x) && validBasisDimensions(y)
                          && x.q.rows() == y.q.rows();
  const bool matching_svd = rank > 0 && rank <= std::min(x.q.cols(), y.q.cols())
                         && svd.U.rows() == x.q.cols() && svd.V.rows() == y.q.cols()
                         && svd.U.cols() == rank && svd.V.cols() == rank;
  if (!aligned_bases || !matching_svd) {
    throw std::invalid_argument("Incompatible QR bases or canonical decomposition");
  }

  const double score_scale = std::sqrt(static_cast<double>(x.q.rows() - 1));
  // Undo the column pivots after solving R a = sqrt(T - 1) U.
  const Matrix pivoted_x = x.r.triangularView<Eigen::Upper>().solve(score_scale * svd.U);
  const Matrix pivoted_y = y.r.triangularView<Eigen::Upper>().solve(score_scale * svd.V);
  if (!pivoted_x.allFinite() || !pivoted_y.allFinite()) {
    throw std::runtime_error("CCA triangular solve produced nonfinite directions");
  }

  CcaModel model{clampCorrelations(svd.s), x.permutation * pivoted_x, y.permutation * pivoted_y,
                 x.mean, y.mean};
  if (!scores) {
    return {std::move(model), {}, {}};
  }
  return {std::move(model), score_scale * (x.q * svd.U), score_scale * (y.q * svd.V)};
}

CcaFit fitQr(const Matrix& x, const Matrix& y, double pivot_tolerance, bool scores) {
  validatePair(x, y);
  const auto bx = factorCcaPanel(x, pivot_tolerance);
  const auto by = factorCcaPanel(y, pivot_tolerance);
  const Matrix cross = bx.q.transpose() * by.q;
  const auto svd = thinSVD(cross);
  return recover(bx, by, svd, scores);
}

}

CcaFit recoverCca(const CcaBasis& x, const CcaBasis& y, const SVDResult& svd) {
  return recover(x, y, svd, true);
}

CcaFit fitCcaQr(const Matrix& x, const Matrix& y, double pivot_tolerance) {
  return fitQr(x, y, pivot_tolerance, true);
}

CcaModel fitCcaQrModel(const Matrix& x, const Matrix& y, double pivot_tolerance) {
  return fitQr(x, y, pivot_tolerance, false).model;
}

Vector ccaSpectrum(const Matrix& x, const Matrix& y, double pivot_tolerance) {
  validatePair(x, y);
  const auto bx = factorCcaPanel(x, pivot_tolerance);
  const auto by = factorCcaPanel(y, pivot_tolerance);
  const Matrix cross = bx.q.transpose() * by.q;
  Eigen::JacobiSVD<Matrix> svd(cross);
  if (svd.info() != Eigen::Success) {
    throw std::runtime_error("Canonical spectrum decomposition failed");
  }
  return clampCorrelations(svd.singularValues());
}

CcaFit fitCcaWhitening(const Matrix& x, const Matrix& y) {
  validatePair(x, y);
  validatePanel(x);
  validatePanel(y);
  const Eigen::RowVectorXd x_mean = x.colwise().mean();
  const Eigen::RowVectorXd y_mean = y.colwise().mean();
  const double scale = std::sqrt(static_cast<double>(x.rows() - 1));
  const Matrix xc = (x.rowwise() - x_mean) / scale;
  const Matrix yc = (y.rowwise() - y_mean) / scale;

  // The whitened panels and the QR bases are related by orthogonal rotations.
  const Matrix wx = symmetricPowerSPD(xc.transpose() * xc, -0.5);
  const Matrix wy = symmetricPowerSPD(yc.transpose() * yc, -0.5);
  const SVDResult svd = thinSVD((xc * wx).transpose() * (yc * wy));
  CcaModel model{clampCorrelations(svd.s), wx * svd.U, wy * svd.V, x_mean, y_mean};
  Matrix xs = model.transformX(x);
  Matrix ys = model.transformY(y);
  return {std::move(model), std::move(xs), std::move(ys)};
}

}
