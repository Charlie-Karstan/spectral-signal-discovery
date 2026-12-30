#include "check.hpp"
#include "ssd/cca.hpp"

#include <limits>

using namespace ssd;

int main() try {
    Matrix z(8, 4);
    z << 1, 1, 1, 1,
         1, 1,-1,-1,
         1,-1, 1,-1,
         1,-1,-1, 1,
        -1, 1, 1,-1,
        -1, 1,-1, 1,
        -1,-1, 1, 1,
        -1,-1,-1,-1;

    Matrix x(8, 2), y(8, 2);
    x.col(0) = z.col(0);
    x.col(1) = 2 * z.col(0) + 10 * z.col(1);
    y.col(0) = 0.8 * z.col(0) + 0.6 * z.col(2);
    y.col(1) = 0.3 * z.col(1) + std::sqrt(0.91) * z.col(3);
    x.array() += 25.0;
    y.array() -= 10.0;

    const auto qr = fitCcaQr(x, y);
    const auto white = fitCcaWhitening(x, y);
    const Vector expected = (Vector(2) << 0.8, 0.3).finished();
    check(qr.model.correlations.isApprox(expected, 1e-12), "Known CCA spectrum");
    check(white.model.correlations.isApprox(expected, 1e-12), "Whitening CCA spectrum");
    check(ccaSpectrum(x, y).isApprox(expected, 1e-12), "Values-only reference spectrum");
    check(qr.model.transformX(x).isApprox(qr.x_scores, 1e-12), "Pivoted X direction recovery");
    check(qr.model.transformY(y).isApprox(qr.y_scores, 1e-12), "Y direction recovery");
    check(sampleCovariance(qr.x_scores).isApprox(Matrix::Identity(2, 2), 1e-12),
          "Unit score covariance");
    check(sampleCrossCovariance(qr.x_scores, qr.y_scores).isApprox(expected.asDiagonal().toDenseMatrix(), 1e-12),
          "Matched score cross-covariance");
    Matrix new_x = x.topRows(3);
    new_x.array() += 4.0;
    check(qr.model.transformX(new_x).isApprox((new_x.rowwise() - qr.model.x_mean) * qr.model.x_directions),
          "Fixed training means on new observations");
    check(qr.model.transformX(Matrix(0, 2)).rows() == 0, "Empty prediction partition");
    const auto basis = factorCcaPanel(x);
    check((basis.q * basis.r).isApprox(centerColumns(x) * basis.permutation), "Pivoted factorization");

    rejects([&] { fitCcaQr(x, y.topRows(7)); }, "Mismatched observations");
    rejects([&] { fitCcaQr(x.topRows(2), y.topRows(2)); }, "Excess centered features");
    rejects([&] { qr.model.transformX(z); }, "Transform feature mismatch");
    x.col(1) = 2 * x.col(0);
    rejects([&] { fitCcaQr(x, y); }, "Rank deficient QR panel");
    rejects([&] { fitCcaWhitening(x, y); }, "Rank deficient whitening panel");
    x.col(1) += 1e-12 * z.col(1);
    rejects([&] { fitCcaQr(x, y); }, "Near-collinear panel");
    x(0, 0) = std::numeric_limits<double>::quiet_NaN();
    rejects([&] { fitCcaQr(x, y); }, "Nonfinite panel");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
