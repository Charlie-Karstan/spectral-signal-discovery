#include "check.hpp"
#include "ssd/randomized.hpp"
#include "ssd/synthetics.hpp"

using namespace ssd;

int main() try {
    Matrix low_rank = Matrix::Zero(10, 7);
    low_rank.diagonal().head(3) << 6, 3, 1;
    const auto fit = randomizedSVD(low_rank, {3, 2, 1, 2024});
    check((fit.U * fit.s.asDiagonal() * fit.V.transpose()).isApprox(low_rank, 1e-12),
          "Exact recovery at known rank");
    check((fit.U.transpose() * fit.U).isApprox(Matrix::Identity(3, 3)), "Left orthonormality");
    check((fit.V.transpose() * fit.V).isApprox(Matrix::Identity(3, 3)), "Right orthonormality");
    rejects([&] { randomizedSVD(low_rank, {8}); }, "Invalid target rank");
    rejects([&] { randomizedSVD(low_rank, {3, -1}); }, "Invalid oversampling");

    const auto panels = syntheticPanels(70, 8, 6, (Vector(2) << 0.9, 0.8).finished(), 1212);
    const auto x = factorCcaPanel(panels.x);
    const auto y = factorCcaPanel(panels.y);
    const Matrix cross = x.q.transpose() * y.q;
    const Matrix forward_rhs = Matrix::Identity(6, 3);
    const Matrix reverse_rhs = Matrix::Identity(8, 3);
    check(ccaCrossMultiply(x.q, y.q, forward_rhs).isApprox(cross * forward_rhs), "K product");
    check(ccaCrossMultiply(y.q, x.q, reverse_rhs).isApprox(cross.transpose() * reverse_rhs), "K^T product");
    rejects([&] { ccaCrossMultiply(x.q, y.q, reverse_rhs); }, "Incompatible operand");

    const RandomizedOptions options{3, 2, 1, 334};
    const auto explicit_fit = randomizedSVD(cross, options);
    const auto implicit_fit = randomizedCcaSVD(x.q, y.q, options);
    check(explicit_fit.s.isApprox(implicit_fit.s, 1e-12), "Explicit and implicit approximations");
    near(projectionDistance(explicit_fit.U, implicit_fit.U), 0.0, 1e-11, "Left approximation space");
    near(projectionDistance(explicit_fit.V, implicit_fit.V), 0.0, 1e-11, "Right approximation space");
    const auto full = fitCcaQr(panels.x, panels.y);
    const auto truncated = fitCcaRandomized(panels.x, panels.y, {3, 40, 0, 2});
    check(truncated.model.correlations.isApprox(full.model.correlations.head(3), 1e-12),
          "Full sampled range yields exact leading spectrum");
    check(truncated.model.transformX(panels.x).isApprox(truncated.x_scores), "Randomized fitted directions");
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
