# Spectral Signal Discovery

Spectral Signal Discovery is a reusable C++20 library for fitting and screening canonical correlation models. It studies when sample canonical directions recover a low-rank population relationship in high dimensions. The library uses Eigen and exposes the CMake target **ssd::ssd**.

## Method

The library implements covariance whitening and thin, pivoted QR. For centered panels, whitening and orthonormalizing produce the same singular spectrum.

$$
\sigma\left(S_{XX}^{-1/2}S_{XY}S_{YY}^{-1/2}\right)
=\sigma(Q_X^\top Q_Y).
$$

QR avoids forming covariance inverse square roots. The upper Wachter edge screens squared canonical correlations, and Gaussian simulations calibrate the largest correlation in finite samples. For controlled signals, the synthetic generator applies the innovation covariance root as a low-rank update. Randomized CCA can apply the cross-matrix to a sketch as $Q_X^\top(Q_Y\Omega)$ without forming it.

## Findings

- In four independent Gaussian designs, Wachter screening selected a direction in 8.75–15.0% of trials. The 5% Monte Carlo rule selected in 3.75–5.63%.
- With 241 observations, 38 and 28 features, and one population correlation of 0.60, Monte Carlo screening reduced mean predictor projector error from 1.28 at fixed rank two to 0.85. The oracle rank gave 0.84. Screening changes how many directions are kept. At a given rank the estimates are the same.
- In the largest spiked benchmark, full CCA took 311 ms and both rank-eight randomized fits took about 110 ms. The explicit method was faster in the prepared decomposition. The matrix-free fit avoids the cross-matrix allocation.
- In the secondary industry-volatility experiment, validation-selected rank improved on full CCA in all three holdouts. The per-industry autoregression had the lowest log-variance MSE in each.

## Use

Configure with CMake and Eigen:

~~~sh
cmake -S . -B .build/release -DCMAKE_BUILD_TYPE=Release
cmake --build .build/release
ctest --test-dir .build/release --output-on-failure
~~~

For panels with full column rank after centering and $p+q<T-1$:

~~~cpp
#include <ssd/cca.hpp>
#include <ssd/spectral.hpp>

auto fit = ssd::fitCcaQr(X, Y);
ssd::WachterLaw null_law(X.rows(), X.cols(), Y.cols());
auto selected = ssd::filterCca(fit.model, null_law.singularEdge());
auto scores = selected.transformX(X_new);
~~~

Open the [executed research notebook](notebooks/spectral_signal_discovery.ipynb) for the figures and comparisons. It runs from the committed aggregate results. Build, data and benchmark details are in the [reproduction notes](docs/reproducibility.md).

## References

[Hotelling (1936)](https://doi.org/10.1093/biomet/28.3-4.321) · [Johnstone (2008), Wachter law and the Jacobi ensemble](https://doi.org/10.1214/08-AOS605) · [Halko, Martinsson and Tropp (2011)](https://tropp.caltech.edu/papers/HMT11-Finding-Structure.pdf)
