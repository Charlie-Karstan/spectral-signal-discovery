# Spectral Signal Discovery

Spectral Signal Discovery is a modular C++20 library for estimating and selecting canonical relationships between high-dimensional data panels. The central research problem is distinguishing low-rank population dependence from correlations induced by finite-sample estimation noise.

The project investigates how reliably latent relationships can be recovered across dimensionality and signal-strength regimes, and whether their estimation can be accelerated by exploiting low-rank matrix structure.

Run `.build/release/ssd_analyze X.csv Y.csv --terminal` for a summary of two row-aligned numeric CSVs. Add `--header` if both files have headers, or see [how to export CSV reports](#analyse-your-own-data).

## Mathematical framework

### Canonical correlation analysis

Given centred data panels $X_c\in\mathbb{R}^{T\times p}$ and $Y_c\in\mathbb{R}^{T\times q}$, canonical correlation analysis identifies linear combinations of their variables with maximal cross-panel correlation:

$$
\max_{a,b}\quad a^\top S_{XY}b
\qquad \text{s.t.}\qquad
a^\top S_{XX}a=b^\top S_{YY}b=1.
$$

Covariance whitening reduces this constrained optimisation problem to a singular value decomposition:

$$
K=S_{XX}^{-1/2}S_{XY}S_{YY}^{-1/2}
=U\operatorname{diag}(s_i)V^\top.
$$

The singular values $s_i$ are the sample canonical correlations.

An equivalent numerical formulation follows from the column-pivoted QR factorisations

$$
X_cP_X=Q_XR_X,\qquad Y_cP_Y=Q_YR_Y,
$$

which yield

$$
\sigma(K)=\sigma(Q_X^\top Q_Y).
$$

The QR formulation avoids constructing covariance inverse square roots and the associated amplification of numerical conditioning problems.

### Random matrix theory and spectral selection

Even independent high-dimensional panels exhibit nonzero sample canonical correlations. Under the independent Gaussian null, the Wachter law characterises the limiting distribution of their squared singular values.

Let $c_X=p/(T-1)$ and $c_Y=q/(T-1)$, with $c_X+c_Y<1$. The upper spectral edge is

$$
\lambda_+=
c_X+c_Y-2c_Xc_Y+
2\sqrt{c_Xc_Y(1-c_X)(1-c_Y)}.
$$

This motivates retaining only canonical components satisfying

$$
s_i>\sqrt{\lambda_+}.
$$

Finite-sample Monte Carlo calibration supplements the asymptotic threshold using the distribution of the largest sample canonical correlation under independence.

### Controlled signal recovery

To evaluate recovery against known population relationships, synthetic panels are constructed from

$$
A=U_0DV_0^\top,\qquad
Y=XA+E(I-A^\top A)^{1/2},
$$

where $X$ and $E$ are independent standard Gaussian matrices, $U_0,V_0$ have orthonormal columns and $D$ contains the prescribed population canonical correlations.

Exploiting the low-rank structure of $A$ gives the equivalent formulation

$$
Y=E+
\left[XU_0D+EV_0\left(\sqrt{I-D^2}-I\right)\right]V_0^\top.
$$

The resulting implementation avoids constructing and decomposing the full innovation covariance matrix. Since $D$ is diagonal, the matrix square root reduces to element-wise operations on the injected correlations.

### Randomized low-rank approximation

When only the leading canonical components are required, randomized SVD approximates their subspace from a Gaussian sketch $\Omega$.

Rather than explicitly constructing $K_Q=Q_X^\top Q_Y$, the matrix-free implementation evaluates

$$
K_Q\Omega=Q_X^\top(Q_Y\Omega).
$$

The resulting low-dimensional basis $Z=\operatorname{orth}(K_Q\Omega)$ gives

$$
K_Q\approx ZZ^\top K_Q,
$$

reducing the subsequent decomposition to a smaller projected matrix. Its computational advantage depends on the panel dimensions, approximation rank and spectral separation.

## Findings

| Experiment | Result |
| --- | --- |
| Null calibration | Across four Gaussian designs, Wachter screening selected at least one component in 8.75–15.0% of independent trials, compared with 3.75–5.63% under Monte Carlo calibration at a nominal 5% level. |
| Latent signal recovery | With $(T,p,q)=(241,38,28)$ and one injected population relationship at $\rho=0.60$, Monte Carlo screening reduced mean predictor projector error from 1.28 at fixed rank two to 0.85, approaching the oracle-rank benchmark of 0.84. |
| Computational efficiency | In the largest spiked benchmark, randomized CCA reduced end-to-end runtime from 311 ms to approximately 110 ms, yielding a **2.8× speedup** over full CCA. |

Spectral filtering improves rank selection rather than the estimation of individual canonical directions at a fixed rank. Explicit randomized SVD was faster than its matrix-free counterpart in the prepared decomposition, while the latter avoids allocating the full cross-matrix.

### Financial application

The library is additionally evaluated on cross-industry volatility forecasting using the Kenneth French 49-industry portfolios.

Validation-selected reduced-rank CCA improved upon unrestricted CCA across all three chronological holdouts. However, the per-industry autoregressive benchmark achieved the lowest log-variance forecasting error in each period.

## Library interface

The numerical engine is implemented in C++20 with Eigen and exposes reusable modules for linear algebra, CCA, spectral selection, statistical calibration and randomized SVD.

For paired training panels $X,Y$ and new observations:

```cpp
#include <ssd/cca.hpp>
#include <ssd/spectral.hpp>

auto fit = ssd::fitCcaQr(X, Y);

ssd::WachterLaw nullLaw(X.rows(), X.cols(), Y.cols());
auto selected = ssd::filterCca(fit.model, nullLaw.singularEdge());

auto scores = selected.transformX(X_new);
```

Install the library to a local prefix.

~~~sh
cmake --install .build/release --prefix "$PWD/.build/install"
~~~

Set `CMAKE_PREFIX_PATH` to that installation prefix when configuring the downstream project. In its CMakeLists.txt:

~~~cmake
find_package(ssd CONFIG REQUIRED)
target_link_libraries(my_project PRIVATE ssd::ssd)
~~~

## Build and reproduction

Requires C++20, CMake and Eigen.

```sh
cmake -S . -B .build/release -DCMAKE_BUILD_TYPE=Release
cmake --build .build/release
ctest --test-dir .build/release --output-on-failure
```

The [research notebook](notebooks/spectral_signal_discovery.ipynb) contains the executed experiments, figures and benchmark comparisons.

Detailed experimental specifications and reproduction commands are available in the [reproduction notes](docs/reproducibility.md).

## Analyse your own data

Pass two numeric CSVs with observations in the same row order. Use the optional header flag if both files begin with feature names.

~~~sh
.build/release/ssd_analyze X.csv Y.csv
.build/release/ssd_analyze X.csv Y.csv --header --method monte-carlo \
  --report summary,spectrum --output results/run1 --terminal
~~~

CSV and terminal output are opt-in. The report names are summary, spectrum, directions, and scores. Direction matrices contain all estimated canonical components. Score matrices contain only the retained components. See the [input and output conventions](docs/reproducibility.md#external-csv-analysis) for the corresponding filenames.

From an external C++ project linked to `ssd::ssd`, call the writer with an already fitted model and threshold:

~~~cpp
#include <ssd/report.hpp>
#include <ssd/spectral.hpp>

const auto model = ssd::fitCcaQrModel(X, Y);
const ssd::WachterLaw nullLaw(X.rows(), X.cols(), Y.cols());

ssd::ReportData data{model.correlations, X.rows(), {X.cols()}, {Y.cols()}};
data.method = ssd::SelectionMethod::wachter;
data.threshold = nullLaw.singularEdge();
data.model = &model;
ssd::writeReport("results/run1", data, {.summary = true, .directions = true});
~~~

## References

- Hotelling (1936), [Relations Between Two Sets of Variates](https://doi.org/10.1093/biomet/28.3-4.321).
- Johnstone (2008), [Multivariate Analysis and Jacobi Ensembles](https://doi.org/10.1214/08-AOS605).
- Halko, Martinsson and Tropp (2011), [Finding Structure with Randomness](https://tropp.caltech.edu/papers/HMT11-Finding-Structure.pdf).
