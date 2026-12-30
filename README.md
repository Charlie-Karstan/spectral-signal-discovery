# Spectral Signal Discovery

Spectral Signal Discovery is a C++20 research library for distinguishing low-dimensional linear relationships from high-dimensional sampling noise. It compares exact canonical correlation analysis (CCA), asymptotic and finite-sample spectral selection, randomized low-rank approximation, and chronological industry-return forecasts. The numerical and statistical engine is in C++. The Python notebooks read its CSV outputs and render the results.

## Reproduce the research

Install CMake 3.20 or newer, a C++20 compiler, and Eigen with its CMake package. The reference run used Eigen 5.0.1 and AppleClang 21. Python 3.13 is the tested notebook environment. C++ builds and tests require only Eigen.

```sh
cmake -S . -B .build/release -DCMAKE_BUILD_TYPE=Release
cmake --build .build/release --parallel 3
ctest --test-dir .build/release --output-on-failure
.build/release/ssd_demo

.build/release/ssd_statistics .build/results default 1729 399 160 0.05
.build/release/ssd_benchmark .build/results default 5 411
python3 scripts/fetch_industries.py
.build/release/ssd_finance .build/data/industry_daily.csv .build/results 199 719 0.05

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PATH="$PWD/.venv/bin:$PATH" .venv/bin/jupyter nbconvert \
  --to notebook --execute --inplace --ExecutePreprocessor.timeout=120 notebooks/*.ipynb
```

Run the timing command on its own to limit interference from other processes. The default experiment runs took under a minute in total on the reference laptop, excluding the build, download, and notebook execution. For larger statistical repetitions and an extra shape, use `ssd_statistics .build/large-stat large`. Use `ssd_benchmark .build/large-bench large 7 411` to add a 640-predictor case. A different results directory can be passed to the notebooks through the `SSD_RESULTS_DIR` environment variable. `SSD_DATA_DIR` selects the provenance-file directory.

The ingestion script caches the source ZIP and accepts `--archive PATH` for an existing download and `--output PATH` for a different CSV destination. The source archive is revised over time. Compare its SHA-256 digest and the normalized CSV digest with the [reference provenance](results/reference/data_provenance.json) when reproducing the financial figures. C++ uses explicitly seeded streams. The C++ standard library implementations of Gaussian draws and shuffling can differ across platforms.

### Notebooks and result files

| Notebook | C++ outputs |
| --- | --- |
| [Gaussian null and controlled signals](notebooks/01_gaussian_null_and_signals.ipynb) | `selection.csv`, `null_spectrum.csv`, `null_maxima.csv`, `wachter_density.csv` |
| [Randomized SVD accuracy and runtime](notebooks/02_randomized_svd.ipynb) | `benchmark_exact.csv`, `benchmark_randomized.csv`, `benchmark_products.csv`, `benchmark_environment.csv` |
| [Chronological industry-return forecasts](notebooks/03_industry_returns.ipynb) | `finance_metrics.csv`, `finance_components.csv`, `finance_industries.csv`, `finance_splits.csv` |

The notebooks include their executed plots and tables. [Reference CSVs](results/reference/) preserve the benchmark, simulation, and financial summaries. Raw market inputs and regenerable run output live under `.build/`.

The notebook setup cell resets Matplotlib to its default style and prints which font renderer it found. Figures use LaTeX Computer Modern when a TeX installation with `type1cm` and `cm-super` is available, with Matplotlib's bundled Computer Modern as a fallback.

## Methodology

### Exact CCA and fitted transformations

For centered panels with $T$ paired rows, covariance whitening factors $S_{xx}^{-1/2}S_{xy}S_{yy}^{-1/2}$. The primary exact implementation instead uses column-pivoted QR on each panel, $X_cP_x=Q_xR_x$ and $Y_cP_y=Q_yR_y$. The two formulations have identical singular values in exact arithmetic. Given $Q_x^\top Q_y=U\operatorname{diag}(s)V^\top$, the predictor directions are $\sqrt{T-1}\,P_xR_x^{-1}U$. The implementation obtains them through triangular solves, with the corresponding calculation for the response. Training score columns have unit sample variance. Fitted transformations always subtract the training means.

Unregularized CCA requires $0<p,q<T$ and full column rank in each centered panel. The QR model screens relative pivots at a configurable tolerance of $10^{-10}$ by default. This is a numerical rank check. Covariance whitening applies a stricter SPD eigenvalue cutoff for negative matrix powers because forming covariance matrices squares the condition number. When $p+q>T-1$, geometric intersections force unit sample correlations and limit their inferential value. The Wachter and Gaussian calibration routines cover the strict $p+q<T-1$ regime.

### Selection and recovery

With $c_x=p/(T-1)$ and $c_y=q/(T-1)$, the Wachter law gives the limiting bulk for **squared** canonical correlations $\lambda=s^2$. The upper edge is

$$
\lambda_+=c_x+c_y-2c_xc_y+2\sqrt{c_xc_y(1-c_x)(1-c_y)}.
$$

Hard screening retains only $s>\sqrt{\lambda_+}$. Matched Gaussian Monte Carlo instead simulates the *largest unsquared* sample correlation. The plus-one test counts simulated maxima greater than or equal to the observed maximum. The corresponding strict order-statistic threshold gives the same global decision, including ties. Both the threshold and p-value address the complete reference null. Selected components under alternatives can include noise.

The synthetic generator sets $A=U_0\operatorname{diag}(\rho)V_0^\top$ and $Y=XA+E(I-A^\top A)^{1/2}$ for independent Gaussian $X,E$. Its marginal population covariances are identity and the cross-covariance is $A$. The default sweep crosses two observation counts, two dimension pairs, two nonzero signal ranks and five spike strengths, plus independent null trials. It reports detections, excess rank, rank error, strength error, and projector distances between selected and true feature subspaces. Projector distances are invariant to signs and basis choice and account for unequal ranks. Evaluation repetitions share a calibration within each shape, so the plotted Wilson intervals are conditional on that calibration.

### Randomized approximation and benchmark protocol

The randomized range finder samples $K\Omega$ with configurable rank, oversampling and reorthogonalized power iterations. With $K=Q_x^\top Q_y$ the matrix-free path applies $K$ and $K^\top$ by multiplying through the two QR bases, and decomposes only the projected matrix. The exact reference uses full thin Eigen Jacobi SVD. The benchmark includes an explicit randomized path with the same sketch and settings for a like-for-like comparison.

The benchmark records separate QR, cross-matrix construction, prepared decomposition and whole-fit timings. It reports medians and ranges from five repetitions after one warmup, with one Eigen thread and fixed input and sketch seeds. It exports leading singular-value errors, left and right projector distances, residual error relative to exact rank-$k$ truncation and agreement with exact Wachter selections. The product benchmark also compares reusing a prebuilt cross-matrix against constructing it for a single product. Memory columns give theoretical sizes for individual double-precision buffers.

### Financial design

The source is the [Kenneth R. French Data Library daily 49-industry portfolios](https://mba.tuck.dartmouth.edu/pages/Faculty/ken.french/Data_Library/det_49_ind_port.html), using the first, value-weighted table. The reference archive is the October 2026 CRSP vintage. The input spans 1999–2025, including history for lookbacks, and contains 6,791 daily sessions. Ingestion converts percentage returns to decimals and rejects invalid or missing daily observations in the research sample. All features are computed in C++ from daily log returns.

The predictor panel stacks 49 current-session log returns, 49 trailing five-session log return sums and 49 trailing 20-session root mean square log returns. The target panel consists of 49 log-return sums from the next five sessions. Target intervals must finish strictly before each partition's right boundary. The training start is January 2000, with expanding windows.

| Training through | Validation | Test |
| --- | --- | --- |
| 2009 | 2010–2012 | 2013–2016 |
| 2013 | 2014–2016 | 2017–2020 |
| 2017 | 2018–2020 | 2021–2025 |

The training mean forecasts each outcome from its training-period average. CCA forecasts regress original outcomes on retained training predictor scores. Using every canonical predictor score recovers ordinary least squares for these full-column-rank panels. The ridge baseline standardizes predictors using training moments and selects its penalty from `{0.001, 0.01, 0.1, 1, 10, 100}` on validation MSE. All reported pairs of holdout scores use fixed training directions. Forecast comparisons use the same held-out observations and pooled MSE and out-of-sample $R^2$ against the training mean. Per-industry MSE, $R^2$ and forecast correlations are exported as well.

Gaussian calibration assumes independent Gaussian rows and is a reference diagnostic for market data. A second calibration circularly shifts all training outcomes together, using distinct uniformly sampled nonidentity rotations. It preserves the sequence and cross-sectional outcome covariance up to the circular seam. The associated p-values have a randomization interpretation under cyclic-shift exchangeability. Nonstationarity, overlapping horizons and regime changes make that assumption questionable. Reported financial forecast errors are descriptive because adjacent errors can be dependent. The data are revised histories and may have publication delays relative to the forecast origin.

## Reference findings

- **Gaussian null.** Across four shapes with 160 independent null trials each, Wachter screening selected a component 8.75–15.0% of the time. The nominal 5% Monte Carlo procedure selected 3.75–5.63%. At $T=241$, $p=38$, $q=28$, global Monte Carlo detection for a rank-one spike rose from 8.1% at $\rho=0.30$ to 94.4% at $\rho=0.60$. Subspace recovery remained imperfect, and high global detection could coexist with underestimating rank.
- **Computation.** At $T=1{,}281$, $p=320$, $q=240$ with eight spikes, the rank-eight, 16-oversample, two-power-pass run retained the same eight Wachter selections as full SVD. The maximum leading singular-value error was 0.043 and the reconstruction residual was 1.004 times the optimal rank-eight residual. The comparable crowded Gaussian-bulk run still had a left projector distance of 2.65. Whole-fit medians were 175.0 ms for full CCA, 64.2 ms for explicit randomized CCA and 64.9 ms for matrix-free randomized CCA. With a prebuilt cross-matrix, the prepared explicit randomized decomposition took 1.4 ms versus 6.2 ms for the matrix-free decomposition.
- **Industry returns.** Panel shifts retained 3–4 components across the three training windows, compared with 32–33 for Gaussian screening by simulation. The most recent test period produced $R^2=-38.43\%$ for unfiltered CCA, $-33.75\%$ for Wachter and Gaussian Monte Carlo, $-3.38\%$ for panel-shift screening, and $+0.11\%$ for ridge. The frozen training mean beat all CCA forecasts in all three windows. The small ridge gain in the latest period is descriptive. These results pertain to this archive, feature set, horizon and evaluation protocol.

## Library layout and integration

| Path | Role |
| --- | --- |
| `include/ssd/`, `src/` | Linear algebra, CCA, Wachter filtering, null simulation, controlled signals, randomized SVD and finance |
| `apps/` | Demo, statistical experiment and financial evaluation CLIs |
| `benchmarks/` | Release computational benchmark |
| `tests/` | Six CTest suites for numerical, statistical and chronological correctness |
| `scripts/` | Public data ingestion and provenance recording |
| `notebooks/`, `results/reference/` | Executed presentation and reference summary tables |

Install the library to a local prefix with `cmake --install .build/release --prefix "$PWD/.build/install"`. Pass that prefix in `CMAKE_PREFIX_PATH` when configuring another CMake project. Use `find_package(ssd CONFIG REQUIRED)` and link to `ssd::ssd`.

```cpp
#include <ssd/cca.hpp>
#include <ssd/spectral.hpp>
#include <ssd/synthetics.hpp>

int main() {
    const auto sample = ssd::syntheticPanels(
        241, 38, 28, ssd::Vector::Constant(1, 0.75), 71);
    const auto fit = ssd::fitCcaQr(sample.x, sample.y);
    const ssd::WachterLaw null_law(sample.x.rows(), sample.x.cols(), sample.y.cols());
    const auto model = ssd::filterCca(fit.model, null_law.singularEdge());
    const auto selected_scores = model.transformX(sample.x.topRows(3));
    return selected_scores.rows() == 3 ? 0 : 1;
}
```

The test suites cover analytical relationships, rank and input validation, strict filtering, seeded calibration and simulations, approximation accuracy, and outcome-window purging. To repeat the AddressSanitizer and UndefinedBehaviorSanitizer run with Clang or GCC:

```sh
cmake -S . -B .build/sanitized -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS="-g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=address,undefined"
cmake --build .build/sanitized --parallel 2
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
  ctest --test-dir .build/sanitized --output-on-failure
```

## References

- Hotelling (1936), [Relations Between Two Sets of Variates](https://doi.org/10.1093/biomet/28.3-4.321).
- Wachter (1980), *The Limiting Empirical Measure of Multiple Discriminant Ratios*, Annals of Statistics 8(5), 937–957. Johnstone (2008) gives the canonical correlation parameterization in [Multivariate Analysis and Jacobi Ensembles](https://doi.org/10.1214/08-AOS605).
- Bao, Hu, Pan, and Zhou (2019), [Canonical Correlation Coefficients of High-Dimensional Gaussian Vectors](https://doi.org/10.1214/18-AOS1704).
- Phipson and Smyth (2010), [Permutation P-values Should Never Be Zero](https://arxiv.org/abs/1603.05766).
- Halko, Martinsson, and Tropp (2011), [Finding Structure with Randomness](https://tropp.caltech.edu/papers/HMT11-Finding-Structure.pdf).
