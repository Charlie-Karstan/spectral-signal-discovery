# Reproducibility

## Volatility protocol

The input is the daily value-weighted 49-industry panel from the [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html), restricted to 1999–2025. The first observed session anchors successive disjoint five-session blocks. Discard the incomplete final block. Convert decimal simple returns to log returns and take the natural log of the block's mean squared log return, floored at $10^{-12}$ in variance units.

At the close of block $t$, the 98 predictors are the 49 current log variances and the 49 averages over blocks $t-3,\ldots,t$. The 49 targets are the log variances of block $t+1$. These are daily-data proxies with a HAR-inspired lag structure. [Corsi (2009)](https://doi.org/10.1093/jjfinec/nbp001)

| Train from 2000 through | Validation | Test |
| --- | --- | --- |
| 2009 | 2010–2012 | 2013–2016 |
| 2013 | 2014–2016 | 2017–2020 |
| 2017 | 2018–2020 | 2021–2025 |

An eligible row has its origin on or after the partition start and its target end before the next partition boundary. This drops targets that straddle a boundary. Feature windows can draw on earlier completed blocks. Fit means, directions and regressions once on each training window. Forecasts can use newly observed lagged volatility during validation and testing.

Compare the historical training mean, lag-one persistence, and one two-predictor OLS regression per industry with full CCA, Wachter-selected CCA, and reduced-rank CCA. Select reduced rank by validation MSE over $\{0,1,2,4,8,16,24,32\}$, preferring the smaller rank on a tie. Fit all CCA forecasts by regressing the original targets on retained predictor scores. Treat the Wachter rule as a diagnostic under serial dependence. Pool squared errors equally across held-out blocks and industries. Report MSE and $R^2_{\mathrm{OS}}=1-\mathrm{MSE}/\mathrm{MSE}_{\mathrm{training\ mean}}$.

## Build, run and plot

The library requires CMake 3.20+, a C++20 compiler and Eigen. The Python kernel reads the committed aggregate CSVs by default. From the repository root:

~~~sh
cmake -S . -B .build/release -DCMAKE_BUILD_TYPE=Release
cmake --build .build/release --parallel 3
ctest --test-dir .build/release --output-on-failure

.build/release/ssd_statistics .build/results default 1729 399 160 0.05
.build/release/ssd_benchmark .build/results default 5 411
python3 scripts/fetch_industries.py
.build/release/ssd_finance .build/data/industry_daily.csv .build/results

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PATH="$PWD/.venv/bin:$PATH" .venv/bin/jupyter nbconvert \
  --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 notebooks/spectral_signal_discovery.ipynb
~~~

Set the absolute path in SSD_RESULTS_DIR to read a fresh run. The saved figures use LaTeX Computer Modern. Set SSD_USE_TEX=1 to use a local TeX installation with type1cm and cm-super, or use the notebook's bundled Computer Modern default.

The archive is cached in .build/data/ and can be supplied with --archive PATH. The [provenance file](../results/reference/data_provenance.json) records the source, CRSP vintage and both SHA-256 digests. The upstream archive can change. Only aggregate experiment outputs are committed.

Use cmake --install .build/release --prefix PATH to install the library. Downstream CMake projects can add that prefix to CMAKE_PREFIX_PATH, call find_package(ssd CONFIG REQUIRED), and link ssd::ssd. The build directory also exposes the ssd::ssd alias.

## Simulation and timing

The search crosses T in {241, 481}, (p,q) in {(18,14), (38,28)}, ranks one and three, and spike correlations from 0.15 to 0.75 in steps of 0.15. Each signal condition has 160 replicates, with 160 additional independent null trials per shape. Each shape shares a separate 399-draw calibration. The fixed baseline always keeps two directions. The oracle keeps the true rank and uses the same estimated directions as the other methods. Projector distances are measured in the original coordinates and include rank mismatch. The same seeds reproduce the draws with the same C++ standard library implementation.

For the timings, T = 4p + 1 and q = 3p/4, with p in {40, 80, 160, 320}. The two cases use independent Gaussian panels or eight injected spikes. Both randomized methods use the same rank-eight sketches with 16 extra columns and zero or two power iterations. They are timed against full Jacobi SVD. Prepared decomposition starts with K for explicit methods and Q_X,Q_Y for the implicit one. Whole-fit timings include centering, QR, and recovery of directions and scores. Each stage is timed separately, so the medians are not additive. The product test uses width 24. Allocation estimates describe individual double-precision buffers rather than process peak memory.

Reference machine: Apple M1 MacBook Air, 8 GB RAM, arm64 macOS 27.2.1 (26B131). AppleClang 21.0.0.21000503, Eigen 5.0.1, Release flags -O3 -DNDEBUG, one Eigen thread. Each row reports the median and range of five repetitions after one warmup. Run timing separately from other experiments. Pass large as the profile for a larger optional case.

QR rejects rank deficiency at a relative pivot tolerance of 10^-10 by default. SPD inversion by negative powers rejects an eigenvalue at or below 10^-12 of the largest. Wachter and the Gaussian null calibration require p+q<T-1. Greater ratios can give forced sample roots of one even in independent panels.

## External CSV analysis

The CLI expects two comma-separated rectangular tables with one paired observation per row, in the same order. By default every row is numeric. Pass --header to treat the first row of both files as feature names. Fields are unquoted, can have surrounding whitespace, and must be nonempty. Use finite numbers and a period as the decimal separator. Omit date and ID columns. Centered panels must have full column rank and p + q < T - 1 for both selection rules.

--method accepts wachter (the default) or monte-carlo (399 Gaussian null draws, seed 1729, level 0.05). The Monte Carlo p-value tests the global reference null. Use --terminal for a short display and --report for a comma-separated list from the table. --output chooses the destination, which defaults to the current directory. Each requested file replaces the file of the same name there.

| Report | Files | Contents |
| --- | --- | --- |
| summary | summary.csv | Dimensions, rule, component count, threshold, retained rank, largest correlation, global Monte Carlo p-value, and fit time in milliseconds. Blank fields mean unavailable. Fit time excludes calibration and file writing. |
| spectrum | spectrum.csv | One-based component index, correlation and its square, strict threshold selection flag, and spectrum type. The CLI produces a full exact spectrum. External callers can label randomized spectra, with extent inferred from the number of supplied components. |
| directions | x_directions.csv, y_directions.csv | Coefficients in original feature coordinates for each estimated component. Rows use header names when provided. |
| scores | x_scores.csv, y_scores.csv | One-based observation indices and one score column per retained component. At rank zero, only the observation column is written. |

The reusable writer takes a descending spectrum and optional selection metadata. With a threshold it retains components strictly above that value. A missing threshold retains all supplied components. Provide the full fitted model for directions. For scores, pass each original panel through ReportPanel::observations together with the fitted model, or supply precomputed scores in spectrum order through ReportPanel::scores. The writer transforms only the retained components of panels whose scores are required and absent.
