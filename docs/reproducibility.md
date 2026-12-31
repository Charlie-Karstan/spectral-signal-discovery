# Reproducibility

Run these commands from the repository root.

## Reproduce the experiments

**Use the committed results.** The notebook reads `results/reference/` by default. This workflow needs Python and the notebook dependencies, with no C++ build or market-data download.

~~~sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
env -u SSD_RESULTS_DIR PATH="$PWD/.venv/bin:$PATH" \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=180 notebooks/spectral_signal_discovery.ipynb
~~~

**Regenerate the results.** Build with CMake 3.20+, a C++20 compiler and Eigen. Run the benchmark separately from other workloads, and point the notebook at the new output directory.

~~~sh
cmake -S . -B .build/release -DCMAKE_BUILD_TYPE=Release
cmake --build .build/release --parallel 3
ctest --test-dir .build/release `--output`-on-failure

.build/release/ssd_statistics .build/results default 1729 399 160 0.05
.build/release/ssd_benchmark .build/results default 5 411
python3 scripts/fetch_industries.py
.build/release/ssd_finance `.build/data/`industry_daily.csv .build/results

SSD_RESULTS_DIR="$PWD/.build/results" PATH="$PWD/.venv/bin:$PATH" \
  .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=180 notebooks/spectral_signal_discovery.ipynb
~~~

The notebook defaults to bundled Computer Modern. Set `SSD_USE_TEX=1` for the saved figures' LaTeX renderer, which requires `type1cm` and `cm-super`.

## Controlled simulation

Cross $T\in\{241,481\}$, $(p,q)\in\{(18,14),(38,28)\}$, true ranks one and three, and spike correlations from 0.15 to 0.75 in steps of 0.15. Run 160 replicates per signal condition and 160 independent null trials per shape. Each shape has a shared 399-draw Gaussian calibration at level 0.05. The fixed baseline retains two components. The oracle uses the true rank and the same estimated directions as the other methods. Projector distances use original feature coordinates and include rank mismatch. Seeds reproduce draws with the same C++ standard library implementation. The Wachter and Gaussian calibration designs require $p+q<T-1$.

## Computational benchmark

Set $T=4p+1$ and $q=3p/4$ for $p\in\{40,80,160,320\}$. Use independent Gaussian panels or eight injected spikes. Compare full Jacobi SVD with explicit and matrix-free randomized fits using identical rank-eight sketches, 16 extra columns and zero or two power iterations. Report the median and range of five repetitions after one warmup. The prepared timing starts from the cross-matrix or the two QR bases. The whole-fit timing includes centering, QR and recovery of directions and scores. The stages are timed independently. The product test uses width 24. Allocation estimates count individual double-precision buffers. Pass `large` as the profile to add the optional `large`r case.

## Financial evaluation

Use daily value-weighted returns for 49 industries from 1999–2025. Starting at the first session, divide log returns into disjoint five-session blocks and discard the incomplete tail. Take the log of mean squared returns floored at $10^{-12}$. Use the current log variance and the trailing four-block mean for each industry to predict next-block log variance. [Corsi (2009)](https://doi.org/10.1093/jjfinec/nbp001)

| Train since 2000 through | Validation | Test |
| --- | --- | --- |
| 2009 | 2010–2012 | 2013–2016 |
| 2013 | 2014–2016 | 2017–2020 |
| 2017 | 2018–2020 | 2021–2025 |

Keep origins within each partition and target ends strictly before its right boundary. Features use completed blocks, including history before the partition. Fit on training data. Compare historical mean, persistence, two-predictor own-industry OLS, full CCA, Wachter CCA and validation-selected CCA. Choose rank by validation MSE over $\{0,1,2,4,8,16,24,32\}$, taking the smaller rank on a tie. Report pooled block-by-industry MSE and $R^2_{\mathrm{OS}}$ relative to the training mean. Treat the Wachter rule as a diagnostic under serial dependence.

## Reference environment and provenance

Apple M1 MacBook Air, 8 GB RAM, arm64 macOS 27.2.1 (26B131), AppleClang 21.0.0.21000503, Eigen 5.0.1, Release flags `-O3 -DNDEBUG` and one Eigen thread. Default relative cutoffs are $10^{-10}$ for QR pivots and $10^{-12}$ for eigenvalues in negative SPD powers.

The [Kenneth French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_49_ind_port.html) archive is cached in `.build/data/` or supplied via `--archive PATH`. The [provenance metadata](../`results/reference/`data_provenance.json) records the source, CRSP vintage and both SHA-256 digests. Upstream data can change. Committed results are aggregates.

## External CSV analysis

Use aligned, rectangular, unquoted CSVs with finite numeric fields and a decimal point. Omit date and ID columns. Use `--header` for feature names in both files. Centered panels must have full column rank and $p+q<T-1$. Select `wachter` (default) or `monte-carlo` (399 draws, seed 1729, level 0.05). The Monte Carlo p-value tests the global reference null.

| Option | Files |
| --- | --- |
| summary | `summary.csv` |
| spectrum | `spectrum.csv` |
| directions | `x_directions.csv`, `y_directions.csv` |
| scores | `x_scores.csv`, `y_scores.csv` |

The reported fit time excludes calibration and file writing. Blank summary fields indicate unavailable values. Spectrum rows give one-based indices, correlations and their squares, strict threshold selection flags, and spectrum type. Directions use original feature coordinates. At rank zero, score files contain observation IDs only. `--output` defaults to the current directory and each requested file replaces its namesake. For the [C++ writer](../README.md#analyse-your-own-data), pass the fitted model and original panels for scores, or supply precomputed scores in spectrum order.
