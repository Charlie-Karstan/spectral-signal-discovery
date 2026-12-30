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
