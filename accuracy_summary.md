# Accuracy summary

**On every one of the 1.4 million reference points, extreme inputs included, each f64 that a distribution or special function returns has a relative error of at most 1e-12.** The exceptions are listed below. Inputs between the points are covered by design, not by measurement; a counterexample is a bug. In everyday use the error is about 1e-16, the rounding of f64 itself.

Each table gives two numbers:

- **Median**: the typical error for reasonable values. These are probabilities from 0.001 to 0.999, with parameters and arguments from 0.001 to 1e6.
- **Worst**: the largest error found, extreme inputs included (far tails, tiny and huge parameters, the ends of the f64 range).

The columns without a library name are commonstats. The others are SciPy 1.18.1, statrs 0.19.1 and Boost.Math 1.93.0, measured on the CI points for distributions and special functions. `–` means the library has no such function, and "fails" means a NaN, a wrong infinity, an error or no answer within seconds; the number after it is the worst error among the finite results.

## Distributions and special functions

Relative error against 1.4 million high-precision reference points. The medians come from the 260,000 of them that run as tests in CI.

| Output | Median | Worst | SciPy median | SciPy worst | statrs median | statrs worst | Boost.Math median | Boost.Math worst |
|---|---|---|---|---|---|---|---|---|
| continuous cdf, sf and their logs | 9.0e-17 | 4.8e-13 | 1.6e-16 | fails, 6.9e299 | 1.7e-15 | fails, 3.7e298 | 1.0e-16 | fails, 1.2e7 |
| continuous densities and their logs | 1.3e-16 | 7.3e-13 | 5.4e-16 | fails, 5.2e296 | 9.6e-16 | fails, 4.5e307 | 1.2e-16 | fails, 3.2e299 |
| continuous quantiles | 8.7e-17 | 6.0e-13 | 1.7e-16 | fails, 1.6e301 | 2.5e-15 | fails, 4.9e309 | 7.6e-17 | fails, 1.6e301 |
| discrete masses and their logs | 6.9e-17 | 4.5e-15 | 3.9e-14 | fails, 1.6e293 | 2.6e-12 | fails, 1.0e392 | 1.1e-16 | fails, 9.6e83 |
| discrete cdf and sf | 8.0e-17 | 1.1e-13 | 3.9e-16 | fails, 1.0 | 2.1e-12 | fails, 4.3e248 | 1.6e-16 | fails, 2.2e-2 |
| discrete quantiles | exact | exact | exact | fails, 1.0 | exact | fails, 10 | exact | fails, 1.0 |
| multivariate normal density and its log | 1.1e-16 | 2.8e-13 | 2.9e-16 | 6.3e-6 | 1.1e-16 | fails, 2.3e-7 | – | – |
| `erf`, `erfc` and their inverses | 4.8e-17 | 8.0e-16 | 4.9e-17 | 4.0e-6 | 5.6e-17 | 1.0e-10 | 4.0e-17 | 3.6e-16 |
| `gamma`, `ln_gamma`, `ln_beta`, `digamma` | 8.3e-17 | 2.6e-14 | 1.1e-16 | fails, 1.6 | 1.6e-15 | fails, 4.0e292 | 6.8e-17 | 3.4e-14 |
| `beta` | 2.4e-16 | 1.2e-13 | 1.3e-14 | 1.2e-7 | 7.9e-14 | 5.5e-2 | 2.1e-16 | 4.2e-13 |
| incomplete gamma and beta, and their logs | 1.1e-16 | 9.5e-14 | 1.3e-16 | 1.0 | 9.4e-15 | fails, 2.5e37 | 1.5e-16 | fails, 2.7e-5 |
| inverse incomplete beta | 3.9e-17 | 6.7e-13 | 6.1e-17 | fails, 52 | 1.5e-13 | fails, 1.5e297 | 4.5e-17 | fails, 6.0e5 |

A result below 2.2e-308, the smallest normal f64, is measured relative to that number.

Four exceptions go past 1e-12:

- Log densities of `Gamma`, `Weibull` and `LogNormal` in small regions where their terms cancel. The absolute error there stays below 1e-13.
- Quantiles of `LogNormal` with `mu` beyond about ±1000: up to about 5e-16 × |mu|, for example 7e-12 near 10,000.
- `StudentizedRange` with fewer than 1.02 groups and `df` below 0.01: up to 5e-5.
- `.loc_scale()`: next to a finite upper end, for `cdf` next to a finite lower end other than 0, and for a distribution very narrow for its position. The docs of `LocScale` give the errors.

The module docs give the worst error of each function.

## Descriptives

Error against exact arithmetic, for samples of 10 to 1000 values.

| Statistic | Median | Worst | SciPy median | SciPy worst | statrs median | statrs worst | Boost.Math median | Boost.Math worst |
|---|---|---|---|---|---|---|---|---|
| mean | 4.1e-17 | 1.1e-16 | 7.5e-17 | 1.2e-15 | 1.3e-16 | 9.2e-15 | 8.9e-17 | 3.0e-15 |
| variance | 6.0e-17 | 2.6e-16 | 7.5e-17 | 4.2e-16 | 3.9e-16 | 3.8e-14 | 4.0e-16 | 3.9e-14 |
| sd | 4.5e-17 | 2.0e-16 | 5.0e-17 | 2.2e-16 | 2.0e-16 | 1.9e-14 | 2.0e-16 | 2.0e-14 |
| skewness | 5.0e-17 | 6.7e-16 | 1.2e-15 | 2.5e-13 | 4.1e-16 | 6.9e-14 | 4.3e-16 | 7.0e-14 |
| kurtosis | 2.5e-16 | 2.4e-15 | 6.4e-16 | 1.2e-13 | – | – | 1.3e-15 | 6.7e-14 |
| covariance | 1.7e-17 | 2.6e-16 | 3.3e-17 | 3.8e-16 | 1.9e-16 | 1.9e-14 | – | – |
| correlation (Pearson) | 2.1e-17 | 2.8e-16 | 3.0e-17 | 3.4e-16 | – | – | 1.8e-16 | 1.8e-14 |

The error is relative for the mean, variance and sd. For the skewness and kurtosis it is absolute, or relative where the value is above 1. For the covariance it is relative to the product of the two standard deviations, and for the correlation it is absolute.

The streaming accumulators give the same statistics with a median error of at most 6.5e-16 and a worst error of 1.3e-14, both for the kurtosis.

## Tests that switch to an approximation

These p-values are exact up to some sample size and approximate above it. The error is that of the p-value, relative to the exact one, for p from 0.001 up.

| Test | When | Median | Worst | SciPy median | SciPy worst |
|---|---|---|---|---|---|
| Wilcoxon signed-rank | exact: no ties | 1.1e-16 | 1.0e-15 | 0.2% | 8% |
| | exact: ties | 0 | 4.4e-16 | 0.7% | 31% |
| Mann–Whitney | exact: always without ties; with ties up to about 700 values a sample, or 5000 with few distinct values, and for a small sample against a large one (10 against 50,000, or 20 against 400,000 with 90% equal values) | 1.2e-15 | 6.2e-13 | 0.8% | 170% |
| | Fourier inversion with rounded ranks: a small sample against a still larger one, with ties | 1e-8 | 0.1% | not measured | not measured |
| | saddlepoint approximation: other large samples with ties | 0.001% | 7% | not measured | not measured |
| Spearman | exact: no ties, n ≤ 20 | 3.8e-17 | 1.1e-16 | 1% | 100% |
| | corrected t approximation: no ties, n > 20 | 0.01% | 0.05% | 0.5% | 27% |
| | exact: with ties up to about 20 values, or 30 on 3 levels, and thousands of values on few levels where one value takes up nearly all of both samples | 0 | 5.9e-15 | 18% | 100% |
| | Pearson curves: other samples with ties | 0.3% | 6% | 0.6% | 26% |
| Kendall | exact: no ties, n ≤ 100 | 3.3e-16 | 2.6e-15 | 0.6% | 14% |
| | Pearson curve: no ties, n > 100 | 0.0004% | 0.02% | 0.4% | 7% |
| | exact: with ties up to about 25 values, or 60 on 3 levels, and thousands of values on few levels where one value takes up nearly all of both samples | 0 | 7.9e-16 | 13% | 94% |
| | Pearson curves: other samples with ties | 0.3% | 4% | 2% | 34% |
| Kolmogorov–Smirnov, one sample | exact: one-sided always; two-sided for n < 40, for n·D² < 3.7 (from a table) and for n·D² ≥ 6 | 5.6e-17 | 3.4e-13 | 1.2e-16 | 8.7e-6 |
| | series approximation with a fitted correction: two-sided, n ≥ 40 and 3.7 ≤ n·D² < 6 | 0 | 2.0e-15 | 1.4e-13 | 4.7e-11 |
| Kolmogorov–Smirnov, two samples | exact: up to about 50,000 values a sample, at any size when nA = nB without ties | 1.9e-16 | 2e-13 | 1.6e-16 | 15% |
| | large-sample approximation: larger samples | 0.02% | 6% | 0.2% | 55% |
| Anderson–Darling, against a distribution | stored series: every n | 1.3e-14 | 6.6e-13 | not measured | not measured |
| Anderson–Darling, normality | stored series: every n | 0.0005% | 0.03% | not measured | not measured |
| Anderson–Darling, two samples | exact: 10 against 10 and other small samples, one value against any number, few distinct values | 0 | 3.3e-16 | not measured | not measured |
| | sum on 1000 to 8000 steps: up to 240 values in the smaller sample, or fewer than 100 of them expected outside the largest group of equal values | 0.8% | from a third too small to 5 times too large, where a third or more of the values are equal and the smaller sample has few outside them | not measured | not measured |
| | limit distribution: without ties, from nA·nB = 40,000 and 20 values in the smaller sample | 0.2% | 2.0% | not measured | not measured |
| | normal approximation: other large samples with ties | 1.1% | 18% | not measured | not measured |

- The worst Mann–Whitney error is for 147 values against 30,654 with 86% of all values equal.
- Speed exception: for a small sample against a large one with ties, the exact Mann–Whitney p-value has an absolute error below 1e-14. Its relative error is above 1e-12 for small p, up to 1e-5 at p = 1e-9.
- Speed exception: where one value or 0 holds nearly all of more than about 100,000 differences and more than about 100 others are nearly all different, the signed-rank p-value has a relative error of up to 1e-5 for 2 million differences and 1.3e-3 for 5 million.
- Speed exception: without ties, the Mann–Whitney p-value of samples of at least 22 values, 58 together, has a relative error of up to 6.2e-13 for p below 0.1.
- Approximate p-values get worse below 0.001. Mann–Whitney with rounded ranks is up to 8% off near p = 1e-8. Spearman's without ties at n = 21 is within 0.3% down to p = 1e-6 and 2.1% down to 1e-10. Kendall's without ties at n = 101 is within 0.5% down to p = 1e-6.
- The rows with ties are for 10 to 50 values with 3 to 20 distinct levels. The true p behind the two rows of Pearson curves comes from a million permutations, whose own error is about as large as the errors shown.
- The Anderson–Darling errors for a distribution and for normality are relative to the reference values in `tests/fixtures/`. Of the two-sample ones, those of the sum and of the normal approximation are from random cases against simulation, whose own error is about 0.4% at p = 0.05, 1% at 0.01 and 3% at 0.001. Those of the limit distribution are against the sum.
- With ties and one dominant value in each sample, Spearman's and Kendall's approximate p can be about half of the true one. This was the worst of 1428 samples of up to 20,000 values. With three equally common values in both samples and about 120 pairs, Spearman's is up to 23% off. Below 1e-5 p can be 10 times too small and more. `Method::Permutation` avoids the approximation.

## `TDigest`

The error is in rank: 0.1% means that the quantile asked for at 0.500 is the true one at 0.499 or 0.501.

| Output | When | Median | Worst |
|---|---|---|---|
| `min`, `max`, `quantile(0)`, `quantile(1)` | always exact | 0 | 0 |
| other quantiles | approximation, `delta` = 100 | 0.05% | 0.8% |
| | approximation, `delta` = 500 | 0.01% | 0.4% |

The worst is for uniform, normal, Cauchy and log-normal data. Data spread over many decades does worse; the `TDigest` docs give those errors.
