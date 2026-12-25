# Accuracy summary

**Every f64 that a distribution or special function returns has a relative error of at most 1e-12, for any valid input.** Two exceptions are listed below. In everyday use the error is about 1e-16, the rounding of f64 itself.

Each table gives two numbers:

- **Median**: the typical error for reasonable values. These are probabilities from 0.001 to 0.999, with parameters and arguments from 0.001 to 1e6.
- **Worst**: the largest error found, extreme inputs included (far tails, tiny and huge parameters, the ends of the f64 range).

## Distributions and special functions

Relative error against 1.4 million high-precision reference points. The medians come from the 260,000 of them that run as tests in CI.

| Output | Median | Worst |
|---|---|---|
| continuous cdf, sf and their logs | 9.0e-17 | 4.8e-13 |
| continuous densities and their logs | 1.3e-16 | 7.3e-13 |
| continuous quantiles | 8.7e-17 | 6.0e-13 |
| discrete masses and their logs | 6.9e-17 | 4.5e-15 |
| discrete cdf and sf | 8.0e-17 | 1.1e-13 |
| discrete quantiles | exact | exact |
| multivariate normal density and its log | 1.1e-16 | 2.8e-13 |
| `erf`, `erfc` and their inverses | 4.8e-17 | 8.0e-16 |
| `gamma`, `ln_gamma`, `ln_beta`, `digamma` | 8.3e-17 | 2.6e-14 |
| `beta` | 2.4e-16 | 1.2e-13 |
| incomplete gamma and beta, and their logs | 1.1e-16 | 9.5e-14 |
| inverse incomplete beta | 3.9e-17 | 6.7e-13 |

A result below 2.2e-308, the smallest normal f64, is measured relative to that number.

Two exceptions go past 1e-12:

- Log densities of `Gamma` and `Weibull` in small regions where their terms cancel. The absolute error there stays below 1e-13.
- `StudentizedRange` with fewer than 1.02 groups and `df` below 0.01: up to 5e-5.

The module docs give the worst error of each function.

## Descriptives

Error against exact arithmetic, for samples of 10 to 1000 values.

| Statistic | Median | Worst |
|---|---|---|
| mean | 4.1e-17 | 1.1e-16 |
| variance | 6.0e-17 | 2.6e-16 |
| sd | 4.5e-17 | 2.0e-16 |
| skewness | 5.0e-17 | 6.7e-16 |
| kurtosis | 2.5e-16 | 2.4e-15 |
| covariance | 1.7e-17 | 2.6e-16 |
| correlation (Pearson) | 2.1e-17 | 2.8e-16 |

The error is relative for the mean, variance and sd. For the skewness and kurtosis it is absolute, or relative where the value is above 1. For the covariance it is relative to the product of the two standard deviations, and for the correlation it is absolute.

The streaming accumulators give the same statistics with a median error of at most 6.5e-16 and a worst error of 1.3e-14, both for the kurtosis.

## Tests that switch to an approximation

These p-values are exact up to some sample size and approximate above it. The error is that of the p-value, relative to the exact one, for p from 0.001 up.

| Test | When | Median | Worst |
|---|---|---|---|
| Mann–Whitney (`RankSum`) | exact: always without ties; with ties up to about 700 values a sample, or 5000 with few distinct values, and for a small sample against a large one (10 against 50,000) | 1.2e-15 | 6.2e-13 |
| | saddlepoint approximation: other large samples with ties | 0.001% | 9% |
| Spearman | exact: no ties, n ≤ 14 | 4.1e-17 | 2.3e-16 |
| | corrected t approximation: n > 14 | 0.05% | 0.8% |
| Kendall | exact: no ties, n ≤ 100 | 3.3e-16 | 2.6e-15 |
| | normal approximation: n > 100 | 0.4% | 7% |
| Kolmogorov–Smirnov, one sample | exact: one-sided always; two-sided up to n = 1666, and above it while n·D ≤ 100 or n·D² ≥ 6 | 2.9e-17 | 2.9e-15 |
| | series approximation: the other two-sided cases | 2.4e-13 | 1.3e-10 |
| Kolmogorov–Smirnov, two samples | exact: up to about 50,000 values a sample, at any size when nA = nB without ties | 1.9e-16 | 2e-13 |
| | large-sample approximation: larger samples | 0.02% | 6% |

- The worst `RankSum` error is for 100 values against 15,000 with 90% of all values equal. Without such a large group of equal values it is 2%, for 25 values against 20,000 with 15 distinct values.
- Speed exception: for a small sample against a large one with ties, the exact `RankSum` p-value has an absolute error below 1e-14. Its relative error is above 1e-12 for small p, up to 1e-5 at p = 1e-9.
- Approximate p-values get worse below 0.001. Near p = 1e-6, Spearman's at n = 15 is 44% too small and Kendall's at n = 101 is 56% too large.

**Ties.** With any tie, Spearman (plain t) and Kendall use the approximation at every sample size. Measured for 10 to 50 values with 3 to 20 distinct levels, p from 0.001 up:

| Test | Median | Worst |
|---|---|---|
| Spearman | 8% | 100% |
| Kendall | 9% | 94% |

`Method::Permutation` avoids the approximation.

## `TDigest`

The error is in rank: 0.1% means that the quantile asked for at 0.500 is the true one at 0.499 or 0.501.

| Output | When | Median | Worst |
|---|---|---|---|
| `min`, `max`, `quantile(0)`, `quantile(1)` | always exact | 0 | 0 |
| other quantiles | approximation, `delta` = 100 | 0.05% | 0.8% |
| | approximation, `delta` = 500 | 0.01% | 0.4% |

The worst is for uniform, normal, Cauchy and log-normal data. Data spread over many decades does worse; the `TDigest` docs give those errors.
