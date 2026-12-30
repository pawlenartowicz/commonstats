//! The multivariate normal distribution `N_p(μ, Σ)`.
//!
//! Matrices are column-major `p × p` slices, as in [`crate::linalg`]: entry
//! `(i, j)` sits at index `j·p + i`. A covariance must be symmetric, and its
//! lower triangle (`i ≥ j`) is the one used. Of a Cholesky factor only the lower
//! triangle is read.
//! The type factors the covariance once, `Σ = L·Lᵀ`
//! ([`crate::linalg::cholesky`]), and every density goes through one forward
//! substitution `z = L⁻¹(x − μ)`, in double-double where `Σ` is
//! ill-conditioned ([`MvnPrecision`]).
//!
//! <!-- accuracy:begin -->
//! ## Accuracy
//!
//! Worst relative error against the reference values (6600 rows). A cell shows the worst error in the bulk, then the worst over every row; "none" means no row of that function is in the bulk, and a dash means the function has no rows. The bulk is the regimes bulk, mean and mode, and quantile levels 0.01 to 0.99, with every shape parameter between 1e-3 and 1e6. `(n fail)` counts rows that miss the pass rule: relative error at most 1e-14, or at most 1e-12 with r at most 10, where r is the error in units of 2⁻⁵² times the condition scale of the row. A log-valued row whose exp(T) is a normal f64 with |T| above 1 must also have an absolute error at most 1e-12, with r at most 10 when it exceeds 1e-14.
//!
//! | Function | bulk / all |
//! |---|---|
//! | `MultivariateNormal::log_density` | none / 2.2e-15 |
//! | `MultivariateNormal::density` | none / 2.8e-13 |
//! <!-- accuracy:end -->

use alloc::vec::Vec;

use crate::dd::{
    Dd, dd_add, dd_div, dd_mul, dd_neg, dd_sqrt, exp_dd, ln_dd, ln_split, two_prod, two_sum,
};
use crate::dist::{LN_SQRT_2PI_DD, draws::std_normal_draw};
use crate::error::StatError;
use crate::linalg;
use crate::math::{self, positive_normal, pow2};
use crate::rng::RandomSource;

/// Multivariate normal distribution `N_p(μ, Σ)` with mean vector `μ`
/// (length `p`) and positive definite covariance `Σ` (`p × p`, column-major).
///
/// Convention: `Σ` is the **covariance** matrix (not its inverse, not a
/// Cholesky factor; [`MultivariateNormal::from_cholesky`] takes the factor).
/// Density `(2π)^{−p/2}·det(Σ)^{−½}·exp(−½(x − μ)ᵀΣ⁻¹(x − μ))`. Matches
/// `scipy.stats.multivariate_normal(mean, cov)`. A singular (positive
/// semidefinite) `Σ` is not supported.
///
/// Precision: the f64 Cholesky factor carries a componentwise backward
/// error of `ε·|L|·|Lᵀ|`, which moves `ln det Σ` and `Σ⁻¹`, and so `ln f`,
/// by about `ε·κ` relative, `κ` the condition number of `Σ` with each
/// coordinate scaled to unit-order variance (about that of the correlation
/// matrix; `diag(1e6, 1e-6)` has `κ = 1`): up to 5.4e-9 in `ln f` at `κ`
/// near 1e8. So under [`MvnPrecision::Auto`], the default of [`Self::new`]
/// and [`Self::from_cholesky`], the constructor bounds `κ` from below from
/// the f64 factor. Up to 1e3 every call uses the f64 factor. Above it the
/// constructor also keeps a double-double factor (a double-double Cholesky
/// of `Σ`, or for `from_cholesky` the given `L`, which is exact), and
/// [`Self::log_density`], [`Self::density`], [`Self::mahalanobis_sq`] and
/// the `ln det Σ` of [`Self::entropy`] use it. [`MvnPrecision::F64`]
/// ([`Self::new_with`], [`Self::from_cholesky_with`]) skips the estimate and
/// keeps the f64 factor at every condition number. [`Self::sample`] and
/// [`Self::cholesky`] always use the f64 factor.
///
/// Accuracy under `Auto`: see the table in the module docs (p = 2 to 20,
/// `cond(Σ)` below 10 and from 1e7 to 1e9, variances 1e-300 to 1e300). Under `F64`
/// the relative error at `cond(Σ)` from 1e7 to 1e9 reaches 5.4e-9 in `log_density`
/// and 1.2e-6 in `density`.
///
/// Cost under `Auto`, in approximate multiples of `F64` for p = 2 to 20:
/// construction takes 2 to 3 times as long. Where the condition estimate passes
/// 1e3 it takes 4 to 8 times as long (`new`; 1.5 times for `from_cholesky`), each
/// call 2.5 to 5 times, and the type holds `2p² + p` more f64s.
#[derive(Debug, Clone, PartialEq)]
pub struct MultivariateNormal {
    mean: Vec<f64>,
    /// Full symmetric `p × p`, column-major, built from the lower triangle.
    cov: Vec<f64>,
    /// Lower Cholesky factor `L`, upper triangle 0.
    chol: Vec<f64>,
    /// `½p·ln 2π + Σ ln L_jj` as a double-double; see `ln_norm`. Taken from
    /// the double-double factor where there is one.
    ln_norm: Dd,
    /// The double-double factor, present when the condition estimate passes
    /// `COND_DD` under [`MvnPrecision::Auto`].
    dd: Option<DdFactor>,
}

/// Which arithmetic the densities and [`MultivariateNormal::mahalanobis_sq`]
/// use, chosen at construction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum MvnPrecision {
    /// Estimate the scaled condition number `κ` of `Σ` from the f64 factor; above 1e3,
    /// also build a double-double factor and solve in double-double.
    #[default]
    Auto,
    /// The f64 factor and f64 solve only, with no condition estimate. The
    /// error grows to about `ε·κ` relative (see [`MultivariateNormal`]).
    F64,
}

/// Condition estimate above which `Auto` takes the double-double path. The
/// f64 error is about `ε·κ` absolute in `ln f`, 2e-13 at 1e3.
const COND_DD: f64 = 1e3;

/// Lower Cholesky factor of `D·Σ·D` as double-doubles, column-major, and
/// the diagonal of `D`, `scale[j] = 2^{−k_j}`. `D` is the per-coordinate
/// power-of-2 scaling of [`row_scales`]; being exact, it is undone exactly in
/// `ln det Σ` and in the solve. It keeps every variance's low parts out of
/// the subnormal range (one scale for all coordinates underflows the small
/// variances where they span more than about 1e±300) and Dekker's split in
/// `two_prod` clear of overflow.
#[derive(Debug, Clone, PartialEq)]
struct DdFactor {
    l: Vec<Dd>,
    scale: Vec<f64>,
}

/// `2^{−k_j}` with `2^{−k_j}·m_j` in `[1, 2)` for `step = 1`, or
/// `2^{−2k_j}·m_j` in `[1, 4)` for `step = 2`; `m_j` positive and normal,
/// so `|k_j| ≤ 1023`. Products with it, and quotients by it, are exact
/// wherever the result is normal.
fn row_scales(m: impl Iterator<Item = f64>, step: i32) -> Vec<f64> {
    m.map(|v| libm::scalbn(1.0, -libm::ilogb(v).div_euclid(step)))
        .collect()
}

/// `L` with its rows scaled into `[1, 2)`, and the scales. `None` where a row
/// spans more than about 2^1022, which pushes its scaled `L_jj` below the
/// normal range.
fn rows_to_unit(chol: &[f64], p: usize) -> Option<(Vec<f64>, Vec<f64>)> {
    let d = row_scales(
        (0..p).map(|j| (0..=j).fold(0.0, |m: f64, c| m.max(chol[c * p + j].abs()))),
        1,
    );
    let l = scale_rows(chol, &d, p);
    (0..p)
        .all(|j| positive_normal(l[j * p + j]))
        .then_some((l, d))
}

/// `D·L` (row `j` times `s_j`), the f64 Cholesky factor of `D·Σ·D` where
/// `L` is that of `Σ`: power-of-2 scaling commutes with every rounding of
/// the factorization.
fn scale_rows(chol: &[f64], s: &[f64], p: usize) -> Vec<f64> {
    let mut l = chol.to_vec();
    for col in l.chunks_mut(p) {
        for (v, &sj) in col.iter_mut().zip(s) {
            *v *= sj;
        }
    }
    l
}

/// `‖S⁻¹‖₁` from below for `S = L·Lᵀ`, by one step of Hager's method as in LAPACK `dlacn2`
/// (N. J. Higham, ACM TOMS 14(4), 1988, Algorithm 674): `‖S⁻¹x‖₁` at
/// `x = 1/p`, then at the unit vector `e_j` the gradient picks, then at the
/// alternating vector `(−1)^i·(1 + i/(p−1))` (scaled by `2/(3p)`), which
/// catches the `ρ → 1` direction that `1/p` is orthogonal to. A lower
/// bound only: a near-null direction orthogonal to all three probes is
/// missed (`needs_dd` adds a pivot bound for that). `S⁻¹` is applied as
/// `L⁻ᵀL⁻¹`; overflow there gives `+∞` or NaN, read as ill-conditioned.
fn inv_norm1_est(chol: &[f64], p: usize) -> Result<f64, StatError> {
    let l1 = |v: &[f64]| v.iter().map(|a| a.abs()).sum::<f64>();
    let inv = |v: &mut [f64]| -> Result<(), StatError> {
        linalg::solve_lower(chol, p, v)?;
        linalg::solve_lower_t(chol, p, v)
    };
    let mut buf = alloc::vec![0.0; 2 * p];
    let (x, z) = buf.split_at_mut(p);
    x.fill(1.0 / p as f64);
    inv(x)?;
    let mut est = l1(x);
    for (zi, xi) in z.iter_mut().zip(x.iter()) {
        *zi = if *xi >= 0.0 { 1.0 } else { -1.0 };
    }
    inv(z)?;
    let (j, zj) = z
        .iter()
        .map(|v| v.abs())
        .enumerate()
        .fold((0, -1.0), |b, (i, a)| if a > b.1 { (i, a) } else { b });
    // Hager's test: `e_j` can raise the estimate only where `|z_j| > zᵀx`.
    if zj > z.iter().sum::<f64>() / p as f64 {
        x.fill(0.0);
        x[j] = 1.0;
        inv(x)?;
        est = nan_max(est, l1(x));
    }
    for (i, xi) in x.iter_mut().enumerate() {
        let v = 1.0 + i as f64 / (p - 1) as f64;
        *xi = if i % 2 == 0 { v } else { -v };
    }
    inv(x)?;
    Ok(nan_max(est, 2.0 * l1(x) / (3.0 * p as f64)))
}

/// The larger of `a` and `b`, NaN if either is (`f64::max` drops a NaN).
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// Largest column sum of `|a|`, `a` `p × p` column-major.
fn norm1(a: &[f64], p: usize) -> f64 {
    a.chunks(p)
        .map(|c| c.iter().map(|v| v.abs()).sum::<f64>())
        .fold(0.0, f64::max)
}

/// Whether `Auto` takes the double-double path, from the f64 factor `l` of
/// the scaled `D·Σ·D` and `norm1`, its `‖·‖₁` or a bound on it. The f64
/// factor's error follows the condition number of the scaled matrix, not of
/// `Σ` (N. J. Higham, Accuracy and Stability of Numerical Algorithms, 2nd
/// ed., 2002, ch. 10), so `diag(1e6, 1e-6)` stays on the f64 path. Two lower
/// bounds, either above `COND_DD` or not a number: `norm1·‖(D·Σ·D)⁻¹‖₁`
/// estimated, and `max_j Σ_jj / L_jj²` (`(Σ⁻¹)_jj ≥ 1/L_jj²`,
/// `λ_max(Σ) ≥ Σ_jj`), which catches the near-null directions the one Hager
/// step can miss. On the
/// reference covariances (p = 2 to 20) the larger bound is 0.88 to 4.4
/// times `κ₂` of the scaled matrix: at most 7.4 where `κ₂ < 3`, at least
/// 1.2e6 where `κ₂ > 8e5`.
fn needs_dd(norm1: f64, l: &[f64], p: usize) -> Result<bool, StatError> {
    if p == 1 {
        return Ok(false);
    }
    let above = |c: f64| c.is_nan() || c > COND_DD;
    let pivot = (0..p).any(|j| {
        let row: f64 = (0..=j).map(|k| l[k * p + j] * l[k * p + j]).sum();
        above(row / (l[j * p + j] * l[j * p + j]))
    });
    Ok(pivot || above(norm1 * inv_norm1_est(l, p)?))
}

/// Double-double Cholesky of `D·Σ·D` (`full` symmetric,
/// `D = diag(2^{−k_j})`), the column order and sums of [`linalg::cholesky`].
/// Its backward error is `ε²·|L|·|Lᵀ|` where the f64 factor's is
/// `ε·|L|·|Lᵀ|`.
fn dd_cholesky(full: &[f64], p: usize, d: &[f64]) -> Result<Vec<Dd>, StatError> {
    let mut l = alloc::vec![(0.0, 0.0); p * p];
    for j in 0..p {
        for i in j..p {
            let mut s = (full[j * p + i] * d[i] * d[j], 0.0);
            for c in 0..j {
                s = dd_add(s, dd_neg(dd_mul(l[c * p + i], l[c * p + j])));
            }
            l[j * p + i] = if i == j {
                if s.0.is_nan() || s.0 <= 0.0 {
                    return Err(StatError::NotPositiveDefinite { column: j });
                }
                dd_sqrt(s)
            } else {
                dd_div(s, l[j * p + j])
            };
        }
    }
    Ok(l)
}

/// Largest difference between the two triangles of a covariance, in units of
/// `√(Σ_ii·Σ_jj)`, that counts as rounding. NumPy's `multivariate_normal` has the
/// same default. A covariance computed as a product is off by a few ε.
const SYMMETRY_TOL: f64 = 1e-8;

/// `p` and `p²` after the shared checks of both constructors: `mean`
/// non-empty and finite, `matrix.len() == p²`.
fn check_shape(mean: &[f64], matrix: &[f64]) -> Result<(usize, usize), StatError> {
    let p = mean.len();
    if p == 0 {
        return Err(StatError::EmptyInput);
    }
    let pp = p.checked_mul(p).ok_or(StatError::MismatchedLengths {
        a: usize::MAX,
        b: matrix.len(),
    })?;
    crate::linalg::check_len(pp, 1, matrix.len())?;
    if mean.iter().any(|m| !m.is_finite()) {
        return Err(StatError::DomainError(
            "MultivariateNormal: mean must be finite",
        ));
    }
    Ok((p, pp))
}

/// `p·ln √(2π) + Σ ln L_jj` as a double-double, the `ln L_jj` added in
/// ascending `j`. `density` is `exp` of a log that holds this term, and `exp`
/// turns the log's absolute rounding into relative error: at `Σ = 1e-300·I₂`
/// the term is about 690, whose f64 rounding alone is 5.7e-14 relative in the
/// density. So `ln_diag(j)` gives each `ln L_jj` as a double-double,
/// `p·ln √(2π)` is carried in two parts, and the sum is accumulated in
/// double-double.
fn ln_norm(p: usize, ln_diag: impl Fn(usize) -> Dd) -> Dd {
    let (h, l) = two_prod(p as f64, LN_SQRT_2PI_DD.0);
    let mut s = two_sum(h, l + p as f64 * LN_SQRT_2PI_DD.1);
    for j in 0..p {
        s = dd_add(s, ln_diag(j));
    }
    s
}

/// [`ln_norm`] of an f64 factor, each `ln L_jj` split exactly as
/// `e·ln 2 + ln m` (`L_jj = m·2^e`, `ln_split`).
fn ln_norm_f64(chol: &[f64], p: usize) -> Dd {
    ln_norm(p, |j| {
        let (h, l) = ln_split(chol[j * p + j]);
        two_sum(h, l)
    })
}

impl MultivariateNormal {
    /// Construct `N_p(mean, cov)`, factoring `cov = L·Lᵀ` once.
    ///
    /// # Parameters
    /// - `mean`: the mean vector `μ`, length `p ≥ 1`, finite entries.
    /// - `cov`: the covariance `Σ`, `p × p` column-major (length `p²`),
    ///   symmetric and positive definite. Differences between the triangles up
    ///   to `1e-8·√(Σ_ii·Σ_jj)` are taken as rounding; [`Self::cov`] returns
    ///   the symmetric matrix built from the lower one.
    ///
    /// Cost: O(p³) for the factorization, two `p²` buffers. Under
    /// [`MvnPrecision::Auto`] also an O(p²) condition estimate on a scaled
    /// `p²` copy of the factor and, above 1e3, an O(p³) double-double
    /// factorization and a `2p²` buffer (see the type's costs).
    ///
    /// # Errors
    /// - [`StatError::EmptyInput`] if `mean` is empty.
    /// - [`StatError::MismatchedLengths`] if `cov.len() != p²` (`a = p²`, or
    ///   `usize::MAX` where `p²` overflows).
    /// - [`StatError::DomainError`] if an entry of `mean` is not finite, a
    ///   diagonal entry of `cov` is subnormal (above 0, below
    ///   `f64::MIN_POSITIVE`), or `cov` is not symmetric.
    /// - [`StatError::NonFinite`] if an entry of `cov` is not finite.
    /// - [`StatError::NotPositiveDefinite`] from [`linalg::cholesky`] if `cov`
    ///   is not positive definite in floating point, or, where the
    ///   double-double factor is built, if it finds a pivot at or below 0.
    ///
    /// ```
    /// use commonstats::dist::MultivariateNormal;
    /// // Σ = [[4, 2], [2, 10]] = L·Lᵀ with L = [[2, 0], [1, 3]].
    /// let m = MultivariateNormal::new(&[1.0, -1.0], &[4.0, 2.0, 2.0, 10.0]).unwrap();
    /// assert_eq!(m.cholesky(), &[2.0, 1.0, 0.0, 3.0]);
    /// // x − μ = (2, 3), z = L⁻¹(x − μ) = (1, 2/3).
    /// let d2 = m.mahalanobis_sq(&[3.0, 2.0]).unwrap();
    /// assert!((d2 - 13.0 / 9.0).abs() < 1e-15);
    /// assert!(MultivariateNormal::new(&[0.0, 0.0], &[1.0, 2.0, 2.0, 1.0]).is_err());
    /// ```
    pub fn new(mean: &[f64], cov: &[f64]) -> Result<Self, StatError> {
        Self::new_with(mean, cov, MvnPrecision::Auto)
    }

    /// [`Self::new`] with the arithmetic chosen by `precision`;
    /// [`MvnPrecision::F64`] skips the condition estimate and the
    /// double-double factor.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn new_with(mean: &[f64], cov: &[f64], precision: MvnPrecision) -> Result<Self, StatError> {
        let (p, pp) = check_shape(mean, cov)?;
        if cov.iter().any(|v| !v.is_finite()) {
            return Err(StatError::NonFinite(
                "MultivariateNormal: cov must be finite",
            ));
        }
        if (0..p).any(|j| {
            let d = cov[j * p + j];
            d > 0.0 && d < f64::MIN_POSITIVE
        }) {
            return Err(StatError::DomainError(
                "MultivariateNormal: a variance is subnormal",
            ));
        }
        let mut full = alloc::vec![0.0; pp];
        for j in 0..p {
            for i in j..p {
                let v = cov[j * p + i];
                full[j * p + i] = v;
                full[i * p + j] = v;
            }
        }
        let mut chol = full.clone();
        linalg::cholesky(&mut chol, p)?;
        // After the factorization, so that every variance is above 0.
        let sd: Vec<f64> = (0..p).map(|j| math::sqrt(full[j * p + j])).collect();
        let apart = |i: usize, j: usize| math::fabs(cov[j * p + i] - cov[i * p + j]);
        if (0..p).any(|j| (0..j).any(|i| apart(i, j) > SYMMETRY_TOL * (sd[i] * sd[j]))) {
            return Err(StatError::DomainError(
                "MultivariateNormal: cov must be symmetric",
            ));
        }
        let d = match precision {
            MvnPrecision::Auto => row_scales((0..p).map(|j| full[j * p + j]), 2),
            MvnPrecision::F64 => Vec::new(),
        };
        let dd_needed = !d.is_empty() && {
            // ‖D·Σ·D‖₁.
            let norm1 = (0..p)
                .map(|j| {
                    let col = full[j * p..(j + 1) * p].iter().zip(&d);
                    col.map(|(v, &di)| v.abs() * di * d[j]).sum::<f64>()
                })
                .fold(0.0, f64::max);
            needs_dd(norm1, &scale_rows(&chol, &d, p), p)?
        };
        let (ln_norm, dd) = if dd_needed {
            let l = dd_cholesky(&full, p, &d)?;
            let ln_norm = ln_norm(p, |j| {
                let (h, lo) = l[j * p + j];
                ln_dd((h / d[j], lo / d[j]))
            });
            (ln_norm, Some(DdFactor { l, scale: d }))
        } else {
            (ln_norm_f64(&chol, p), None)
        };
        Ok(MultivariateNormal {
            mean: mean.to_vec(),
            cov: full,
            chol,
            ln_norm,
            dd,
        })
    }

    /// Construct `N_p(mean, L·Lᵀ)` from a lower Cholesky factor `L` of the
    /// covariance. `cov()` is formed as `L·Lᵀ`, entry `(i, j)` adding
    /// `L_ik·L_jk` in ascending `k`; where `L` holds entries near
    /// `√f64::MAX` an entry of `cov()` may overflow to `±∞`, and where they
    /// are near or below `√f64::MIN_POSITIVE` it may underflow to a subnormal
    /// or 0, while the densities, which use `L` only, stay correct.
    ///
    /// # Parameters
    /// - `mean`: the mean vector `μ`, length `p ≥ 1`, finite entries.
    /// - `l`: `L`, `p × p` column-major (length `p²`); diagonal finite and at
    ///   least `f64::MIN_POSITIVE`, entries below it finite. The upper
    ///   triangle is ignored.
    ///
    /// Cost: O(p³) for `L·Lᵀ`, two `p²` buffers. Under
    /// [`MvnPrecision::Auto`] also an O(p²) condition estimate on a scaled
    /// `p²` copy of `L` and, above 1e3, a `2p²` buffer. The double-double
    /// path matters here too: with an exact `L` at `cond(L·Lᵀ)` near 1e8 the
    /// f64 solve is still up to 1e-11 off `ln f` (absolute). Where a row of
    /// `L` spans more than about 2^1022 (largest entry over `L_jj`), scaling
    /// it would make `L_jj` subnormal, so that `L` keeps the f64 path.
    ///
    /// # Errors
    /// - [`StatError::EmptyInput`] if `mean` is empty.
    /// - [`StatError::MismatchedLengths`] if `l.len() != p²` (`a = p²`, or
    ///   `usize::MAX` where `p²` overflows).
    /// - [`StatError::NotPositiveDefinite`] `{ column: j }` if `L_jj` is not a
    ///   finite number above 0.
    /// - [`StatError::DomainError`] if an entry of `mean` is not finite or an
    ///   `L_jj` is subnormal.
    /// - [`StatError::NonFinite`] if an entry below the diagonal is not finite.
    pub fn from_cholesky(mean: &[f64], l: &[f64]) -> Result<Self, StatError> {
        Self::from_cholesky_with(mean, l, MvnPrecision::Auto)
    }

    /// [`Self::from_cholesky`] with the arithmetic chosen by `precision`;
    /// [`MvnPrecision::F64`] skips the condition estimate and the
    /// double-double copy of `L`.
    ///
    /// # Errors
    /// As [`Self::from_cholesky`].
    pub fn from_cholesky_with(
        mean: &[f64],
        l: &[f64],
        precision: MvnPrecision,
    ) -> Result<Self, StatError> {
        let (p, pp) = check_shape(mean, l)?;
        let mut chol = alloc::vec![0.0; pp];
        for j in 0..p {
            let d = l[j * p + j];
            if !(d.is_finite() && d > 0.0) {
                return Err(StatError::NotPositiveDefinite { column: j });
            }
            if !positive_normal(d) {
                return Err(StatError::DomainError(
                    "MultivariateNormal: a diagonal entry of L is subnormal",
                ));
            }
            if l[j * p + j + 1..(j + 1) * p].iter().any(|v| !v.is_finite()) {
                return Err(StatError::NonFinite(
                    "MultivariateNormal: L must be finite below the diagonal",
                ));
            }
            chol[j * p + j..(j + 1) * p].copy_from_slice(&l[j * p + j..(j + 1) * p]);
        }
        // 2⁻⁵²⁰: the product of two entries times its square is at most 2¹⁰⁰⁸.
        const DOWN: f64 = pow2(-520);
        let mut cov = alloc::vec![0.0; pp];
        for j in 0..p {
            for i in j..p {
                let dot = |c: f64| {
                    (0..=j).fold(0.0, |s, k| {
                        s + (c * chol[k * p + i]) * (c * chol[k * p + j])
                    })
                };
                let mut s = dot(1.0);
                if !s.is_finite() {
                    // Terms or partial sums past the f64 range: the sum itself
                    // can be an f64, or of either sign, so take it scaled.
                    s = dot(DOWN) / DOWN / DOWN;
                }
                cov[j * p + i] = s;
                cov[i * p + j] = s;
            }
        }
        let dd = if precision == MvnPrecision::Auto {
            // Rows of L into [1, 2): the factor of D·Σ·D, from L itself, as
            // `cov` over- or underflows where L passes about 1e±154. Where a
            // row cannot be scaled the f64 solve stays exact.
            match rows_to_unit(&chol, p) {
                None => None,
                Some((l, d)) => {
                    // ‖D·L‖₁·‖D·L‖_∞ ≥ ‖D·Σ·D‖₁.
                    let row_max = (0..p)
                        .map(|i| (0..=i).map(|j| l[j * p + i].abs()).sum::<f64>())
                        .fold(0.0, f64::max);
                    // L is exact input, so its double-double copy is exact; the
                    // f64 solve alone still loses up to 1e-11 absolute in `ln f`
                    // at cond(Σ) = 1e8.
                    needs_dd(norm1(&l, p) * row_max, &l, p)?.then(|| DdFactor {
                        l: l.iter().map(|&v| (v, 0.0)).collect(),
                        scale: d,
                    })
                }
            }
        } else {
            None
        };
        Ok(MultivariateNormal {
            mean: mean.to_vec(),
            cov,
            ln_norm: ln_norm_f64(&chol, p),
            chol,
            dd,
        })
    }

    /// The dimension `p`.
    pub fn dim(&self) -> usize {
        self.mean.len()
    }

    /// The mean vector `μ`, length `p`.
    pub fn mean(&self) -> &[f64] {
        &self.mean
    }

    /// The covariance `Σ`, full and symmetric, `p × p` column-major: the
    /// lower triangle given to [`Self::new`] mirrored, or `L·Lᵀ` after
    /// [`Self::from_cholesky`].
    pub fn cov(&self) -> &[f64] {
        &self.cov
    }

    /// The lower Cholesky factor `L` of `Σ = L·Lᵀ`, `p × p` column-major,
    /// upper triangle 0.
    pub fn cholesky(&self) -> &[f64] {
        &self.chol
    }

    /// `h = ½‖z‖²`, `z = L⁻¹(x − μ)`, as a double-double. NaN for a NaN
    /// coordinate and `+∞` for an infinite one (any infinite coordinate makes
    /// `‖z‖` infinite, `L` being invertible), both before any arithmetic, so
    /// `(+∞, −∞)` never forms `∞ − ∞`. Inlined so the f64 path's result comes
    /// back as one f64: a pair stored as two halves and loaded as one 16-byte
    /// value stalls store forwarding, 30% of a call at p = 2.
    #[inline(always)]
    fn half_maha(&self, x: &[f64]) -> Result<Dd, StatError> {
        let p = self.dim();
        crate::linalg::check_len(p, 1, x.len())?;
        if x.iter().any(|v| v.is_nan()) {
            return Ok((f64::NAN, 0.0));
        }
        if x.iter().any(|v| v.is_infinite()) {
            return Ok((f64::INFINITY, 0.0));
        }
        match &self.dd {
            Some(dd) => Ok(self.half_maha_dd(dd, x)),
            None => {
                let h = self.half_maha_f64(x)?;
                if h.is_finite() {
                    Ok((h, 0.0))
                } else {
                    Ok(self.half_maha_scaled(h, x))
                }
            }
        }
    }

    /// [`Self::half_maha`] for an `h` that the f64 solve returned as NaN or
    /// `+∞`: a product on its way overflowed, which also happens where `‖z‖`
    /// is an f64 (an entry of `L` far above the diagonal of its row). Solved
    /// again by [`Self::half_maha_dd`] with the rows of the f64 factor scaled
    /// into `[1, 2)`, where a result that is not finite means `h` overflows.
    /// Where a row spans too much to scale, `h` as it came.
    #[cold]
    fn half_maha_scaled(&self, h: f64, x: &[f64]) -> Dd {
        match rows_to_unit(&self.chol, self.dim()) {
            None => (h, 0.0),
            Some((l, scale)) => {
                let l = l.iter().map(|&v| (v, 0.0)).collect();
                self.half_maha_dd(&DdFactor { l, scale }, x)
            }
        }
    }

    /// [`Self::half_maha`] with the f64 factor, `x` finite. Where `x − μ`
    /// overflows, `w = L⁻¹(½x − ½μ)` and `h = Σ 2·w_j²`; otherwise
    /// `h = Σ (½z_j)·z_j`, ascending `j`. Each form overflows only where `h`
    /// does.
    fn half_maha_f64(&self, x: &[f64]) -> Result<f64, StatError> {
        let p = self.dim();
        let mut d: Vec<f64> = x.iter().zip(&self.mean).map(|(a, m)| a - m).collect();
        let halved = d.iter().any(|v| v.is_infinite());
        if halved {
            for (di, (a, m)) in d.iter_mut().zip(x.iter().zip(&self.mean)) {
                *di = 0.5 * a - 0.5 * m;
            }
        }
        linalg::solve_lower(&self.chol, p, &mut d)?;
        let mut h = 0.0;
        if halved {
            for w in &d {
                h += 2.0 * (w * w);
            }
        } else {
            for z in &d {
                h += (0.5 * z) * z;
            }
        }
        Ok(h)
    }

    /// `½‖z‖²` in double-double: `z = (D·L)⁻¹·D·(x − μ)` by forward
    /// substitution with the double-double factor of `D·Σ·D`, the difference
    /// exact. Where `scale[i] ≤ 1` coordinate `i` is scaled first, so its
    /// difference overflows only where `‖z‖` does; elsewhere it is scaled
    /// after, and an overflow means `‖z‖ ≥ ‖D·(x − μ)‖ / (2p)` (`D·Σ·D` has
    /// trace below `4p²`), past `f64::MAX`. Any overflow or NaN on the way
    /// therefore means `h` overflows: `+∞`.
    fn half_maha_dd(&self, dd: &DdFactor, x: &[f64]) -> Dd {
        let p = self.dim();
        let mut z: Vec<Dd> = x
            .iter()
            .zip(&self.mean)
            .zip(&dd.scale)
            .map(|((&a, &m), &s)| {
                if s <= 1.0 {
                    two_sum(a * s, -(m * s))
                } else {
                    let (h, l) = two_sum(a, -m);
                    (h * s, l * s)
                }
            })
            .collect();
        for c in 0..p {
            z[c] = dd_div(z[c], dd.l[c * p + c]);
            let zc = z[c];
            for i in c + 1..p {
                z[i] = dd_add(z[i], dd_neg(dd_mul(dd.l[c * p + i], zc)));
            }
        }
        let mut h = (0.0, 0.0);
        for v in &z {
            h = dd_add(h, dd_mul(*v, *v));
        }
        if h.0.is_finite() && h.1.is_finite() {
            (0.5 * h.0, 0.5 * h.1)
        } else {
            (f64::INFINITY, 0.0)
        }
    }

    /// `ln f(x)` as a double-double `−ln_norm − h`, or the exact edge value
    /// (NaN, `−∞`) in `hi` with `lo = 0`.
    #[inline(always)]
    fn log_density_dd(&self, x: &[f64]) -> Result<Dd, StatError> {
        let h = self.half_maha(x)?;
        if !h.0.is_finite() {
            return Ok((-h.0, 0.0));
        }
        Ok(dd_add(dd_neg(self.ln_norm), dd_neg(h)))
    }

    /// Natural log of the density at `x`,
    /// `−½(p·ln 2π + 2·Σ ln L_jj + ‖z‖²)` with `z = L⁻¹(x − μ)` from one
    /// forward substitution. Same convention as
    /// `scipy.stats.multivariate_normal(mean, cov).logpdf(x)`; checked against
    /// the reference values (`tests/fixtures/accuracy_multivariate.json`).
    ///
    /// `x`: the point, length `p`. A NaN coordinate gives NaN; an infinite one
    /// gives `−∞` before any arithmetic. Where `x − μ` overflows the result
    /// is still finite if `½‖z‖²` fits in f64.
    ///
    /// Accuracy: see the table in the module docs, and the type for
    /// [`MvnPrecision::F64`].
    ///
    /// Cost: O(p²) per call, one `Vec` of length `p`; on the double-double
    /// path 2.5× to 4.7× the f64 call (see the type).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `x.len() != p`.
    pub fn log_density(&self, x: &[f64]) -> Result<f64, StatError> {
        let (hi, lo) = self.log_density_dd(x)?;
        Ok(hi + lo)
    }

    /// Density at `x`, `exp` of the log density carried as a double-double
    /// `hi + lo` (see `exp_dd`). Same convention as
    /// `scipy.stats.multivariate_normal(mean, cov).pdf(x)`; checked against
    /// the reference values (`tests/fixtures/accuracy_multivariate.json`).
    ///
    /// It is never formed as `exp(−½‖z‖²)` over the normalizer
    /// `(2π)^{p/2}·det(Σ)^{½}`: that form returns 0 where only the exponential
    /// underflows (at `Σ = 1e-300·I₂`, `x = (4e-149, 0)` the density is
    /// 5.84e-49) and overflows in the normalizer at large variances. The
    /// log's `ln det Σ` part (about ±690 per dimension at variances near
    /// 1e∓300) is summed in double-double, so its rounding does not reach the
    /// density as relative error.
    ///
    /// Accuracy: see the table in the module docs, and the type for
    /// [`MvnPrecision::F64`].
    ///
    /// `x`: the point, length `p`. A NaN coordinate gives NaN; an infinite one
    /// gives 0.
    ///
    /// Cost: O(p²) per call, one `Vec` of length `p`; on the double-double
    /// path 2.5× to 4.7× the f64 call (see the type).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `x.len() != p`.
    pub fn density(&self, x: &[f64]) -> Result<f64, StatError> {
        Ok(exp_dd(self.log_density_dd(x)?))
    }

    /// Squared Mahalanobis distance `(x − μ)ᵀΣ⁻¹(x − μ) = ‖z‖²`,
    /// `z = L⁻¹(x − μ)`.
    ///
    /// `x`: the point, length `p`. A NaN coordinate gives NaN; an infinite one
    /// gives `+∞`. `+∞` also where `‖z‖²` exceeds `f64::MAX`. Relative error
    /// about `ε·κ` on the f64 path (`κ` as in [`MultivariateNormal`]), a few
    /// `ε` on the double-double one.
    ///
    /// Cost: O(p²) per call, one `Vec` of length `p`; on the double-double
    /// path 2.5× to 4.7× the f64 call (see the type).
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `x.len() != p`.
    pub fn mahalanobis_sq(&self, x: &[f64]) -> Result<f64, StatError> {
        let (h, lo) = self.half_maha(x)?;
        Ok(2.0 * (h + lo))
    }

    /// Differential entropy in nats, `½p·(1 + ln 2π) + Σ ln L_jj`
    /// (`= ½ ln det(2πe·Σ)`). Matches
    /// `scipy.stats.multivariate_normal(mean, cov).entropy()`.
    pub fn entropy(&self) -> f64 {
        let (hi, lo) = dd_add((0.5 * self.dim() as f64, 0.0), self.ln_norm);
        hi + lo
    }

    /// Draw one sample into `out`: `out_i = μ_i + Σ_{j ≤ i} L_ij·z_j` with
    /// `z_j` the standard normal of the scalar `Normal` sampler, drawn in
    /// order by the ziggurat (one 64-bit word per coordinate on about 99% of
    /// draws), the sum taken in ascending `j`. A draw is a fixed function of the words of `rng`,
    /// any [`RandomSource`]; with [`CommonStatsRng`](crate::rng::CommonStatsRng) the
    /// same `(seed, draw_id)` gives the same draw. Its first coordinate is
    /// the `Normal::new(μ₀, L₀₀)` draw of the same words. A coordinate is ±∞
    /// only where its sum is past `f64::MAX`.
    ///
    /// `out`: length `p`, overwritten.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `out.len() != p`.
    pub fn sample<R: RandomSource + ?Sized>(
        &self,
        rng: &mut R,
        out: &mut [f64],
    ) -> Result<(), StatError> {
        let p = self.dim();
        crate::linalg::check_len(p, 1, out.len())?;
        for z in out.iter_mut() {
            *z = std_normal_draw(rng);
        }
        // Rows from the bottom: row i reads out[0..=i], still all z.
        for i in (0..p).rev() {
            let mut s = self.chol[i] * out[0];
            for j in 1..=i {
                s += self.chol[j * p + i] * out[j];
            }
            let x = self.mean[i] + s;
            out[i] = if x.is_finite() {
                x
            } else {
                // A term or a partial sum can overflow where the total is an
                // f64: the same sum scaled by 2⁻⁶⁴, which no `p` can overflow.
                const DOWN: f64 = pow2(-64);
                let s = (0..=i).fold(0.0, |s, j| s + DOWN * self.chol[j * p + i] * out[j]);
                (DOWN * self.mean[i] + s) / DOWN
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
