//! Householder QR and least squares ([`Qr`]).
use super::{check_len, norm2, norm2_from, sum_sq};
use crate::dd::two_sum;
use crate::error::StatError;
use crate::math;
use alloc::vec::Vec;

/// Relative tolerance of the QR rank rule, R's `lm.fit` default (LINPACK
/// `dqrdc2`).
pub(crate) const RANK_TOL: f64 = 1e-7;

/// 2¹⁰²¹: the largest column or `y` norm, exclusive, the reflections take.
/// Below it `|α − β| ≤ 2‖x‖` and the reflection sum `τ·v'y ≤ 2‖y‖` stay below
/// 2¹⁰²², so nothing overflows and `1/(α − β)` stays a normal number.
const NORM_MAX: f64 = math::pow2(1021);

/// The power of two a column of original norm `norm` is multiplied by before
/// it is factored: 2⁶⁰⁰ for a norm below 2⁻⁹⁰⁰, else 1. What is left of a
/// column that passes the rank rule is then far above the subnormals, where
/// the norm, `1/(α − β)` and the rank rule itself would lose their digits.
fn col_scale(norm: f64) -> f64 {
    const TINY: f64 = math::pow2(-900);
    const UP: f64 = math::pow2(600);
    if norm < TINY { UP } else { 1.0 }
}

/// `NonFinite` for an entry ±∞ and `TooLarge` for `‖y‖ ≥ 2¹⁰²¹` (`NORM_MAX`); a
/// NaN in `y` without ±∞ passes and propagates.
fn check_norm(y: &[f64]) -> Result<(), StatError> {
    let norm = norm2(y);
    // `norm2` is NaN for data with ±∞, but a NaN alone can give that too.
    if norm.is_nan() && y.iter().any(|v| v.is_infinite()) {
        return Err(StatError::NonFinite("qr: y has ±∞"));
    }
    if norm >= NORM_MAX {
        return Err(StatError::TooLarge("qr: the norm of y is 2^1021 or more"));
    }
    Ok(())
}

/// Householder QR factor `X = Q R` of an `n × p` matrix, `n ≥ p`, without
/// column pivoting. `Q` is kept as its `p` reflectors, never formed.
#[derive(Debug, Clone)]
pub struct Qr {
    n: usize,
    p: usize,
    // As LAPACK `dgeqrf`: `R` on and above the diagonal of an `n × p`
    // column-major buffer, the reflector `v_j` below it (`v_j[j] = 1` implied).
    // Column `j` of this `R` is that of `X` times `col_scale(norms[j])`.
    a: Vec<f64>,
    // `τ_j`, with `H_j = I − τ_j v_j v_j'` and `Q = H_0 ⋯ H_{p−1}`.
    tau: Vec<f64>,
    // Original column norms, for the rank rule and `col_scale`; a buffer so
    // `refactor` does not allocate.
    norms: Vec<f64>,
}

/// Householder QR factor of the `n × p` column-major matrix `x` (GVL
/// §5.2.2), as LAPACK `dgeqrf` (reflectors by `dlarfg`).
///
/// Rank rule, R's `lm` (LINPACK `dqrdc2`, `tol = 1e-7`): before reflecting
/// column `j`, its norm left after removing the earlier columns,
/// `‖x[j..n, j]‖` at that step, is compared with its original norm `‖x_j‖`
/// (an original norm of 0 read as 1, so an all-zero column fails). Below
/// `1e-7 · ‖x_j‖` the column is a linear combination of the earlier ones and
/// the factor stops with [`StatError::RankDeficient`]` { column: j }`: the
/// first column R's `lm` reports as `NA`. No pivoting, so `R`'s columns stay
/// in the order of `x`. Norms do not overflow or underflow, so columns of any
/// finite scale, subnormal ones included, factor as long as each column's norm
/// is below 2¹⁰²¹ (≈ 2.2e307), past which the reflections would overflow.
///
/// Sums, here and in every [`Qr`] method that applies `Q` or `Q'`: each sum
/// of squares (the norms of the rank rule and of each Householder column) is
/// summed in four lanes, and each dot product of a reflector with a column
/// in four lanes that carry their rounding errors (TwoSum, the compensated
/// sum of Ogita, Rump & Oishi 2005). The order of every sum is fixed and only
/// correctly rounded `+`, `−`, `×` and `÷` are used, so a result is the same
/// bits on every run.
///
/// `x`: `n × p` column-major, finite, `n ≥ p`. `n = 0` or `p = 0` gives an
/// empty factor.
///
/// # Errors
/// [`StatError::MismatchedLengths`] if `x.len() != n·p`;
/// [`StatError::DomainError`] if `n < p`; [`StatError::NonFinite`] if an entry
/// is NaN or ±∞; [`StatError::TooLarge`] if `n·p` overflows `usize` or a
/// column's norm is 2¹⁰²¹ or more;
/// [`StatError::RankDeficient`] by the rank rule above.
///
/// ```
/// use commonstats::linalg::qr;
/// // y = 1 + 2x through four points: least squares recovers (1, 2).
/// let x = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 2.0, 3.0]; // columns: 1, x
/// let f = qr(&x, 4, 2).unwrap();
/// let b = f.solve_ls(&[1.0, 3.0, 5.0, 7.0]).unwrap();
/// assert!((b[0] - 1.0).abs() < 1e-14 && (b[1] - 2.0).abs() < 1e-14);
/// ```
pub fn qr(x: &[f64], n: usize, p: usize) -> Result<Qr, StatError> {
    qr_owned(x.to_vec(), n, p)
}

/// [`qr`] in the buffer of `x`.
pub(crate) fn qr_owned(x: Vec<f64>, n: usize, p: usize) -> Result<Qr, StatError> {
    if n < p {
        return Err(StatError::DomainError("qr: needs n ≥ p"));
    }
    check_len(n, p, x.len())?;
    check_finite(&x)?;
    let mut norms = alloc::vec![0.0; p];
    rank_norms(&x, n, &mut norms);
    Qr::from_scanned(x, n, p, norms)
}

fn check_finite(x: &[f64]) -> Result<(), StatError> {
    if x.iter().any(|v| !v.is_finite()) {
        return Err(StatError::NonFinite("qr: an entry is NaN or ±∞"));
    }
    Ok(())
}

/// `‖x_j‖` of the columns of the `n`-row matrix `x` into `out`, one per
/// column, a norm of 0 read as 1: what the QR rank rule compares with.
pub(crate) fn rank_norms(x: &[f64], n: usize, out: &mut [f64]) {
    for (s, col) in out.iter_mut().zip(x.chunks_exact(n.max(1))) {
        let norm = norm2(col);
        *s = if norm == 0.0 { 1.0 } else { norm };
    }
}

impl Qr {
    /// Rows of the factored matrix.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Columns of the factored matrix.
    pub fn p(&self) -> usize {
        self.p
    }

    /// Factor a new `x` of the same `n × p` into the buffers already held,
    /// with no allocation (the per-draw QR of a permutation test). Same rank
    /// rule and errors as [`qr`]; after an error the factor is not usable.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `x.len() != n·p`;
    /// [`StatError::NonFinite`] if an entry is NaN or ±∞;
    /// [`StatError::TooLarge`] if `n·p` overflows `usize` or a column's norm is
    /// 2¹⁰²¹ or more; [`StatError::RankDeficient`] as [`qr`].
    pub fn refactor(&mut self, x: &[f64]) -> Result<(), StatError> {
        let (n, p) = (self.n, self.p);
        check_len(n, p, x.len())?;
        check_finite(x)?;
        self.a.copy_from_slice(x);
        rank_norms(&self.a, n, &mut self.norms);
        self.householder()
    }

    /// Factor the finite `n × p` matrix `a`, already scanned for NaN and ±∞ by
    /// the caller, with the rank rule comparing column `j` with `norms[j]`
    /// (from [`rank_norms`], possibly of another matrix: [`Ols::fit`] factors
    /// a centred `x` against the norms of the uncentred one).
    ///
    /// [`Ols::fit`]: crate::Ols::fit
    pub(crate) fn from_scanned(
        a: Vec<f64>,
        n: usize,
        p: usize,
        norms: Vec<f64>,
    ) -> Result<Qr, StatError> {
        debug_assert!(n >= p && a.len() == n * p && norms.len() == p);
        let mut f = Qr {
            n,
            p,
            a,
            tau: alloc::vec![0.0; p],
            norms,
        };
        f.householder()?;
        Ok(f)
    }

    /// The Householder steps on `a` in place, against `norms`.
    fn householder(&mut self) -> Result<(), StatError> {
        let (n, p) = (self.n, self.p);
        if self.norms.iter().any(|&s| s >= NORM_MAX) {
            return Err(StatError::TooLarge("qr: a column's norm is 2^1021 or more"));
        }
        for (j, &norm) in self.norms.iter().enumerate() {
            let up = col_scale(norm);
            if up != 1.0 {
                for v in &mut self.a[j * n..(j + 1) * n] {
                    *v *= up;
                }
            }
        }
        for j in 0..p {
            let (done, rest) = self.a.split_at_mut((j + 1) * n);
            let col = &mut done[j * n + j..];
            // dlarfg: H (α, x̃)' = (β, 0)', β = −sign(α)·‖(α, x̃)‖,
            // τ = (β − α)/β, v = (1, x̃/(α − β)).
            let alpha = col[0];
            let tail_zero = col[1..].iter().all(|&v| v == 0.0);
            let tail_sq = sum_sq(&col[1..]);
            let plain = alpha * alpha + tail_sq;
            let left = norm2_from(plain, col);
            if left < RANK_TOL * (self.norms[j] * col_scale(self.norms[j])) {
                return Err(StatError::RankDeficient { column: j });
            }
            if tail_zero {
                self.tau[j] = 0.0; // already (α, 0)': H = I
                continue;
            }
            let beta = if alpha >= 0.0 { -left } else { left };
            let tau = (beta - alpha) / beta;
            let scale = 1.0 / (alpha - beta);
            for v in &mut col[1..] {
                *v *= scale;
            }
            col[0] = beta;
            self.tau[j] = tau;
            for other in rest.chunks_exact_mut(n) {
                reflect(col, tau, &mut other[j..]);
            }
        }
        Ok(())
    }

    /// `y ← Q'y = H_{p−1} ⋯ H_0 y`. `y`: length `n`.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `y.len() != n`;
    /// [`StatError::TooLarge`] if `‖y‖` is 2¹⁰²¹ or more;
    /// [`StatError::NonFinite`] if an entry is ±∞.
    /// NaN in `y` propagates.
    pub fn apply_qt(&self, y: &mut [f64]) -> Result<(), StatError> {
        check_len(self.n, 1, y.len())?;
        check_norm(y)?;
        self.qt(y);
        Ok(())
    }

    /// [`Qr::apply_qt`] for a `y` of length `n` and norm below 2¹⁰²¹, which
    /// the caller guarantees.
    pub(crate) fn qt(&self, y: &mut [f64]) {
        for j in 0..self.p {
            reflect(
                &self.a[j * self.n + j..(j + 1) * self.n],
                self.tau[j],
                &mut y[j..],
            );
        }
    }

    /// `y ← Q y = H_0 ⋯ H_{p−1} y`. `y`: length `n`.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `y.len() != n`;
    /// [`StatError::TooLarge`] if `‖y‖` is 2¹⁰²¹ or more;
    /// [`StatError::NonFinite`] if an entry is ±∞.
    /// NaN in `y` propagates.
    pub fn apply_q(&self, y: &mut [f64]) -> Result<(), StatError> {
        check_len(self.n, 1, y.len())?;
        check_norm(y)?;
        self.q(y);
        Ok(())
    }

    /// [`Qr::apply_q`] for a `y` of length `n` and norm below 2¹⁰²¹, which
    /// the caller guarantees.
    fn q(&self, y: &mut [f64]) {
        for j in (0..self.p).rev() {
            reflect(
                &self.a[j * self.n + j..(j + 1) * self.n],
                self.tau[j],
                &mut y[j..],
            );
        }
    }

    /// `y ← (I − Q₁Q₁') y`, with `Q₁` the first `p` columns of `Q` (an
    /// orthonormal basis of the columns of `x`): the residual of `y` after
    /// least squares on `x`. Computed as `Q'y`, its first `p` entries zeroed,
    /// then `Q`. `y`: length `n`.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `y.len() != n`;
    /// [`StatError::TooLarge`] if `‖y‖` is 2¹⁰²¹ or more;
    /// [`StatError::NonFinite`] if an entry is ±∞.
    /// NaN in `y` propagates.
    pub fn project_out(&self, y: &mut [f64]) -> Result<(), StatError> {
        check_len(self.n, 1, y.len())?;
        check_norm(y)?;
        // `Q'y` and the projection have the norm of `y` or less, so `Q` needs
        // no check.
        self.qt(y);
        y[..self.p].fill(0.0);
        self.q(y);
        Ok(())
    }

    /// Least-squares coefficients `b = argmin ‖y − x b‖` (GVL §5.3.3): `Q'y`,
    /// then back substitution `R b = (Q'y)[..p]`. `y`: length `n`. Returns
    /// `p` coefficients.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `y.len() != n`;
    /// [`StatError::TooLarge`] if `‖y‖` is 2¹⁰²¹ or more;
    /// [`StatError::NonFinite`] if an entry is ±∞.
    /// NaN in `y` propagates.
    pub fn solve_ls(&self, y: &[f64]) -> Result<Vec<f64>, StatError> {
        let mut c = y.to_vec();
        self.apply_qt(&mut c)?;
        c.truncate(self.p);
        self.solve_r(&mut c);
        Ok(c)
    }

    /// `c ← R⁻¹ c` by back substitution, `R` the leading `c.len()` square
    /// block: `c[i] = (c[i] − Σ_{k>i} R[i][k] c[k]) / R[i][i]` on the stored
    /// `R`, then `c[i]` times the scale of column `i`.
    pub(crate) fn solve_r(&self, c: &mut [f64]) {
        self.solve_stored_r(c);
        for (c, &norm) in c.iter_mut().zip(&self.norms) {
            *c *= col_scale(norm);
        }
    }

    /// [`Qr::solve_r`] with the stored `R`, the scales left out.
    fn solve_stored_r(&self, c: &mut [f64]) {
        let n = self.n;
        for i in (0..c.len()).rev() {
            let mut s = c[i];
            for k in i + 1..c.len() {
                s -= self.a[k * n + i] * c[k];
            }
            c[i] = s / self.a[i * n + i];
        }
    }

    /// `z ← R⁻ᵀ z` by forward substitution, `R` the leading `z.len()` square
    /// block: `z[i] = (z[i] − Σ_{k<i} R[k][i] z[k]) / R[i][i]`, the terms
    /// subtracted in ascending `k`, on the stored `R` and `z[i]` times the
    /// scale of column `i`.
    pub(crate) fn solve_rt(&self, z: &mut [f64]) {
        let n = self.n;
        for i in 0..z.len() {
            let mut s = z[i] * col_scale(self.norms[i]);
            for k in 0..i {
                s -= self.a[i * n + k] * z[k];
            }
            z[i] = s / self.a[i * n + i];
        }
    }

    /// The inverse of the stored `R`, `p × p` column-major upper triangular:
    /// column `j` solves `R c = e_j`. Row `i` times the scale of column `i` is
    /// that of `R⁻¹`.
    fn stored_r_inv(&self) -> Vec<f64> {
        let p = self.p;
        let mut rinv = alloc::vec![0.0; p * p];
        for (j, col) in rinv.chunks_exact_mut(p.max(1)).take(p).enumerate() {
            col[j] = 1.0;
            self.solve_stored_r(&mut col[..j + 1]);
        }
        rinv
    }

    /// `(w, up)` for each `j` with `w·up = ‖row j of R⁻¹‖`, which is
    /// `√((X'X)⁻¹[j][j])` without squaring entries that may overflow or
    /// underflow. `up` is the scale of column `j`, kept apart because `w·up`
    /// overflows for a norm below 5.6e-309 where `σ·w·up` need not.
    pub(crate) fn rinv_row_norms(&self) -> Vec<(f64, f64)> {
        let p = self.p;
        let rinv = self.stored_r_inv();
        let mut row = Vec::with_capacity(p);
        (0..p)
            .map(|j| {
                row.clear();
                row.extend((j..p).map(|k| rinv[k * p + j]));
                (norm2(&row), col_scale(self.norms[j]))
            })
            .collect()
    }

    /// `√(Σ_j w_j²·‖row j of R⁻¹‖²)`: with `w` the column norms of the matrix
    /// whose rounding matters, about how far relative errors of ε in its columns
    /// turn the space they span, in units of ε. At least `√p` for the norms of
    /// `X` itself. `buf`: length `p`.
    pub(crate) fn rinv_norm(&self, w: &[f64], buf: &mut [f64]) -> f64 {
        let mut sum = 0.0;
        for j in 0..self.p {
            let c = &mut buf[..j + 1];
            c.fill(0.0);
            c[j] = 1.0;
            self.solve_stored_r(c);
            for ((c, w), &norm) in c.iter().zip(w).zip(&self.norms) {
                let v = c * w * col_scale(norm);
                sum += v * v;
            }
        }
        math::sqrt(sum)
    }

    /// `(X'X)⁻¹ = R⁻¹ R⁻ᵀ`, `p × p` column-major and symmetric, from `R`
    /// alone: the covariance of the least-squares coefficients over `σ²`.
    pub fn xtx_inv(&self) -> Vec<f64> {
        let p = self.p;
        let mut rinv = self.stored_r_inv();
        for col in rinv.chunks_exact_mut(p.max(1)) {
            for (v, &norm) in col.iter_mut().zip(&self.norms) {
                *v *= col_scale(norm);
            }
        }
        let mut out = alloc::vec![0.0; p * p];
        for i in 0..p {
            for j in 0..=i {
                // (R⁻¹R⁻ᵀ)[i][j] = Σ_{k ≥ i} R⁻¹[i][k] R⁻¹[j][k], i ≥ j.
                let s: f64 = (i..p).map(|k| rinv[k * p + i] * rinv[k * p + j]).sum();
                out[j * p + i] = s;
                out[i * p + j] = s;
            }
        }
        out
    }
}

/// `y ← H y`, `H = I − τ v v'`, with `v = (1, col[1..])` and `y` of the same
/// length: `s = τ (y[0] + Σ v_i y_i)`, `y ← y − s v`.
///
/// The dot product is compensated: the products `v_i y_i` are plain f64,
/// summed in four lanes (lane `k` takes the entries at `4i + k`), each lane
/// carrying the rounding error of its additions by TwoSum. Then `y[0]` and
/// the lanes in order, then the last `len mod 4` products in order, are added
/// by TwoSum; the result is that sum plus `e + ((c₀ + c₁) + (c₂ + c₃))`, `e`
/// the errors of these last additions and `c_k` those of lane `k`.
fn reflect(col: &[f64], tau: f64, y: &mut [f64]) {
    if tau == 0.0 {
        return;
    }
    let (v, w) = (&col[1..], &y[1..]);
    let (mut l, mut c) = ([0.0f64; 4], [0.0f64; 4]);
    let (vc, wc) = (v.chunks_exact(4), w.chunks_exact(4));
    let (vr, wr) = (vc.remainder(), wc.remainder());
    for (a, b) in vc.zip(wc) {
        for k in 0..4 {
            let (t, e) = two_sum(l[k], a[k] * b[k]);
            l[k] = t;
            c[k] += e;
        }
    }
    let (mut s, mut e) = two_sum(y[0], l[0]);
    for &lk in &l[1..] {
        let (t, f) = two_sum(s, lk);
        s = t;
        e += f;
    }
    for (a, b) in vr.iter().zip(wr) {
        let (t, f) = two_sum(s, a * b);
        s = t;
        e += f;
    }
    let mut s = s + (e + ((c[0] + c[1]) + (c[2] + c[3])));
    s *= tau;
    y[0] -= s;
    for (v, yi) in col[1..].iter().zip(&mut y[1..]) {
        *yi -= s * v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qr_solves_and_projects() {
        // y = 2 + 3x − x² exactly at five points: zero residual.
        let xs = [-1.0, 0.0, 1.0, 2.5, 4.0];
        let mut x = Vec::new();
        for pow in 0..3 {
            x.extend(xs.iter().map(|&v: &f64| v.powi(pow)));
        }
        let y: Vec<f64> = xs.iter().map(|&v| 2.0 + 3.0 * v - v * v).collect();
        let f = qr(&x, 5, 3).unwrap();
        let b = f.solve_ls(&y).unwrap();
        for (got, want) in b.iter().zip([2.0, 3.0, -1.0]) {
            assert!((got - want).abs() < 1e-13, "{got} vs {want}");
        }
        let mut r = y.clone();
        f.project_out(&mut r).unwrap();
        assert!(r.iter().all(|v| v.abs() < 1e-13));
        // Q is orthogonal: Q Q' y = y.
        let mut z = y.clone();
        f.apply_qt(&mut z).unwrap();
        f.apply_q(&mut z).unwrap();
        assert!(z.iter().zip(&y).all(|(a, b)| (a - b).abs() < 1e-13));
        // (X'X)⁻¹ times X'X is I.
        let inv = f.xtx_inv();
        for i in 0..3 {
            for j in 0..3 {
                let s: f64 = (0..3)
                    .map(|k| {
                        let xtx: f64 = (0..5).map(|r| x[r + 5 * k] * x[r + 5 * j]).sum();
                        inv[i + 3 * k] * xtx
                    })
                    .sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((s - want).abs() < 1e-12, "({i}, {j}): {s}");
            }
        }
    }

    #[test]
    fn qr_rank_rule_and_edges() {
        // Column 1 is all zero; column 2 duplicates column 0.
        let zero = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(
            qr(&zero, 3, 2).unwrap_err(),
            StatError::RankDeficient { column: 1 }
        );
        let dup = [1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 1.0, 2.0, 3.0];
        assert_eq!(
            qr(&dup, 3, 3).unwrap_err(),
            StatError::RankDeficient { column: 2 }
        );
        assert!(matches!(
            qr(&[1.0, 2.0], 1, 2),
            Err(StatError::DomainError(_))
        ));
        assert!(matches!(
            qr(&[1.0, f64::INFINITY], 2, 1),
            Err(StatError::NonFinite(_))
        ));
        assert_eq!(
            qr(&[1.0, 2.0], 3, 1).unwrap_err(),
            StatError::MismatchedLengths { a: 3, b: 2 }
        );
        // p = 0: an empty factor; Q'y = y and project_out keeps y.
        let f = qr(&[], 3, 0).unwrap();
        let mut y = [1.0, 2.0, 3.0];
        f.project_out(&mut y).unwrap();
        assert_eq!(y, [1.0, 2.0, 3.0]);
        assert!(f.solve_ls(&y).unwrap().is_empty() && f.xtx_inv().is_empty());
        assert_eq!(qr(&[], 0, 0).unwrap().n(), 0);
        // refactor reuses the buffers for a new matrix of the same shape.
        let mut f = qr(&[1.0, 0.0, 0.0, 1.0], 2, 2).unwrap();
        f.refactor(&[2.0, 0.0, 0.0, 4.0]).unwrap();
        assert_eq!(f.solve_ls(&[2.0, 4.0]).unwrap(), [1.0, 1.0]);
        assert!(f.refactor(&[1.0, 2.0, 2.0, 4.0]).is_err());
    }

    #[test]
    fn qr_norm_limit() {
        // Below 2^1021 a design and y scaled by powers of two give the
        // coefficients of the ordinary fit, scaled back; at 2^1021 both are
        // refused: past it `α − β` and the reflection sums can overflow.
        let up = |v: &[f64], e: i32| -> Vec<f64> { v.iter().map(|t| t * 2f64.powi(e)).collect() };
        let x = [1.0, 0.0, 1.0, 0.0, 0.5, 0.25, 0.0, 1.0, 0.0, 1.0, 0.75, 0.5];
        let y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.5];
        let base = qr(&x, 6, 2).unwrap().solve_ls(&y).unwrap();
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-15 * b.abs();
        let big_x = qr(&up(&x, 1019), 6, 2).unwrap();
        for (b, &want) in big_x.solve_ls(&y).unwrap().iter().zip(&base) {
            assert!(close(b * 2f64.powi(1019), want));
        }
        // ‖y‖ ≈ 2^1020.3.
        let big_y = qr(&x, 6, 2).unwrap().solve_ls(&up(&y, 1017)).unwrap();
        for (b, &want) in big_y.iter().zip(&base) {
            assert!(close(b * 2f64.powi(-1017), want));
        }
        let large = |r: Result<(), StatError>| matches!(r, Err(StatError::TooLarge(_)));
        let inf_y = |r: Result<(), StatError>| matches!(r, Err(StatError::NonFinite(_)));
        assert!(large(
            qr(&[1e308, 0.0, 1e308, 0.0, 1.0, 2.0], 6, 1).map(drop)
        ));
        assert!(large(qr(&up(&[1.0; 4], 1020), 4, 1).map(drop)));
        let f = qr(&x, 6, 2).unwrap();
        let mut huge = up(&y, 1018);
        assert!(large(f.solve_ls(&huge).map(drop)));
        assert!(large(f.apply_qt(&mut huge)));
        assert!(large(f.apply_q(&mut huge)));
        assert!(large(f.project_out(&mut huge)));
        // A NaN in y still propagates.
        let mut nan = y;
        nan[2] = f64::NAN;
        assert!(f.solve_ls(&nan).unwrap().iter().all(|b| b.is_nan()));
        // ±∞ in y does not, with a NaN beside it or not.
        for with in [y[0], f64::NAN] {
            for inf in [f64::INFINITY, f64::NEG_INFINITY] {
                let mut y = y;
                (y[0], y[3]) = (with, inf);
                assert!(inf_y(f.solve_ls(&y).map(drop)));
                assert!(inf_y(f.apply_qt(&mut y)));
                assert!(inf_y(f.apply_q(&mut y)));
                assert!(inf_y(f.project_out(&mut y)));
            }
        }
    }

    #[test]
    fn qr_rank_rule_holds_for_subnormal_columns() {
        // Column 1 is twice column 0, both a few hundred times 2^-1074.
        let c = [3.0, 1.0, 4.0, 1.0, 5.0].map(|v| v * 100.0 * 5e-324);
        let x: Vec<f64> = c.iter().copied().chain(c.iter().map(|v| 2.0 * v)).collect();
        assert_eq!(
            qr(&x, 5, 2).unwrap_err(),
            StatError::RankDeficient { column: 1 }
        );
    }
}
