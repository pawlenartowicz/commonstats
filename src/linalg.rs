//! Dense linear algebra for small statistical problems: Householder QR and
//! least squares, Cholesky and its triangular solves, and the Gram matrix.
//!
//! All matrices are `f64`, column-major (entry `(i, j)` of an `n`-row matrix
//! at `i + j·n`, as LAPACK). Pure Rust, one code path on every platform.
//! References: Golub & Van Loan, *Matrix Computations*, 4th ed. (GVL), §4.2
//! (Cholesky), §5.2.2 (Householder QR), §5.3.3 (least squares).
use crate::error::StatError;
use crate::math;
use alloc::vec::Vec;

/// Relative tolerance of the QR rank rule, R's `lm.fit` default (LINPACK
/// `dqrdc2`).
const RANK_TOL: f64 = 1e-7;

/// Householder QR factor `X = Q R` of an `n × p` matrix, `n ≥ p`, without
/// column pivoting. `Q` is kept as its `p` reflectors, never formed.
///
/// Storage, as LAPACK `dgeqrf`: `R` on and above the diagonal of an `n × p`
/// column-major buffer, the reflector `v_j` below it (`v_j[j] = 1` implied),
/// and `τ_j` per column, with `H_j = I − τ_j v_j v_j'` and `Q = H_0 ⋯ H_{p−1}`.
#[derive(Debug, Clone)]
pub struct Qr {
    n: usize,
    p: usize,
    a: Vec<f64>,
    tau: Vec<f64>,
    // Original column norms, for the rank rule; a buffer so `refactor` does
    // not allocate.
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
/// in the order of `x`. Norms are plain sums of squares: entries above about
/// `1e150` overflow them (shortcut: unscaled norms, upgrade to `dnrm2`
/// scaling if such data appears).
///
/// `x`: `n × p` column-major, finite, `n ≥ p`. `n = 0` or `p = 0` gives an
/// empty factor.
///
/// # Errors
/// [`StatError::MismatchedLengths`] if `x.len() != n·p`;
/// [`StatError::DomainError`] if `n < p` or an entry is NaN or ±∞;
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
    if n < p {
        return Err(StatError::DomainError("qr: needs n ≥ p"));
    }
    let mut f = Qr {
        n,
        p,
        a: alloc::vec![0.0; n * p],
        tau: alloc::vec![0.0; p],
        norms: alloc::vec![0.0; p],
    };
    f.refactor(x)?;
    Ok(f)
}

/// [`StatError::MismatchedLengths`] unless a slice of length `got` has the
/// `want` entries the matrix shape asks for.
fn check_len(want: usize, got: usize) -> Result<(), StatError> {
    if want == got {
        Ok(())
    } else {
        Err(StatError::MismatchedLengths { a: want, b: got })
    }
}

/// `Σ x²`.
fn sum_sq(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum()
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
    /// [`StatError::DomainError`] if an entry is NaN or ±∞;
    /// [`StatError::RankDeficient`] as [`qr`].
    pub fn refactor(&mut self, x: &[f64]) -> Result<(), StatError> {
        let (n, p) = (self.n, self.p);
        if x.len() != n * p {
            return Err(StatError::MismatchedLengths {
                a: n * p,
                b: x.len(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(StatError::DomainError("qr: an entry is NaN or ±∞"));
        }
        self.a.copy_from_slice(x);
        for (j, col) in self.a.chunks_exact(n.max(1)).take(p).enumerate() {
            let norm = math::sqrt(sum_sq(col));
            self.norms[j] = if norm == 0.0 { 1.0 } else { norm };
        }
        for j in 0..p {
            let (done, rest) = self.a.split_at_mut((j + 1) * n);
            let col = &mut done[j * n + j..];
            // dlarfg: H (α, x̃)' = (β, 0)', β = −sign(α)·‖(α, x̃)‖,
            // τ = (β − α)/β, v = (1, x̃/(α − β)).
            let alpha = col[0];
            let tail_sq = sum_sq(&col[1..]);
            let left = math::sqrt(alpha * alpha + tail_sq);
            if left < RANK_TOL * self.norms[j] {
                return Err(StatError::RankDeficient { column: j });
            }
            if tail_sq == 0.0 {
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
    /// [`StatError::MismatchedLengths`] if `y.len() != n`.
    pub fn apply_qt(&self, y: &mut [f64]) -> Result<(), StatError> {
        check_len(self.n, y.len())?;
        for j in 0..self.p {
            reflect(
                &self.a[j * self.n + j..(j + 1) * self.n],
                self.tau[j],
                &mut y[j..],
            );
        }
        Ok(())
    }

    /// `y ← Q y = H_0 ⋯ H_{p−1} y`. `y`: length `n`.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `y.len() != n`.
    pub fn apply_q(&self, y: &mut [f64]) -> Result<(), StatError> {
        check_len(self.n, y.len())?;
        for j in (0..self.p).rev() {
            reflect(
                &self.a[j * self.n + j..(j + 1) * self.n],
                self.tau[j],
                &mut y[j..],
            );
        }
        Ok(())
    }

    /// `y ← (I − Q₁Q₁') y`, with `Q₁` the first `p` columns of `Q` (an
    /// orthonormal basis of the columns of `x`): the residual of `y` after
    /// least squares on `x`. Computed as `Q'y`, its first `p` entries zeroed,
    /// then `Q`. `y`: length `n`.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `y.len() != n`.
    pub fn project_out(&self, y: &mut [f64]) -> Result<(), StatError> {
        self.apply_qt(y)?;
        y[..self.p].fill(0.0);
        self.apply_q(y)
    }

    /// Least-squares coefficients `b = argmin ‖y − x b‖` (GVL §5.3.3): `Q'y`,
    /// then back substitution `R b = (Q'y)[..p]`. `y`: length `n`. Returns
    /// `p` coefficients.
    ///
    /// # Errors
    /// [`StatError::MismatchedLengths`] if `y.len() != n`.
    pub fn solve_ls(&self, y: &[f64]) -> Result<Vec<f64>, StatError> {
        let mut c = y.to_vec();
        self.apply_qt(&mut c)?;
        c.truncate(self.p);
        self.solve_r(&mut c);
        Ok(c)
    }

    /// `c ← R⁻¹ c` by back substitution, `R` the leading `c.len()` square
    /// block: `c[i] = (c[i] − Σ_{k>i} R[i][k] c[k]) / R[i][i]`.
    fn solve_r(&self, c: &mut [f64]) {
        let n = self.n;
        for i in (0..c.len()).rev() {
            let mut s = c[i];
            for k in i + 1..c.len() {
                s -= self.a[k * n + i] * c[k];
            }
            c[i] = s / self.a[i * n + i];
        }
    }

    /// `(X'X)⁻¹ = R⁻¹ R⁻ᵀ`, `p × p` column-major and symmetric, from `R`
    /// alone: the covariance of the least-squares coefficients over `σ²`.
    pub fn xtx_inv(&self) -> Vec<f64> {
        let p = self.p;
        // Column j of R⁻¹ (upper triangular) solves R c = e_j.
        let mut rinv = alloc::vec![0.0; p * p];
        for (j, col) in rinv.chunks_exact_mut(p.max(1)).take(p).enumerate() {
            col[j] = 1.0;
            self.solve_r(&mut col[..j + 1]);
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
fn reflect(col: &[f64], tau: f64, y: &mut [f64]) {
    if tau == 0.0 {
        return;
    }
    let mut s = y[0];
    for (v, yi) in col[1..].iter().zip(&y[1..]) {
        s += v * yi;
    }
    s *= tau;
    y[0] -= s;
    for (v, yi) in col[1..].iter().zip(&mut y[1..]) {
        *yi -= s * v;
    }
}

/// Lower Cholesky factor `L` of the symmetric `n × n` matrix `a`, `a = L L'`
/// (GVL §4.2, as LAPACK `dpotrf` with `uplo = 'L'`), in place: the lower
/// triangle of `a` becomes `L` and the upper triangle is zeroed. Only the
/// lower triangle of `a` is read.
///
/// `L[j][j] = √(a[j][j] − Σ_{k<j} L[j][k]²)` and, for `i > j`,
/// `L[i][j] = (a[i][j] − Σ_{k<j} L[i][k] L[j][k]) / L[j][j]`. Summation
/// order, fixed so results are reproducible bit for bit: each entry starts
/// from `a[i][j]` and subtracts its terms in ascending `k`, one at a time
/// (the left-looking column update).
///
/// `a`: `n × n` column-major, `a.len() == n²`. Non-finite entries are not
/// scanned for: they reach a pivot and fail it.
///
/// # Errors
/// [`StatError::MismatchedLengths`] if `a.len() != n²`;
/// [`StatError::NotPositiveDefinite`]` { column: j }` when pivot `j` is not
/// a finite number `> 0`.
///
/// ```
/// use commonstats::linalg::{cholesky, solve_lower, solve_lower_t};
/// let mut a = [4.0, 2.0, 2.0, 10.0]; // L = [[2, 0], [1, 3]]
/// cholesky(&mut a, 2).unwrap();
/// assert_eq!(a, [2.0, 1.0, 0.0, 3.0]);
/// // Solve A x = b, b = A·(1, 1)' = (6, 12)': L⁻¹ then L'⁻¹.
/// let mut x = [6.0, 12.0];
/// solve_lower(&a, 2, &mut x).unwrap();
/// solve_lower_t(&a, 2, &mut x).unwrap();
/// assert_eq!(x, [1.0, 1.0]);
/// ```
pub fn cholesky(a: &mut [f64], n: usize) -> Result<(), StatError> {
    check_len(n * n, a.len())?;
    for j in 0..n {
        let (left, rest) = a.split_at_mut(j * n);
        let col = &mut rest[..n];
        for k in 0..j {
            let lk = &left[k * n..(k + 1) * n];
            let ljk = lk[j];
            for (c, &l) in col[j..].iter_mut().zip(&lk[j..]) {
                *c -= l * ljk;
            }
        }
        let d = col[j];
        if !(d.is_finite() && d > 0.0) {
            return Err(StatError::NotPositiveDefinite { column: j });
        }
        let l = math::sqrt(d);
        col[j] = l;
        for c in &mut col[j + 1..] {
            *c /= l;
        }
        col[..j].fill(0.0);
    }
    Ok(())
}

/// `x ← L⁻¹ x` by forward substitution, `L` from [`cholesky`]:
/// `x[i] = (x[i] − Σ_{k<i} L[i][k] x[k]) / L[i][i]`, the terms subtracted in
/// ascending `k`. `l`: `n × n` column-major; `x`: length `n`.
///
/// # Errors
/// [`StatError::MismatchedLengths`] if `l.len() != n²` or `x.len() != n`.
pub fn solve_lower(l: &[f64], n: usize, x: &mut [f64]) -> Result<(), StatError> {
    check_len(n * n, l.len())?;
    check_len(n, x.len())?;
    // Column form: x[k] is final once divided, then leaves every later x[i].
    for k in 0..n {
        let col = &l[k * n..(k + 1) * n];
        x[k] /= col[k];
        let xk = x[k];
        for (xi, &lik) in x[k + 1..].iter_mut().zip(&col[k + 1..]) {
            *xi -= lik * xk;
        }
    }
    Ok(())
}

/// `x ← L'⁻¹ x` by back substitution, `L` from [`cholesky`]:
/// `x[k] = (x[k] − Σ_{i>k} L[i][k] x[i]) / L[k][k]`, the terms subtracted in
/// descending `i` (a dot product down column `k` of `L`). `l`: `n × n`
/// column-major; `x`: length `n`.
///
/// # Errors
/// [`StatError::MismatchedLengths`] if `l.len() != n²` or `x.len() != n`.
pub fn solve_lower_t(l: &[f64], n: usize, x: &mut [f64]) -> Result<(), StatError> {
    check_len(n * n, l.len())?;
    check_len(n, x.len())?;
    for k in (0..n).rev() {
        let col = &l[k * n..(k + 1) * n];
        let mut s = x[k];
        for i in (k + 1..n).rev() {
            s -= col[i] * x[i];
        }
        x[k] = s / col[k];
    }
    Ok(())
}

/// Gram matrix `G = Σ_v v v'` of a set of vectors of length `m`, each stored
/// contiguously (`vectors` holds them back to back): `D D'` with one vector
/// per column of `D`.
///
/// Summation order, fixed so results are reproducible bit for bit: each
/// entry adds the products `v[a]·v[b]` of the vectors in their stored order,
/// one at a time. The lower triangle is accumulated 8 vectors per pass (the
/// remainder one per pass) and then mirrored.
///
/// `vectors`: length a multiple of `m`; `m ≥ 1` (`m = 0` gives an empty
/// matrix). Returns `m × m`, full and symmetric.
///
/// # Errors
/// [`StatError::DomainError`] if `vectors.len()` is not a multiple of `m`.
///
/// ```
/// use commonstats::linalg::gram;
/// // Vectors (1, 2) and (3, 4): G = [[1+9, 2+12], [2+12, 4+16]].
/// assert_eq!(gram(&[1.0, 2.0, 3.0, 4.0], 2).unwrap(), [10.0, 14.0, 14.0, 20.0]);
/// ```
pub fn gram(vectors: &[f64], m: usize) -> Result<Vec<f64>, StatError> {
    if m == 0 {
        return Ok(Vec::new());
    }
    if vectors.len() % m != 0 {
        return Err(StatError::DomainError(
            "gram: vectors.len() is not a multiple of m",
        ));
    }
    let mut g = alloc::vec![0.0f64; m * m];
    let mut blocks = vectors.chunks_exact(8 * m);
    for block in &mut blocks {
        let v: [&[f64]; 8] = core::array::from_fn(|k| &block[k * m..(k + 1) * m]);
        for a in 0..m {
            let xa: [f64; 8] = core::array::from_fn(|k| v[k][a]);
            let vb: [&[f64]; 8] = core::array::from_fn(|k| &v[k][..=a]);
            for (b, slot) in g[a * m..=a * m + a].iter_mut().enumerate() {
                let mut s = *slot;
                for k in 0..8 {
                    s += xa[k] * vb[k][b];
                }
                *slot = s;
            }
        }
    }
    for col in blocks.remainder().chunks_exact(m) {
        for (a, &x) in col.iter().enumerate() {
            for (slot, &y) in g[a * m..=a * m + a].iter_mut().zip(col) {
                *slot += x * y;
            }
        }
    }
    for a in 0..m {
        for b in 0..a {
            g[b * m + a] = g[a * m + b];
        }
    }
    Ok(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    // A 3 × 3 matrix with a hand factor: L = [[2,0,0],[1,3,0],[-1,2,1]].
    #[test]
    fn cholesky_and_solves_match_a_hand_example() {
        // Column-major L.
        let l = [2.0, 1.0, -1.0, 0.0, 3.0, 2.0, 0.0, 0.0, 1.0];
        let mut a = [0.0f64; 9];
        for i in 0..3 {
            for j in 0..3 {
                a[i + 3 * j] = (0..3).map(|k| l[i + 3 * k] * l[j + 3 * k]).sum();
            }
        }
        cholesky(&mut a, 3).unwrap();
        assert_eq!(a, l);
        // L x = b with x = [1, 2, 3]: b = [2, 7, 6].
        let mut b = [2.0, 7.0, 6.0];
        solve_lower(&a, 3, &mut b).unwrap();
        assert_eq!(b, [1.0, 2.0, 3.0]);
        // L' x = b with x = [1, 2, 3]: b = [2·1 + 1·2 − 1·3, 3·2 + 2·3, 3].
        let mut b = [1.0, 12.0, 3.0];
        solve_lower_t(&a, 3, &mut b).unwrap();
        assert_eq!(b, [1.0, 2.0, 3.0]);
    }

    #[test]
    fn non_positive_definite_is_refused() {
        let mut a = [1.0, 2.0, 2.0, 1.0];
        assert_eq!(
            cholesky(&mut a, 2),
            Err(StatError::NotPositiveDefinite { column: 1 })
        );
        let mut a = [f64::NAN, 0.0, 0.0, 1.0];
        assert_eq!(
            cholesky(&mut a, 2),
            Err(StatError::NotPositiveDefinite { column: 0 })
        );
    }

    /// neurostats's row-major Cholesky and solves (its `chol.rs`), the
    /// summation order [`cholesky`], [`solve_lower`] and [`solve_lower_t`]
    /// must reproduce bit for bit.
    fn chol_row_major(a: &mut [f64], n: usize) {
        for j in 0..n {
            for i in j..n {
                let mut s = a[i * n + j];
                for k in 0..j {
                    s -= a[i * n + k] * a[j * n + k];
                }
                a[i * n + j] = if i == j {
                    math::sqrt(s)
                } else {
                    s / a[j * n + j]
                };
            }
        }
    }

    #[test]
    fn cholesky_keeps_the_row_major_order() {
        let n = 40;
        // G + λI from non-integer vectors, as neurostats's GLS factor.
        let v: Vec<f64> = (0..3 * n * n)
            .map(|i| math::sin(i as f64 * 0.377) + 0.1)
            .collect();
        let mut a = gram(&v, n).unwrap();
        for j in 0..n {
            a[j * n + j] += 0.731;
        }
        let mut row = a.clone();
        chol_row_major(&mut row, n);
        let mut col = a;
        cholesky(&mut col, n).unwrap();
        for i in 0..n {
            for j in 0..=i {
                assert_eq!(
                    col[i + j * n].to_bits(),
                    row[i * n + j].to_bits(),
                    "({i}, {j})"
                );
            }
        }
        let b: Vec<f64> = (0..n).map(|i| math::cos(i as f64)).collect();
        // Row-major forward and back substitution of chol.rs.
        let mut want = b.clone();
        for i in 0..n {
            let mut s = want[i];
            for k in 0..i {
                s -= row[i * n + k] * want[k];
            }
            want[i] = s / row[i * n + i];
        }
        let mut got = b;
        solve_lower(&col, n, &mut got).unwrap();
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        for i in (0..n).rev() {
            want[i] /= row[i * n + i];
            let xi = want[i];
            for k in 0..i {
                want[k] -= row[i * n + k] * xi;
            }
        }
        solve_lower_t(&col, n, &mut got).unwrap();
        assert!(
            got.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }

    /// The one-vector-per-pass order every `gram` entry must reproduce.
    fn gram_one_per_pass(vectors: &[f64], m: usize) -> Vec<f64> {
        let mut g = alloc::vec![0.0f64; m * m];
        for col in vectors.chunks_exact(m) {
            for (a, &x) in col.iter().enumerate() {
                for (slot, &y) in g[a * m..a * m + a + 1].iter_mut().zip(col) {
                    *slot += x * y;
                }
            }
        }
        for a in 0..m {
            for b in 0..a {
                g[b * m + a] = g[a * m + b];
            }
        }
        g
    }

    #[test]
    fn gram_keeps_the_one_per_pass_order() {
        let m = 13;
        // Values with many significant bits, so a reordered sum shows.
        let v: Vec<f64> = (0..21 * m)
            .map(|i| math::sin(i as f64 * 0.7311) * 1e3 + 1.0 / (i as f64 + 1.0))
            .collect();
        for count in [16, 21, 3] {
            let x = &v[..count * m];
            let got = gram(x, m).unwrap();
            let want = gram_one_per_pass(x, m);
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{count}"
            );
        }
        assert!(gram(&[], 0).unwrap().is_empty());
        // Lengths that do not fit the shape are errors in release builds too.
        assert!(gram(&[1.0, 2.0, 3.0], 2).is_err());
        assert!(solve_lower(&[2.0, 1.0, 0.0, 3.0], 2, &mut [2.0, 7.0, 99.0]).is_err());
        assert!(cholesky(&mut [4.0, 2.0, 2.0], 2).is_err());
    }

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
            Err(StatError::DomainError(_))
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
}
