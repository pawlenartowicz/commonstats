//! Dense linear algebra for small statistical problems: Householder QR and
//! least squares, Cholesky and its triangular solves, the Gram matrix, and the
//! top-k eigenpairs of a symmetric tridiagonal matrix.
//!
//! All matrices are `f64`, column-major (entry `(i, j)` of an `n`-row matrix
//! at `i + j·n`, as LAPACK). Pure Rust, one code path on every platform.
//! References: Golub & Van Loan, *Matrix Computations*, 4th ed. (GVL), §4.2
//! (Cholesky), §5.2.2 (Householder QR), §5.3.3 (least squares), §8.4.1
//! (Sturm bisection for tridiagonal eigenvalues).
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

/// Eigenvalues and eigenvectors of a symmetric matrix of order `n`.
///
/// `values` ascending; `vectors` column-major, `n × values.len()`, column `j`
/// the unit eigenvector of `values[j]`. Sign rule: the largest-magnitude
/// entry of each vector is positive.
#[derive(Debug, Clone, PartialEq)]
pub struct SymEig {
    /// Order of the matrix.
    pub n: usize,
    /// Eigenvalues, ascending.
    pub values: Vec<f64>,
    /// Eigenvectors, column-major `n × values.len()`.
    pub vectors: Vec<f64>,
}

/// The `k` largest eigenpairs of the symmetric tridiagonal matrix `T` with
/// diagonal `d` (length `m`) and off-diagonal `e` (length `m − 1`), as
/// [`SymEig`] with `n = m`, values ascending and vectors `m × k`.
///
/// Method, LAPACK `dstebz` + `dstein`: `T` splits into blocks where
/// `e_i² < ε²|d_i d_{i+1}| + f64::MIN_POSITIVE`; in each block, eigenvalues
/// by bisection on Kahan's Sturm count (GVL §8.4.1) to a bracket of
/// `max(2ε·max(|lo|, |hi|), ε·‖T_block‖, pivmin)`, every count narrowing all
/// target brackets; eigenvectors by inverse iteration with tridiagonal LU
/// and partial pivoting from fixed-seed start vectors, so the result depends
/// only on the input. The `k` largest are taken over all blocks; a 1 × 1
/// block contributes its entry exactly. `T` is first scaled by the power of
/// two that brings its largest entry into `[1, 2)` (exact, except for entries
/// below `2^-1022` after scaling, which flush to 0).
///
/// Departures from LAPACK: the LU is `dgttrf`'s (LAPACK `dstein` uses
/// `dlagtf`), and inverse iteration runs up to 5 solves until `dstein`'s
/// growth test passes, then 2 more (`dstein` caps the total at 5).
///
/// Eigenvalues agree with SciPy's `eigh_tridiagonal` (`dstebz` + `dstein`) to
/// `m·ε·‖T‖₁`. Measured on 3000 random tridiagonal matrices (`m ≤ 121`, among
/// them near-diagonal, near-zero-cluster, glued Wilkinson and scaled ones) and
/// on Toeplitz, Wilkinson, graded and rank-deficient cases up to `m = 1000`:
/// residual `‖TZ − ZΛ‖_F` below `0.6·m·ε·‖T‖₁`, `‖Z'Z − I‖_F` below
/// `3·m·ε` (worst 2.75, the Toeplitz matrix `d = 0`, `e = 1`, `m = 101`,
/// where SciPy gives 2.84).
///
/// Speed: about 26 ms at `m = 924`, `k = 50` (random entries, one core at
/// 2.2 GHz).
///
/// `k = 0` or `m = 0` returns empty `values` and `vectors`.
///
/// # Errors
/// [`StatError::MismatchedLengths`] if `m ≥ 1` and `e.len() + 1 != m`;
/// [`StatError::DomainError`] for a non-finite entry or `k > m`;
/// [`StatError::NoConvergence`] if inverse iteration fails `dstein`'s growth
/// test after 5 solves.
///
/// ```
/// use commonstats::linalg::tridiag_top_k;
/// // [[2, 1], [1, 2]] has eigenvalues 1 and 3; (1, 1)/√2 belongs to 3.
/// let r = tridiag_top_k(&[2.0, 2.0], &[1.0], 1).unwrap();
/// assert!((r.values[0] - 3.0).abs() < 1e-15);
/// assert!((r.vectors[0] - 0.5f64.sqrt()).abs() < 1e-15);
/// assert!((r.vectors[1] - 0.5f64.sqrt()).abs() < 1e-15);
/// ```
pub fn tridiag_top_k(d: &[f64], e: &[f64], k: usize) -> Result<SymEig, StatError> {
    let m = d.len();
    if m >= 1 && e.len() + 1 != m {
        return Err(StatError::MismatchedLengths { a: m, b: e.len() });
    }
    if d.iter().chain(e).any(|x| !x.is_finite()) {
        return Err(StatError::DomainError("tridiag_top_k: non-finite entry"));
    }
    if k > m {
        return Err(StatError::DomainError("tridiag_top_k: k > m"));
    }
    if k == 0 {
        return Ok(SymEig {
            n: m,
            values: Vec::new(),
            vectors: Vec::new(),
        });
    }
    // Work on T·2^-p, the largest entry in [1, 2): keeps e², pivots and the
    // inverse-iteration growth far from overflow and underflow.
    let big = d.iter().chain(e).fold(0.0f64, |a, x| a.max(x.abs()));
    let p = if big > 0.0 { libm::ilogb(big) } else { 0 };
    let ds: Vec<f64> = d.iter().map(|&x| libm::scalbn(x, -p)).collect();
    let es: Vec<f64> = e.iter().map(|&x| libm::scalbn(x, -p)).collect();

    // Block boundaries, `dstebz`'s split test; each block's eigenpairs are T's.
    let eps2 = f64::EPSILON * f64::EPSILON;
    let mut starts = alloc::vec![0];
    for i in 0..m - 1 {
        if es[i] * es[i] < eps2 * (ds[i] * ds[i + 1]).abs() + f64::MIN_POSITIVE {
            starts.push(i + 1);
        }
    }
    starts.push(m);

    // The k largest over the top-k candidates of every block, stable on ties.
    let mut cand: Vec<(f64, usize)> = Vec::new();
    for (b, w) in starts.windows(2).enumerate() {
        let (lo, hi) = (w[0], w[1]);
        if hi - lo == 1 {
            cand.push((ds[lo], b));
        } else {
            let vals = top_eigenvalues(&ds[lo..hi], &es[lo..hi - 1], k.min(hi - lo));
            cand.extend(vals.into_iter().map(|v| (v, b)));
        }
    }
    cand.sort_by(|x, y| x.0.total_cmp(&y.0));
    let cand = &cand[cand.len() - k..];

    let mut vectors = alloc::vec![0.0f64; m * k];
    for (b, w) in starts.windows(2).enumerate() {
        let (lo, hi) = (w[0], w[1]);
        let cols: Vec<usize> = (0..k).filter(|&j| cand[j].1 == b).collect();
        if cols.is_empty() {
            continue;
        }
        let size = hi - lo;
        let zb = if size == 1 {
            alloc::vec![1.0]
        } else {
            let vals: Vec<f64> = cols.iter().map(|&j| cand[j].0).collect();
            inverse_iteration(&ds[lo..hi], &es[lo..hi - 1], &vals)?
        };
        for (t, &j) in cols.iter().enumerate() {
            vectors[j * m + lo..j * m + hi].copy_from_slice(&zb[t * size..(t + 1) * size]);
        }
    }
    let values = cand.iter().map(|c| libm::scalbn(c.0, p)).collect();
    Ok(SymEig {
        n: m,
        values,
        vectors,
    })
}

/// Seed of the start vectors of inverse iteration: results depend only on
/// the input, never on a caller's RNG.
const TRIDIAG_SEED: u64 = 0x7472_6964_6961_6731;

/// Eigenvectors of one unsplit block `T` for its ascending eigenvalues
/// `values` by inverse iteration (LAPACK `dstein`), column-major
/// `m × values.len()`, `m ≥ 2`.
///
/// Per eigenvalue: factor `T − λI` by tridiagonal LU with partial pivoting
/// (`dgttrf`); solve from a fixed-seed start vector, the right-hand side
/// scaled first to `max|x| = m‖T‖₁ max(ε, |u_mm|)`, with `dlagts`'s pivot
/// perturbation (a pivot moves by `±tol`, doubling, only when the division
/// would overflow; `tol = ε·max|U|`), until `max|x| ≥ √(0.1/m)` (at most 5
/// solves), then 2 more. An eigenvalue closer than `10ε|λ|` to the previous
/// one is moved to `10ε|λ|` above it; within a cluster (neighbours closer
/// than `10⁻³‖T‖₁`) each solve is followed by modified Gram–Schmidt against
/// the cluster's earlier vectors.
fn inverse_iteration(d: &[f64], e: &[f64], values: &[f64]) -> Result<Vec<f64>, StatError> {
    let (m, k) = (d.len(), values.len());
    let eps = f64::EPSILON;
    let norm1 = gershgorin(d, e).0;
    let growth = math::sqrt(0.1 / m as f64);
    let mut z = alloc::vec![0.0f64; m * k];
    // LU of T − λI: U's diagonal and two superdiagonals, L's multipliers,
    // and whether rows i and i+1 were swapped at step i.
    let (mut u0, mut u1, mut u2) = (
        alloc::vec![0.0; m],
        alloc::vec![0.0; m],
        alloc::vec![0.0; m],
    );
    let (mut l, mut swap) = (alloc::vec![0.0; m], alloc::vec![false; m]);
    let mut x = alloc::vec![0.0f64; m];
    let (mut prev, mut cluster) = (0.0f64, 0);
    for j in 0..k {
        let mut lam = values[j];
        if j > 0 {
            let pert = 10.0 * eps * lam.abs();
            if lam - prev < pert {
                lam = prev + pert;
            }
            if lam - prev > 1e-3 * norm1 {
                cluster = j;
            }
        }
        prev = lam;

        for i in 0..m {
            u0[i] = d[i] - lam;
            u1[i] = if i + 1 < m { e[i] } else { 0.0 };
            u2[i] = 0.0;
        }
        for i in 0..m - 1 {
            let (a, b) = (u0[i], e[i]);
            if a.abs() >= b.abs() {
                swap[i] = false;
                l[i] = if a != 0.0 { b / a } else { 0.0 };
                u0[i + 1] -= l[i] * u1[i];
            } else {
                swap[i] = true;
                let f = a / b;
                l[i] = f;
                u0[i] = b;
                let t = u1[i];
                u1[i] = u0[i + 1];
                u0[i + 1] = t - f * u0[i + 1];
                if i + 2 < m {
                    u2[i] = u1[i + 1];
                    u1[i + 1] *= -f;
                }
            }
        }
        let umax = u0
            .iter()
            .chain(&u1)
            .chain(&u2)
            .fold(0.0f64, |a, v| a.max(v.abs()));
        let tol = if umax > 0.0 { eps * umax } else { eps };

        let mut rng = crate::rng::CommonStatsRng::new(TRIDIAG_SEED, j as u64);
        for xi in x.iter_mut() {
            *xi = (rng.next_u32() as f64 + 0.5) / 2147483648.0 - 1.0;
        }
        let target = m as f64 * norm1 * eps.max(u0[m - 1].abs());
        let mut passed = 0;
        for solves in 1.. {
            let big = x.iter().fold(0.0f64, |a, v| a.max(v.abs()));
            if big > 0.0 {
                let s = target / big;
                x.iter_mut().for_each(|v| *v *= s);
            }
            for i in 0..m - 1 {
                if swap[i] {
                    let t = x[i];
                    x[i] = x[i + 1];
                    x[i + 1] = t - l[i] * x[i];
                } else {
                    x[i + 1] -= l[i] * x[i];
                }
            }
            for i in (0..m).rev() {
                let mut t = x[i];
                if i + 1 < m {
                    t -= u1[i] * x[i + 1];
                }
                if i + 2 < m {
                    t -= u2[i] * x[i + 2];
                }
                x[i] = perturbed_div(t, u0[i], tol);
            }
            for c in cluster..j {
                let zc = &z[c * m..(c + 1) * m];
                let dot: f64 = zc.iter().zip(&x).map(|(a, b)| a * b).sum();
                x.iter_mut().zip(zc).for_each(|(v, w)| *v -= dot * w);
            }
            if passed > 0 || x.iter().fold(0.0f64, |a, v| a.max(v.abs())) >= growth {
                passed += 1;
            }
            if passed == 3 {
                break;
            }
            if passed == 0 && solves == 5 {
                return Err(StatError::NoConvergence { iterations: 5 });
            }
        }

        let norm = math::sqrt(x.iter().map(|v| v * v).sum());
        let col = &mut z[j * m..(j + 1) * m];
        for (zi, xi) in col.iter_mut().zip(&x) {
            *zi = xi / norm;
        }
        // Sign rule on the stored column: its first largest-magnitude entry is positive.
        let top = (0..m).fold(0, |b, i| if col[i].abs() > col[b].abs() { i } else { b });
        if col[top] < 0.0 {
            col.iter_mut().for_each(|v| *v = -*v);
        }
    }
    Ok(z)
}

/// `t / a` for one back-substitution step, as LAPACK `dlagts` with job −1:
/// when the quotient would overflow (or `a = 0`), `a` moves away from 0 by
/// `tol`, then `2·tol`, `4·tol`, … until it does not. Ends by construction:
/// the step doubles until `|a| ≥ 1`.
fn perturbed_div(t: f64, a: f64, tol: f64) -> f64 {
    let (sfmin, bignum) = (f64::MIN_POSITIVE, 1.0 / f64::MIN_POSITIVE);
    let mut a = a;
    let mut pert = if a < 0.0 { -tol } else { tol };
    loop {
        let abs = a.abs();
        if abs < 1.0 {
            if abs < sfmin {
                if abs == 0.0 || t.abs() * sfmin > abs {
                    a += pert;
                    pert *= 2.0;
                    continue;
                }
                return (t * bignum) / (a * bignum);
            } else if t.abs() > abs * bignum {
                a += pert;
                pert *= 2.0;
                continue;
            }
        }
        return t / a;
    }
}

/// Number of eigenvalues of `T` below `x`: the count of negative pivots of
/// the LDLᵀ factor of `T − xI`, a pivot smaller than `pivmin` in magnitude
/// taken as `−pivmin` (Kahan's Sturm count, as LAPACK `dlaebz`).
fn sturm_count(d: &[f64], e: &[f64], x: f64, pivmin: f64) -> usize {
    let mut count = 0;
    let mut q = 1.0;
    for (i, &di) in d.iter().enumerate() {
        q = if i == 0 {
            di - x
        } else {
            di - x - e[i - 1] * e[i - 1] / q
        };
        if q.abs() < pivmin {
            q = -pivmin;
        }
        if q < 0.0 {
            count += 1;
        }
    }
    count
}

/// `‖T‖₁` (the largest column sum of `|T|`) and the Gershgorin interval.
fn gershgorin(d: &[f64], e: &[f64]) -> (f64, f64, f64) {
    let (mut norm1, mut lo, mut hi) = (0.0f64, f64::INFINITY, f64::NEG_INFINITY);
    for (i, &di) in d.iter().enumerate() {
        let r = if i > 0 { e[i - 1].abs() } else { 0.0 } + e.get(i).map_or(0.0, |x| x.abs());
        norm1 = norm1.max(di.abs() + r);
        lo = lo.min(di - r);
        hi = hi.max(di + r);
    }
    (norm1, lo, hi)
}

/// The `k` largest eigenvalues of `T`, ascending, by Sturm bisection
/// (LAPACK `dstebz`; GVL §8.4.1). All targets share one set of brackets:
/// every count narrows each bracket its point falls inside. A bracket stops
/// at `max(2ε·max(|lo|, |hi|), atoli, pivmin)` (`dlaebz`), with `dstebz`'s
/// default absolute tolerance `atoli = ε·max(|gl|, |gu|)` over the
/// Gershgorin interval `[gl, gu]`. `1 ≤ k ≤ m`.
fn top_eigenvalues(d: &[f64], e: &[f64], k: usize) -> Vec<f64> {
    let m = d.len();
    let eps = f64::EPSILON;
    let pivmin = f64::MIN_POSITIVE * e.iter().fold(1.0f64, |a, x| a.max(x * x));
    let (norm1, glo, ghi) = gershgorin(d, e);
    let atoli = eps * glo.abs().max(ghi.abs());
    let widen = 2.0 * m as f64 * eps * (ghi - glo).max(norm1);
    let first = m - k;
    let mut lo = alloc::vec![glo - widen; k];
    let mut hi = alloc::vec![ghi + widen; k];
    for t in 0..k {
        loop {
            let (a, b) = (lo[t], hi[t]);
            let mid = 0.5 * (a + b);
            let width = (2.0 * eps * a.abs().max(b.abs())).max(atoli).max(pivmin);
            // The bracket is narrow enough, or no float lies strictly inside it.
            if b - a <= width || mid <= a || mid >= b {
                break;
            }
            let c = sturm_count(d, e, mid, pivmin);
            for s in t..k {
                if lo[s] < mid && mid < hi[s] {
                    // λ_{first+s} < mid exactly when more than first+s eigenvalues lie below mid.
                    if c > first + s {
                        hi[s] = mid
                    } else {
                        lo[s] = mid
                    }
                }
            }
        }
    }
    lo.iter().zip(&hi).map(|(a, b)| 0.5 * (a + b)).collect()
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

    #[test]
    fn tridiag_rejects_bad_input() {
        assert_eq!(
            tridiag_top_k(&[1.0, 2.0], &[], 1),
            Err(StatError::MismatchedLengths { a: 2, b: 0 })
        );
        for (d, e, k) in [
            (&[1.0, f64::NAN][..], &[0.5][..], 1),
            (&[1.0, 2.0], &[f64::INFINITY], 1),
            (&[1.0, 2.0], &[0.5], 3),
        ] {
            assert!(matches!(
                tridiag_top_k(d, e, k),
                Err(StatError::DomainError(_))
            ));
        }
    }

    #[test]
    fn tridiag_trivial_sizes() {
        let r = tridiag_top_k(&[], &[], 0).unwrap();
        assert_eq!((r.n, r.values.len(), r.vectors.len()), (0, 0, 0));
        let r = tridiag_top_k(&[1.0, 2.0], &[0.5], 0).unwrap();
        assert_eq!((r.n, r.values.len(), r.vectors.len()), (2, 0, 0));
        let r = tridiag_top_k(&[-4.5], &[], 1).unwrap();
        assert_eq!(
            (r.n, r.values, r.vectors),
            (1, alloc::vec![-4.5], alloc::vec![1.0])
        );
    }

    fn toeplitz(m: usize, f: f64) -> (Vec<f64>, Vec<f64>) {
        (alloc::vec![2.0 * f; m], alloc::vec![-f; m - 1])
    }

    // Eigenvalue j (1-based, ascending) of the (2, −1) Toeplitz matrix.
    fn toeplitz_value(m: usize, j: usize) -> f64 {
        2.0 - 2.0 * (j as f64 * core::f64::consts::PI / (m + 1) as f64).cos()
    }

    #[test]
    fn sturm_count_diagonal() {
        let (d, e) = ([3.0, 1.0, 2.0], [0.0, 0.0]);
        let counts: Vec<usize> = [0.5, 1.5, 2.5, 3.5]
            .iter()
            .map(|&x| sturm_count(&d, &e, x, f64::MIN_POSITIVE))
            .collect();
        assert_eq!(counts, [0, 1, 2, 3]);
    }

    #[test]
    fn top_eigenvalues_toeplitz() {
        let (d, e) = toeplitz(100, 1.0);
        let v = top_eigenvalues(&d, &e, 10);
        let tol = 100.0 * f64::EPSILON * 4.0;
        for (i, &x) in v.iter().enumerate() {
            assert!((x - toeplitz_value(100, 91 + i)).abs() <= tol, "{i}: {x}");
        }
    }

    #[test]
    fn top_eigenvalues_two_by_two() {
        for (a, b, c) in [(1.0f64, 2.0f64, 3.0f64), (-1e3, 1e-3, 1e3)] {
            let h = (((a - c) / 2.0).powi(2) + b * b).sqrt();
            let want = [(a + c) / 2.0 - h, (a + c) / 2.0 + h];
            let v = top_eigenvalues(&[a, c], &[b], 2);
            let tol = 2.0 * f64::EPSILON * want[0].abs().max(want[1].abs());
            for i in 0..2 {
                assert!(
                    (v[i] - want[i]).abs() <= tol,
                    "{a} {b} {c}: {v:?} vs {want:?}"
                );
            }
        }
    }

    #[test]
    fn top_eigenvalues_scaled() {
        let (d, e) = toeplitz(100, 1.0);
        let base = top_eigenvalues(&d, &e, 10);
        for f in [1e150, 1e-150] {
            let (d, e) = toeplitz(100, f);
            let v = top_eigenvalues(&d, &e, 10);
            let tol = 100.0 * f64::EPSILON * 4.0 * f;
            for i in 0..10 {
                assert!((v[i] - base[i] * f).abs() <= tol, "{f}: {i}");
            }
        }
    }

    #[test]
    fn top_eigenvalues_indefinite() {
        let d: Vec<f64> = (0..20)
            .map(|i| if i % 2 == 0 { 5.0 } else { -5.0 })
            .collect();
        let v = top_eigenvalues(&d, &[1.0; 19], 20);
        assert!(v.windows(2).all(|w| w[0] <= w[1]));
        assert!(v.iter().sum::<f64>().abs() <= 20.0 * f64::EPSILON * 7.0);
    }

    // ‖TZ − ZΛ‖_F of a top-k result.
    fn tridiag_residual(d: &[f64], e: &[f64], r: &SymEig) -> f64 {
        let m = d.len();
        let mut s = 0.0;
        for (j, &lam) in r.values.iter().enumerate() {
            let z = &r.vectors[j * m..(j + 1) * m];
            for i in 0..m {
                let mut tz = d[i] * z[i];
                if i > 0 {
                    tz += e[i - 1] * z[i - 1];
                }
                if i + 1 < m {
                    tz += e[i] * z[i + 1];
                }
                s += (tz - lam * z[i]).powi(2);
            }
        }
        s.sqrt()
    }

    // ‖Z'Z − I‖_F.
    fn tridiag_orth(r: &SymEig) -> f64 {
        let (m, k) = (r.n, r.values.len());
        let mut s = 0.0;
        for a in 0..k {
            for b in 0..k {
                let dot: f64 = (0..m)
                    .map(|i| r.vectors[a * m + i] * r.vectors[b * m + i])
                    .sum();
                s += (dot - if a == b { 1.0 } else { 0.0 }).powi(2);
            }
        }
        s.sqrt()
    }

    // Largest |z − w| over a column, up to the sign of w.
    fn col_diff(z: &[f64], w: &[f64]) -> f64 {
        let p = z
            .iter()
            .zip(w)
            .fold(0.0f64, |a, (x, y)| a.max((x - y).abs()));
        let n = z
            .iter()
            .zip(w)
            .fold(0.0f64, |a, (x, y)| a.max((x + y).abs()));
        p.min(n)
    }

    // The first largest-magnitude entry of every column is positive.
    fn sign_rule_holds(r: &SymEig) -> bool {
        r.vectors.chunks_exact(r.n).all(|z| {
            let i = (0..z.len()).fold(0, |b, i| if z[i].abs() > z[b].abs() { i } else { b });
            z[i] > 0.0
        })
    }

    fn random_tridiag(m: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = crate::rng::CommonStatsRng::new(seed, 0);
        let mut u = || (rng.next_u32() as f64 + 0.5) / 2147483648.0 - 1.0;
        let d = (0..m).map(|_| u()).collect();
        let e = (0..m - 1).map(|_| u()).collect();
        (d, e)
    }

    #[test]
    fn tridiag_toeplitz_vectors() {
        let m = 100;
        let (d, e) = toeplitz(m, 1.0);
        let r = tridiag_top_k(&d, &e, 10).unwrap();
        assert!(sign_rule_holds(&r));
        let c = (2.0 / 101.0f64).sqrt();
        for t in 0..10 {
            let j = (91 + t) as f64;
            let w: Vec<f64> = (1..=m)
                .map(|i| c * (i as f64 * j * core::f64::consts::PI / 101.0).sin())
                .collect();
            assert!(col_diff(&r.vectors[t * m..(t + 1) * m], &w) <= 1e-12, "{t}");
        }
    }

    #[test]
    fn tridiag_residual_orthogonality() {
        let (td, te) = toeplitz(200, 1.0);
        let (rd, re) = random_tridiag(200, 7);
        for (d, e) in [(td, te), (rd, re)] {
            let r = tridiag_top_k(&d, &e, 50).unwrap();
            let norm1 = gershgorin(&d, &e).0;
            let m = 200.0 * f64::EPSILON;
            assert!(tridiag_residual(&d, &e, &r) <= m * norm1);
            assert!(tridiag_orth(&r) <= 2.0 * m);
        }
    }

    #[test]
    fn tridiag_repeated_eigenvalues() {
        let r = tridiag_top_k(&[1.0; 4], &[0.0; 3], 4).unwrap();
        assert!(
            r.values
                .iter()
                .all(|&v| (v - 1.0).abs() <= 4.0 * f64::EPSILON)
        );
        assert!(tridiag_orth(&r) <= 2.0 * 4.0 * f64::EPSILON);
    }

    #[test]
    fn tridiag_tie_at_cut() {
        let (d, e) = ([3.0, 3.0, 1.0], [0.0, 0.0]);
        let r = tridiag_top_k(&d, &e, 1).unwrap();
        assert!((r.values[0] - 3.0).abs() <= 12.0 * f64::EPSILON);
        assert!(tridiag_orth(&r) <= 30.0 * f64::EPSILON);
        assert!(r.vectors[2].abs() < 1e-15);
        let r = tridiag_top_k(&d, &e, 2).unwrap();
        assert!(
            r.values
                .iter()
                .all(|&v| (v - 3.0).abs() <= 12.0 * f64::EPSILON)
        );
        assert!(tridiag_orth(&r) <= 30.0 * f64::EPSILON);
    }

    #[test]
    fn tridiag_wilkinson() {
        let d: Vec<f64> = (0..21).map(|i: i32| (10 - i).abs() as f64).collect();
        let r = tridiag_top_k(&d, &[1.0; 20], 4).unwrap();
        assert!(r.values[3] - r.values[2] < 1e-13);
        assert!(tridiag_orth(&r) <= 2.0 * 21.0 * f64::EPSILON);
        assert!(tridiag_residual(&d, &[1.0; 20], &r) <= 21.0 * f64::EPSILON * 12.0);
    }

    #[test]
    fn tridiag_scaled_vectors() {
        let (d, e) = toeplitz(100, 1.0);
        let base = tridiag_top_k(&d, &e, 10).unwrap();
        for f in [1e150, 1e-150] {
            let (d, e) = toeplitz(100, f);
            let r = tridiag_top_k(&d, &e, 10).unwrap();
            for t in 0..10 {
                let z = &r.vectors[t * 100..(t + 1) * 100];
                assert!(
                    col_diff(z, &base.vectors[t * 100..(t + 1) * 100]) <= 1e-12,
                    "{f} {t}"
                );
            }
        }
    }

    #[test]
    fn tridiag_deterministic() {
        let (d, e) = random_tridiag(300, 11);
        let a = tridiag_top_k(&d, &e, 40).unwrap();
        assert_eq!(a, tridiag_top_k(&d, &e, 40).unwrap());
    }

    #[test]
    fn tridiag_zero_matrix() {
        let r = tridiag_top_k(&[0.0; 3], &[0.0; 2], 2).unwrap();
        assert_eq!(r.values, [0.0, 0.0]);
        assert!(tridiag_orth(&r) <= 3.0 * f64::EPSILON);
    }

    // Eigenvalue clusters within about ε‖T‖ of 0, weakly coupled: LAPACK's
    // absolute bisection tolerance, block splitting and overflow-only pivot
    // perturbation keep the vectors orthogonal.
    #[test]
    fn tridiag_near_zero_clusters() {
        let cases: [(&[f64], &[f64]); 3] = [
            (
                &[0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0],
                &[0.0, 1e-12, 1e-12, 0.0, 0.0, -1e-12],
            ),
            (&[1.0, 0.0, -1.0, 0.0, 0.0], &[1e-30, -1e-12, -1e-12, 1e-30]),
            (&[0.0, 0.0, -1.0], &[1e-30, 1e-12]),
        ];
        for (d, e) in cases {
            let m = d.len();
            let r = tridiag_top_k(d, e, m).unwrap();
            assert!(
                tridiag_orth(&r) <= 2.0 * m as f64 * f64::EPSILON,
                "{d:?}: {}",
                tridiag_orth(&r)
            );
            assert!(tridiag_residual(d, e, &r) <= m as f64 * f64::EPSILON * 2.0);
        }
    }

    #[test]
    fn tridiag_entries_near_max() {
        let r = tridiag_top_k(&[f64::MAX, -f64::MAX], &[0.0], 2).unwrap();
        assert_eq!(r.values, [-f64::MAX, f64::MAX]);
        let r = tridiag_top_k(&[1e308, 1e308], &[1e308], 2).unwrap();
        assert!(r.vectors.iter().all(|v| v.is_finite()));
        assert!(r.values[0].abs() <= 1e293);
    }
}
