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

mod cholesky;
mod qr;
mod tridiag;

pub use cholesky::{cholesky, solve_lower, solve_lower_t};
pub use qr::{Qr, qr};
pub(crate) use qr::{RANK_TOL, qr_owned, rank_norms};
pub use tridiag::{SymEig, tridiag_top_k};

/// [`StatError::TooLarge`] if `rows·cols` overflows `usize`, else
/// [`StatError::MismatchedLengths`] unless a slice of length `got` has the
/// `rows·cols` entries the matrix shape asks for. Runs before any allocation.
pub(crate) fn check_len(rows: usize, cols: usize, got: usize) -> Result<(), StatError> {
    let want = rows
        .checked_mul(cols)
        .ok_or(StatError::TooLarge("matrix size overflows usize"))?;
    if want == got {
        Ok(())
    } else {
        Err(StatError::MismatchedLengths { a: want, b: got })
    }
}

/// `Σ a_i b_i` of two slices of equal length, in four lanes: lane `k` sums the
/// products at `4i + k`, the lanes are added as `(l₀ + l₁) + (l₂ + l₃)`, then
/// the last `len mod 4` products in order.
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut l = [0.0f64; 4];
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (u, v) in ca.zip(cb) {
        for k in 0..4 {
            l[k] += u[k] * v[k];
        }
    }
    let mut s = (l[0] + l[1]) + (l[2] + l[3]);
    for (u, v) in ra.iter().zip(rb) {
        s += u * v;
    }
    s
}

/// `Σ x`, plain, in the lane order of [`dot`].
pub(crate) fn sum(x: &[f64]) -> f64 {
    let mut l = [0.0f64; 4];
    let chunks = x.chunks_exact(4);
    let rest = chunks.remainder();
    for v in chunks {
        for k in 0..4 {
            l[k] += v[k];
        }
    }
    let mut s = (l[0] + l[1]) + (l[2] + l[3]);
    for v in rest {
        s += v;
    }
    s
}

/// `Σ x²` in four lanes, as [`dot`]`(x, x)`.
pub(crate) fn sum_sq(x: &[f64]) -> f64 {
    dot(x, x)
}

/// Whether a sum of squares is far enough from overflow and underflow that
/// its plain square root is right.
pub(crate) fn sq_in_range(s: f64) -> bool {
    s > 1e-250 && s < 1e300
}

/// `‖x‖` of finite `x` without overflow or underflow. The plain sum of squares
/// is kept when it is a normal number far from both ends; otherwise the
/// entries are scaled by their largest magnitude first (the idea of LAPACK
/// `dnrm2`).
pub(crate) fn norm2(x: &[f64]) -> f64 {
    norm2_from(sum_sq(x), x)
}

/// [`norm2`] of `x` with its plain sum of squares `s` already formed.
pub(crate) fn norm2_from(s: f64, x: &[f64]) -> f64 {
    if sq_in_range(s) {
        return math::sqrt(s);
    }
    let m = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if m == 0.0 {
        return 0.0;
    }
    m * math::sqrt(x.iter().map(|v| (v / m) * (v / m)).sum())
}

/// Gram matrix `G = Σ_v v v'` of a set of vectors of length `m`, each stored
/// contiguously (`vectors` holds them back to back): `D D'` with one vector
/// per column of `D`.
///
/// Summation order, fixed so results are reproducible bit for bit: each
/// entry adds the products `v[a]·v[b]` of the vectors in their stored order,
/// one at a time. One triangle is accumulated 8 vectors per pass (the
/// remainder one per pass) and then mirrored.
///
/// `vectors`: length a multiple of `m`; `m ≥ 1` (`m = 0` gives an empty
/// matrix). Returns `m × m`, full and symmetric.
///
/// # Errors
/// [`StatError::DomainError`] if `vectors.len()` is not a multiple of `m`;
/// [`StatError::TooLarge`] if `m > 10_000` (the result would pass 800 MB).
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
    if m > 10_000 {
        return Err(StatError::TooLarge("gram: m is above 10000"));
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
            .map(|i| libm::sin(i as f64 * 0.7311) * 1e3 + 1.0 / (i as f64 + 1.0))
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
}
