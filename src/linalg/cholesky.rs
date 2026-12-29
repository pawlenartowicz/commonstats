//! The Cholesky factor and its triangular solves.
use super::check_len;
use crate::error::StatError;
use crate::math;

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
/// [`StatError::TooLarge`] if `n²` overflows `usize`;
/// [`StatError::NotPositiveDefinite`]` { column: j }` when pivot `j` is not
/// a finite number `> 0`; `a` is then partly overwritten.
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
    check_len(n, n, a.len())?;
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
/// [`StatError::MismatchedLengths`] if `l.len() != n²` or `x.len() != n`;
/// [`StatError::TooLarge`] if `n²` overflows `usize`;
/// [`StatError::DomainError`] if `L` has a 0 on its diagonal.
pub fn solve_lower(l: &[f64], n: usize, x: &mut [f64]) -> Result<(), StatError> {
    check_len(n, n, l.len())?;
    check_len(n, 1, x.len())?;
    // Column form: x[k] is final once divided, then leaves every later x[i].
    for k in 0..n {
        let col = &l[k * n..(k + 1) * n];
        if col[k] == 0.0 {
            return Err(StatError::DomainError("solve_lower: zero on the diagonal"));
        }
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
/// [`StatError::MismatchedLengths`] if `l.len() != n²` or `x.len() != n`;
/// [`StatError::TooLarge`] if `n²` overflows `usize`;
/// [`StatError::DomainError`] if `L` has a 0 on its diagonal.
pub fn solve_lower_t(l: &[f64], n: usize, x: &mut [f64]) -> Result<(), StatError> {
    check_len(n, n, l.len())?;
    check_len(n, 1, x.len())?;
    for k in (0..n).rev() {
        let col = &l[k * n..(k + 1) * n];
        if col[k] == 0.0 {
            return Err(StatError::DomainError(
                "solve_lower_t: zero on the diagonal",
            ));
        }
        let mut s = x[k];
        for i in (k + 1..n).rev() {
            s -= col[i] * x[i];
        }
        x[k] = s / col[k];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::gram;
    use alloc::vec::Vec;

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

    /// A row-major Cholesky and solves: the summation order [`cholesky`],
    /// [`solve_lower`] and [`solve_lower_t`] must reproduce bit for bit.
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
        // G + λI from non-integer vectors.
        let v: Vec<f64> = (0..3 * n * n)
            .map(|i| libm::sin(i as f64 * 0.377) + 0.1)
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
        let b: Vec<f64> = (0..n).map(|i| libm::cos(i as f64)).collect();
        // Row-major forward and back substitution.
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
}
