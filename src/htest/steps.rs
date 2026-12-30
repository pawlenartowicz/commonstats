//! The decimal step of data: values typed with a few decimals are whole
//! numbers of steps, and sums of whole numbers are exact.
use crate::math;
use alloc::vec::Vec;

/// Largest number of steps of an f64 and of an f32 value: 10 and 4 bits short
/// of the significand, so that data without a step do not fit by chance.
const MAX_STEPS: [f64; 2] = [math::pow2(43), math::pow2(20)];

/// `x` in whole numbers of its step, each below 2⁴³ in absolute value: 3.2 and
/// 0.5 are 32 and 5. The step is `1/(m·10^d)`, for the first `m` in 1..=12 and
/// then `d` in 0..=15 where every value is the f64 nearest a whole number of
/// steps, or the nearest f32 when every value is an f32. `m` covers means of a
/// few items. `None` when nothing fits: logs, residuals, NaN, ±∞.
pub(super) fn whole_steps<'a>(x: impl Iterator<Item = &'a f64> + Clone) -> Option<Vec<f64>> {
    let single = x.clone().all(|&v| f64::from(v as f32) == v);
    for (narrow, max) in [false, true].into_iter().zip(MAX_STEPS) {
        if narrow && !single {
            break;
        }
        for m in 1..=12 {
            let mut q = f64::from(m);
            // m·10^15 is still exact in f64, so `k / q` is rounded once.
            for _ in 0..=15 {
                let fits = |&v: &f64| {
                    let k = math::round(v * q);
                    let back = if narrow {
                        f64::from((k / q) as f32)
                    } else {
                        k / q
                    };
                    math::fabs(k) < max && back == v
                };
                if x.clone().all(fits) {
                    return Some(x.map(|v| math::round(v * q)).collect());
                }
                q *= 10.0;
            }
        }
    }
    None
}

/// Subtract the first value from all: the statistics that do not depend on the
/// origin then work on small numbers.
pub(super) fn from_first(x: &mut [f64]) {
    let first = x[0];
    x.iter_mut().for_each(|v| *v -= first);
}

/// The largest `|x|`.
pub(super) fn max_abs(x: &[f64]) -> f64 {
    x.iter().fold(0.0, |m, v| m.max(math::fabs(*v)))
}

/// Whether `n` whole numbers up to `max` keep `n·Σx² − (Σx)²` and
/// `n·Σxy − Σx·Σy` inside `i128`.
pub(super) fn sums_fit(n: usize, max: f64) -> bool {
    n as f64 * max < math::pow2(62)
}

/// `Σx` of whole numbers, exactly.
pub(super) fn exact_sum(x: &[f64]) -> i128 {
    x.iter().map(|&k| i128::from(k as i64)).sum()
}

/// `Σx` and `n·Σx² − (Σx)²` of `n` whole numbers, exact ([`sums_fit`]).
pub(super) fn exact_sums(x: &[f64]) -> (i128, i128) {
    let (mut s, mut q) = (0_i128, 0_i128);
    for &v in x {
        let k = v as i64;
        s += i128::from(k);
        q += i128::from(k) * i128::from(k);
    }
    (s, x.len() as i128 * q - s * s)
}

#[cfg(test)]
mod tests {
    use super::whole_steps;
    use alloc::vec;

    #[test]
    fn steps_of_typed_data() {
        let single = |v: f32| f64::from(v);
        for (x, k) in [
            (vec![3.0, -1.0, 0.0], Some(vec![3.0, -1.0, 0.0])),
            (vec![3.2, 0.5, -0.1], Some(vec![32.0, 5.0, -1.0])),
            (vec![1.0 / 3.0, 2.0, 7.0 / 3.0], Some(vec![1.0, 6.0, 7.0])),
            (vec![1.25e-13, 3e-15], Some(vec![125.0, 3.0])),
            (vec![single(0.1), single(2.7)], Some(vec![1.0, 27.0])),
            (vec![2.0_f64.ln(), 1.0], None),
            (vec![1.0, f64::NAN], None),
            (vec![1.0, f64::INFINITY], None),
            // 2⁴³ and more steps.
            (vec![1e13, 1.0], None),
        ] {
            assert_eq!(whole_steps(x.iter()), k, "{x:?}");
        }
    }
}
