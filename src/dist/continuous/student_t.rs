use super::POLISH_TAIL_FROM;
use super::normal::STANDARD;
use crate::dd::{Dd, dd_add, dd_mul, ln_dd};
use crate::dist::draws::{DIRECT_FROM, gamma_draw, ln_gamma_draw, std_normal_draw};
use crate::dist::{Bound, ContinuousCdf, ContinuousDensity, Distribution, Sampler};
use crate::error::{StatError, check_prob};
use crate::math::{self, positive_normal};
use crate::rng::RandomSource;
use crate::special::incomplete::{ln_a_beta, ln_beta_reg_small_z, value_of_dd};
use crate::special::inverse::{bracketed_newton, norm_quantile, polish_root};
use crate::special::student;

/// Student's t distribution with `df` degrees of freedom.
///
/// Convention: standard (location 0, scale 1); [`ContinuousDensity::loc_scale`] gives the others. Mean defined for `df>1`,
/// variance `df>2`, skewness `df>3`, excess kurtosis `df>4`. At `df = ∞` it is
/// `Normal(0, 1)`, bit for bit. The cdf and sf take
/// finite sums at whole `df ≤ 50` (even `df` for `|x| < 1e6`, odd `df > 1` for
/// `|x| < 2`), elsewhere a series in `df/(df + x²)` or an expansion in `erfc`, and
/// the incomplete beta for an extreme `df` or a tail below 1e-305; the quantile is
/// in closed form at `df` 1, 2 and (tail mass ≤ ¼) 4, else one step of fourth
/// order from a series start (Hill 1970, Cornish–Fisher). Below `df = 1` the
/// quantile is an iteration and costs several times more.
/// Matches `scipy.stats.t(df)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StudentT {
    df: f64,
    /// The density at 0, `1/(√df·B(½, df/2))`, the normalizing constant of
    /// pdf = c·(1+x²/df)^{−(df+1)/2} (Abramowitz & Stegun 26.7.1). Formed once in
    /// `new` (`student::density_at_0`), with its log.
    pub(super) c: f64,
    ln_c: f64,
}

impl StudentT {
    /// Construct `t(df)` with `df > 0`, `∞` included.
    ///
    /// # Errors
    /// `DomainError` if `df` is NaN or below `f64::MIN_POSITIVE` (subnormal, zero or negative).
    ///
    /// ```
    /// use commonstats::dist::continuous::StudentT;
    /// use commonstats::dist::ContinuousCdf;
    /// let t = StudentT::new(5.0).unwrap();
    /// assert_eq!(t.quantile(0.5).unwrap(), 0.0);
    /// assert!(StudentT::new(0.0).is_err());
    /// ```
    pub fn new(df: f64) -> Result<Self, StatError> {
        if !positive_normal(df) && df != f64::INFINITY {
            return Err(StatError::DomainError(
                "StudentT: df must be ≥ f64::MIN_POSITIVE (df = ∞ allowed)",
            ));
        }
        let c = if df == f64::INFINITY {
            STANDARD.density(0.0)
        } else {
            student::density_at_0(df)
        };
        Ok(StudentT {
            df,
            c,
            ln_c: math::log(c),
        })
    }
}

impl Distribution for StudentT {
    fn support_min(&self) -> Bound {
        Bound::NegInfinity
    }
    fn support_max(&self) -> Bound {
        Bound::PosInfinity
    }
    fn mean(&self) -> Option<f64> {
        if self.df > 1.0 { Some(0.0) } else { None }
    }
    fn variance(&self) -> Option<f64> {
        if self.df == f64::INFINITY {
            Some(1.0)
        } else if self.df > 2.0 {
            Some(self.df / (self.df - 2.0))
        } else {
            None
        }
    }
    fn skewness(&self) -> Option<f64> {
        if self.df > 3.0 { Some(0.0) } else { None }
    }
    fn kurtosis_excess(&self) -> Option<f64> {
        if self.df > 4.0 {
            Some(6.0 / (self.df - 4.0))
        } else {
            None
        }
    }
}

impl ContinuousDensity for StudentT {
    /// `exp` of the log density where `ln f ≥ −21`. Below, `exp` would carry the
    /// `|ln f|·ε` relative rounding of the log, so the power `(1 + x²/df)^{−(df+1)/2}`
    /// is formed itself (`student::density_far`); below `ln f = −1e3` both are 0.
    fn density(&self, x: f64) -> f64 {
        if self.df == f64::INFINITY {
            return STANDARD.density(x);
        }
        let l = self.log_density(x);
        if l < -21.0 && l > -1e3 {
            student::density_far(self.df, self.c, x)
        } else {
            math::exp(l)
        }
    }
    fn log_density(&self, x: f64) -> f64 {
        if self.df == f64::INFINITY {
            return STANDARD.log_density(x);
        }
        let df = self.df;
        // ln(1 + x²/df). Where `x²/df` overflows it is `2 ln|x| − ln df +
        // log1p(df/x²)`, and the last term is below 1e-308.
        let u = x / df * x;
        let ln_kernel = if u.is_finite() {
            libm::log1p(u)
        } else {
            2.0 * math::log(math::fabs(x)) - math::log(df)
        };
        self.ln_c - 0.5 * (df + 1.0) * ln_kernel
    }
}

impl StudentT {
    /// `(z, y) = (df/(df + x²), x²/(df + x²))`, each by its own division, also
    /// where `x²` overflows; `(0, NaN)` at `x = ±∞`.
    fn beta_args(&self, x: f64) -> (f64, f64) {
        let (df, x2) = (self.df, x * x);
        if x2 == f64::INFINITY && x.is_finite() {
            // `x²` overflows (|x| > 1.3e154): both ratios divided through by
            // |x|, where `df/|x|` and the sum stay finite.
            let ax = math::fabs(x);
            let u = df / ax;
            return (u / (u + ax), ax / (u + ax));
        }
        (df / (df + x2), x2 / (df + x2))
    }
}

impl ContinuousCdf for StudentT {
    fn cdf(&self, x: f64) -> f64 {
        self.sf(-x)
    }
    /// The tail beyond `|x|` for `x ≥ 0`, `1 −` it below 0.
    fn sf(&self, x: f64) -> f64 {
        if self.df == f64::INFINITY {
            return STANDARD.sf(x);
        }
        if x.is_nan() {
            return x;
        }
        let tail = self.tail(x);
        if x >= 0.0 { tail } else { 1.0 - tail }
    }
    /// `ln cdf(x)`, also where the cdf underflows: `ln P(X > |x|)` (`ln_tail`)
    /// for `x ≤ 0`, else `log1p(−tail)` with the tail value from `tail`,
    /// the small tail never recovered as `1 − cdf`. The tail as `e^{ln_tail}`
    /// would carry `|ln_tail|·ε` relative error (600ε at `t(7.6e9).ln_cdf(35.3)`
    /// ≈ −1.27e-273). `−∞` at `x = −∞`, `0` at `+∞`, NaN for a
    /// NaN `x`. Matches `scipy.stats.t(df).logcdf`.
    fn ln_cdf(&self, x: f64) -> f64 {
        self.ln_side(-x)
    }
    /// `ln sf(x)`, the mirror of `ln_cdf` by symmetry. Matches
    /// `scipy.stats.t(df).logsf`.
    fn ln_sf(&self, x: f64) -> f64 {
        self.ln_side(x)
    }
    fn quantile(&self, p: f64) -> Result<f64, StatError> {
        if self.df == f64::INFINITY {
            return STANDARD.quantile(p);
        }
        check_prob(p)?;
        if p == 0.0 {
            return Ok(f64::NEG_INFINITY);
        }
        if p == 1.0 {
            return Ok(f64::INFINITY);
        }
        // `p < 0.5`, not `<=`: at the median `-solve_tail(0.5)` would be `-0.0`.
        Ok(if p < 0.5 {
            -self.solve_tail(p)
        } else {
            self.solve_tail(1.0 - p)
        })
    }
    /// Symmetry: `isf(q) = −quantile(q)`, solved on the tail mass `q` directly.
    fn isf(&self, q: f64) -> Result<f64, StatError> {
        if self.df == f64::INFINITY {
            return STANDARD.isf(q);
        }
        check_prob(q)?;
        if q == 0.0 {
            return Ok(f64::INFINITY);
        }
        if q == 1.0 {
            return Ok(f64::NEG_INFINITY);
        }
        Ok(if q <= 0.5 {
            self.solve_tail(q)
        } else {
            -self.solve_tail(1.0 - q)
        })
    }
}

impl StudentT {
    /// `P(X > |x|)`: `student::tail`, and the tail of `halves` where that gives
    /// none (below 1e-305, or an extreme `df`).
    fn tail(&self, x: f64) -> f64 {
        let p = student::tail(self.df, self.c, x);
        if !p.is_nan() {
            p
        } else if x.is_infinite() {
            0.0
        } else {
            self.halves(x).1
        }
    }

    /// The mass on one side of 0, split at `|x|`: `(central, tail)` with
    /// `central = P(0 < X < |x|) = ½·I_y(½, df/2)`, `tail = P(X > |x|) =
    /// ½·I_z(df/2, ½)`, `y = x²/(df + x²)`, `z = 1 − y`, summing to ½. `y` and
    /// `z` are each formed by their own division and passed together to the
    /// incomplete-beta kernel, which evaluates whichever of the two masses lies
    /// below its reflection point and gives the other as ½ minus it. Neither
    /// is ever recovered from `1 −` a rounded near-1 argument: near `x = 0`
    /// that would lose every digit of `central` (and of `cdf(x) − ½`), and at
    /// large df, where `z` sits within `x²/df` of 1, digits of the tail. Where
    /// `z` is subnormal or 0 (`x²` overflowed) the tail is `far_tail`, the
    /// closed form of `far_tail_ln`, which takes `ln z` from `x` and `df`.
    pub(super) fn halves(&self, x: f64) -> (f64, f64) {
        let a = 0.5 * self.df;
        let (z, y) = self.beta_args(x);
        if z < f64::MIN_POSITIVE {
            if let Some(ln_tail) = self.far_tail_ln(x, z) {
                // `central = −½·expm1(ln(2·tail))`, not `½ − tail`: at small df
                // the tail is close to ½ and the difference would lose every
                // digit (0 at df = 2.2e-308, x = 7.1).
                let (hi, lo) = self.far_ln_2tail(x);
                let central = -0.5 * math::expm1(hi + lo);
                return (central, self.far_tail(x, ln_tail));
            }
            if z == 0.0 {
                // `x²` overflowed and the far-tail form does not apply, so
                // df ≳ 1e145 and the tail `≈ (1 + x²/df)^{−df/2}` is below the
                // f64 range.
                return (0.5, 0.0);
            }
        }
        let (m, e, central_side) = crate::special::incomplete::beta_reg_parts(a, 0.5, z, y);
        let v = crate::special::incomplete::value_of_parts(0.5 * m, e);
        if central_side {
            (v, 0.5 - v)
        } else {
            (0.5 - v, v)
        }
    }

    /// `ln P(X > |x|) = ln(½·I_z(df/2, ½))`, `z = df/(df + x²)` (from
    /// `beta_args`), in the far tail; see `ln_beta_reg_small_z`. `ln z ≈ ln df −
    /// 2 ln|x|` drops `ln(1 + df/x²) ≈ z`, below resolution there, and never
    /// forms `x²`.
    fn far_tail_ln(&self, x: f64, z: f64) -> Option<f64> {
        ln_beta_reg_small_z(0.5 * self.df, 0.5, z, || {
            math::log(self.df) - 2.0 * math::log(math::fabs(x))
        })
        .map(|l| l - core::f64::consts::LN_2)
    }

    /// `P(X > |x|) = e^{ln_tail}` for `ln_tail` from `far_tail_ln`. That
    /// log is `a·ln z − ln(a·B(a, ½)) − ln 2`, `a = df/2`, `ln z = ln df − 2·ln|x|`,
    /// and its rounding would carry `|ln_tail|·ε` relative into the value
    /// (1.4e-13 at df = 1, `|x|` = 3.2e299); so `a·ln z` is formed in
    /// double-double (`ln_dd`) and applied by `value_of_dd`. Below `ln_tail =
    /// −1e3` the value is 0 either way.
    fn far_tail(&self, x: f64, ln_tail: f64) -> f64 {
        if ln_tail < -1e3 {
            return math::exp(ln_tail);
        }
        let rest = -(ln_a_beta(0.5 * self.df, 0.5) + core::f64::consts::LN_2);
        value_of_dd(1.0, dd_add(self.far_a_ln_z(x), (rest, 0.0)))
    }

    /// `a·ln z` of the far tail in double-double, `a = df/2`, `ln z = ln df −
    /// 2·ln|x|`.
    fn far_a_ln_z(&self, x: f64) -> Dd {
        let ln_z = dd_add(
            ln_dd((self.df, 0.0)),
            dd_mul((-2.0, 0.0), ln_dd((math::fabs(x), 0.0))),
        );
        dd_mul((0.5 * self.df, 0.0), ln_z)
    }

    /// `ln(2·P(X > |x|)) = a·ln z − ln(a·B(a, ½))` in the far tail, each part
    /// to its own relative precision, so the log stays accurate where it is
    /// near 0 (small df).
    fn far_ln_2tail(&self, x: f64) -> Dd {
        dd_add(self.far_a_ln_z(x), (-ln_a_beta(0.5 * self.df, 0.5), 0.0))
    }

    /// `ln P(X > |x|)`: the log of `student::tail` where it gives one, else
    /// `far_tail_ln` where it applies, else `ln_beta_reg`, which keeps the log of
    /// a tail below the normal range, where `ln` of the tail value would see only
    /// its subnormal bits. `−ln 2` at `x = 0`.
    pub(super) fn ln_tail(&self, x: f64) -> f64 {
        let p = student::tail(self.df, self.c, x);
        if !p.is_nan() {
            return math::log(p);
        }
        let (z, y) = self.beta_args(x);
        self.far_tail_ln(x, z).unwrap_or_else(|| {
            crate::special::incomplete::ln_beta_reg(0.5 * self.df, 0.5, z, y)
                - core::f64::consts::LN_2
        })
    }
    /// `ln P(X > x)`: the tail beyond `x` for `x ≥ 0`, its complement for
    /// `x < 0`.
    fn ln_side(&self, x: f64) -> f64 {
        if self.df == f64::INFINITY {
            return STANDARD.ln_sf(x);
        }
        if x.is_nan() {
            return x;
        }
        if x.is_infinite() {
            return if x > 0.0 { f64::NEG_INFINITY } else { 0.0 };
        }
        if x >= 0.0 {
            self.ln_tail(x)
        } else {
            libm::log1p(-self.tail(x))
        }
    }

    /// `x ≥ 0` with upper-tail mass `t ∈ (0, 0.5]`: `P(X > x) = t`. Both
    /// `quantile` and `isf` map their argument onto this by symmetry, so the
    /// Newton residual is formed from the small mass on its side — the tail
    /// `t`, or near `t = ½` the central mass `½ − t` — and never from `1 − cdf`.
    fn solve_tail(&self, t: f64) -> f64 {
        if t == 0.5 {
            return 0.0;
        }
        if let Some(x) = student::isf(self.df, self.c, t) {
            return x;
        }
        let x = if self.df > 1.0 {
            student::hill_seed(self.df, t)
        } else {
            -norm_quantile(t)
        };
        let ln_pdf = |x: f64| self.log_density(x);
        if t > 0.25 {
            // Central mass `½ − t`, exact for `t ∈ [¼, ½]` (Sterbenz). Near t = ½
            // the root is near 0 and `sf(x) − t` carries the absolute ~5e-17
            // rounding of a number near ½, a relative error of ~5e-17/(½ − t) in
            // x; the residual on the central mass keeps full relative precision.
            // It rises with x like a cdf, `∝ x` near 0.
            // Its log rounds by `|ln(½ − t)|·ε`, which a small slope in ln x
            // (df ≪ 1) magnifies, hence the step on the mass itself.
            let central = |x: f64| self.halves(x).0;
            let m = 0.5 - t;
            let x = bracketed_newton(x, m, false, true, &|x| math::log(central(x)), &ln_pdf);
            polish_root(x, m, false, &central, &ln_pdf)
        } else {
            let x = bracketed_newton(x, t, true, true, &|x| self.ln_tail(x), &ln_pdf);
            if t > POLISH_TAIL_FROM {
                return x;
            }
            polish_root(x, t, true, &|x| self.tail(x), &ln_pdf)
        }
    }
}

/// Composition: a standard normal over the root of a gamma, `z·√(a/G)` with
/// `a = df/2`, `z` the ziggurat normal of the `Normal` sampler (one 64-bit word
/// on most draws) and `G ~ Gamma(a)` (a variable number of words, as the `Gamma`
/// sampler). Below `a = 0.1` (`DIRECT_FROM`) it takes `G` in log form, so a draw is `±∞` only
/// where the true draw is beyond `f64::MAX`. Draws for one seed are not coupled
/// across `df`; [`Sampler::sample_inverse_cdf`] is.
impl Sampler for StudentT {
    fn sample<R: RandomSource + ?Sized>(&self, rng: &mut R) -> f64 {
        let a = 0.5 * self.df;
        let z = std_normal_draw(rng);
        if self.df == f64::INFINITY {
            return z;
        }
        if a >= DIRECT_FROM {
            z * math::sqrt(a / gamma_draw(a, rng))
        } else {
            let h = 0.5 * (math::log(a) - ln_gamma_draw(a, rng));
            let r = z * math::exp(h);
            if r.is_infinite() {
                // `e^h` can overflow while `|z|·e^h` is still finite.
                return math::copysign(math::exp(h + math::log(math::fabs(z))), z);
            }
            r
        }
    }
}
