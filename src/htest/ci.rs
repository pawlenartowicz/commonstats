//! Critical values of the closed-form confidence intervals, from the inverse
//! special functions.
use crate::error::StatError;
use crate::math;
use crate::special::student;
use crate::special::{erfc_inv, inv_beta_reg};

/// Reject a confidence `level` outside the open interval (0, 1).
pub(crate) fn check_level(level: f64) -> Result<(), StatError> {
    // `level > 0` excludes 0 (and NaN); a range `0.0..1.0` would admit 0.
    if !(level > 0.0 && level < 1.0) {
        Err(StatError::ProbabilityOutOfRange(level))
    } else {
        Ok(())
    }
}

/// Two-sided t critical value t_{1-α/2, df}, α = 1-level: the upper α/2 quantile
/// by `student::isf`; where that gives none (df < 1), sqrt(df*(1/x - 1)) with
/// x = inv_beta_reg(df/2, 1/2, α).
pub(crate) fn t_crit(level: f64, df: f64) -> f64 {
    let alpha_tail = 1.0 - level;
    student::isf(df, student::density_at_0(df), 0.5 * alpha_tail).unwrap_or_else(|| {
        let x = inv_beta_reg(df / 2.0, 0.5, alpha_tail);
        math::sqrt(df * (1.0 / x - 1.0))
    })
}

/// Two-sided normal critical value z_{1-α/2} = √2 · erfc_inv(1-level).
/// e.g. level 0.95 → √2·erfc_inv(0.05) = 1.95996 (pinned in the proportion-CI test).
pub(crate) fn z_crit(level: f64) -> f64 {
    core::f64::consts::SQRT_2 * erfc_inv(1.0 - level)
}

#[cfg(test)]
mod tests {
    use crate::error::StatError;
    use crate::htest::{OneSample, OneSampleH, Proportion, ProportionH};
    #[test]
    fn level_outside_open_interval_errors() {
        let f = OneSample::fit(&[1., 2., 3., 4., 5.]).unwrap();
        for level in [0.0, 1.0, -0.5, 1.5, f64::NAN] {
            assert!(
                matches!(
                    f.ci(OneSampleH::Mean { mu0: 0.0 }, level),
                    Err(StatError::ProbabilityOutOfRange(_))
                ),
                "level {level} accepted"
            );
        }
    }
    #[test]
    fn proportion_ci_known() {
        // Wald 95% for p̂=0.4, n=100: p̂ ± 1.959964·√(p̂q̂/n) (scipy norm.ppf(0.975)).
        let ci = Proportion::fit(40, 100)
            .unwrap()
            .ci(ProportionH::Rate { p0: 0.5 }, 0.95)
            .unwrap();
        assert!(
            (ci.lower - 0.3039817664728938).abs() < 1e-9,
            "lower {}",
            ci.lower
        );
        assert!(
            (ci.upper - 0.4960182335271062).abs() < 1e-9,
            "upper {}",
            ci.upper
        );
    }
}
