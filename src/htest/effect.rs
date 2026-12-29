//! Hedges' g and its small-sample factor.
use crate::math;
use crate::special::ln_beta;

/// Hedges' exact small-sample factor `J(df) = Γ(df/2) / (√(df/2)·Γ((df − 1)/2))`
/// (Hedges 1981, J. Educ. Stat. 6:107). With `m = df/2`, the gamma ratio is
/// `Γ(m)/Γ(m − ½) = √π / B(m − ½, ½)`, so `J = √(π/m)·exp(−ln B(m − ½, ½))`:
/// `ln_beta` forms that ratio without subtracting two large log-gammas, which
/// would lose ≈ ε·ln Γ(m) (1e-9 relative at df = 1e6). J(1) = 0 (Γ(0) = ∞), as
/// R `effectsize`.
fn hedges_j(df: f64) -> f64 {
    let m = df / 2.0;
    math::sqrt(core::f64::consts::PI / m) * math::exp(-ln_beta(m - 0.5, 0.5))
}

/// Hedges' g = d·J(df). J(1) = 0 makes g = ±0 for every finite d, so also in the
/// limit d = ±inf.
pub(crate) fn hedges_g(d: f64, df: f64) -> f64 {
    let j = hedges_j(df);
    if j == 0.0 && d.is_infinite() {
        math::copysign(0.0, d)
    } else {
        d * j
    }
}

#[cfg(test)]
mod tests {
    use super::hedges_j;

    // mpmath at 40 digits: gamma(df/2) / (sqrt(df/2) * gamma((df-1)/2)).
    #[test]
    fn hedges_j_matches_mpmath() {
        let cases = [
            (2.0, 0.5641895835477563),
            (3.0, 0.7236012545582676),
            (10.0, 0.9227456080530871),
            (57.0, 0.9867744000089332),
            (1e3, 0.9992497811797164),
            (1e6, 0.9999992499997813),
            (1e9, 0.99999999925),
        ];
        for (df, want) in cases {
            let got = hedges_j(df);
            assert!(
                ((got - want) / want).abs() < 4e-15,
                "df {df}: {got} vs {want}"
            );
        }
        assert_eq!(hedges_j(1.0), 0.0);
    }
}
