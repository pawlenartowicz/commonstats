//! `density`.
use super::*;

pub(super) fn density_fam(c: &mut Ctx) {
    let sets: Vec<Vec<f64>> = vec![
        vec![],
        vec![1.0],
        vec![NAN, NAN],
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![0.0, 0.0, 0.0, 1.0],
        vec![5.0; 6],
        vec![1.0, 2.0, INF],
        vec![1.0, 2.0, 3.0, NAN],
        vec![1e300, -1e300, 5e299],
        vec![1e-300, 2e-300, 3e-300],
        data(10_000, 31),
    ];
    let bws = [
        Bandwidth::Silverman,
        Bandwidth::Scott,
        Bandwidth::Fixed(5e-324),
        Bandwidth::Fixed(1e-300),
        Bandwidth::Fixed(1.0),
        Bandwidth::Fixed(1e300),
        Bandwidth::Fixed(0.0),
        Bandwidth::Fixed(-1.0),
        Bandwidth::Fixed(NAN),
        Bandwidth::Fixed(INF),
    ];
    for x in &sets {
        let nn: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
        let has_nan = nn.len() != x.len();
        // A rule bandwidth is NaN when the sd is 0 or not finite.
        let rule_nan = x.iter().any(|v| !v.is_finite()) || x.iter().all(|v| *v == x[0]);
        for k in [Kernel::Gaussian, Kernel::Epanechnikov] {
            for bw in bws {
                let fl = format!("Kde::fit(&{}, Kernel::{k:?}, Bandwidth::{bw:?})", lits(x));
                cl(
                    c,
                    fl.clone(),
                    || Kde::fit(x, k, bw).map(|d| (d.bandwidth(), d.n())),
                    |r| match r {
                        Ok((h, _))
                            if h.is_nan()
                                && rule_nan
                                && matches!(bw, Bandwidth::Silverman | Bandwidth::Scott) =>
                        {
                            None
                        }
                        Ok((h, _)) if !(*h > 0.0 && h.is_finite()) => {
                            Some(format!("bandwidth {}", lit(*h)))
                        }
                        Ok((_, n)) if *n != x.len() => {
                            Some(format!("n() = {n} for {} values", x.len()))
                        }
                        Ok(_) => match bw {
                            Bandwidth::Fixed(h) if !(h > 0.0 && h.is_finite()) => {
                                Some("Ok for an invalid fixed bandwidth".into())
                            }
                            _ => None,
                        },
                        Err(StatError::EmptyInput) => {
                            (!x.is_empty()).then(|| format!("{r:?} with {} values", x.len()))
                        }
                        // A rule needs the sd.
                        Err(StatError::TooFewObservations { .. }) => (x.len() != 1
                            || matches!(bw, Bandwidth::Fixed(_)))
                        .then(|| format!("{r:?} with {} values", x.len())),
                        Err(StatError::DomainError(_)) => {
                            (!matches!(bw, Bandwidth::Fixed(h) if !(h > 0.0 && h.is_finite())))
                                .then(|| format!("{r:?}"))
                        }
                        Err(e) => Some(format!("{e:?}")),
                    },
                );
                let Ok(d) = Kde::fit(x, k, bw) else { continue };
                let lab = format!("{fl}.unwrap()");
                let mut grid: Vec<f64> =
                    vec![f64::NEG_INFINITY, -1e300, 0.0, 1.0, 2.5, 1e300, INF, NAN];
                grid.extend(nn.iter().take(3));
                let h = d.bandwidth();
                if let Some(&first) = nn.first() {
                    grid.push(first + h);
                    grid.push(first - h);
                }
                cl(
                    c,
                    format!("{lab}.evaluate(&{})", lits(&grid)),
                    || {
                        (
                            d.evaluate(&grid),
                            grid.iter().map(|&g| d.density(g)).collect::<Vec<_>>(),
                        )
                    },
                    |(e, s)| {
                        // NaN exactly where a NaN point, bandwidth or observation gives it.
                        let nan_at = |g: f64| g.is_nan() || h.is_nan() || has_nan;
                        if let Some((g, v)) = grid
                            .iter()
                            .zip(e)
                            .find(|(g, v)| v.is_nan() != nan_at(**g) || **v < 0.0)
                        {
                            return Some(format!("density({}) = {}", lit(*g), lit(*v)));
                        }
                        if let Some((g, v)) = grid
                            .iter()
                            .zip(e)
                            .find(|(g, v)| g.is_infinite() && !nan_at(**g) && **v != 0.0)
                        {
                            return Some(format!(
                                "density({}) = {} (documented 0)",
                                lit(*g),
                                lit(*v)
                            ));
                        }
                        // Equal, or within rounding where `evaluate` sums in cells.
                        let near = |a: f64, b: f64| (a - b).abs() <= 1e-14 * b;
                        (e.iter().zip(s))
                            .any(|(a, b)| a.to_bits() != b.to_bits() && !near(*a, *b))
                            .then(|| "evaluate differs from density".into())
                    },
                );
                // the estimate integrates to 1 (trapezoid over ±12h past the data, when h is resolvable)
                let fin: Vec<f64> = nn.iter().copied().filter(|v| v.is_finite()).collect();
                if let (Some(lo), Some(hi)) = (
                    fin.iter().cloned().reduce(f64::min),
                    fin.iter().cloned().reduce(f64::max),
                ) {
                    let (a, b) = (lo - 12.0 * h, hi + 12.0 * h);
                    // the grid step must also be resolvable next to the data (b − a can round to 0)
                    if !has_nan
                        && (b - a).is_finite()
                        && h > (b - a) / 2e4
                        && (b - a) / 4e4 > 4.0 * EPS * a.abs().max(b.abs())
                        && fin.len() <= 10_000
                    {
                        cl(
                            c,
                            format!("∫ {lab}.density(x) dx"),
                            || {
                                let m = 40_000;
                                let w = (b - a) / m as f64;
                                (0..=m)
                                    .map(|i| {
                                        d.density(a + i as f64 * w)
                                            * if i == 0 || i == m { 0.5 } else { 1.0 }
                                    })
                                    .sum::<f64>()
                                    * w
                            },
                            |&s| {
                                let nf = fin.len() as f64 / d.n() as f64; // mass of the finite points
                                ((s - nf).abs() > 2e-3)
                                    .then(|| format!("integral {} (want {})", lit(s), lit(nf)))
                            },
                        );
                    }
                }
            }
        }
    }

    // histogram + values(Norm)
    let hsets: Vec<Vec<f64>> = vec![
        (1..=100).map(|i| i as f64).collect(),
        vec![1.0, 2.0, NAN, 2.5, 3.0, -50.0, 500.0],
        vec![-1e300, 1e300, 0.0],
        vec![-f64::MAX, f64::MAX],
        vec![1.0, 1.0, 1.0],
        vec![0.0, 1e-300],
        data(100_000, 32),
    ];
    let bins = [
        Bins::Fixed(1),
        Bins::Fixed(7),
        Bins::Width(0.3),
        Bins::Width(1e299),
        Bins::Width(1e302),
        Bins::Edges(vec![0.0, 1.0, 10.0, 100.0]),
        Bins::Edges(vec![f64::NEG_INFINITY, 0.0, INF]),
        Bins::Edges(vec![0.0, 0.0, 1.0]),
        Bins::Edges(vec![1.0]),
        Bins::Edges(vec![0.0, NAN, 1.0]),
        Bins::Rule(Rule::Sturges),
        Bins::Rule(Rule::Scott),
        Bins::Rule(Rule::FreedmanDiaconis),
        Bins::Rule(Rule::Rice),
        Bins::Rule(Rule::Sqrt),
    ];
    for x in &hsets {
        let nn = x.iter().filter(|v| !v.is_nan()).count() as u64;
        for b in &bins {
            let hl = format!("histogram(&{}, Bins::{b:?})", lits(x));
            cl(
                c,
                hl,
                || {
                    histogram(x, b.clone()).map(|h| {
                        (
                            h.values(Norm::Count),
                            h.values(Norm::Probability),
                            h.values(Norm::Density),
                            h.clone(),
                        )
                    })
                },
                |r| match r {
                    Err(e) => {
                        // Given edges need no data range.
                        let ranged = !matches!(b, Bins::Edges(_));
                        let nonfinite = ranged
                            && (x.iter().all(|v| v.is_nan()) || x.iter().any(|v| v.is_infinite()));
                        // Equal values are a DomainError, ±∞ or not.
                        let flat = x
                            .iter()
                            .filter(|v| !v.is_nan())
                            .all(|v| Some(v) == x.iter().find(|v| !v.is_nan()));
                        let ok = match e {
                            StatError::NonFinite(_) => nonfinite,
                            StatError::DomainError(_) | StatError::TooLarge(_) => {
                                !nonfinite || flat
                            }
                            _ => false,
                        };
                        (!ok).then(|| format!("{e:?}"))
                    }
                    Ok((cnt, pr, de, h)) => {
                        let n_in: u64 = h.counts.iter().sum();
                        if h.edges.len() != h.counts.len() + 1 || cnt.len() != h.counts.len() {
                            return Some("edges/counts lengths".into());
                        }
                        if n_in + h.underflow + h.overflow != nn {
                            return Some(format!(
                                "in {n_in} + under {} + over {} != {nn} non-NaN",
                                h.underflow, h.overflow
                            ));
                        }
                        if h.nan != x.len() as u64 - nn {
                            return Some(format!("nan {} != {} NaN", h.nan, x.len() as u64 - nn));
                        }
                        if h.nan > 0 {
                            return (!cnt.iter().chain(pr).chain(de).all(|v| v.is_nan()))
                                .then(|| "NaN in the data but values not NaN".into());
                        }
                        if let Some(w) = h.edges.windows(2).find(|w| !(w[0] < w[1])) {
                            return Some(format!(
                                "edges not increasing: {} {}",
                                lit(w[0]),
                                lit(w[1])
                            ));
                        }
                        if n_in == 0 {
                            return (!(pr.iter().all(|v| v.is_nan())
                                && de.iter().all(|v| v.is_nan())))
                            .then(|| "n_in = 0 but not NaN (documented NaN)".into());
                        }
                        if pr.iter().chain(de.iter()).any(|v| v.is_nan()) {
                            return Some(format!("NaN in values: prob {pr:?} density {de:?}"));
                        }
                        let sp: f64 = pr.iter().sum();
                        let widths: Vec<f64> = h.edges.windows(2).map(|w| w[1] - w[0]).collect();
                        let sd: f64 = de
                            .iter()
                            .zip(&widths)
                            .filter(|(_, w)| w.is_finite())
                            .map(|(d, w)| d * w)
                            .sum();
                        let all_finite_w = widths.iter().all(|w| w.is_finite());
                        if (sp - 1.0).abs() > 1e-12 {
                            Some(format!("probabilities sum to {}", lit(sp)))
                        } else if all_finite_w && (sd - 1.0).abs() > 1e-12 {
                            Some(format!("density integrates to {}", lit(sd)))
                        } else {
                            None
                        }
                    }
                },
            );
        }
    }
}
