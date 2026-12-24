//! Times every function of the accuracy replay at its reference points
//! (`tests/fixtures/accuracy_*.json`), to compare the crate with itself across
//! a change. One call is `eval` from `tests/common/accuracy_eval.rs`, the call
//! `tests/accuracy.rs` makes: the lookup of the function by its name, for a
//! distribution its constructor, and the function. The lookup costs the same
//! before and after a change, so a change in a function that takes a few
//! nanoseconds shows smaller than it is.
//!
//! Prints the best of `REPS` passes of `CALLS` calls in nanoseconds per call,
//! by name, and saves the table to `target/speed.tsv`. With `--compare` it
//! saves nothing and prints the saved time, the new one and new ÷ saved,
//! largest ratio first. Timings need a quiet machine with the clock locked.
#[path = "../tests/common/accuracy_eval.rs"]
mod accuracy_eval;

use accuracy_eval::{Arg, eval};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::hint::black_box;
use std::time::Instant;

const REPS: usize = 7;
const CALLS: usize = 2000;
const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const SAVED: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/target/speed.tsv");

#[derive(Deserialize)]
struct Point {
    #[serde(rename = "fn")]
    name: String,
    params: Vec<String>,
    x: String,
}

/// One function's points: `eval`'s `params` and `x`, parsed.
type Inputs = Vec<(Vec<Arg>, Arg)>;

fn load() -> BTreeMap<String, Inputs> {
    let parse = |s: &String| Arg::parse(s).expect("fixture number");
    let mut fns: BTreeMap<String, Inputs> = BTreeMap::new();
    for entry in std::fs::read_dir(FIXTURES).expect(FIXTURES) {
        let path = entry.expect(FIXTURES).path();
        if !path
            .file_name()
            .is_some_and(|f| f.to_string_lossy().starts_with("accuracy_"))
        {
            continue;
        }
        let txt = std::fs::read_to_string(&path).expect("fixture read");
        let points: Vec<Point> = serde_json::from_str(&txt).expect("fixture parse");
        for p in points {
            let params = p.params.iter().map(parse).collect();
            fns.entry(p.name).or_default().push((params, parse(&p.x)));
        }
    }
    fns
}

/// Nanoseconds per call of `name`: the best of `REPS` passes of `CALLS` calls
/// over `pts`, repeated when there are fewer than `CALLS`.
fn time(name: &str, pts: &Inputs) -> f64 {
    // Untimed: every point must evaluate, or the passes would time an error path.
    for (params, x) in pts {
        if let Err(e) = eval(name, params, *x) {
            panic!("{name}({params:?}; {x:?}): {e}");
        }
    }
    let best = (0..REPS)
        .map(|_| {
            let t = Instant::now();
            for (params, x) in pts.iter().cycle().take(CALLS) {
                let _ = black_box(eval(black_box(name), black_box(params), black_box(*x)));
            }
            t.elapsed()
        })
        .min()
        .unwrap();
    best.as_secs_f64() * 1e9 / CALLS as f64
}

fn main() {
    // Read before timing, so a missing file fails at once.
    let saved: Option<BTreeMap<String, f64>> =
        std::env::args().any(|a| a == "--compare").then(|| {
            std::fs::read_to_string(SAVED)
                .unwrap_or_else(|e| panic!("{SAVED}: {e}; run without --compare first"))
                .lines()
                .filter_map(|l| l.split_once('\t'))
                .map(|(name, ns)| (name.to_string(), ns.parse().expect("saved time")))
                .collect()
        });
    let fns = load();
    let now: Vec<(&String, f64)> = fns.iter().map(|(n, pts)| (n, time(n, pts))).collect();
    let w = now.iter().map(|r| r.0.len()).max().unwrap_or(0);
    let Some(saved) = saved else {
        println!("{:<w$}{:>12}", "function", "ns/call");
        let mut tsv = String::new();
        for (name, ns) in &now {
            println!("{name:<w$}{ns:>12.1}");
            tsv += &format!("{name}\t{ns:.3}\n");
        }
        std::fs::write(SAVED, tsv).unwrap_or_else(|e| panic!("{SAVED}: {e}"));
        return;
    };
    // No saved time: 0, so the ratio is inf and the row comes first.
    let mut rows: Vec<(&String, f64, f64)> = now
        .iter()
        .map(|&(name, ns)| (name, saved.get(name).copied().unwrap_or(0.0), ns))
        .collect();
    rows.sort_by(|a, b| (b.2 / b.1).total_cmp(&(a.2 / a.1)));
    println!(
        "{:<w$}{:>12}{:>12}{:>11}",
        "function", "saved ns", "now ns", "now/saved"
    );
    for (name, was, ns) in rows {
        println!("{name:<w$}{was:>12.1}{ns:>12.1}{:>11.3}", ns / was);
    }
}
