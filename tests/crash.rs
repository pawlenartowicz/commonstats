//! Crash tests B and C: every public function swept over hard inputs, each call
//! in a child process with a hang budget and a memory limit, or all in one
//! process on wasm32 (see `common/crash_harness.rs`). The run fails on a record
//! that `KNOWN` does not list and on a `KNOWN` entry that matches no record.
//!
//! Arguments: `--only a,b` runs only the named families; `--ignored` runs only
//! the `SLOW` families, `--include-ignored` runs all. Other arguments are
//! ignored. `CRASH_HANG` (seconds) overrides the hang budgets; `CRASH_OUT`
//! names a file that receives every record.
//!
//! Do not run under `--release`: integer overflow would wrap silently there,
//! and the tests rely on overflow checks (on in the test profile).

// The checks are written `!(x <= tol)` on purpose: a NaN must fail them.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

#[path = "common/crash_b.rs"]
mod crash_b;
#[path = "common/crash_c/mod.rs"]
mod crash_c;
#[path = "common/crash_harness.rs"]
mod crash_harness;
#[path = "common/crash_known.rs"]
mod crash_known;

use crash_harness::Family;
use crash_known::{Build, KNOWN};
use std::time::Duration;

/// Families run only with `--ignored` or `--include-ignored`: each takes
/// about 10 s or more on its own.
const SLOW: &[&str] = &["htest_twosample", "density"];

/// Families with a 30 s hang budget: `density` integrates KDEs of 10,000
/// points, about 5 s per call with `libm` float math.
const LONG_HANG: &[&str] = &["density"];

/// B families with the 5 s budget of the C families: `b4_hyper_big` takes
/// Hypergeometric quantiles at N = 1e15, whose cdf sums about 8·sd terms
/// (0.3–0.6 s a call, more on a busy machine).
const MID_HANG: &[&str] = &["b4_hyper_big"];

fn main() {
    let all: Vec<Family> = crash_b::FAMILIES
        .iter()
        .chain(crash_c::FAMILIES)
        .copied()
        .collect();
    if crash_harness::child_main(&all) {
        return;
    }
    let args: Vec<String> = std::env::args().collect();
    let has = |a: &str| args.iter().any(|x| x == a);
    let only: Option<Vec<String>> = args.iter().position(|a| a == "--only").map(|i| {
        let list = args
            .get(i + 1)
            .expect("--only needs a comma-separated family list");
        list.split(',').map(String::from).collect()
    });
    let (ignored, include) = (has("--ignored"), has("--include-ignored"));
    if let Some(o) = &only {
        for name in o {
            assert!(
                all.iter().any(|(n, _)| n == name),
                "--only: unknown family {name}"
            );
            if SLOW.contains(&name.as_str()) && !(ignored || include) {
                println!("--only: {name} is SLOW, skipped (add --ignored or --include-ignored)");
            }
        }
    }
    let picked = |fams: &[Family]| -> Vec<Family> {
        fams.iter()
            .filter(|(n, _)| include || ignored == SLOW.contains(n))
            .filter(|(n, _)| only.as_ref().is_none_or(|o| o.iter().any(|x| x == n)))
            .copied()
            .collect()
    };
    let env_hang = std::env::var("CRASH_HANG")
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    let hang = |default: f64| Duration::from_secs_f64(env_hang.unwrap_or(default));
    let (fb, fc) = (picked(crash_b::FAMILIES), picked(crash_c::FAMILIES));
    let (fc_long, fc): (Vec<Family>, Vec<Family>) =
        fc.into_iter().partition(|(n, _)| LONG_HANG.contains(n));
    let (fb_mid, fb): (Vec<Family>, Vec<Family>) =
        fb.into_iter().partition(|(n, _)| MID_HANG.contains(n));
    let mut records = crash_harness::run(&fb, hang(2.0));
    records.extend(crash_harness::run(&fb_mid, hang(5.0)));
    records.extend(crash_harness::run(&fc, hang(5.0)));
    records.extend(crash_harness::run(&fc_long, hang(30.0)));
    if let Ok(p) = std::env::var("CRASH_OUT") {
        std::fs::write(p, records.join("\n") + "\n").unwrap();
    }
    let ran: Vec<&str> = fb
        .iter()
        .chain(&fb_mid)
        .chain(&fc)
        .chain(&fc_long)
        .map(|(n, _)| *n)
        .collect();

    let build_fits = |b: &Build| match b {
        Build::Both => true,
        Build::Std => !cfg!(feature = "bit-parity"),
        Build::Libm => cfg!(feature = "bit-parity"),
    };
    let known: Vec<_> = KNOWN.iter().filter(|k| build_fits(&k.build)).collect();
    let mut used = vec![false; known.len()];
    let mut unexpected = Vec::new();
    for r in &records {
        let Some((family, rest)) = ["FAIL ", "HANG ", "DIED ", "GAVE UP "]
            .iter()
            .find_map(|k| r.strip_prefix(k))
            .map(|s| s.split_once(' ').unwrap_or((s, "")))
        else {
            continue; // SLOW records depend on the machine
        };
        let mut hit = false;
        for (k, u) in known.iter().zip(used.iter_mut()) {
            if k.family == family && rest.contains(k.pat) {
                *u = true;
                hit = true;
            }
        }
        if !hit {
            unexpected.push(r);
        }
    }
    for r in &unexpected {
        println!("UNEXPECTED {r}");
    }
    let stale: Vec<_> = known
        .iter()
        .zip(&used)
        .filter(|(k, u)| !**u && ran.contains(&k.family))
        .map(|(k, _)| k)
        .collect();
    for k in &stale {
        println!(
            "STALE {} {:?} [{}]: fixed? delete it",
            k.family, k.pat, k.tag
        );
    }
    if !unexpected.is_empty() || !stale.is_empty() {
        std::process::exit(1);
    }
}
