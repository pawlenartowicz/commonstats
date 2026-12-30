//! Crash-test harness for commonstats (used by `tests/crash.rs`).
//!
//! A test binary is a list of families (`(name, fn(&mut Ctx))`). Run without
//! arguments, the binary is the parent: it re-runs itself once per family as a
//! child process (`<exe> child <family> <start>`), under a virtual-memory limit
//! (`ulimit -v`; macOS refuses it and Windows has none, so the child runs
//! unlimited there). The child prints `CALL <idx> <label>` to stderr before every
//! call. If no line arrives within the hang budget the parent kills the child
//! and records a HANG at the last call; if the child dies (stack overflow,
//! failed allocation, abort) the parent records DIED at the last call. Either
//! way the parent restarts the family at the next call, so one bad call never
//! hides the rest. Calls must run in a fixed order for this to work.
//!
//! On wasm32 there are no child processes, so the families run in the test's own
//! process. A failed check is a record as above. A panic aborts the run, and the
//! panic hook prints the call; a hang is left to the caller's time limit.
//!
//! Records (one per line, in the results file):
//! - `FAIL <family> <label> :: <message>`: a check failed, or the call panicked
//!   (`PANIC <message> @ file:line`).
//! - `HANG <family> <label>`: no return within the budget.
//! - `DIED <family> <label> :: <exit status>`: the process ended mid-call.
//! - `SLOW <family> <seconds> <label>`: the call returned but took over 50 ms.

use std::cell::RefCell;
use std::io::{BufRead, BufReader, Write};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// One family of calls.
pub type Family = (&'static str, fn(&mut Ctx));

const SLOW_S: f64 = 0.05;
const MAX_RESTARTS: usize = 40;

thread_local! {
    static LAST_PANIC: RefCell<String> = const { RefCell::new(String::new()) };
    /// The label of the running call (wasm32 only).
    static LAST_CALL: RefCell<String> = const { RefCell::new(String::new()) };
}

/// The per-child call context.
pub struct Ctx {
    idx: u64,
    start: u64,
    err: std::io::Stderr,
    /// `<label> :: <message>` of each failed call (wasm32 only).
    fails: Vec<String>,
}

impl Ctx {
    /// Run `f` as call number `idx`, then `check` its value (None = pass).
    /// `label` should be a pasteable Rust expression, e.g.
    /// `Gamma::new(1e300, 1.0)?.quantile(0.5)` (use [`lit`] for floats).
    pub fn call<T>(
        &mut self,
        label: impl FnOnce() -> String,
        f: impl FnOnce() -> T,
        check: impl FnOnce(&T) -> Option<String>,
    ) {
        self.idx += 1;
        if self.idx <= self.start {
            return;
        }
        let label = label();
        if cfg!(target_family = "wasm") {
            LAST_CALL.with(|l| l.borrow_mut().clone_from(&label));
            if let Some(m) = check(&f()) {
                self.fails
                    .push(format!("{label} :: {}", m.replace('\n', " ")));
            }
            return;
        }
        let mut e = self.err.lock();
        let _ = writeln!(e, "CALL {} {}", self.idx, label);
        drop(e);
        let t = Instant::now();
        let r = catch_unwind(AssertUnwindSafe(f));
        let dt = t.elapsed().as_secs_f64();
        let msg = match r {
            Err(_) => Some(format!("PANIC {}", LAST_PANIC.with(|p| p.borrow().clone()))),
            Ok(v) => check(&v),
        };
        let mut e = self.err.lock();
        if let Some(m) = msg {
            let _ = writeln!(e, "FAIL {} {} :: {}", self.idx, label, m.replace('\n', " "));
        }
        if dt > SLOW_S {
            let _ = writeln!(e, "SLOW {} {:.3} {}", self.idx, dt, label);
        }
    }

    /// A call whose only check is "returns" (no panic, hang or abort).
    pub fn run<T>(&mut self, label: impl FnOnce() -> String, f: impl FnOnce() -> T) {
        self.call(label, f, |_| None);
    }
}

/// A float as a Rust literal: `f64::MAX`, `f64::NAN`, `-0.0`, `1e300`.
pub fn lit(x: f64) -> String {
    if x.is_nan() {
        "f64::NAN".into()
    } else if x == f64::INFINITY {
        "f64::INFINITY".into()
    } else if x == f64::NEG_INFINITY {
        "f64::NEG_INFINITY".into()
    } else if x == f64::MAX {
        "f64::MAX".into()
    } else if x == -f64::MAX {
        "-f64::MAX".into()
    } else if x == f64::MIN_POSITIVE {
        "f64::MIN_POSITIVE".into()
    } else {
        format!("{x:?}")
    }
}

/// `lit` over a slice, abbreviated past 6 values.
pub fn lits(xs: &[f64]) -> String {
    if xs.len() <= 6 {
        format!(
            "[{}]",
            xs.iter().map(|&x| lit(x)).collect::<Vec<_>>().join(", ")
        )
    } else {
        format!(
            "[{}, … {} values]",
            xs[..3]
                .iter()
                .map(|&x| lit(x))
                .collect::<Vec<_>>()
                .join(", "),
            xs.len()
        )
    }
}

/// Check: a probability in [0, 1] (NaN fails).
pub fn prob(v: &f64) -> Option<String> {
    (!(0.0..=1.0).contains(v)).then(|| format!("not in [0,1]: {}", lit(*v)))
}

/// Check: not NaN.
pub fn not_nan(v: &f64) -> Option<String> {
    v.is_nan().then(|| "NaN".to_string())
}

/// Relative difference, with both-NaN and both-equal (incl. ±inf) as 0.
pub fn rel(a: f64, b: f64) -> f64 {
    if a == b || (a.is_nan() && b.is_nan()) {
        0.0
    } else {
        (a - b).abs() / a.abs().max(b.abs())
    }
}

fn child(families: &[Family], fam: &str, start: u64) {
    std::panic::set_hook(Box::new(|info| {
        let loc = info
            .location()
            .map(|l| format!(" @ {}:{}", l.file(), l.line()))
            .unwrap_or_default();
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| info.payload().downcast_ref::<String>().cloned())
            .unwrap_or_default();
        LAST_PANIC.with(|p| *p.borrow_mut() = format!("{msg}{loc}"));
    }));
    let f = families
        .iter()
        .find(|(n, _)| *n == fam)
        .expect("unknown family")
        .1;
    let mut c = Ctx {
        idx: 0,
        start,
        err: std::io::stderr(),
        fails: Vec::new(),
    };
    f(&mut c);
    eprintln!("DONE {}", c.idx);
}

enum Line {
    L(String),
    Eof,
}

/// Run one family to the end, restarting after hangs and deaths.
fn parent_family(
    exe: &str,
    fam: &str,
    hang: Duration,
    mem_kb: u64,
    out: &mut Vec<String>,
) -> (u64, usize, usize, usize, usize, f64) {
    let t0 = Instant::now();
    let (mut start, mut restarts) = (0u64, 0usize);
    let (mut calls, mut fails, mut hangs, mut died, mut slow) = (0u64, 0, 0, 0, 0);
    loop {
        let mut cmd = if cfg!(windows) {
            Command::new(exe)
        } else {
            let mut sh = Command::new("sh");
            sh.arg("-c")
                .arg(format!(
                    "ulimit -v {mem_kb} 2>/dev/null; ulimit -c 0; exec \"$0\" \"$@\""
                ))
                .arg(exe);
            sh
        };
        let mut ch = cmd
            .arg("child")
            .arg(fam)
            .arg(start.to_string())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn child");
        let err = ch.stderr.take().unwrap();
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            for l in BufReader::new(err).lines().map_while(Result::ok) {
                if tx.send(Line::L(l)).is_err() {
                    return;
                }
            }
            let _ = tx.send(Line::Eof);
        });
        let mut last: (u64, String) = (start, String::from("(before the first call)"));
        let mut done = false;
        let mut stop: Option<String> = None;
        loop {
            match rx.recv_timeout(hang) {
                Ok(Line::L(l)) => {
                    let (tag, rest) = l.split_once(' ').unwrap_or((l.as_str(), ""));
                    match tag {
                        "CALL" => {
                            let (i, lab) = rest.split_once(' ').unwrap_or((rest, ""));
                            last = (i.parse().unwrap_or(last.0), lab.to_string());
                        }
                        "FAIL" => {
                            fails += 1;
                            let (_, r) = rest.split_once(' ').unwrap_or(("", rest));
                            out.push(format!("FAIL {fam} {r}"));
                        }
                        "SLOW" => {
                            slow += 1;
                            let (_, r) = rest.split_once(' ').unwrap_or(("", rest));
                            out.push(format!("SLOW {fam} {r}"));
                        }
                        "DONE" => {
                            calls = rest.trim().parse().unwrap_or(0);
                            done = true;
                        }
                        _ => {}
                    }
                }
                Ok(Line::Eof) => {
                    let st = ch.wait().map(|s| s.to_string()).unwrap_or_default();
                    if !done {
                        died += 1;
                        stop = Some(format!("DIED {fam} {} :: {st}", last.1));
                    }
                    break;
                }
                Err(_) => {
                    let _ = ch.kill();
                    let _ = ch.wait();
                    hangs += 1;
                    stop = Some(format!("HANG {fam} {}", last.1));
                    break;
                }
            }
        }
        match stop {
            None => break,
            Some(s) => {
                out.push(s);
                restarts += 1;
                if restarts > MAX_RESTARTS {
                    out.push(format!(
                        "GAVE UP {fam} after {MAX_RESTARTS} restarts, at call {}",
                        last.0
                    ));
                    break;
                }
                start = last.0;
            }
        }
    }
    (calls, fails, hangs, died, slow, t0.elapsed().as_secs_f64())
}

/// Child mode: when the process was started as `<exe> child <family> <start>`,
/// run that family from call `start` and return true; otherwise return false.
pub fn child_main(families: &[Family]) -> bool {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) != Some("child") {
        return false;
    }
    child(families, &args[2], args[3].parse().unwrap());
    true
}

/// Run every family in this process, print its number of calls and return the
/// `FAIL` records.
fn run_in_process(families: &[Family]) -> Vec<String> {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        LAST_CALL.with(|l| eprintln!("panic in {}", l.borrow()));
        default_hook(info);
    }));
    let mut out = Vec::new();
    for (fam, f) in families {
        println!("{fam}"); // before the calls: names the family if they hang
        let mut c = Ctx {
            idx: 0,
            start: 0,
            err: std::io::stderr(),
            fails: Vec::new(),
        };
        f(&mut c);
        println!("  {} calls, {} fails", c.idx, c.fails.len());
        out.extend(c.fails.iter().map(|r| format!("FAIL {fam} {r}")));
    }
    out
}

/// Parent mode: run every family in `families` with hang budget `hang`, print
/// the per-family table and return the records. Environment: `CRASH_MEM_GB`
/// memory limit (default 8).
pub fn run(families: &[Family], hang: Duration) -> Vec<String> {
    if families.is_empty() {
        return Vec::new();
    }
    if cfg!(target_family = "wasm") {
        return run_in_process(families);
    }
    let exe = std::env::current_exe()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let mem_kb = std::env::var("CRASH_MEM_GB")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(8)
        * 1024
        * 1024;
    let mut out = Vec::new();
    println!(
        "{:<28} {:>9} {:>7} {:>6} {:>6} {:>6} {:>8}",
        "family", "calls", "fails", "hangs", "died", "slow", "seconds"
    );
    let mut tot = (0u64, 0usize, 0usize, 0usize, 0usize);
    for (fam, _) in families {
        let (c, f, h, d, s, t) = parent_family(&exe, fam, hang, mem_kb, &mut out);
        println!("{fam:<28} {c:>9} {f:>7} {h:>6} {d:>6} {s:>6} {t:>8.1}");
        tot = (tot.0 + c, tot.1 + f, tot.2 + h, tot.3 + d, tot.4 + s);
    }
    println!(
        "{:<28} {:>9} {:>7} {:>6} {:>6} {:>6}",
        "TOTAL", tot.0, tot.1, tot.2, tot.3, tot.4
    );
    out
}
