//! Open crash-test records. Each entry names the root cause (`tag`) whose fix
//! removes it; `tests/crash.rs` fails on a record no entry matches and on an
//! entry that matches no record.

/// The builds an entry applies to.
#[allow(dead_code)] // `Std` and `Libm`: no open record is build-specific today
pub enum Build {
    /// Both float-math builds.
    Both,
    /// The default build (`std` float math).
    Std,
    /// The bit-parity build (feature `bit-parity`, `libm` float math).
    Libm,
}

/// One open record group: every FAIL, HANG, DIED or GAVE UP record of
/// `family` whose text after `<KIND> <family> ` contains `pat`.
pub struct Known {
    pub family: &'static str,
    pub pat: &'static str,
    pub tag: &'static str,
    pub build: Build,
}

// One line per entry, so a fix deletes its lines by tag.
#[rustfmt::skip]
pub const KNOWN: &[Known] = &[
];
