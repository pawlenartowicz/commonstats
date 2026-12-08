//! Elementary float functions behind every build. With feature `std` and
//! without `bit-parity` they call `std`'s `f64` methods (the host's math
//! library, faster). Otherwise they call `libm`, which gives the same bits on
//! every target. `log1p` is not here: `libm`'s is faster than glibc's, so call
//! sites use `libm::log1p` in every build.

macro_rules! route {
    ($($name:ident($($arg:ident),*) => $method:ident;)*) => {$(
        #[inline]
        // Some (`cos`, `tan`, `atan`, `sinh`, `cosh`) are only called from `dist`.
        #[cfg_attr(not(feature = "dist"), allow(dead_code))]
        pub(crate) fn $name(x: f64 $(, $arg: f64)*) -> f64 {
            #[cfg(all(feature = "std", not(feature = "bit-parity")))]
            {
                x.$method($($arg),*)
            }
            #[cfg(not(all(feature = "std", not(feature = "bit-parity"))))]
            {
                libm::$name(x $(, $arg)*)
            }
        }
    )*};
}

route! {
    log() => ln;
    log2() => log2;
    exp() => exp;
    expm1() => exp_m1;
    pow(y) => powf;
    sqrt() => sqrt;
    cbrt() => cbrt;
    fabs() => abs;
    floor() => floor;
    ceil() => ceil;
    trunc() => trunc;
    copysign(y) => copysign;
    fma(y, z) => mul_add;
    sin() => sin;
    cos() => cos;
    tan() => tan;
    asin() => asin;
    atan() => atan;
    sinh() => sinh;
    cosh() => cosh;
    tanh() => tanh;
    atanh() => atanh;
}
