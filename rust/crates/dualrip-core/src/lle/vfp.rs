//! VFPv2 single and double precision arithmetic.

/// Largest finite single precision value.
const MAX32: f64 = 3.4028234663852886e38;
/// Smallest normal single precision magnitude.
const TINY32: f64 = 1.1754943508222875e-38;
/// Smallest normal double precision magnitude.
const TINY64: f64 = 2.2250738585072014e-308;
/// Default single precision NaN.
const NAN32: u32 = 0x7FC0_0000;
/// Default double precision NaN.
const NAN64: u64 = 0x7FF8_0000_0000_0000;
/// FPSCR flush-to-zero bit.
const FZ: u32 = 1 << 24;
/// FPSCR default NaN bit.
const DN: u32 = 1 << 25;

/// Register file and status of the floating point unit.
#[derive(Clone, Debug)]
pub struct Vfp {
    /// Single precision registers, with doubles in two consecutive words.
    pub w: [u32; 32],
    /// Floating point status and control register.
    pub fpscr: u32,
    /// Floating point exception register.
    pub fpexc: u32,
}

impl Default for Vfp {
    fn default() -> Self {
        Vfp { w: [0; 32], fpscr: 0, fpexc: 0x4000_0000 }
    }
}

/// Data processing operations on registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Mla,
    Mls,
    Nmla,
    Nmls,
    Mul,
    Nmul,
    Add,
    Sub,
    Div,
}

/// Operations on one register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Un {
    Mov,
    Abs,
    Neg,
    Sqrt,
}

/// Arithmetic operations that report the sign of their rounding error.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arith {
    Add,
    Mul,
    Div,
}

/// Returns 1, -1 or 0 for the sign of x.
fn sign(x: f64) -> i32 {
    i32::from(x > 0.0) - i32::from(x < 0.0)
}

/// Returns the magnitude of x with the sign of s.
fn copysign(x: f64, s: f64) -> f64 {
    x.copysign(s)
}

/// Returns the neighbour of x in the direction of toward, or x when they are equal or NaN.
fn next_toward(x: f64, toward: f64) -> f64 {
    if x.is_nan() || toward.is_nan() || x == toward {
        return x;
    }
    if x == 0.0 {
        let tiny = f64::from_bits(1);
        return if toward > 0.0 { tiny } else { -tiny };
    }
    let b = x.to_bits();
    let up = (toward > x) == (x > 0.0);
    f64::from_bits(if up { b + 1 } else { b - 1 })
}

/// The next single precision value above f when up is set, else below it.
fn step32(f: f64, up: bool) -> f64 {
    if f == 0.0 {
        let tiny = f64::from(f32::from_bits(1));
        return if up { tiny } else { -tiny };
    }
    let b = (f as f32).to_bits();
    f64::from(f32::from_bits(if (f > 0.0) == up { b + 1 } else { b - 1 }))
}

/// The error sign of a fused multiply-add, 0 when it could not be computed.
fn fma_sign(a: f64, b: f64, c: f64) -> i32 {
    let x = a.mul_add(b, c);
    if x.is_finite() {
        sign(x)
    } else {
        0
    }
}

impl Vfp {
    /// Returns the rounding mode field of the FPSCR.
    fn mode(&self) -> u32 {
        (self.fpscr >> 22) & 3
    }

    /// Rounds a double result under the FPSCR mode and flush-to-zero setting, given its error sign e.
    fn round64(&self, r: f64, e: i32, finite: bool) -> f64 {
        let mode = self.mode();
        let mut r = r;
        if r.is_infinite() && finite {
            // directed rounding stops at the largest finite value on overflow
            let big = copysign(f64::MAX, r);
            if mode == 3 || (mode == 1 && r < 0.0) || (mode == 2 && r > 0.0) {
                return big;
            }
            return r;
        }
        if mode != 0 && e != 0 {
            if mode == 3 {
                if (r > 0.0 && e < 0) || (r < 0.0 && e > 0) {
                    r = next_toward(r, 0.0);
                }
            } else if mode == 1 && e > 0 {
                r = next_toward(r, f64::INFINITY);
            } else if mode == 2 && e < 0 {
                r = next_toward(r, f64::NEG_INFINITY);
            }
        }
        if self.fpscr & FZ != 0 && r != 0.0 && r.abs() < TINY64 {
            r = copysign(0.0, r);
        }
        r
    }

    /// Rounds a double to the nearest single precision value under the FPSCR mode.
    fn round32(&self, r: f64, e: i32) -> f64 {
        let mode = self.mode();
        if r.is_infinite() || r.is_nan() {
            return r;
        }
        if r.abs() > MAX32 {
            let big = copysign(MAX32, r);
            let hi = copysign(f64::INFINITY, r);
            if mode == 0 {
                let f = f64::from(r as f32);
                return if f.is_infinite() { hi } else { f };
            }
            if mode == 3 || (mode == 1 && r < 0.0) || (mode == 2 && r > 0.0) {
                return big;
            }
            return hi;
        }
        let mut f = f64::from(r as f32);
        if f == r {
            if e != 0 && mode != 0 {
                if mode == 3 && ((r > 0.0 && e < 0) || (r < 0.0 && e > 0)) {
                    f = step32(f, r < 0.0);
                } else if mode == 1 && e > 0 {
                    f = step32(f, true);
                } else if mode == 2 && e < 0 {
                    f = step32(f, false);
                }
            }
        } else {
            let (lo, hi) = if f < r { (f, step32(f, true)) } else { (step32(f, false), f) };
            if mode == 3 {
                f = if r > 0.0 { lo } else { hi };
            } else if mode == 1 {
                f = hi;
            } else if mode == 2 {
                f = lo;
            } else if r == (lo + hi) / 2.0 && e != 0 {
                // a tie in double is not a tie in the exact result
                f = if e > 0 { hi } else { lo };
            }
        }
        if self.fpscr & FZ != 0 && f != 0.0 && f.abs() < TINY32 {
            f = copysign(0.0, f);
        }
        f
    }

    /// Returns the 64-bit value of the double register i.
    fn bits64(&self, i: usize) -> u64 {
        u64::from(self.w[2 * i]) | (u64::from(self.w[2 * i + 1]) << 32)
    }

    /// Stores the 64-bit value b in the double register i.
    fn set_bits64(&mut self, i: usize, b: u64) {
        self.w[2 * i] = b as u32;
        self.w[2 * i + 1] = (b >> 32) as u32;
    }

    /// Returns register i as a double, read as a double when dbl is set, with tiny values flushed to zero under FZ.
    fn get(&self, i: usize, dbl: bool) -> f64 {
        let (x, tiny) = if dbl { (f64::from_bits(self.bits64(i)), TINY64) } else { (f64::from(f32::from_bits(self.w[i])), TINY32) };
        if self.fpscr & FZ != 0 && x != 0.0 && x.abs() < tiny && !x.is_nan() {
            return copysign(0.0, x);
        }
        x
    }

    /// Stores x in register i as a double or a single, using the default NaN for NaN values.
    fn put(&mut self, i: usize, dbl: bool, x: f64) {
        if x.is_nan() {
            self.put_nan(i, dbl, None);
        } else if dbl {
            self.set_bits64(i, x.to_bits());
        } else {
            self.w[i] = (x as f32).to_bits();
        }
    }

    /// A NaN result: the default NaN, or the first NaN operand made quiet.
    fn put_nan(&mut self, i: usize, dbl: bool, src: Option<u64>) {
        if dbl {
            let b = match src {
                Some(s) if self.fpscr & DN == 0 => s | (1 << 51),
                _ => NAN64,
            };
            self.set_bits64(i, b);
        } else {
            self.w[i] = match src {
                Some(s) if self.fpscr & DN == 0 => (s as u32) | 0x40_0000,
                _ => NAN32,
            };
        }
    }

    /// Bits of the first NaN among the operand registers, signalling ones first.
    fn nan_src(&self, dbl: bool, regs: &[usize]) -> Option<u64> {
        let mut first = None;
        for &i in regs {
            let (b, nan, quiet) = if dbl {
                let b = self.bits64(i);
                (b, (b >> 52) & 0x7FF == 0x7FF && b & ((1 << 52) - 1) != 0, (b >> 51) & 1 != 0)
            } else {
                let b = u64::from(self.w[i]);
                (b, (b >> 23) & 0xFF == 0xFF && b & 0x7F_FFFF != 0, (b >> 22) & 1 != 0)
            };
            if nan {
                if !quiet {
                    return Some(b);
                }
                first.get_or_insert(b);
            }
        }
        first
    }

    /// Returns the result of an arithmetic op, its error sign and whether the operands are finite.
    fn arith(op: Arith, a: f64, b: f64) -> (f64, i32, bool) {
        let finite = !(a.is_infinite() || b.is_infinite());
        match op {
            Arith::Add => {
                let r = a + b;
                if r.is_infinite() || !finite {
                    return (r, 0, finite);
                }
                let bb = r - a;
                (r, sign((a - (r - bb)) + (b - bb)), finite)
            }
            Arith::Mul => {
                let r = a * b;
                if r.is_infinite() || !finite || r == 0.0 {
                    let e = if r != 0.0 || a == 0.0 || b == 0.0 { 0 } else { sign(a) * sign(b) };
                    return (r, e, finite);
                }
                (r, fma_sign(a, b, -r), finite)
            }
            Arith::Div => {
                if b == 0.0 {
                    if a == 0.0 || a.is_nan() {
                        return (f64::NAN, 0, finite);
                    }
                    return (copysign(f64::INFINITY, a) * copysign(1.0, b), 0, false);
                }
                if a.is_infinite() && b.is_infinite() {
                    return (f64::NAN, 0, finite);
                }
                let r = a / b;
                if r.is_infinite() || !finite || (r == 0.0 && a == 0.0) {
                    return (r, 0, finite);
                }
                (r, fma_sign(-r, b, a) * sign(b), finite)
            }
        }
    }

    /// Rounds r to the precision selected by dbl.
    fn round(&self, dbl: bool, r: f64, e: i32, finite: bool) -> f64 {
        if dbl {
            self.round64(r, e, finite)
        } else {
            self.round32(r, e)
        }
    }

    /// Data processing on registers, returns false for short vector operations.
    pub fn dp(&mut self, op: Op, dbl: bool, d: usize, n: usize, m: usize) -> bool {
        if self.fpscr & 0x37_0000 != 0 {
            return false;
        }
        let (a, b) = (self.get(n, dbl), self.get(m, dbl));
        if a.is_nan() || b.is_nan() {
            let src = match op {
                Op::Mla | Op::Mls | Op::Nmla | Op::Nmls => self.nan_src(dbl, &[d, n, m]),
                _ => self.nan_src(dbl, &[n, m]),
            };
            self.put_nan(d, dbl, src);
            return true;
        }
        if matches!(op, Op::Add | Op::Sub | Op::Mul | Op::Nmul | Op::Div) {
            let kind = match op {
                Op::Add | Op::Sub => Arith::Add,
                Op::Div => Arith::Div,
                _ => Arith::Mul,
            };
            let bb = if op == Op::Sub { -b } else { b };
            let (r, e, fin) = Self::arith(kind, a, bb);
            if r.is_nan() || (kind == Arith::Mul && ((a.is_infinite() && b == 0.0) || (b.is_infinite() && a == 0.0))) {
                self.put_nan(d, dbl, None);
                return true;
            }
            if kind == Arith::Add && a.is_infinite() && b.is_infinite() && (a + bb).is_nan() {
                self.put_nan(d, dbl, None);
                return true;
            }
            let mut v = self.round(dbl, r, e, fin);
            if op == Op::Nmul {
                v = -v;
            }
            self.put(d, dbl, v);
            return true;
        }
        // multiply-accumulate: the product is rounded, then the sum
        if (a.is_infinite() && b == 0.0) || (b.is_infinite() && a == 0.0) {
            self.put_nan(d, dbl, None);
            return true;
        }
        let (r, e, fin) = Self::arith(Arith::Mul, a, b);
        let mut p = self.round(dbl, r, e, fin);
        let mut acc = self.get(d, dbl);
        if acc.is_nan() {
            let src = self.nan_src(dbl, &[d]);
            self.put_nan(d, dbl, src);
            return true;
        }
        if matches!(op, Op::Mls | Op::Nmla) {
            p = -p;
        }
        if matches!(op, Op::Nmla | Op::Nmls) {
            acc = -acc;
        }
        if acc.is_infinite() && p.is_infinite() && acc != p {
            self.put_nan(d, dbl, None);
            return true;
        }
        let (r, e, fin) = Self::arith(Arith::Add, acc, p);
        let v = self.round(dbl, r, e, fin);
        self.put(d, dbl, v);
        true
    }

    /// Applies a unary operation from register m to register d.
    pub fn un(&mut self, op: Un, dbl: bool, d: usize, m: usize) {
        if op != Un::Sqrt {
            if dbl {
                let (lo, mut hi) = (self.w[2 * m], self.w[2 * m + 1]);
                match op {
                    Un::Abs => hi &= 0x7FFF_FFFF,
                    Un::Neg => hi ^= 0x8000_0000,
                    _ => {}
                }
                self.w[2 * d] = lo;
                self.w[2 * d + 1] = hi;
            } else {
                let b = self.w[m];
                self.w[d] = match op {
                    Un::Abs => b & 0x7FFF_FFFF,
                    Un::Neg => b ^ 0x8000_0000,
                    _ => b,
                };
            }
            return;
        }
        let x = self.get(m, dbl);
        if x.is_nan() {
            let src = self.nan_src(dbl, &[m]);
            self.put_nan(d, dbl, src);
            return;
        }
        if x < 0.0 {
            self.put_nan(d, dbl, None);
            return;
        }
        if x.is_infinite() || x == 0.0 {
            self.put(d, dbl, x);
            return;
        }
        let r = x.sqrt();
        let e = fma_sign(-r, r, x);
        let v = self.round(dbl, r, e, true);
        self.put(d, dbl, v);
    }

    /// Compares d with m, or zero for None, and sets the FPSCR flags.
    pub fn cmp(&mut self, dbl: bool, d: usize, m: Option<usize>) {
        let a = self.get(d, dbl);
        let b = m.map_or(0.0, |m| self.get(m, dbl));
        let nzcv = if a.is_nan() || b.is_nan() {
            0b0011
        } else if a == b {
            0b0110
        } else if a < b {
            0b1000
        } else {
            0b0010
        };
        self.fpscr = (self.fpscr & 0x0FFF_FFFF) | (nzcv << 28);
    }

    /// Single to double, or double to single.
    pub fn cvt_sd(&mut self, d: usize, m: usize, to_double: bool) {
        if to_double {
            let x = self.get(m, false);
            if x.is_nan() {
                let src = self.nan_src(false, &[m]).map(|s| ((s & 0x8000_0000) << 32) | 0x7FF0_0000_0000_0000 | ((s & 0x7F_FFFF) << 29));
                self.put_nan(d, true, src);
                return;
            }
            self.set_bits64(d, x.to_bits());
            return;
        }
        let x = self.get(m, true);
        if x.is_nan() {
            let src = self.nan_src(true, &[m]).map(|s| ((s >> 32) & 0x8000_0000) | 0x7F80_0000 | ((s >> 29) & 0x7F_FFFF));
            self.put_nan(d, false, src);
            return;
        }
        let v = self.round32(x, 0);
        self.put(d, false, v);
    }

    /// Converts the integer in register m to a float in register d.
    pub fn cvt_from_int(&mut self, d: usize, dbl: bool, m: usize, signed: bool) {
        let v = self.w[m];
        let x = if signed { f64::from(v as i32) } else { f64::from(v) };
        let x = if dbl { x } else { self.round32(x, 0) };
        self.put(d, dbl, x);
    }

    /// Converts register m to a saturated integer in register d, rounding toward zero when toward_zero is set.
    pub fn cvt_to_int(&mut self, d: usize, dbl: bool, m: usize, signed: bool, toward_zero: bool) {
        let x = self.get(m, dbl);
        let v: i64 = if x.is_nan() {
            0
        } else {
            let mode = if toward_zero { 3 } else { self.mode() };
            let (lo, hi) = if signed { (-(1i64 << 31), (1i64 << 31) - 1) } else { (0, (1i64 << 32) - 1) };
            let r = if x.is_infinite() {
                x
            } else {
                match mode {
                    3 => x.trunc(),
                    1 => x.ceil(),
                    2 => x.floor(),
                    _ => x.round_ties_even(),
                }
            };
            if r < lo as f64 {
                lo
            } else if r > hi as f64 {
                hi
            } else {
                r as i64
            }
        };
        self.w[d] = v as u32;
    }
}
