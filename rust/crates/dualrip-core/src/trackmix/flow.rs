//! Follows the paths of an ARM function with symbolic values: constants, arguments, loads and the conditions each path takes.

use std::collections::HashMap;
use std::rc::Rc;

use super::arm::{decode, decode_thumb, Alu, Amount, Insn, Op, Operand, Shift, AL, LR, PC, SP};
use super::image::Section;

/// A symbolic value.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Val {
    /// Nothing known.
    Unknown,
    /// A constant.
    Const(u32),
    /// Argument register of the function at its entry.
    Arg(u8),
    /// Stack argument at a byte offset above the entry stack pointer.
    StackArg(u32),
    /// Stack pointer moved by a byte offset from its entry value.
    Sp(u32),
    /// Return address the function was entered with.
    Link,
    /// Result of the call made at an address.
    Ret(u32),
    /// Word read at a fixed address, with its width.
    Mem(u32, u8),
    /// Value read at a symbolic address, with its width.
    Load(Rc<Val>, u8),
    /// A symbolic value plus a constant.
    Add(Rc<Val>, u32),
    /// A value plus an unknown index.
    Index(Rc<Val>),
    /// A value multiplied by an unknown power of two.
    Scaled(Rc<Val>),
    /// The bits two values share, from a test.
    Test(Rc<Val>, Rc<Val>),
}

impl Val {
    /// Returns the constant held, or None when the value is not constant.
    pub fn constant(&self) -> Option<u32> {
        match self {
            Val::Const(c) => Some(*c),
            _ => None,
        }
    }

    /// Returns the argument number the value is, counting stack arguments after the four registers.
    pub fn argument(&self) -> Option<u32> {
        match self {
            Val::Arg(k) => Some(u32::from(*k)),
            Val::StackArg(off) => Some(4 + off / 4),
            _ => None,
        }
    }
}

/// Returns a plus b.
pub fn add(a: &Val, b: &Val) -> Val {
    match (a, b) {
        (Val::Const(x), Val::Const(y)) => Val::Const(x.wrapping_add(*y)),
        (Val::Const(c), v) | (v, Val::Const(c)) => offset(v, *c),
        (Val::Unknown, Val::Unknown) => Val::Unknown,
        (Val::Unknown, v) | (v, Val::Unknown) => Val::Index(Rc::new(v.clone())),
        (x, y) => {
            // a constant base keeps its place, an unknown part becomes an index
            if matches!(y, Val::Scaled(_) | Val::Load(..) | Val::Mem(..)) {
                Val::Index(Rc::new(x.clone()))
            } else {
                Val::Index(Rc::new(y.clone()))
            }
        }
    }
}

/// Returns v plus the constant c.
fn offset(v: &Val, c: u32) -> Val {
    if c == 0 {
        return v.clone();
    }
    match v {
        Val::Sp(o) => Val::Sp(o.wrapping_add(c)),
        Val::Add(base, o) => offset(base, o.wrapping_add(c)),
        Val::Unknown => Val::Unknown,
        _ => Val::Add(Rc::new(v.clone()), c),
    }
}

/// A condition a path took: the comparison, its two sides and the condition field that held.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cond {
    /// Condition field that held.
    pub cc: u8,
    /// Left side of the comparison.
    pub a: Val,
    /// Right side of the comparison.
    pub b: Val,
}

/// The state of one path.
#[derive(Debug, Clone)]
pub struct State {
    /// Address of the next instruction.
    pub pc: u32,
    /// Registers.
    pub r: [Val; 16],
    /// Memory written by the path, by address.
    pub mem: HashMap<Val, Val>,
    /// The two sides of the last comparison.
    flags: Option<(Val, Val)>,
    /// Conditions taken so far.
    pub cons: Vec<Cond>,
    /// Values a watch noted on the path, each with a tag of its choosing.
    pub notes: Vec<(u8, Val)>,
    /// Times each address ran.
    visits: HashMap<u32, u16>,
    /// Instructions run.
    steps: u32,
}

impl State {
    /// Returns the state at the entry of a function.
    fn entry(pc: u32) -> State {
        let mut r: [Val; 16] = std::array::from_fn(|k| if k < 4 { Val::Arg(k as u8) } else { Val::Unknown });
        r[SP as usize] = Val::Sp(0);
        r[LR as usize] = Val::Link;
        State { pc, r, mem: HashMap::new(), flags: None, cons: Vec::new(), notes: Vec::new(), visits: HashMap::new(), steps: 0 }
    }

    /// Returns the value of argument k at a call, from the registers then the stack.
    pub fn arg(&self, k: u32) -> Val {
        if k < 4 {
            return self.r[k as usize].clone();
        }
        match &self.r[SP as usize] {
            Val::Sp(o) => self.mem.get(&Val::Sp(o.wrapping_add(4 * (k - 4)))).cloned().unwrap_or(Val::Unknown),
            _ => Val::Unknown,
        }
    }
}

/// Limits of a walk.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Paths explored at most.
    pub paths: u32,
    /// Instructions run by one path at most.
    pub steps: u32,
    /// Times one address may run in a path.
    pub visits: u16,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits { paths: 4000, steps: 3000, visits: 40 }
    }
}

/// What a walk reports as it goes.
pub trait Watch {
    /// Sees a call to target, or to an unknown address, and may give its result.
    fn call(&mut self, _s: &mut State, _site: u32, _target: Option<u32>) -> Option<Val> {
        None
    }

    /// Sees a store of a value of width bytes at an address.
    fn store(&mut self, _s: &State, _addr: &Val, _value: &Val, _width: u8) {}

    /// Sees a path return.
    fn ret(&mut self, _s: &State) {}
}

/// Code of the sections a function can see: its own first, then the resident code.
pub struct View<'a> {
    /// Sections by lookup order.
    secs: Vec<&'a Section>,
}

impl<'a> View<'a> {
    /// Returns the view from the section named first, with the resident sections after it.
    pub fn new(sections: &'a [Section], first: &str) -> View<'a> {
        let mut secs: Vec<&Section> = sections.iter().filter(|s| s.name == first || s.resident()).collect();
        secs.sort_by_key(|s| (s.name != first, !s.resident()));
        View { secs }
    }

    /// Returns the little-endian value of width bytes at addr, or None when no section holds it.
    pub fn read(&self, addr: u32, width: u8) -> Option<u32> {
        let s = self.secs.iter().find(|s| s.holds(addr) && s.holds(addr.wrapping_add(u32::from(width) - 1)))?;
        let at = (addr - s.base) as usize;
        Some(s.data[at..at + width as usize].iter().rev().fold(0u32, |v, &b| v << 8 | u32::from(b)))
    }

    /// Returns the instruction at addr, Thumb when bit 0 is set, or None when no section holds it.
    pub fn insn(&self, addr: u32) -> Option<Insn> {
        if addr & 1 == 0 {
            return self.read(addr, 4).map(|w| decode(w, addr));
        }
        let at = addr & !1;
        let h = self.read(at, 2)?;
        Some(decode_thumb(h as u16, self.read(at.wrapping_add(2), 2).unwrap_or(0) as u16, addr))
    }
}

/// Returns the condition field that fails when cc holds.
fn negate(cc: u8) -> u8 {
    cc ^ 1
}

/// Returns the signed reading of a word.
fn sgn(x: u32) -> i64 {
    i64::from(x as i32)
}

/// Returns whether cc holds for the comparison of two constants.
fn holds(cc: u8, x: u32, y: u32) -> Option<bool> {
    Some(match cc {
        0 => x == y,
        1 => x != y,
        2 => x >= y,
        3 => x < y,
        4 => (x.wrapping_sub(y) as i32) < 0,
        5 => (x.wrapping_sub(y) as i32) >= 0,
        8 => x > y,
        9 => x <= y,
        10 => sgn(x) >= sgn(y),
        11 => sgn(x) < sgn(y),
        12 => sgn(x) > sgn(y),
        13 => sgn(x) <= sgn(y),
        _ => return None,
    })
}

/// Returns whether cc holds given the conditions the path already took, or None when they do not decide it.
fn implied(cons: &[Cond], cc: u8, a: &Val, b: &Val) -> Option<bool> {
    for c in cons {
        if &c.a != a {
            continue;
        }
        if &c.b == b {
            if c.cc == cc {
                return Some(true);
            }
            if c.cc == negate(cc) {
                return Some(false);
            }
        }
        // an equality to a constant decides the comparisons to other constants
        if let (0, Some(y), Some(z)) = (c.cc, c.b.constant(), b.constant()) {
            return holds(cc, y, z);
        }
    }
    None
}

/// Returns the value of an operand.
fn operand(s: &State, i: &Insn, op: &Operand) -> Val {
    match *op {
        Operand::Imm(v) => Val::Const(v),
        Operand::Reg(rm, shift, amount) => {
            let v = if rm == PC { Val::Const(i.pc) } else { s.r[rm as usize].clone() };
            let n = match amount {
                Amount::Imm(n) => Some(n),
                Amount::Reg(rs) => s.r[rs as usize].constant().map(|n| n & 0xFF),
            };
            match (v.constant(), n) {
                (_, Some(0)) if shift == Shift::Lsl => v,
                (Some(x), Some(n)) => Val::Const(match shift {
                    Shift::Lsl => x.checked_shl(n).unwrap_or(0),
                    Shift::Lsr => x.checked_shr(n).unwrap_or(0),
                    Shift::Asr => ((x as i32) >> n.min(31)) as u32,
                    Shift::Ror => x.rotate_right(n),
                }),
                _ if shift == Shift::Lsl && v != Val::Unknown => Val::Scaled(Rc::new(v)),
                _ => Val::Unknown,
            }
        }
    }
}

/// Returns the value read at addr, from what the path wrote or from the code for a literal.
fn load(view: &View, s: &State, addr: &Val, width: u8, literal: bool) -> Val {
    if let Some(v) = s.mem.get(addr) {
        return v.clone();
    }
    match addr {
        Val::Const(a) if literal => view.read(*a, width).map(Val::Const).unwrap_or(Val::Unknown),
        Val::Const(a) => Val::Mem(*a, width),
        Val::Sp(o) if (*o as i32) >= 0 => Val::StackArg(*o),
        Val::Unknown => Val::Unknown,
        _ => Val::Load(Rc::new(addr.clone()), width),
    }
}

/// Follows every path of the function at start, reporting to watch, and returns the number of paths.
pub fn walk(view: &View, start: u32, watch: &mut dyn Watch, limits: Limits) -> u32 {
    let mut stack = vec![State::entry(start)];
    let mut paths = 0;
    while let Some(mut s) = stack.pop() {
        if paths >= limits.paths {
            break;
        }
        loop {
            s.steps += 1;
            let seen = s.visits.entry(s.pc).or_insert(0);
            *seen += 1;
            if s.steps > limits.steps || *seen > limits.visits {
                paths += 1;
                break;
            }
            let Some(i) = view.insn(s.pc) else {
                paths += 1;
                break;
            };
            if i.cond != AL && i.cond < 14 {
                let taken = match &s.flags {
                    None => None,
                    Some((a, b)) => match (a.constant(), b.constant()) {
                        (Some(x), Some(y)) => holds(i.cond, x, y),
                        _ => implied(&s.cons, i.cond, a, b),
                    },
                };
                // a loop run enough times leaves through its exit
                let taken = match (taken, i.op) {
                    (None, Op::Branch { target, link: false }) if s.visits.get(&target).copied().unwrap_or(0) >= 2 => Some(false),
                    _ => taken,
                };
                match taken {
                    Some(false) => {
                        s.pc = i.next;
                        continue;
                    }
                    Some(true) => {}
                    None => {
                        let mut other = s.clone();
                        if let Some((a, b)) = &s.flags {
                            other.cons.push(Cond { cc: negate(i.cond), a: a.clone(), b: b.clone() });
                            s.cons.push(Cond { cc: i.cond, a: a.clone(), b: b.clone() });
                        }
                        other.pc = i.next;
                        stack.push(other);
                    }
                }
            }
            if step(view, &mut s, &i, watch) {
                paths += 1;
                break;
            }
        }
    }
    paths
}

/// Runs one instruction, returning true when the path ends.
fn step(view: &View, s: &mut State, i: &Insn, watch: &mut dyn Watch) -> bool {
    s.pc = i.next;
    match i.op {
        Op::Branch { target, link: false } => {
            s.pc = target;
            false
        }
        Op::Branch { target, link: true } => {
            let ret = watch.call(s, i.addr, Some(target));
            clobber(s, ret.unwrap_or(Val::Ret(i.addr)));
            false
        }
        Op::BranchReg { rm, link } => {
            // a jump to the return address, in the link register or reloaded from the stack, is a return
            if !link && (rm == LR || s.r[rm as usize] == Val::Link) {
                watch.ret(s);
                return true;
            }
            let target = s.r[rm as usize].constant();
            let ret = watch.call(s, i.addr, target);
            if link {
                clobber(s, ret.unwrap_or(Val::Ret(i.addr)));
                return false;
            }
            // a jump through a register is a tail call that ends what can be followed
            watch.ret(s);
            true
        }
        Op::Block { load, rn, regs, pre, up, back } => block(view, s, watch, load, rn, regs, pre, up, back),
        Op::Transfer { load: true, width, signed, rd, rn, offset, down, pre, back } => {
            let base = if rn == PC { Val::Const(i.pc) } else { s.r[rn as usize].clone() };
            let off = signed_offset(s, i, &offset, down);
            let at = if pre { add(&base, &off) } else { base.clone() };
            let mut v = load(view, s, &at, width, rn == PC);
            if let (true, Some(x)) = (signed, v.constant()) {
                v = Val::Const(if width == 1 { x as u8 as i8 as i32 as u32 } else { x as u16 as i16 as i32 as u32 });
            }
            if back && rn != PC {
                s.r[rn as usize] = if pre { at } else { add(&base, &off) };
            }
            if rd == PC {
                watch.ret(s);
                return true;
            }
            s.r[rd as usize] = v;
            false
        }
        Op::Transfer { load: false, width, rd, rn, offset, down, pre, back, .. } => {
            let base = s.r[rn as usize].clone();
            let off = signed_offset(s, i, &offset, down);
            let at = if pre { add(&base, &off) } else { base.clone() };
            let mut v = s.r[rd as usize].clone();
            if let (true, Some(x)) = (width < 4, v.constant()) {
                v = Val::Const(x & ((1u32 << (8 * u32::from(width))) - 1));
            }
            watch.store(s, &at, &v, width);
            s.mem.insert(at.clone(), v);
            if back {
                s.r[rn as usize] = if pre { at } else { add(&base, &off) };
            }
            false
        }
        Op::Data { alu, flags, rd, rn, op2 } => {
            let ends = data(s, i, alu, flags, rd, rn, &op2);
            if ends {
                watch.ret(s);
            }
            ends
        }
        Op::Mul { rd, rm, rs, acc } => {
            let v = match (s.r[rm as usize].constant(), s.r[rs as usize].constant(), acc.map(|a| s.r[a as usize].constant())) {
                (Some(x), Some(y), None) => Val::Const(x.wrapping_mul(y)),
                (Some(x), Some(y), Some(Some(z))) => Val::Const(x.wrapping_mul(y).wrapping_add(z)),
                _ => Val::Unknown,
            };
            s.r[rd as usize] = v;
            false
        }
        Op::Other { rd } => {
            if let Some(rd) = rd.filter(|&r| r < PC) {
                s.r[rd as usize] = Val::Unknown;
            }
            false
        }
    }
}

/// Returns the offset of a transfer, negated when it goes down.
fn signed_offset(s: &State, i: &Insn, offset: &Operand, down: bool) -> Val {
    let v = operand(s, i, offset);
    match (down, v.constant()) {
        (false, _) => v,
        (true, Some(x)) => Val::Const(x.wrapping_neg()),
        (true, None) => Val::Unknown,
    }
}

/// Clears the registers a call may change and sets its result.
fn clobber(s: &mut State, ret: Val) {
    for k in [1usize, 2, 3, 12] {
        s.r[k] = Val::Unknown;
    }
    s.r[0] = ret;
    s.flags = None;
}

/// Runs a block transfer, returning true when it returns.
#[allow(clippy::too_many_arguments)]
fn block(view: &View, s: &mut State, watch: &mut dyn Watch, load_: bool, rn: u8, regs: u16, pre: bool, up: bool, back: bool) -> bool {
    let count = regs.count_ones();
    let base = s.r[rn as usize].clone();
    // the lowest register always takes the lowest address
    let first: u32 = match (up, pre) {
        (true, false) => 0,
        (true, true) => 4,
        (false, false) => (4u32.wrapping_mul(count)).wrapping_neg().wrapping_add(4),
        (false, true) => (4u32.wrapping_mul(count)).wrapping_neg(),
    };
    let mut ends = false;
    for (k, r) in (0..16u8).filter(|r| regs >> r & 1 != 0).enumerate() {
        let at = add(&base, &Val::Const(first.wrapping_add(4 * k as u32)));
        if load_ {
            if r == PC {
                ends = true;
            } else {
                s.r[r as usize] = load(view, s, &at, 4, false);
            }
        } else {
            let v = s.r[r as usize].clone();
            watch.store(s, &at, &v, 4);
            s.mem.insert(at, v);
        }
    }
    if back && !(load_ && regs >> rn & 1 != 0) {
        let moved = 4u32.wrapping_mul(count);
        s.r[rn as usize] = add(&base, &Val::Const(if up { moved } else { moved.wrapping_neg() }));
    }
    if ends {
        watch.ret(s);
    }
    ends
}

/// Runs a data processing instruction.
fn data(s: &mut State, i: &Insn, alu: Alu, flags: bool, rd: u8, rn: u8, op2: &Operand) -> bool {
    let a = if rn == PC { Val::Const(i.pc) } else { s.r[rn as usize].clone() };
    let b = operand(s, i, op2);
    let both = a.constant().zip(b.constant());
    let v = match alu {
        Alu::Tst | Alu::Teq => {
            s.flags = Some((
                match both {
                    Some((x, y)) => Val::Const(if alu == Alu::Tst { x & y } else { x ^ y }),
                    None => Val::Test(Rc::new(a), Rc::new(b)),
                },
                Val::Const(0),
            ));
            return false;
        }
        Alu::Cmp => {
            s.flags = Some((a, b));
            return false;
        }
        Alu::Cmn => {
            s.flags = Some((a, b.constant().map(|y| Val::Const(y.wrapping_neg())).unwrap_or(Val::Unknown)));
            return false;
        }
        Alu::Mov => b,
        Alu::Mvn => b.constant().map(|y| Val::Const(!y)).unwrap_or(Val::Unknown),
        Alu::Add => add(&a, &b),
        Alu::Sub => match b.constant() {
            Some(y) => add(&a, &Val::Const(y.wrapping_neg())),
            None if a != Val::Unknown && a.constant().is_none() => Val::Index(Rc::new(a.clone())),
            None => Val::Unknown,
        },
        _ => match both {
            Some((x, y)) => Val::Const(match alu {
                Alu::Rsb => y.wrapping_sub(x),
                Alu::And => x & y,
                Alu::Orr => x | y,
                Alu::Eor => x ^ y,
                Alu::Bic => x & !y,
                _ => return unknown(s, rd, flags),
            }),
            None => Val::Unknown,
        },
    };
    if rd == PC {
        // a write to the program counter leaves what can be followed
        return true;
    }
    if flags {
        s.flags = Some(if alu == Alu::Sub { (s.r[rn as usize].clone(), operand(s, i, op2)) } else { (v.clone(), Val::Const(0)) });
    }
    s.r[rd as usize] = v;
    false
}

/// Writes an unknown value to rd.
fn unknown(s: &mut State, rd: u8, flags: bool) -> bool {
    if rd < PC {
        s.r[rd as usize] = Val::Unknown;
    }
    if flags {
        s.flags = None;
    }
    false
}
