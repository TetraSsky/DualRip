//! Finds the track masks a game mutes and the sequence each one goes with, by following its ARM9 code.
//!
//! The anchors are the sound library's own functions, found by what they do: the one storing a sequence number into a
//! player, and the one sending the command the ARM7 driver runs as a track mute. From there the code that starts
//! sequences and the code that mutes tracks are followed path by path, and a mask is tied to a sequence only when the
//! same path starts that sequence or compares a value proven to be its number.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::rc::Rc;

use super::arm::{Alu, Amount, Insn, Op, Operand, Shift, AL, LR, PC, SP};
use super::flow::{add, walk, Cond, Limits, State, Val, View, Watch};
use super::image::Section;

/// Instructions searched back from a store for the start of a short leaf.
const LEAF_BACK: u32 = 9;
/// Levels of callers searched above a function for the sequence it is called under.
const GUARD_DEPTH: u8 = 2;
/// Note tag of a sequence number given to a starting function.
const SEQ: u8 = 0;
/// Note tag of a mask given to a function storing it into the mask field.
const MASK: u8 = 1;
/// Note tag of a mask muted on the path.
const MUTED: u8 = 2;
/// Note tag of a mask heard again on the path.
const UNMUTED: u8 = 3;

/// Code of a program, indexed for the searches.
pub struct Program<'a> {
    /// Sections of the program.
    sections: &'a [Section],
    /// Branches of each section: site, target and whether it links, Thumb addresses with bit 0 set.
    branches: Vec<Vec<(u32, u32, bool)>>,
    /// Known function starts of each section, sorted, Thumb ones with bit 0 set.
    entries: Vec<Vec<u32>>,
}

/// Halfwords searched back from a Thumb instruction for the push starting its function.
const THUMB_BACK: u32 = 4000;

/// Returns true for a push of registers on the stack.
fn is_push(op: &Op) -> bool {
    matches!(op, Op::Block { load: false, rn: SP, pre: true, up: false, back: true, .. })
}

/// Returns true for a return.
fn is_return(op: &Op) -> bool {
    match *op {
        Op::BranchReg { rm: LR, link: false } => true,
        Op::Block { load: true, rn: SP, regs, .. } => regs >> PC & 1 != 0,
        _ => false,
    }
}

impl<'a> Program<'a> {
    /// Returns the indexed program.
    pub fn new(sections: &'a [Section]) -> Program<'a> {
        let mut branches = Vec::new();
        let mut literals = Vec::new();
        for s in sections {
            let view = View::new(sections, &s.name);
            let mut b = Vec::new();
            let mut l = HashSet::new();
            for addr in (0..s.data.len() as u32 / 4).map(|k| s.base + 4 * k) {
                let Some(i) = view.insn(addr) else { continue };
                match i.op {
                    // only unconditional branches count, a data word read as code is rarely one
                    Op::Branch { target, link } if i.cond >= AL => b.push((addr, target, link)),
                    Op::Transfer { load: true, rn: PC, offset: Operand::Imm(off), down: false, pre: true, .. } => {
                        l.insert(i.pc.wrapping_add(off));
                    }
                    _ => {}
                }
            }
            // calls in Thumb code are two halfwords, read at every halfword
            for addr in (0..s.data.len() as u32 / 2).map(|k| (s.base + 2 * k) | 1) {
                if let Some(Insn { op: Op::Branch { target, link: true }, .. }) = view.insn(addr) {
                    b.push((addr, target, true));
                }
            }
            branches.push(b);
            literals.push(l);
        }
        let mut entries = Vec::new();
        for (k, s) in sections.iter().enumerate() {
            let view = View::new(sections, &s.name);
            let mut ts = BTreeSet::new();
            for (j, other) in sections.iter().enumerate() {
                // a call into another section lands in it only when the caller's own code is not at that address
                if j != k && !other.reaches(s) {
                    continue;
                }
                // a Thumb site is taken only for a target starting with a push, two halfwords of data rarely being a call to one
                ts.extend(
                    branches[j]
                        .iter()
                        .filter(|&&(site, t, link)| {
                            link && s.holds(t) && (j == k || !other.holds(t)) && (site & 1 == 0 || view.insn(t).is_some_and(|i| is_push(&i.op)))
                        })
                        .map(|&(_, t, _)| t),
                );
            }
            let plausible = |t: u32| -> bool {
                let Some(i) = view.insn(t) else { return false };
                if is_push(&i.op) {
                    return true;
                }
                // a Thumb function calling another starts with a push, a leaf is never needed
                if t & 1 != 0 {
                    return false;
                }
                // a function without a push starts right after the previous one's return, jump or literal pool
                if !s.holds(t.wrapping_sub(4)) {
                    return true;
                }
                let Some(p) = view.insn(t.wrapping_sub(4)) else { return true };
                literals[k].contains(&p.addr) || (p.cond == AL && (is_return(&p.op) || matches!(p.op, Op::Branch { link: false, .. })))
            };
            entries.push(ts.into_iter().filter(|&t| plausible(t)).collect());
        }
        Program { sections, branches, entries }
    }

    /// Returns the view of the code from section sec.
    fn view(&self, sec: usize) -> View<'a> {
        View::new(self.sections, &self.sections[sec].name)
    }

    /// Returns the start of the function holding addr in section sec: the closer of its push and the last known start of the same mode.
    fn func_start(&self, sec: usize, addr: u32) -> Option<u32> {
        let s = &self.sections[sec];
        let view = self.view(sec);
        let thumb = addr & 1;
        let (step, back) = if thumb != 0 { (2, THUMB_BACK) } else { (4, 2000) };
        let push = (0..back).map(|k| addr.wrapping_sub(step * k)).take_while(|&a| s.holds(a)).find(|&a| view.insn(a).is_some_and(|i| is_push(&i.op)));
        let es = &self.entries[sec];
        let called = es[..es.partition_point(|&e| e <= addr)].iter().rev().find(|&&e| e & 1 == thumb).copied();
        push.into_iter().chain(called).max()
    }

    /// Returns the functions that call or jump to f in section sec, each with its section and the site.
    fn callers(&self, sec: usize, f: u32) -> Vec<(usize, u32, u32)> {
        let mut out = Vec::new();
        for (k, s) in self.sections.iter().enumerate() {
            // a call from another section reaches f only when both can be loaded and the caller's own code is elsewhere
            if k != sec && (!s.reaches(&self.sections[sec]) || s.holds(f)) {
                continue;
            }
            for &(site, t, _) in &self.branches[k] {
                if t == f {
                    if let Some(g) = self.func_start(k, site) {
                        out.push((k, g, site));
                    }
                }
            }
        }
        out
    }

    /// Returns the first section holding addr.
    fn section_of(&self, addr: u32) -> Option<usize> {
        self.sections.iter().position(|s| s.holds(addr))
    }
}

/// A watch made of closures.
struct Hooks<C, S, R> {
    /// Sees calls.
    call: C,
    /// Sees stores.
    store: S,
    /// Sees returns.
    ret: R,
}

impl<C, S, R> Watch for Hooks<C, S, R>
where
    C: FnMut(&mut State, u32, Option<u32>),
    S: FnMut(&State, &Val, &Val, u8),
    R: FnMut(&State),
{
    fn call(&mut self, s: &mut State, site: u32, target: Option<u32>) -> Option<Val> {
        (self.call)(s, site, target);
        None
    }

    fn store(&mut self, s: &State, addr: &Val, value: &Val, width: u8) {
        (self.store)(s, addr, value, width)
    }

    fn ret(&mut self, s: &State) {
        (self.ret)(s)
    }
}

/// A watch that only sees calls.
struct OnCalls<C>(C);

impl<C: FnMut(&mut State, u32, Option<u32>)> Watch for OnCalls<C> {
    fn call(&mut self, s: &mut State, site: u32, target: Option<u32>) -> Option<Val> {
        (self.0)(s, site, target);
        None
    }
}

/// Returns the halfword fields a short leaf stores into the object its first argument points to, or None when it does anything else.
fn leaf_stores(view: &View, start: u32) -> Option<HashMap<u32, Val>> {
    let mut stores = Vec::new();
    let mut calls = 0;
    let mut hooks = Hooks {
        call: |_: &mut State, _, _| calls += 1,
        store: |_: &State, a: &Val, v: &Val, w: u8| stores.push((a.clone(), v.clone(), w)),
        ret: |_: &State| {},
    };
    walk(view, start, &mut hooks, Limits { paths: 8, steps: 16, ..Limits::default() });
    if calls > 0 || stores.is_empty() {
        return None;
    }
    let player = Val::Load(Rc::new(Val::Arg(0)), 4);
    let mut out = HashMap::new();
    for (a, v, w) in stores {
        match a {
            Val::Add(base, off) if w == 2 && *base == player => {
                out.insert(off, v);
            }
            _ => return None,
        }
    }
    Some(out)
}

/// Returns the leaf that stores a sequence number into a player, with its section and the offset of the number in the player.
///
/// It stores 1 into the player's type and its second argument into the number, and the leaf for sequence archives
/// sits next to it, storing 2 into the same type and its two arguments into the number and the halfword after it.
fn find_set_seq_no(p: &Program) -> Option<(usize, u32, u32)> {
    let mut leaves: Vec<(usize, u32, HashMap<u32, Val>)> = Vec::new();
    let mut tried = HashSet::new();
    for (k, s) in p.sections.iter().enumerate() {
        let view = p.view(k);
        for addr in (0..s.data.len() as u32 / 4).map(|n| s.base + 4 * n) {
            if !view.insn(addr).is_some_and(|i| matches!(i.op, Op::Transfer { load: false, width: 2, rd: 1, .. })) {
                continue;
            }
            for back in (1..=LEAF_BACK).rev() {
                let start = addr.wrapping_sub(4 * back);
                if !s.holds(start) || !tried.insert((k, start)) {
                    continue;
                }
                if let Some(got) = leaf_stores(&view, start).filter(|g| g.values().any(|v| *v == Val::Arg(1))) {
                    leaves.push((k, start, got));
                    break;
                }
            }
        }
    }
    let mut found = Vec::new();
    for (k, start, got) in &leaves {
        let ones: Vec<u32> = got.iter().filter(|(_, v)| **v == Val::Const(1)).map(|(f, _)| *f).collect();
        let nums: Vec<u32> = got.iter().filter(|(_, v)| **v == Val::Arg(1)).map(|(f, _)| *f).collect();
        if got.len() != 2 || ones.len() != 1 || nums.len() != 1 {
            continue;
        }
        let (t, f) = (ones[0], nums[0]);
        let sibling = leaves.iter().any(|(j, other, g)| {
            j == k
                && other != start
                && other.abs_diff(*start) <= 0x40
                && g.get(&t) == Some(&Val::Const(2))
                && g.get(&f) == Some(&Val::Arg(1))
                && g.get(&(f + 2)) == Some(&Val::Arg(2))
        });
        if sibling {
            found.push((*k, *start, f));
        }
    }
    found.sort_unstable();
    found.dedup();
    (found.len() == 1).then(|| found[0])
}

/// How a function uses its third argument.
#[derive(Debug, Default)]
struct FlagUse {
    /// Widths of the stores of a value made from it.
    widths: BTreeSet<u8>,
    /// Whether it is compared or switched on before a byte store, choosing what is written.
    chooses_byte: bool,
}

/// Returns how the function at f uses its third argument, following the calls it is passed to.
///
/// The registers holding a value made from the argument are followed in the order of the code, up to its first return.
fn flag_use(view: &View, f: u32, depth: u8) -> FlagUse {
    let mut out = FlagUse::default();
    let mut held: u16 = 1 << 2;
    let mut compared = false;
    for i in (0..64u32).filter_map(|k| view.insn(f + 4 * k)) {
        let has = |r: u8| held >> r & 1 != 0;
        match i.op {
            Op::Data { rd, rn, op2, alu, .. } => {
                let from = (!matches!(alu, Alu::Mov | Alu::Mvn) && has(rn)) || matches!(op2, Operand::Reg(rm, _, _) if has(rm));
                if matches!(alu, Alu::Tst | Alu::Teq | Alu::Cmp | Alu::Cmn) || rd == PC {
                    compared |= from;
                } else {
                    held = if from { held | 1 << rd } else { held & !(1 << rd) };
                }
            }
            Op::Transfer { load: false, width, rd, .. } => {
                if has(rd) {
                    out.widths.insert(width);
                }
                out.chooses_byte |= compared && width == 1;
            }
            Op::Transfer { load: true, rd, .. } if rd < PC => held &= !(1 << rd),
            Op::Branch { target, link: true } => {
                if has(2) && depth > 0 {
                    let inner = flag_use(view, target & !1, depth - 1);
                    out.widths.extend(inner.widths);
                    out.chooses_byte |= inner.chooses_byte;
                }
                held &= !0x100F;
            }
            _ if i.cond == AL && is_return(&i.op) => break,
            _ => {}
        }
    }
    out
}

/// Returns true when the ARM7 driver runs command number id as a track mute.
///
/// Its case calls a function that walks the sixteen tracks of the mask given as second argument, shifting it right by
/// one for each track, and sets a bit of a byte of each track by its third argument, the mute flag.
fn runs_track_mute(arm7: &[Section], cases: &[u32], id: u32) -> bool {
    let Some(&case) = cases.get(id as usize) else { return false };
    let view = View::new(arm7, "arm7");
    let callee = (0..8u32).filter_map(|k| view.insn(case + 4 * k)).find_map(|i| match i.op {
        Op::Branch { target, link: true } => Some(target),
        _ => None,
    });
    let Some(callee) = callee else { return false };
    let ins: Vec<_> = (0..64u32).filter_map(|k| view.insn(callee + 4 * k)).collect();
    let mask = ins.iter().find_map(|i| match i.op {
        Op::Data { alu: Alu::Mov, rd, op2: Operand::Reg(1, Shift::Lsl, Amount::Imm(0)), .. } => Some(rd),
        _ => None,
    });
    let Some(m) = mask else { return false };
    let shifts = ins
        .iter()
        .any(|i| matches!(i.op, Op::Data { alu: Alu::Mov, rd, op2: Operand::Reg(rm, Shift::Lsr, Amount::Imm(1)), .. } if rd == m && rm == m));
    let tracks = ins.iter().any(|i| matches!(i.op, Op::Data { alu: Alu::Cmp, op2: Operand::Imm(16), .. }));
    // the flag is a bit of a byte: written as one, or choosing which byte is written, never stored wider
    let flag = flag_use(&view, callee, 2);
    shifts && tracks && flag.widths.iter().all(|&w| w == 1) && (flag.widths.contains(&1) || flag.chooses_byte)
}

/// Returns the sound library's track mute function and the handle functions calling it, checked against the ARM7 driver.
///
/// A handle function reads the number of the handle's player into the first argument and calls the library, which
/// sends a numbered command: the one whose number the driver runs as a track mute is the mute.
fn find_mute(p: &Program, arm7: &[Section], cases: &[u32]) -> Option<(usize, u32, Vec<u32>)> {
    let mut wrappers: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (k, s) in p.sections.iter().enumerate() {
        let view = p.view(k);
        for addr in (0..s.data.len() as u32 / 4).map(|n| s.base + 4 * n) {
            let reads = view.insn(addr).is_some_and(|i| {
                i.cond == AL
                    && matches!(
                        i.op,
                        Op::Transfer { load: true, width: 1, signed: false, rd: 0, rn: 0, offset: Operand::Imm(_), pre: true, back: false, .. }
                    )
            });
            if !reads {
                continue;
            }
            let next = (1..4u32).filter_map(|n| view.insn(addr + 4 * n)).find_map(|j| match j.op {
                Op::Branch { target, .. } if j.cond == AL => Some(target),
                _ => None,
            });
            if let (Some(t), Some(w)) = (next, p.func_start(k, addr)) {
                wrappers.entry(t).or_default().push(w);
            }
        }
    }
    let mut found = Vec::new();
    for (f, mut ws) in wrappers {
        let Some(sec) = p.section_of(f) else { continue };
        let view = p.view(sec);
        let id = (0..12u32).filter_map(|k| view.insn(f + 4 * k)).find_map(|i| match i.op {
            Op::Data { alu: Alu::Mov, rd: 0, op2: Operand::Imm(v), .. } => Some(v),
            _ => None,
        });
        if id.is_some_and(|id| runs_track_mute(arm7, cases, id)) {
            ws.sort_unstable();
            ws.dedup();
            found.push((sec, f, ws));
        }
    }
    (found.len() == 1).then(|| found.remove(0))
}

/// Functions that pass one of their arguments on as a sequence number, and the fixed addresses that hold one.
struct Starters {
    /// Argument number given as the sequence number, by function.
    args: HashMap<u32, u32>,
    /// Fixed addresses written with a sequence number.
    globals: HashSet<u32>,
}

/// Returns true for a value worth following as a sequence number held elsewhere: neither unknown nor a constant.
fn symbolic(v: &Val) -> bool {
    *v != Val::Unknown && v.constant().is_none()
}

/// Returns the functions that start sequences, learnt back from the leaf that stores the number.
fn learn_starters(p: &Program, sec: usize, leaf: u32) -> Starters {
    let mut st = Starters { args: HashMap::from([(leaf, 1)]), globals: HashSet::new() };
    let mut todo = vec![(sec, leaf)];
    let mut seen = HashSet::new();
    while let Some((sec, f)) = todo.pop() {
        for (k, g, _) in p.callers(sec, f) {
            if !seen.insert((g, f)) {
                continue;
            }
            let mut found: Vec<Val> = Vec::new();
            let mut globals: Vec<u32> = Vec::new();
            let mut stored: Vec<u32> = Vec::new();
            let args = &st.args;
            // a fixed address the path writes with the number it starts, before or after, holds a sequence number
            let mut hooks = Hooks {
                call: |s: &mut State, _, t: Option<u32>| {
                    let Some(&n) = t.and_then(|t| args.get(&t)) else { return };
                    let v = s.arg(n);
                    if symbolic(&v) {
                        globals.extend(s.mem.iter().filter(|(_, x)| **x == v).filter_map(|(a, _)| a.constant()));
                        s.notes.push((SEQ, v.clone()));
                    }
                    found.push(v);
                },
                store: |s: &State, a: &Val, v: &Val, _| {
                    if let Some(a) = a.constant().filter(|_| s.notes.iter().any(|(tag, x)| *tag == SEQ && x == v)) {
                        stored.push(a);
                    }
                },
                ret: |_: &State| {},
            };
            walk(&p.view(k), g, &mut hooks, Limits { paths: 300, ..Limits::default() });
            st.globals.extend(globals.into_iter().chain(stored));
            for v in found {
                if let Some(n) = v.argument() {
                    if let std::collections::hash_map::Entry::Vacant(e) = st.args.entry(g) {
                        e.insert(n);
                        todo.push((k, g));
                    }
                }
            }
        }
    }
    st
}

/// Returns true when v is proven to be a sequence number: the player's number field, a global holding one, or a starting argument.
fn is_seq_value(v: &Val, field: u32, st: &Starters, seq_arg: Option<u32>) -> bool {
    if let Val::Load(at, 2) = v {
        if let Val::Add(base, off) = &**at {
            if *off == field && matches!(&**base, Val::Load(_, 4)) {
                return true;
            }
        }
    }
    if let Val::Mem(addr, _) = v {
        if st.globals.contains(addr) {
            return true;
        }
    }
    seq_arg.is_some() && v.argument() == seq_arg
}

/// Returns c when it can be a sequence number: a halfword below 0xFFFF, the library giving -1 for no sequence.
fn seq_number(c: u32) -> Option<u32> {
    (c < 0xFFFF).then_some(c)
}

/// Returns the sequence numbers a path found a proven sequence number equal to.
fn compared(cons: &[Cond], field: u32, st: &Starters, seq_arg: Option<u32>) -> BTreeSet<u32> {
    cons.iter().filter(|c| c.cc == 0 && is_seq_value(&c.a, field, st, seq_arg)).filter_map(|c| c.b.constant().and_then(seq_number)).collect()
}

/// Calls followed knowing the functions that read the sequence number of a handle's player.
struct SeqReads<'a, C, R> {
    /// Offset of the number in a player.
    field: u32,
    /// Code read for the called functions.
    view: &'a View<'a>,
    /// Whether each function called so far reads the number, by address.
    known: HashMap<u32, bool>,
    /// Sees calls.
    call: C,
    /// Sees returns.
    ret: R,
}

impl<C, R> Watch for SeqReads<'_, C, R>
where
    C: FnMut(&mut State, u32, Option<u32>),
    R: FnMut(&State),
{
    fn call(&mut self, s: &mut State, site: u32, target: Option<u32>) -> Option<Val> {
        (self.call)(s, site, target);
        let t = target?;
        let (view, field) = (self.view, self.field);
        let reads = *self.known.entry(t).or_insert_with(|| reads_seq_no(view, t, field));
        // the result is the number field of the player the handle given holds
        reads.then(|| Val::Load(Rc::new(add(&Val::Load(Rc::new(s.r[0].clone()), 4), &Val::Const(field))), 2))
    }

    fn ret(&mut self, s: &State) {
        (self.ret)(s)
    }
}

/// Returns true when the function at f returns the number field of the player its first argument holds, or a constant.
fn reads_seq_no(view: &View, f: u32, field: u32) -> bool {
    let number = Val::Load(Rc::new(add(&Val::Load(Rc::new(Val::Arg(0)), 4), &Val::Const(field))), 2);
    let mut calls = 0;
    let mut results = Vec::new();
    let mut hooks =
        Hooks { call: |_: &mut State, _, _| calls += 1, store: |_: &State, _: &Val, _: &Val, _| {}, ret: |s: &State| results.push(s.r[0].clone()) };
    walk(view, f, &mut hooks, Limits { paths: 8, steps: 24, ..Limits::default() });
    calls == 0 && results.contains(&number) && results.iter().all(|v| *v == number || v.constant().is_some())
}

/// Returns the one sequence every call to g is made under, compared by its callers up to depth levels above.
fn guarded_by(p: &Program, sec: usize, g: u32, field: u32, st: &Starters, depth: u8) -> Option<u32> {
    let mut seqs = BTreeSet::new();
    let callers = p.callers(sec, g);
    if callers.is_empty() {
        return None;
    }
    for (k, f, site) in callers {
        let view = p.view(k);
        let seq_arg = st.args.get(&f).copied();
        let mut sets: Vec<BTreeSet<u32>> = Vec::new();
        let mut watch = SeqReads {
            field,
            view: &view,
            known: HashMap::new(),
            call: |s: &mut State, at: u32, _| {
                if at == site {
                    sets.push(compared(&s.cons, field, st, seq_arg));
                }
            },
            ret: |_: &State| {},
        };
        walk(&view, f, &mut watch, Limits { paths: 400, ..Limits::default() });
        if sets.is_empty() {
            return None;
        }
        for set in sets {
            match set.len() {
                1 => seqs.extend(set),
                // a call made without a comparison is guarded only by the callers of its own function
                0 if depth > 0 => {
                    seqs.insert(guarded_by(p, k, f, field, st, depth - 1)?);
                }
                _ => return None,
            }
        }
    }
    let mut seqs = seqs.into_iter();
    match (seqs.next(), seqs.next()) {
        (Some(q), None) => Some(q),
        _ => None,
    }
}

/// Returns the low sixteen bits of m when it mutes some tracks but not all.
fn useful(m: u32) -> Option<u16> {
    let m = (m & 0xFFFF) as u16;
    (m != 0 && m != 0xFFFF).then_some(m)
}

/// Track masks a game mutes: those tied to a sequence, and every mask found.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrackMixes {
    /// The sets of tracks the game leaves muted on a sequence, each the mask of one state its code reaches, by sequence number.
    pub sequences: BTreeMap<u32, Vec<u16>>,
    /// Every mask found, tied to a sequence or not.
    pub presets: Vec<u16>,
}

/// Returns the track masks of a game, from its ARM9 code and its ARM7 driver.
pub fn find(arm9: &[Section], arm7: &[Section]) -> TrackMixes {
    let a7: Vec<(u32, Vec<u8>)> = arm7.iter().map(|s| (s.base, s.data.clone())).collect();
    // only an ARM driver can be read for its mute command
    let Some((false, cases)) = crate::lle::locate::command_cases(&a7) else { return TrackMixes::default() };
    let p = Program::new(arm9);
    let Some((sec, leaf, field)) = find_set_seq_no(&p) else { return TrackMixes::default() };
    let Some((mute_sec, mute, wrappers)) = find_mute(&p, arm7, &cases) else { return TrackMixes::default() };
    let st = learn_starters(&p, sec, leaf);
    let targets: HashSet<u32> = std::iter::once(mute).chain(wrappers.iter().copied()).collect();
    let mut funcs = BTreeSet::new();
    for &t in &targets {
        let tsec = if t == mute { mute_sec } else { p.section_of(t).unwrap_or(mute_sec) };
        funcs.extend(p.callers(tsec, t).into_iter().filter(|(_, g, _)| !targets.contains(g)).map(|(k, g, _)| (k, g)));
    }
    let mut by_seq: BTreeMap<u32, BTreeSet<u16>> = BTreeMap::new();
    let mut all = BTreeSet::new();
    let mut fields = BTreeMap::new();
    for &(k, g) in &funcs {
        let mut ends: Vec<State> = Vec::new();
        let view = p.view(k);
        let mut watch = SeqReads {
            field,
            view: &view,
            known: HashMap::new(),
            call: |s: &mut State, _, t: Option<u32>| {
                if t.is_some_and(|t| targets.contains(&t)) {
                    let (mask, flag) = (s.r[1].clone(), s.r[2].clone());
                    s.notes.push((if flag == Val::Const(0) { UNMUTED } else { MUTED }, mask));
                }
            },
            ret: |s: &State| ends.push(s.clone()),
        };
        walk(&view, g, &mut watch, Limits::default());
        let seq_arg = st.args.get(&g).copied();
        let mut guard = None;
        for s in &ends {
            // the tracks a path leaves muted when it returns are one state of the game, the order of its calls applied
            let mut state = Some(0u16);
            for (tag, mask) in s.notes.iter().filter(|(tag, _)| matches!(*tag, MUTED | UNMUTED)) {
                match mask {
                    Val::Const(m) => {
                        let m = (m & 0xFFFF) as u16;
                        if let (MUTED, Some(useful)) = (*tag, useful(u32::from(m))) {
                            all.insert(useful);
                        }
                        state = state.map(|state| if *tag == MUTED { state | m } else { state & !m });
                    }
                    // a mask read from a field of an object argument comes from the functions storing into that field
                    Val::Load(at, w) if *tag == MUTED => {
                        if let Val::Add(base, off) = &**at {
                            if matches!(**base, Val::Arg(_)) {
                                fields.insert(*off, *w);
                            }
                        }
                        state = None;
                    }
                    // a mask the path cannot tell leaves its state unknown
                    _ => state = None,
                }
            }
            let Some(state) = state.and_then(|state| useful(u32::from(state))) else { continue };
            all.insert(state);
            let seqs = compared(&s.cons, field, &st, seq_arg);
            // a function comparing no sequence itself goes with the one its callers compare before calling it
            let q = match (seqs.len(), seqs.first()) {
                (1, Some(&q)) => Some(q),
                (0, _) => *guard.get_or_insert_with(|| guarded_by(&p, k, g, field, &st, GUARD_DEPTH)),
                _ => None,
            };
            if let Some(q) = q {
                by_seq.entry(q).or_default().insert(state);
            }
        }
    }
    for (off, width) in fields {
        for (q, masks) in field_masks(&p, &st, field, off, width) {
            all.extend(masks.iter().copied());
            by_seq.entry(q).or_default().extend(masks);
        }
    }
    TrackMixes { sequences: by_seq.into_iter().map(|(q, ms)| (q, ms.into_iter().collect())).collect(), presets: all.into_iter().collect() }
}

/// Returns the constant masks stored into field off of an object argument, by the sequence started or compared on the same path.
fn field_masks(p: &Program, st: &Starters, field: u32, off: u32, width: u8) -> BTreeMap<u32, BTreeSet<u16>> {
    // functions storing into the field
    let mut stores_in = BTreeSet::new();
    for (k, s) in p.sections.iter().enumerate() {
        let view = p.view(k);
        // words read as ARM, then halfwords read as Thumb
        let arm = (0..s.data.len() as u32 / 4).map(|n| s.base + 4 * n);
        let thumb = (0..s.data.len() as u32 / 2).map(|n| (s.base + 2 * n) | 1);
        for addr in arm.chain(thumb) {
            let hit = view
                .insn(addr)
                .is_some_and(|i| matches!(i.op, Op::Transfer { load: false, width: w, offset: Operand::Imm(o), down: false, pre: true, .. } if w == width && o == off));
            if let Some(g) = hit.then(|| p.func_start(k, addr)).flatten() {
                stores_in.insert((k, g));
            }
        }
    }
    // those passing one of their arguments to the field are setters, the others store constants themselves
    let mut setters: HashMap<u32, (usize, u32)> = HashMap::new();
    let mut todo = BTreeSet::new();
    for &(k, g) in &stores_in {
        let mut hits = Vec::new();
        let mut hooks = Hooks {
            call: |_: &mut State, _, _| {},
            store: |_: &State, a: &Val, v: &Val, w: u8| {
                if matches!(a, Val::Add(base, o) if w == width && *o == off && matches!(**base, Val::Arg(_))) {
                    hits.push(v.clone());
                }
            },
            ret: |_: &State| {},
        };
        walk(&p.view(k), g, &mut hooks, Limits { paths: 200, ..Limits::default() });
        for v in hits {
            if let Some(n) = v.argument() {
                setters.insert(g, (k, n));
            } else if v.constant().is_some() {
                todo.insert((k, g));
            }
        }
    }
    for (&g, &(k, _)) in &setters {
        todo.extend(p.callers(k, g).into_iter().map(|(j, f, _)| (j, f)));
    }
    let mut out: BTreeMap<u32, BTreeSet<u16>> = BTreeMap::new();
    for (k, g) in todo {
        let mut ends: Vec<State> = Vec::new();
        let mut hooks = Hooks {
            call: |s: &mut State, _, t: Option<u32>| {
                let Some(t) = t else { return };
                if let Some(&(_, n)) = setters.get(&t) {
                    let v = s.arg(n);
                    if v.constant().is_some() {
                        s.notes.push((MASK, v));
                    }
                }
                if let Some(&n) = st.args.get(&t) {
                    let v = s.arg(n);
                    s.notes.push((SEQ, v));
                }
            },
            store: |_: &State, _: &Val, _: &Val, _| {},
            ret: |s: &State| ends.push(s.clone()),
        };
        walk(&p.view(k), g, &mut hooks, Limits { paths: 400, ..Limits::default() });
        let seq_arg = st.args.get(&g).copied();
        for s in &ends {
            let given = s.notes.iter().filter(|(tag, _)| *tag == MASK).filter_map(|(_, v)| v.constant());
            let stored = s
                .mem
                .iter()
                .filter(|(a, _)| matches!(a, Val::Add(base, o) if *o == off && matches!(**base, Val::Arg(_))))
                .filter_map(|(_, v)| v.constant());
            let masks: BTreeSet<u16> = given.chain(stored).filter_map(useful).collect();
            if masks.is_empty() {
                continue;
            }
            let mut seqs = compared(&s.cons, field, st, seq_arg);
            let started: Vec<&Val> = s.notes.iter().filter(|(tag, _)| *tag == SEQ).map(|(_, v)| v).collect();
            seqs.extend(started.iter().filter_map(|v| v.constant().and_then(seq_number)));
            // a sequence passed in as an argument is known from the calls to the function
            for n in started.iter().filter_map(|v| v.argument()).collect::<BTreeSet<_>>() {
                for (j, caller, site) in p.callers(k, g) {
                    seqs.extend(const_args_at(p, j, caller, site, n).into_iter().filter_map(seq_number));
                }
            }
            // a field mask only counts with the sequence it goes with
            for q in seqs {
                out.entry(q).or_default().extend(masks.iter().copied());
            }
        }
    }
    out
}

/// Returns the constant values argument n takes at the call made at site.
fn const_args_at(p: &Program, sec: usize, caller: u32, site: u32, n: u32) -> BTreeSet<u32> {
    let mut vals = BTreeSet::new();
    {
        let watch = &mut OnCalls(|s: &mut State, at: u32, _| {
            if let Some(v) = (at == site).then(|| s.arg(n).constant()).flatten() {
                vals.insert(v);
            }
        });
        walk(&p.view(sec), caller, watch, Limits { paths: 200, ..Limits::default() });
    }
    vals
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Code of the handle function returning its player's number, or -1 when the player plays no sequence.
    const SEQ_NO: [u32; 10] =
        [0xE5901000, 0xE3510000, 0x03E00000, 0x012FFF1E, 0xE5901000, 0xE1D103B4, 0xE3500001, 0x13E00000, 0x01D103B8, 0xE12FFF1E];

    /// Returns a section of the resident code holding words from address 0x02000000.
    fn code(words: &[u32]) -> Vec<Section> {
        vec![Section { name: "arm9".to_string(), base: 0x0200_0000, data: words.iter().flat_map(|w| w.to_le_bytes()).collect() }]
    }

    #[test]
    fn a_function_returning_the_number_field_reads_the_sequence_number() {
        let secs = code(&SEQ_NO);
        let view = View::new(&secs, "arm9");
        assert!(reads_seq_no(&view, 0x0200_0000, 0x38));
        // another field of the player is not the number
        assert!(!reads_seq_no(&view, 0x0200_0000, 0x3C));
    }

    #[test]
    fn a_function_comparing_nothing_goes_with_the_sequence_its_caller_compares() {
        let mut words = SEQ_NO.to_vec();
        // the muting function, then its caller reading the number of the handle at offset 4 and calling it on 0x12 only
        words.push(0xE12FFF1E);
        words.extend([0xE92D4010, 0xE1A04000, 0xE5940004, 0xEBFFFFF0, 0xE3500012, 0x18BD8010, 0xE1A00004, 0xEBFFFFF6, 0xE8BD8010]);
        let secs = code(&words);
        let p = Program::new(&secs);
        let st = Starters { args: HashMap::new(), globals: HashSet::new() };
        assert_eq!(guarded_by(&p, 0, 0x0200_0028, 0x38, &st, GUARD_DEPTH), Some(0x12));
        // a caller that calls it under any sequence ties it to none
        words[15] = 0xE1A00000;
        let secs = code(&words);
        let p = Program::new(&secs);
        assert_eq!(guarded_by(&p, 0, 0x0200_0028, 0x38, &st, GUARD_DEPTH), None);
    }

    #[test]
    fn a_thumb_caller_ties_an_arm_function_to_the_sequence_it_compares() {
        let mut words = SEQ_NO.to_vec();
        words.push(0xE12FFF1E);
        // push {r4, lr}, r4 = r0, r0 = [r4 + 4], blx to the reader, compare with 0x12, skip unless equal, blx to the function,
        // then pop {r4}, pop {r3} and bx r3 returning through the reloaded link register
        words.extend([0x1C04B510, 0xF7FF6860, 0x2812EFE6, 0x1C20D102, 0xEFF4F7FF, 0xBC08BC10, 0x00004718]);
        let secs = code(&words);
        let p = Program::new(&secs);
        let st = Starters { args: HashMap::new(), globals: HashSet::new() };
        assert_eq!(p.callers(0, 0x0200_0028), vec![(0, 0x0200_002D, 0x0200_003D)]);
        assert_eq!(guarded_by(&p, 0, 0x0200_0028, 0x38, &st, GUARD_DEPTH), Some(0x12));
        // without the comparison the call is made under any sequence
        words[13] = 0x46C0EFE6;
        let secs = code(&words);
        let p = Program::new(&secs);
        assert_eq!(guarded_by(&p, 0, 0x0200_0028, 0x38, &st, GUARD_DEPTH), None);
    }
}
