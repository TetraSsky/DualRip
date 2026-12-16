//! Random choices of a sequence: the ways its draws can make it play, read from the sequence alone.
//!
//! Only draws whose variable is compared or taken as the program, and draws of the program, are choices. Other draws stay random.
//! The control flow is followed exactly, variables starting at -1 like the driver's: each drawn value is followed to the end.
//! Values after which the sequence plays the same notes and waits with the same arguments play the same way and make one variant.
//! A draw met again on each turn of a loop that plays notes stays random, as the game plays it.

use std::cell::Cell;
use std::collections::{BTreeMap, HashSet};

/// Comparison of a variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Cmp {
    /// Equal.
    Eq,
    /// Greater or equal.
    Ge,
    /// Greater.
    Gt,
    /// Lower or equal.
    Le,
    /// Lower.
    Lt,
    /// Not equal.
    Ne,
}

impl Cmp {
    /// Returns the comparison of an opcode offset from the first comparison, in the order both formats share.
    fn of(index: u8) -> Cmp {
        [Cmp::Eq, Cmp::Ge, Cmp::Gt, Cmp::Le, Cmp::Lt, Cmp::Ne][usize::from(index.min(5))]
    }

    /// Returns the outcome of the comparison of a with b.
    fn test(self, a: i32, b: i32) -> bool {
        match self {
            Cmp::Eq => a == b,
            Cmp::Ge => a >= b,
            Cmp::Gt => a > b,
            Cmp::Le => a <= b,
            Cmp::Lt => a < b,
            Cmp::Ne => a != b,
        }
    }
}

/// Operations a variable command applies, in the order both formats share.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Arith {
    /// Set.
    Set,
    /// Add.
    Add,
    /// Subtract.
    Sub,
    /// Multiply.
    Mul,
    /// Divide.
    Div,
    /// Shift left, right for a negative amount.
    Shift,
    /// Bitwise and.
    And,
    /// Bitwise or.
    Or,
    /// Bitwise exclusive or.
    Xor,
    /// Bitwise not of the operand.
    Not,
    /// Remainder.
    Mod,
}

impl Arith {
    /// Returns the variable after the operation with operand v, as a signed 16-bit value.
    fn apply(self, var: i32, v: i32) -> i32 {
        let out = match self {
            Arith::Set => v,
            Arith::Add => var.wrapping_add(v),
            Arith::Sub => var.wrapping_sub(v),
            Arith::Mul => var.wrapping_mul(v),
            Arith::Div => {
                if v == 0 {
                    var
                } else {
                    var / v
                }
            }
            Arith::Shift => {
                if v < 0 {
                    var >> (-v).min(31)
                } else {
                    var << v.min(31)
                }
            }
            Arith::And => var & v,
            Arith::Or => var | v,
            Arith::Xor => var ^ v,
            Arith::Not => !v,
            Arith::Mod => {
                if v == 0 {
                    var
                } else {
                    var % v
                }
            }
        };
        i32::from(out as i16)
    }
}

/// An operand: a constant or the value of a variable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Val {
    /// A constant.
    Const(i32),
    /// The value of a variable.
    Var(u8),
}

/// How a draw turns the driver's random value into its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// The value modulo the count of results, the 3DS way.
    Modulo,
    /// The value times the count of results over 65536, the DS way.
    Product,
}

/// What one command does, as the analysis sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Op {
    /// Draws a variable from a range of values, the first result being low.
    Draw { var: u8, low: i32, values: Vec<i32>, prefix: bool },
    /// Draws the program from a range.
    DrawProgram { low: i32, values: Vec<i32> },
    /// Applies an operation to a variable.
    Var { var: u8, arith: Arith, value: Val },
    /// Makes a variable unknown, a random operation on it.
    Unknown(u8),
    /// Compares a variable.
    Compare { var: u8, cmp: Cmp, value: Val },
    /// Takes an argument from a variable, the program when the flag is set.
    Uses(u8, bool),
    /// Plays a note, taking an argument from a variable when given.
    Plays(Option<u8>),
    /// Waits, taking its length from a variable when given.
    Waits(Option<u8>),
    /// Jumps.
    Jump(usize),
    /// Calls.
    Call(usize),
    /// Opens a track.
    Open(usize),
    /// Makes the next command conditional.
    If,
    /// Starts a loop of a count of turns, 0 for endless.
    LoopStart(u8),
    /// Ends a loop.
    LoopEnd,
    /// Returns from a call.
    Ret,
    /// Ends the track.
    Fin,
    /// Anything else.
    Other,
}

/// One decoded command.
#[derive(Debug, Clone)]
struct Insn {
    /// Offset of the next command.
    next: usize,
    /// What it does.
    op: Op,
    /// Digest of its bytes, what it plays wherever it sits.
    content: u64,
}

/// Sequence formats with random draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// DS sequences, little-endian arguments.
    Sseq,
    /// 3DS sequences, big-endian arguments.
    Cseq,
}

/// Returns the values from low to high, or from high down to low when high is lower.
fn range(low: i32, high: i32) -> Vec<i32> {
    if high >= low {
        (low..=high).collect()
    } else {
        (high..=low).rev().collect()
    }
}

/// Returns the results of a random variable command with argument value: 0 to value, negated when it is negative.
fn draw_values(value: i32) -> Vec<i32> {
    if value < 0 {
        (0..=-value).map(|v| -v).collect()
    } else {
        (0..=value).collect()
    }
}

/// Returns the operation of a variable command index, None for the random one.
fn arith_of(index: u8) -> Option<Arith> {
    use Arith::*;
    [Some(Set), Some(Add), Some(Sub), Some(Mul), Some(Div), Some(Shift), None, Some(And), Some(Or), Some(Xor), Some(Not), Some(Mod)]
        .get(usize::from(index))
        .copied()
        .flatten()
}

impl Format {
    /// Returns the scaling of the format's draws.
    pub fn scale(self) -> Scale {
        match self {
            Format::Sseq => Scale::Product,
            Format::Cseq => Scale::Modulo,
        }
    }

    /// Returns the signed 16-bit argument at offset at.
    fn s16(self, blob: &[u8], at: usize) -> i32 {
        let (a, b) = (blob.get(at).copied().unwrap_or(0), blob.get(at + 1).copied().unwrap_or(0));
        i32::from(match self {
            Format::Sseq => i16::from_le_bytes([a, b]),
            Format::Cseq => i16::from_be_bytes([a, b]),
        })
    }

    /// Returns the 24-bit offset argument at offset at.
    fn u24(self, blob: &[u8], at: usize) -> usize {
        let b = |k: usize| usize::from(blob.get(at + k).copied().unwrap_or(0));
        match self {
            Format::Sseq => b(0) | b(1) << 8 | b(2) << 16,
            Format::Cseq => b(0) << 16 | b(1) << 8 | b(2),
        }
    }

    /// Returns the command at offset at, or None when it cannot be read.
    fn decode(self, blob: &[u8], at: usize) -> Option<Insn> {
        match self {
            Format::Sseq => self.decode_sseq(blob, at),
            Format::Cseq => self.decode_cseq(blob, at),
        }
    }

    /// Returns what a variable command does: index into the shared operations, variable, operand, and whether a range prefix draws it.
    fn var_op(var: u8, index: u8, value: Val, drawn: Option<(i32, i32)>) -> Op {
        match (drawn, index) {
            (Some((low, high)), 0) => Op::Draw { var, low, values: range(low, high), prefix: true },
            (Some(_), _) => Op::Unknown(var),
            (None, 6) => match value {
                Val::Const(v) => Op::Draw { var, low: 0, values: draw_values(v), prefix: false },
                Val::Var(_) => Op::Unknown(var),
            },
            (None, i) => arith_of(i).map_or(Op::Other, |arith| Op::Var { var, arith, value }),
        }
    }

    /// Returns a DS sequence command.
    fn decode_sseq(self, blob: &[u8], at: usize) -> Option<Insn> {
        use crate::sdat::sequencer::{command_byte_count, read_vl, EXTRA_BYTE, VARIABLE_BYTE_COUNT};
        let c = *blob.get(at)?;
        // an inner command of a prefix takes an extra byte when it is a note or a variable command
        let extra = |inner: u8| usize::from(inner < 0x80 || (0xB0..=0xBD).contains(&inner));
        let op = |next: usize, op: Op| Some(Insn { next, op, content: 0 });
        match c {
            0x93 => op(at + 5, Op::Open(self.u24(blob, at + 2))),
            0x94 => op(at + 4, Op::Jump(self.u24(blob, at + 1))),
            0x95 => op(at + 4, Op::Call(self.u24(blob, at + 1))),
            0xA0 => {
                let inner = *blob.get(at + 1)?;
                let args = at + 2 + extra(inner);
                let (low, high) = (self.s16(blob, args), self.s16(blob, args + 2));
                let var = blob.get(at + 2).copied().unwrap_or(0) & 0x1F;
                let kind = match inner {
                    0xB0..=0xB6 => Self::var_op(var, inner - 0xB0, Val::Const(0), Some((low, high))),
                    0xB8..=0xBD => Op::Other,
                    0x81 => Op::DrawProgram { low, values: range(low, high) },
                    0x80 => Op::Waits(None),
                    i if i < 0x80 => Op::Plays(None),
                    _ => Op::Other,
                };
                op(args + 4, kind)
            }
            0xA1 => {
                let inner = *blob.get(at + 1)?;
                let var_at = at + 2 + extra(inner);
                let src = blob.get(var_at)? & 0x1F;
                let dst = blob.get(at + 2).copied().unwrap_or(0) & 0x1F;
                let kind = match inner {
                    0xB0..=0xB6 => Self::var_op(dst, inner - 0xB0, Val::Var(src), None),
                    0xB8..=0xBD => Op::Compare { var: dst, cmp: Cmp::of(inner - 0xB8), value: Val::Var(src) },
                    0x80 => Op::Waits(Some(src)),
                    i if i < 0x80 => Op::Plays(Some(src)),
                    i => Op::Uses(src, i == 0x81),
                };
                op(var_at + 1, kind)
            }
            0xA2 => op(at + 1, Op::If),
            0xB0..=0xB6 => op(at + 4, Self::var_op(blob.get(at + 1)? & 0x1F, c - 0xB0, Val::Const(self.s16(blob, at + 2)), None)),
            0xB8..=0xBD => {
                op(at + 4, Op::Compare { var: blob.get(at + 1)? & 0x1F, cmp: Cmp::of(c - 0xB8), value: Val::Const(self.s16(blob, at + 2)) })
            }
            0xD4 => op(at + 2, Op::LoopStart(*blob.get(at + 1)?)),
            0xFC => op(at + 1, Op::LoopEnd),
            0xFD => op(at + 1, Op::Ret),
            0xFF => op(at + 1, Op::Fin),
            _ => {
                let n = command_byte_count(c);
                if n == 0 && !matches!(c, 0xD6 | 0xD7 | 0xFE) {
                    return None;
                }
                let mut next = at + 1 + usize::from(n & !(VARIABLE_BYTE_COUNT | EXTRA_BYTE));
                let mut waits = c < 0x80;
                if n & VARIABLE_BYTE_COUNT != 0 {
                    let (value, after) = read_vl(blob, next);
                    waits |= c == 0x80 && value > 0;
                    next = after;
                }
                op(
                    next,
                    if !waits {
                        Op::Other
                    } else if c == 0x80 {
                        Op::Waits(None)
                    } else {
                        Op::Plays(None)
                    },
                )
            }
        }
    }

    /// Returns a 3DS sequence command.
    fn decode_cseq(self, blob: &[u8], at: usize) -> Option<Insn> {
        let c = *blob.get(at)?;
        let next = crate::ctr::sequencer::skip_command(blob, at)?;
        let op = match c {
            0x88 => Op::Open(self.u24(blob, at + 2)),
            0x89 => Op::Jump(self.u24(blob, at + 1)),
            0x8A => Op::Call(self.u24(blob, at + 1)),
            0xA0 => {
                let (inner, sub) = (*blob.get(at + 1)?, blob.get(at + 2).copied().unwrap_or(0));
                let (low, high) = (self.s16(blob, next - 4), self.s16(blob, next - 2));
                let var = blob.get(at + 3).copied().unwrap_or(0) & 0x1F;
                match inner {
                    0xF0 if (0x80..=0x8B).contains(&sub) => Self::var_op(var, sub - 0x80, Val::Const(0), Some((low, high))),
                    0xF0 => Op::Other,
                    0x81 => Op::DrawProgram { low, values: range(low, high) },
                    0x80 => Op::Waits(None),
                    i if i < 0x80 => Op::Plays(None),
                    _ => Op::Other,
                }
            }
            0xA1 => {
                let src = blob.get(next - 1)? & 0x1F;
                let (inner, sub) = (*blob.get(at + 1)?, blob.get(at + 2).copied().unwrap_or(0));
                let dst = blob.get(at + 3).copied().unwrap_or(0) & 0x1F;
                match inner {
                    0xF0 if (0x80..=0x8B).contains(&sub) => Self::var_op(dst, sub - 0x80, Val::Var(src), None),
                    0xF0 if (0x90..=0x95).contains(&sub) => Op::Compare { var: dst, cmp: Cmp::of(sub - 0x90), value: Val::Var(src) },
                    0x80 => Op::Waits(Some(src)),
                    i if i < 0x80 => Op::Plays(Some(src)),
                    i => Op::Uses(src, i == 0x81),
                }
            }
            0xA2 => return Some(Insn { next: at + 1, op: Op::If, content: 0 }),
            0xA3..=0xA5 => {
                if *blob.get(at + 1)? <= 0x80 {
                    Op::Plays(None)
                } else {
                    Op::Other
                }
            }
            0xF0 => {
                let sub = *blob.get(at + 1)?;
                let var = blob.get(at + 2).copied().unwrap_or(0) & 0x1F;
                let value = self.s16(blob, at + 3);
                match sub {
                    0x80..=0x8B => Self::var_op(var, sub - 0x80, Val::Const(value), None),
                    0x90..=0x95 => Op::Compare { var, cmp: Cmp::of(sub - 0x90), value: Val::Const(value) },
                    _ => Op::Other,
                }
            }
            0x80 => {
                if crate::ctr::cprims::read_vl(blob, at + 1).0 > 0 {
                    Op::Waits(None)
                } else {
                    Op::Other
                }
            }
            0xD4 => Op::LoopStart(*blob.get(at + 1)?),
            0xFC => Op::LoopEnd,
            0xFD => Op::Ret,
            0xFF => Op::Fin,
            c if c < 0x80 => Op::Plays(None),
            _ => Op::Other,
        };
        Some(Insn { next, op, content: 0 })
    }
}

/// One drawing command a choice is made at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Site {
    /// Offset of the drawing command.
    pub start: usize,
    /// Offset of the command after it.
    pub end: usize,
    /// Variable drawn, None when the program is drawn.
    pub var: Option<u8>,
    /// Number of values the command draws from.
    count: usize,
    /// First value of the drawn range, from which a prefix draw counts.
    low: i32,
    /// True when the draw is a prefix over a range, false for a random variable command.
    prefix: bool,
}

/// One way the sequence plays: the values picked at each site met, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    /// Site index and the values that play this way.
    pub picks: Vec<(usize, Vec<i32>)>,
}

/// A value the driver's draw must return so that a draw gives a result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Forced {
    /// Offset of the drawing command.
    pub start: usize,
    /// Offset of the command after it.
    pub end: usize,
    /// Value the driver's random function returns.
    pub raw: u32,
}

/// Returns the forced value that applies at read position at, the drawing command's span included.
pub fn forced_at(forced: &[Forced], at: usize) -> Option<u32> {
    forced.iter().find(|f| f.start <= at && at <= f.end).map(|f| f.raw)
}

/// The random choices of one sequence.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Choices {
    /// Drawing commands choices are made at.
    pub sites: Vec<Site>,
    /// Ways the sequence plays, empty when it makes no choice.
    pub variants: Vec<Variant>,
    /// Scaling of the format's draws.
    scale: Option<Scale>,
}

impl Choices {
    /// Returns the number of ways the sequence can play, one when it makes no choice.
    pub fn count(&self) -> usize {
        self.variants.len().max(1)
    }

    /// Returns what variant k picks, empty when the sequence makes no choice.
    pub fn label(&self, k: usize) -> String {
        let Some(variant) = self.variants.get(k) else { return String::new() };
        variant
            .picks
            .iter()
            .map(|(site, values)| {
                let what = self.sites[*site].var.map_or("program".to_string(), |v| format!("v{v}"));
                format!("random {what}: {}", spans(values))
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Returns what several variants that play the same pick together, their values joined site by site.
    pub fn label_of(&self, ks: &[usize]) -> String {
        let mut merged: Vec<(usize, Vec<i32>)> = Vec::new();
        for variant in ks.iter().filter_map(|&k| self.variants.get(k)) {
            for (site, values) in &variant.picks {
                match merged.iter_mut().find(|(s, _)| s == site) {
                    Some((_, all)) => all.extend(values.iter().filter(|v| !all.contains(v)).copied().collect::<Vec<_>>()),
                    None => merged.push((*site, values.clone())),
                }
            }
        }
        merged
            .iter()
            .map(|(site, values)| {
                let what = self.sites[*site].var.map_or("program".to_string(), |v| format!("v{v}"));
                format!("random {what}: {}", spans(values))
            })
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Returns the values the driver's draws return in variant k, the first value of each pick.
    pub fn forced(&self, k: usize) -> Vec<Forced> {
        let scale = self.scale.unwrap_or(Scale::Product);
        let Some(variant) = self.variants.get(k) else { return Vec::new() };
        variant
            .picks
            .iter()
            .map(|(s, values)| {
                let site = &self.sites[*s];
                let value = values[0];
                // the position of the result in the drawn range
                let index = i64::from(if site.prefix { value - site.low } else { value.abs() });
                Forced { start: site.start, end: site.end, raw: raw_for(index, site.count as i64, scale) }
            })
            .collect()
    }
}

/// Returns a random value that gives the result at index among count results both by modulo and by product, the drivers scaling either way.
///
/// The product range of the index spans 65536 / count values, so it holds a value of each remainder while count is at most 256.
fn raw_for(index: i64, count: i64, scale: Scale) -> u32 {
    let count = count.max(1);
    // values r whose product (r * count) >> 16 is the index
    let low = (index * 65536 + count - 1) / count;
    let high = ((index + 1) * 65536 - 1) / count;
    let both = (low..=high.min(low + count)).find(|r| r % count == index);
    match (both, scale) {
        (Some(r), _) => r as u32,
        (None, Scale::Modulo) => index as u32,
        (None, Scale::Product) => low as u32,
    }
}

/// Returns "0, 2-4, 6" for values.
fn spans(values: &[i32]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    let mut out: Vec<(i32, i32)> = Vec::new();
    for v in sorted {
        match out.last_mut() {
            Some(last) if v == last.1 + 1 => last.1 = v,
            _ => out.push((v, v)),
        }
    }
    out.iter().map(|&(a, b)| if a == b { a.to_string() } else { format!("{a}-{b}") }).collect::<Vec<_>>().join(", ")
}

/// Commands of a sequence reachable from its start, with what the walk needs.
struct Program {
    /// Every reachable command by offset.
    insns: BTreeMap<usize, Insn>,
    /// Draws that come back after a note or a wait, staying random.
    replayed: HashSet<usize>,
    /// Variables compared or taken as the program, the only ones whose draws are choices.
    deciding: HashSet<u8>,
    /// Commands walked so far over every branch.
    steps: Cell<u64>,
}

/// An open call or loop of a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Frame {
    /// A call, with its return position.
    Call(usize),
    /// A loop, with its start and remaining turns, 0 for endless.
    Loop(usize, u8),
}

/// Depth of a track's stack of calls and loops.
const STACK: usize = 3;

/// State of the walk of one track.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Track {
    /// Read position.
    pc: usize,
    /// Outcome of the last comparison.
    flag: bool,
    /// The next command runs only when the flag is set.
    conditional: bool,
    /// Calls and loops open, at most STACK deep like the driver's.
    stack: Vec<Frame>,
}

/// State of the walk: the variables, the track being walked and the tracks still to walk.
#[derive(Debug, Clone)]
struct Walk {
    /// Variables, None once unknown.
    vars: [Option<i32>; 32],
    /// Track being walked.
    track: Track,
    /// Tracks opened and not walked yet.
    pending: Vec<usize>,
    /// Digests of the states the current track was in at its jumps and draws, to stop at an endless loop.
    seen: HashSet<u64>,
    /// Sites and values picked so far.
    picks: Vec<(usize, i32)>,
    /// What the walk played: the commands that sound by content, the values taken from variables, and whether each is a note.
    transcript: Vec<Heard>,
}

/// End of one walk: what it picked and what it ran, None for a pick the sequence draws again forever.
type Leaf = Option<(Picks, Vec<Heard>)>;

/// Sites and values a walk picked, in order.
type Picks = Vec<(usize, i32)>;

/// Sites and the values that play one way.
type Merged = Vec<(usize, Vec<i32>)>;

/// One command a walk ran that changes what sounds: its content digest, the value it took from a variable, and whether it plays a note.
type Heard = (u64, i32, bool);

/// Most draws one walk may branch at, beyond which the rest stays random.
const MAX_DEPTH: usize = 8;
/// Commands the analysis of one sequence may walk over every branch, beyond which its draws stay random.
const BUDGET: u64 = 2_000_000;

impl Program {
    /// Returns the variable's value, None when unknown.
    fn value(walk: &Walk, value: Val) -> Option<i32> {
        match value {
            Val::Const(v) => Some(v),
            Val::Var(v) => walk.vars[usize::from(v)],
        }
    }

    /// Walks from the state to every end, branching at each choice, and returns the ends.
    fn walk(&self, mut w: Walk, sites: &mut Vec<Site>) -> Vec<Leaf> {
        loop {
            self.steps.set(self.steps.get() + 1);
            if self.steps.get() > BUDGET {
                return Vec::new();
            }
            let pc = w.track.pc;
            let Some(insn) = self.insns.get(&pc) else { return self.next_track(w, sites) };
            // a loop goes through a jump, a call, a return, a loop end or a draw: the state is checked there
            let turning = matches!(insn.op, Op::Jump(_) | Op::Call(_) | Op::Ret | Op::LoopEnd | Op::Draw { .. } | Op::DrawProgram { .. });
            if turning && !w.seen.insert(digest(&w.track, &w.vars)) {
                // the same state again: an endless loop, or a draw made again forever
                let redraw = matches!(insn.op, Op::Draw { .. } | Op::DrawProgram { .. }) && w.picks.iter().any(|&(s, _)| sites[s].start == pc);
                if redraw {
                    return vec![None];
                }
                w.transcript.push((insn.content, i32::MIN, true));
                return self.next_track(w, sites);
            }
            let skip = std::mem::take(&mut w.track.conditional) && !w.track.flag;
            w.track.pc = insn.next;
            if skip {
                continue;
            }
            match &insn.op {
                Op::Draw { var, low, values, prefix } => {
                    let var = usize::from(*var);
                    if self.replayed.contains(&pc) || !self.deciding.contains(&(var as u8)) || w.picks.len() >= MAX_DEPTH {
                        w.vars[var] = None;
                        continue;
                    }
                    return self.branch(w, sites, pc, insn.next, Some(var as u8), *low, values, *prefix);
                }
                Op::DrawProgram { low, values } => {
                    if self.replayed.contains(&pc) || w.picks.len() >= MAX_DEPTH {
                        w.transcript.push((insn.content, i32::MIN, false));
                        continue;
                    }
                    return self.branch(w, sites, pc, insn.next, None, *low, values, true);
                }
                Op::Var { var, arith, value } => {
                    let var = usize::from(*var);
                    let operand = Self::value(&w, *value);
                    w.vars[var] = match (w.vars[var], operand) {
                        (_, Some(v)) if *arith == Arith::Set || *arith == Arith::Not => Some(arith.apply(0, v)),
                        (Some(a), Some(v)) => Some(arith.apply(a, v)),
                        _ => None,
                    };
                }
                Op::Unknown(var) => w.vars[usize::from(*var)] = None,
                Op::Compare { var, cmp, value } => match (w.vars[usize::from(*var)], Self::value(&w, *value)) {
                    (Some(a), Some(b)) => w.track.flag = cmp.test(a, b),
                    _ => {
                        // a comparison of a value left random: what follows is random too
                        w.transcript.push((insn.content, i32::MIN, true));
                        return self.next_track(w, sites);
                    }
                },
                Op::Plays(var) => w.transcript.push((insn.content, var.map_or(0, |v| w.vars[usize::from(v)].unwrap_or(i32::MIN)), true)),
                Op::Uses(var, _) | Op::Waits(Some(var)) => w.transcript.push((insn.content, w.vars[usize::from(*var)].unwrap_or(i32::MIN), false)),
                Op::Waits(None) | Op::Other => w.transcript.push((insn.content, 0, false)),
                Op::Jump(t) => w.track.pc = *t,
                // a full stack ignores calls and loop starts, a return or a loop end acts on its own kind only, as the driver does
                Op::Call(t) => {
                    if w.track.stack.len() < STACK {
                        w.track.stack.push(Frame::Call(insn.next));
                        w.track.pc = *t;
                    }
                }
                Op::Ret => {
                    if let Some(&Frame::Call(back)) = w.track.stack.last() {
                        w.track.stack.pop();
                        w.track.pc = back;
                    }
                }
                Op::Open(t) => w.pending.push(*t),
                Op::If => w.track.conditional = true,
                Op::LoopStart(count) => {
                    if w.track.stack.len() < STACK {
                        w.track.stack.push(Frame::Loop(insn.next, *count));
                    }
                }
                Op::LoopEnd => {
                    if let Some(&Frame::Loop(start, left)) = w.track.stack.last() {
                        match left {
                            0 => w.track.pc = start,
                            1 => {
                                w.track.stack.pop();
                            }
                            n => {
                                *w.track.stack.last_mut().expect("an open loop") = Frame::Loop(start, n - 1);
                                w.track.pc = start;
                            }
                        }
                    }
                }
                Op::Fin => return self.next_track(w, sites),
            }
        }
    }

    /// Goes on with the next opened track, or ends the walk.
    fn next_track(&self, mut w: Walk, sites: &mut Vec<Site>) -> Vec<Leaf> {
        // what follows the track's last note changes nothing that sounds
        while w.transcript.last().is_some_and(|&(_, _, note)| !note) {
            w.transcript.pop();
        }
        match w.pending.pop() {
            Some(pc) => {
                w.transcript.push((u64::MAX, pc as i32, true));
                w.track = Track { pc, flag: true, conditional: false, stack: Vec::new() };
                w.seen.clear();
                self.walk(w, sites)
            }
            None => vec![Some((w.picks, w.transcript))],
        }
    }

    /// Follows each value a draw can give and returns the ends.
    #[allow(clippy::too_many_arguments)]
    fn branch(&self, w: Walk, sites: &mut Vec<Site>, start: usize, end: usize, var: Option<u8>, low: i32, values: &[i32], prefix: bool) -> Vec<Leaf> {
        let site = match sites.iter().position(|s| s.start == start) {
            Some(index) => index,
            None => {
                sites.push(Site { start, end, var, count: values.len(), low, prefix });
                sites.len() - 1
            }
        };
        // a draw made again in the same walk returns the value picked before, as a forced draw does
        if let Some(&(_, picked)) = w.picks.iter().find(|&&(s, _)| s == site) {
            return self.follow(w, sites, var, picked, start);
        }
        let mut out = Vec::new();
        for &v in values {
            let mut next = w.clone();
            next.picks.push((site, v));
            out.extend(self.follow(next, sites, var, v, start));
        }
        out
    }

    /// Goes on after a draw that gave v.
    fn follow(&self, mut w: Walk, sites: &mut Vec<Site>, var: Option<u8>, v: i32, start: usize) -> Vec<Leaf> {
        match var {
            Some(var) => w.vars[usize::from(var)] = Some(v),
            None => w.transcript.push((self.insns.get(&start).map_or(0, |i| i.content), v, false)),
        }
        self.walk(w, sites)
    }
}

/// Returns a digest of a track state and the variables.
fn digest(track: &Track, vars: &[Option<i32>; 32]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    track.hash(&mut h);
    vars.hash(&mut h);
    h.finish()
}

/// Returns every command reachable from start, the conditional ones followed both ways.
fn reachable(format: Format, blob: &[u8], start: usize) -> BTreeMap<usize, Insn> {
    let mut insns: BTreeMap<usize, Insn> = BTreeMap::new();
    let mut conditional: HashSet<usize> = HashSet::new();
    let mut todo = vec![start];
    while let Some(at) = todo.pop() {
        if insns.contains_key(&at) {
            continue;
        }
        let Some(mut insn) = format.decode(blob, at) else { continue };
        insn.content = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            crate::slice(blob, at, insn.next).hash(&mut h);
            h.finish()
        };
        if insn.op == Op::If {
            conditional.insert(insn.next);
        }
        match insn.op {
            Op::Jump(t) | Op::Call(t) | Op::Open(t) => todo.push(t),
            _ => {}
        }
        if !matches!(insn.op, Op::Jump(_) | Op::Ret | Op::Fin) || conditional.contains(&at) {
            todo.push(insn.next);
        }
        insns.insert(at, insn);
    }
    insns
}

/// Returns the draws met again after a note or a wait, following every path.
fn replayed_draws(insns: &BTreeMap<usize, Insn>) -> HashSet<usize> {
    let returns: Vec<usize> = insns.values().filter_map(|i| matches!(i.op, Op::Call(_)).then_some(i.next)).collect();
    let loop_starts: Vec<usize> = insns.values().filter_map(|i| matches!(i.op, Op::LoopStart(_)).then_some(i.next)).collect();
    let conditional: HashSet<usize> = insns.values().filter_map(|i| (i.op == Op::If).then_some(i.next)).collect();
    let successors = |at: usize, insn: &Insn| -> Vec<usize> {
        let mut out = Vec::new();
        match insn.op {
            Op::Jump(t) => out.push(t),
            Op::Call(t) | Op::Open(t) => out.extend([t, insn.next]),
            Op::Ret => out.extend(returns.iter().copied()),
            Op::Fin => {}
            Op::LoopEnd => {
                out.extend(loop_starts.iter().copied().filter(|&s| s <= at).max());
                out.push(insn.next);
            }
            _ => out.push(insn.next),
        }
        if conditional.contains(&at) && matches!(insn.op, Op::Jump(_) | Op::Ret | Op::Fin) {
            out.push(insn.next);
        }
        out
    };
    let mut out = HashSet::new();
    for (&site, first) in insns {
        if !matches!(first.op, Op::Draw { .. } | Op::DrawProgram { .. }) {
            continue;
        }
        let mut seen: HashSet<(usize, bool)> = HashSet::new();
        let mut todo: Vec<(usize, bool)> = successors(site, first).into_iter().map(|n| (n, false)).collect();
        while let Some((at, played)) = todo.pop() {
            if at == site && played {
                out.insert(site);
                break;
            }
            if at == site || !seen.insert((at, played)) {
                continue;
            }
            let Some(insn) = insns.get(&at) else { continue };
            let played = played || matches!(insn.op, Op::Plays(_) | Op::Waits(_));
            todo.extend(successors(at, insn).into_iter().map(|n| (n, played)));
        }
    }
    out
}

/// Returns the offsets of the commands one track reaches from entry, its jumps and calls followed and the tracks it opens left out.
fn track_code(format: Format, blob: &[u8], entry: usize) -> Vec<usize> {
    let mut seen = std::collections::BTreeSet::new();
    let mut conditional = HashSet::new();
    let mut todo = vec![entry];
    while let Some(at) = todo.pop() {
        if !seen.insert(at) {
            continue;
        }
        let Some(insn) = format.decode(blob, at) else { continue };
        match insn.op {
            Op::Jump(target) | Op::Call(target) => todo.push(target),
            Op::If => {
                conditional.insert(insn.next);
            }
            _ => {}
        }
        if !matches!(insn.op, Op::Jump(_) | Op::Ret | Op::Fin) || conditional.contains(&at) {
            todo.push(insn.next);
        }
    }
    seen.into_iter().collect()
}

/// Returns the numbers of the tracks that play a note in the sequence starting at offset start of blob, the first track being 0.
///
/// A track counts when one of its notes, its jumps and calls followed, can sound: sounds tells whether a program sounds a key, the program a note
/// plays with being followed from 0 along each path, and a note whose program or key comes from a variable always counting. The tracks a first
/// allocation command leaves out never play.
pub fn sequence_tracks(format: Format, blob: &[u8], start: usize, sounds: &dyn Fn(i32, i32) -> bool) -> Vec<u8> {
    let allocated = (blob.get(start) == Some(&0xFE)).then(|| format.s16(blob, start + 1) as u16);
    let program_at = |at: usize| -> i32 {
        match format {
            Format::Sseq => crate::sdat::sequencer::read_vl(blob, at + 1).0 as i32,
            Format::Cseq => crate::ctr::cprims::read_vl(blob, at + 1).0,
        }
    };
    // the programs a stretch of code can leave set, None for one taken from a variable
    let programs_in = |code: &[usize]| -> Vec<Option<i32>> {
        code.iter()
            .filter_map(|&at| match format.decode(blob, at).map(|insn| insn.op) {
                Some(Op::DrawProgram { .. } | Op::Uses(_, true)) => Some(None),
                _ => (blob.get(at) == Some(&0x81)).then(|| Some(program_at(at))),
            })
            .collect()
    };
    let mut playing = std::collections::BTreeSet::new();
    let mut opened = HashSet::new();
    let mut tracks = vec![(0u8, start)];
    while let Some((track, entry)) = tracks.pop() {
        if !opened.insert((track, entry)) {
            continue;
        }
        // any transposition the track sets may apply to any of its notes
        let mut transposes = vec![0];
        transposes.extend(
            track_code(format, blob, entry)
                .into_iter()
                .filter(|&at| blob.get(at) == Some(&0xC3))
                .map(|at| i32::from(blob.get(at + 1).copied().unwrap_or(0) as i8)),
        );
        let mut seen: HashSet<(usize, Option<i32>)> = HashSet::new();
        let mut conditional = HashSet::new();
        let mut todo = vec![(entry, Some(0))];
        while let Some((at, program)) = todo.pop() {
            if !seen.insert((at, program)) {
                continue;
            }
            let Some(insn) = format.decode(blob, at) else { continue };
            let mut after = program;
            match insn.op {
                Op::Plays(source) => {
                    let key = (source.is_none() && blob[at] < 0x80).then(|| i32::from(blob[at]));
                    let heard = match (program, key) {
                        (Some(program), Some(key)) => transposes.iter().any(|t| sounds(program, key + t)),
                        _ => true,
                    };
                    if heard {
                        playing.insert(track);
                    }
                }
                // the track number follows the opcode in both formats
                Op::Open(target) => tracks.extend(blob.get(at + 1).map(|&number| (number, target))),
                Op::Jump(target) => todo.push((target, program)),
                Op::Call(target) => {
                    todo.push((target, program));
                    // after the call, any program the subroutine sets
                    todo.extend(programs_in(&track_code(format, blob, target)).into_iter().map(|set| (insn.next, set)));
                }
                Op::DrawProgram { .. } | Op::Uses(_, true) => after = None,
                Op::If => {
                    conditional.insert(insn.next);
                }
                _ if blob[at] == 0x81 => after = Some(program_at(at)),
                _ => {}
            }
            if conditional.contains(&at) {
                // a conditional command may not run
                todo.push((insn.next, program));
            }
            if !matches!(insn.op, Op::Jump(_) | Op::Ret | Op::Fin) || conditional.contains(&at) {
                todo.push((insn.next, after));
            }
        }
    }
    playing.into_iter().filter(|&n| n < 16 && allocated.is_none_or(|mask| n == 0 || mask >> n & 1 != 0)).collect()
}

/// Returns the random choices of the sequence starting at offset start of blob.
pub fn choices(format: Format, blob: &[u8], start: usize) -> Choices {
    let insns = reachable(format, blob, start);
    let deciding = insns
        .values()
        .filter_map(|i| match i.op {
            Op::Compare { var, .. } | Op::Uses(var, true) => Some(var),
            _ => None,
        })
        .collect();
    let program = Program { replayed: replayed_draws(&insns), deciding, insns, steps: Cell::new(0) };
    let mut sites = Vec::new();
    let w = Walk {
        vars: [Some(-1); 32],
        track: Track { pc: start, flag: true, conditional: false, stack: Vec::new() },
        pending: Vec::new(),
        seen: HashSet::new(),
        picks: Vec::new(),
        transcript: Vec::new(),
    };
    let leaves: Vec<(Picks, Vec<Heard>)> = program.walk(w, &mut sites).into_iter().flatten().collect();
    if program.steps.get() > BUDGET {
        return Choices { sites: Vec::new(), variants: Vec::new(), scale: Some(format.scale()) };
    }
    // ends that ran the same make one variant, its picks merged value by value
    let mut variants: Vec<(Vec<Heard>, Merged)> = Vec::new();
    for (picks, transcript) in leaves {
        match variants.iter_mut().find(|(t, _)| *t == transcript) {
            Some((_, merged)) => {
                for (site, v) in picks {
                    match merged.iter_mut().find(|(s, _)| *s == site) {
                        Some((_, values)) if !values.contains(&v) => values.push(v),
                        Some(_) => {}
                        None => merged.push((site, vec![v])),
                    }
                }
            }
            None => variants.push((transcript, picks.into_iter().map(|(s, v)| (s, vec![v])).collect())),
        }
    }
    if variants.len() < 2 {
        return Choices { sites, variants: Vec::new(), scale: Some(format.scale()) };
    }
    // a site whose values all play the same way is not shown
    let shown: Vec<bool> = (0..sites.len())
        .map(|s| {
            let mut all: Vec<&Vec<i32>> = variants.iter().flat_map(|(_, picks)| picks.iter().filter(|(p, _)| *p == s).map(|(_, v)| v)).collect();
            all.dedup();
            all.len() > 1 || all.first().is_some_and(|v| v.len() < sites[s].count)
        })
        .collect();
    let variants = variants.into_iter().map(|(_, picks)| Variant { picks: picks.into_iter().filter(|(s, _)| shown[*s]).collect() }).collect();
    Choices { sites, variants, scale: Some(format.scale()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_are_those_that_play() {
        // allocate 0, 1 and 3, open 1 and 3 and 5, track 1 only waits, tracks 3 and 5 play a note
        let mut blob = vec![0xFE, 0x0B, 0x00];
        blob.extend([0x93, 1, 0, 0, 0, 0x93, 3, 0, 0, 0, 0x93, 5, 0, 0, 0, 0xFF]);
        let one = blob.len();
        blob.extend([0x80, 0x10, 0xFF]);
        let three = blob.len();
        blob.extend([0x3C, 0x7F, 0x10, 0xFF]);
        for (k, at) in [(5, one), (10, three), (15, three)] {
            blob[k..k + 3].copy_from_slice(&(at as u32).to_le_bytes()[..3]);
        }
        assert_eq!(sequence_tracks(Format::Sseq, &blob, 0, &|_, _| true), vec![3]);
        // a program the bank leaves empty plays nothing
        assert_eq!(sequence_tracks(Format::Sseq, &blob, 0, &|program, _| program != 0), Vec::<u8>::new());
    }

    /// A 3DS voice: draw v0 in 0..1, redraw when it equals the last pick, then one note per value.
    fn voice() -> Vec<u8> {
        vec![
            0xF0, 0x86, 0x00, 0x00, 0x01, // v0 = random 0..1
            0xA1, 0xF0, 0x90, 0x00, 0x1F, // v0 == v31
            0xA2, 0x89, 0x00, 0x00, 0x00, // if: jump back to the draw
            0xA1, 0xF0, 0x80, 0x1F, 0x00, // v31 = v0
            0xF0, 0x90, 0x00, 0x00, 0x00, // v0 == 0
            0xA2, 0x89, 0x00, 0x00, 0x22, // if: jump to the second note
            0x44, 0x7F, 0x00, 0xFF, // note, fin
            0x45, 0x7F, 0x00, 0xFF, // note, fin
        ]
    }

    #[test]
    fn a_redrawn_choice_gives_one_variant_per_path() {
        let found = choices(Format::Cseq, &voice(), 0);
        assert_eq!(found.count(), 2);
        let labels: Vec<String> = (0..2).map(|k| found.label(k)).collect();
        assert!(labels.contains(&"random v0: 0".to_string()) && labels.contains(&"random v0: 1".to_string()));
        let one = labels.iter().position(|l| l.ends_with(": 1")).unwrap();
        let raw = found.forced(one)[0].raw;
        assert_eq!((raw % 2, (raw * 2) >> 16), (1, 1));
    }

    #[test]
    fn a_countdown_groups_the_values_that_reach_the_same_note() {
        // v0 = random 0..5, then three times: v0 == 0 plays a note (A, A, then B), else v0 -= 1
        let mut blob = vec![0xF0, 0x86, 0x00, 0x00, 0x05];
        let a = 0x34u8;
        let b = 0x38u8;
        for target in [a, a, b] {
            blob.extend([0xF0, 0x90, 0x00, 0x00, 0x00, 0xA2, 0x89, 0x00, 0x00, target, 0xF0, 0x82, 0x00, 0x00, 0x01]);
        }
        blob.resize(a as usize, 0xFF);
        blob.extend([0x44, 0x7F, 0x00, 0xFF]);
        blob.extend([0x45, 0x7F, 0x00, 0xFF]);
        let found = choices(Format::Cseq, &blob, 0);
        let mut labels: Vec<String> = (0..found.count()).map(|k| found.label(k)).collect();
        labels.sort();
        assert_eq!(labels, ["random v0: 0-1", "random v0: 2", "random v0: 3-5"]);
    }

    #[test]
    fn copies_of_the_same_commands_play_the_same_way() {
        // DS: v0 = random 0..2, v0 >= 2 jumps to a copy of the block that v0 >= 1 jumps to
        let blob = vec![
            0xB6, 0x00, 0x02, 0x00, // v0 = random 0..2
            0xB9, 0x00, 0x02, 0x00, // v0 >= 2
            0xA2, 0x94, 0x20, 0x00, 0x00, // if: jump to the copy
            0xB9, 0x00, 0x01, 0x00, // v0 >= 1
            0xA2, 0x94, 0x1C, 0x00, 0x00, // if: jump to the block
            0x10, 0x7F, 0x00, 0xFF, 0xFF, 0xFF, // note 0x10, fin
            0x11, 0x7F, 0x00, 0xFF, // 0x1C: note 0x11, fin
            0x11, 0x7F, 0x00, 0xFF, // 0x20: the same
        ];
        let found = choices(Format::Sseq, &blob, 0);
        let mut labels: Vec<String> = (0..found.count()).map(|k| found.label(k)).collect();
        labels.sort();
        assert_eq!(labels, ["random v0: 0", "random v0: 1-2"]);
    }

    #[test]
    fn a_program_set_before_a_shared_note_tells_the_ways_apart() {
        // CSEQ: v0 = random 0..1, v0 == 0 jumps to prg 2, else prg 3, both then the same note
        let blob = vec![
            0xF0, 0x86, 0x00, 0x00, 0x01, // v0 = random 0..1
            0xF0, 0x90, 0x00, 0x00, 0x00, // v0 == 0
            0xA2, 0x89, 0x00, 0x00, 0x15, // if: jump to 0x15
            0x81, 0x03, // prg 3
            0x89, 0x00, 0x00, 0x17, // jump to the note
            0x81, 0x02, // 0x15: prg 2
            0x44, 0x7F, 0x00, 0xFF, // 0x17: note, fin
        ];
        assert_eq!(choices(Format::Cseq, &blob, 0).count(), 2);
    }

    #[test]
    fn a_draw_on_each_turn_of_a_playing_loop_stays_random() {
        // loop: v0 = random 0..1, compare, note, jump back
        let blob = vec![0xF0, 0x86, 0x00, 0x00, 0x01, 0xF0, 0x90, 0x00, 0x00, 0x00, 0x44, 0x7F, 0x00, 0x89, 0x00, 0x00, 0x00];
        assert_eq!(choices(Format::Cseq, &blob, 0).count(), 1);
    }

    #[test]
    fn a_draw_behind_a_game_variable_left_at_its_start_value_is_not_met() {
        // if v1 >= 40 jump to a draw, else fin: v1 starts at -1
        let blob =
            vec![0xF0, 0x91, 0x01, 0x00, 0x28, 0xA2, 0x89, 0x00, 0x00, 0x0B, 0xFF, 0xF0, 0x86, 0x00, 0x00, 0x01, 0xF0, 0x90, 0x00, 0x00, 0x00, 0xFF];
        assert_eq!(choices(Format::Cseq, &blob, 0).count(), 1);
    }

    #[test]
    fn a_ds_draw_is_forced_through_the_product_scaling() {
        // v0 = random 0..3, compared with 2: if equal a note, then fin
        let blob = vec![0xB6, 0x00, 0x03, 0x00, 0xB8, 0x00, 0x02, 0x00, 0xA2, 0x44, 0x7F, 0x00, 0xFF];
        let found = choices(Format::Sseq, &blob, 0);
        assert_eq!(found.count(), 2);
        let two = (0..2).find(|&k| found.label(k) == "random v0: 2").unwrap();
        let raw = found.forced(two)[0].raw;
        assert_eq!((raw * 4) >> 16, 2);
    }

    #[test]
    fn a_forced_value_gives_its_result_by_modulo_and_by_product() {
        for count in [2i64, 3, 5, 14, 50, 256] {
            for index in 0..count {
                let r = i64::from(raw_for(index, count, Scale::Product));
                assert_eq!((r % count, (r * count) >> 16), (index, index), "{index} of {count}");
            }
        }
    }

    #[test]
    fn a_drawn_program_gives_one_variant_per_program() {
        // _r prg 31..33 then a note
        let blob = vec![0xA0, 0x81, 0x00, 0x1F, 0x00, 0x21, 0x44, 0x7F, 0x00, 0xFF];
        let found = choices(Format::Cseq, &blob, 0);
        assert_eq!(found.count(), 3);
        let k = (0..3).find(|&k| found.label(k) == "random program: 33").unwrap();
        let raw = found.forced(k)[0].raw;
        assert_eq!((raw % 3, (raw * 3) >> 16), (2, 2));
    }
}
