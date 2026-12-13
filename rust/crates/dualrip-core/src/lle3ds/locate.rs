//! Locates the sound library entry points in the code of a game.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::image::Image;
use super::kernel::{boot, Console, NoHooks};
use super::templates::TEMPLATES;
use crate::lle::decode::{arm_first_reg, arm_imm, arm_token};

/// Load address of the program code.
pub const BASE: u32 = 0x10_0000;
/// Scratch object that the constructors are run on.
const PROBE: u32 = 0x2300_0000;
/// Multiplier of the driver's random generator.
const LCG_MULTIPLIER: u32 = 1_664_525;

/// Why the sound library could not be found.
#[derive(Debug, Clone)]
pub struct LocateError(pub String);

/// Result of a locator step.
type Found<T> = Result<T, LocateError>;

/// Returns an error that names the item what.
fn missing<T>(what: &str) -> Found<T> {
    Err(LocateError(what.to_string()))
}

/// Addresses of the sound library functions the player calls.
#[derive(Clone, Debug, Default)]
pub struct Addresses {
    /// Address of the sound system initialization function.
    pub system_init: u32,
    /// Address of the sequence interpreter.
    pub interpreter: u32,
    /// Start-up calls of the sound library, in order.
    pub snd_start: Vec<u32>,
    /// Address of the device memory setup function.
    pub set_device_memory: u32,
    /// Address of the function that returns the linear memory base.
    pub linear_base: u32,
    /// Address of the function that returns the linear memory size.
    pub linear_size: u32,
    /// Address of the archive player initialization function.
    pub sap_init: u32,
    /// True when the archive player initialization takes a parameter structure.
    pub sap_init_struct: bool,
    /// Address of the archive player memory size function.
    pub sap_mem: u32,
    /// Address of the stream buffer size function.
    pub sap_strm: u32,
    /// Address of the note-on function.
    pub note_on: u32,
    /// Address of the archive player constructor.
    pub sap_ctor: u32,
    /// Address of the sound setup function.
    pub setup_sound: u32,
    /// Address of the archive player update function.
    pub sap_update: u32,
    /// Address of the data manager initialization function.
    pub dm_init: u32,
    /// Address of the in-memory archive initialization function.
    pub mem_archive_init: u32,
    /// Address of the data manager constructor.
    pub dm_ctor: u32,
    /// Address of the in-memory archive constructor.
    pub mem_archive_ctor: u32,
    /// Function and offset of the byte it sets.
    pub start_candidates: Vec<(u32, i64)>,
    /// Start and end of the driver's frame process.
    pub frame: (u32, u32),
    /// Address of the random draw the sequence makes.
    pub random: u32,
}

/// Returns the target of the branch instruction w at address site.
fn branch_target(w: u32, site: u32) -> u32 {
    let imm = ((w & 0xFF_FFFF) << 8) as i32 >> 8;
    site.wrapping_add(8).wrapping_add((imm * 4) as u32)
}

/// Returns the likeness ratio of two sequences, from the elements they share.
pub fn ratio(a: &[u32], b: &[u32]) -> f64 {
    let (la, lb) = (a.len(), b.len());
    if la + lb == 0 {
        return 1.0;
    }
    let mut b2j: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, &x) in b.iter().enumerate() {
        b2j.entry(x).or_default().push(i);
    }
    let longest = |alo: usize, ahi: usize, blo: usize, bhi: usize| -> (usize, usize, usize) {
        let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0usize);
        let mut j2len: HashMap<usize, usize> = HashMap::new();
        for (i, x) in a.iter().enumerate().take(ahi).skip(alo) {
            let mut newj2len: HashMap<usize, usize> = HashMap::new();
            if let Some(js) = b2j.get(x) {
                for &j in js {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = j.checked_sub(1).and_then(|p| j2len.get(&p)).copied().unwrap_or(0) + 1;
                    newj2len.insert(j, k);
                    if k > bestsize {
                        besti = i + 1 - k;
                        bestj = j + 1 - k;
                        bestsize = k;
                    }
                }
            }
            j2len = newj2len;
        }
        while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
            besti -= 1;
            bestj -= 1;
            bestsize += 1;
        }
        while besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize] {
            bestsize += 1;
        }
        (besti, bestj, bestsize)
    };
    let mut matches = 0usize;
    let mut queue = vec![(0, la, 0, lb)];
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = longest(alo, ahi, blo, bhi);
        if k > 0 {
            matches += k;
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    2.0 * matches as f64 / (la + lb) as f64
}

/// The text of a program, with its function starts and branch sites.
pub struct Code<'a> {
    /// Program code bytes.
    pub data: &'a [u8],
    /// Size of the text section.
    pub tsize: u32,
    layout: (u32, u32, u32, u32, u32, u32, u32),
    /// Text as little-endian words.
    pub words: Vec<u32>,
    /// Branch sites by target, for b and bl of any condition.
    branches: HashMap<u32, Vec<u32>>,
    /// Targets of unconditional bl calls with their sites, in order of first call.
    calls: Vec<(u32, Vec<u32>)>,
    /// Function start addresses, in order.
    pub starts: Vec<u32>,
    tokens: HashMap<u32, Vec<u32>>,
    names: HashMap<String, u32>,
    mnemonic: Vec<u32>, // mnemonic token, by token
}

impl<'a> Code<'a> {
    /// Returns the code of an image, with its function starts and branch sites found.
    pub fn new(image: &'a Image) -> Code<'a> {
        let data = &image.code[..];
        let tsize = image.text_size.min(data.len() as u32);
        let words: Vec<u32> = data[..(tsize & !3) as usize].chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut branches: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut calls: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut call_at: HashMap<u32, usize> = HashMap::new();
        let mut starts = BTreeSet::new();
        let end = BASE + tsize;
        for (i, &w) in words.iter().enumerate() {
            let site = BASE + 4 * i as u32;
            if (w >> 25) & 7 == 5 && w >> 28 != 15 {
                let t = branch_target(w, site);
                branches.entry(t).or_default().push(site);
                if w >> 24 & 1 != 0 {
                    if (BASE..end).contains(&t) {
                        starts.insert(t);
                    }
                    if w >> 28 == 14 {
                        let k = *call_at.entry(t).or_insert_with(|| {
                            calls.push((t, Vec::new()));
                            calls.len() - 1
                        });
                        calls[k].1.push(site);
                    }
                }
            } else if w & 0xFFFF_4000 == 0xE92D_4000 {
                starts.insert(site);
            }
        }
        // functions reached only through tables
        let rest_end = (data.len().saturating_sub(4)) & !3;
        let mut o = (tsize & !3) as usize;
        while o + 4 <= rest_end {
            let v = u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
            if (BASE..end).contains(&v) && v & 3 == 0 {
                starts.insert(v);
            }
            o += 4;
        }
        Code {
            data,
            tsize,
            layout: image.layout,
            words,
            branches,
            calls,
            starts: starts.into_iter().collect(),
            tokens: HashMap::new(),
            names: HashMap::new(),
            mnemonic: Vec::new(),
        }
    }

    /// Returns the word at address a, or 0 when it is outside the program.
    pub fn word(&self, a: u32) -> u32 {
        let o = a.wrapping_sub(BASE) as usize;
        match self.data.get(o..o + 4) {
            Some(b) => u32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            None => 0,
        }
    }

    /// Returns the text word at address a, or 0 when there is none.
    fn text(&self, a: u32) -> u32 {
        self.words.get((a.wrapping_sub(BASE) >> 2) as usize).copied().unwrap_or(0)
    }

    /// Returns the start of the function containing address a.
    fn owner(&self, a: u32) -> u32 {
        let k = self.starts.partition_point(|&s| s <= a);
        self.starts[k.saturating_sub(1)]
    }

    /// Returns the end of the function at f, bounded by the next function start and the end of the text.
    fn bounds(&self, f: u32) -> u32 {
        let k = self.starts.partition_point(|&s| s <= f);
        let end = self.starts.get(k).copied().unwrap_or(f + 0x400);
        end.min(f + 0x4000).min(BASE + self.tsize)
    }

    /// Nearest prologue saving lr at or before a.
    fn func_start(&self, a: u32) -> Option<u32> {
        let mut i = (a.wrapping_sub(BASE) >> 2) as usize;
        while i > 0 {
            if self.words.get(i).is_some_and(|&w| w & 0xFFFF_4000 == 0xE92D_4000) {
                return Some(BASE + 4 * i as u32);
            }
            i -= 1;
        }
        None
    }

    /// Returns the start of the function holding a.
    fn real_start(&self, a: u32) -> u32 {
        let mut i = (a.wrapping_sub(BASE) >> 2) as usize;
        while i > 0 {
            i -= 1;
            let w = self.words[i];
            if w == 0xE12F_FF1E || w & 0xFFFF_8000 == 0xE8BD_8000 {
                break;
            }
        }
        let last = BASE + 4 * i as u32;
        let k = self.starts.partition_point(|&s| s <= last);
        match self.starts.get(k) {
            Some(&s) if s <= a => s,
            _ => last + 4,
        }
    }

    /// Returns the addresses of the ldr instructions whose literal is value, in literal order.
    fn literal_users(&self, value: u32) -> Vec<u32> {
        let pattern = value.to_le_bytes();
        let text = &self.data[..self.tsize as usize];
        let mut out = Vec::new();
        for at in (0..text.len().saturating_sub(3)).filter(|&at| text[at..at + 4] == pattern) {
            if at & 3 != 0 {
                continue;
            }
            for back in (4..4096).step_by(4) {
                let Some(o) = at.checked_sub(back) else { break };
                let w = self.words[o >> 2];
                if w & 0x0F7F_0000 == 0x051F_0000 && (w >> 23) & 1 != 0 && o + 8 + (w & 0xFFF) as usize == at {
                    out.push(BASE + o as u32);
                }
            }
        }
        out
    }

    /// Returns the value a positive pc-relative 'ldr' at a loads.
    fn literal(&self, a: u32) -> u32 {
        self.word(a + 8 + (self.word(a) & 0xFFF))
    }

    /// Returns the functions holding a branch to f.
    fn callers(&self, f: u32) -> Vec<u32> {
        let set: BTreeSet<u32> = self.branches.get(&f).into_iter().flatten().map(|&c| self.owner(c)).collect();
        set.into_iter().collect()
    }

    /// Returns the functions that call f.
    fn callers_of(&self, f: u32) -> Vec<u32> {
        let mut entries = vec![f];
        // a guard 'cmp r0, #0 / bxeq lr' may sit before the prologue
        if self.word(f - 8) == 0xE350_0000 {
            entries.push(f - 8);
        }
        let set: BTreeSet<u32> =
            entries.iter().flat_map(|e| self.branches.get(e).into_iter().flatten()).filter_map(|&c| self.func_start(c)).collect();
        set.into_iter().collect()
    }

    /// Returns the index of the token s, interning it on first use.
    fn intern(&mut self, s: &str) -> u32 {
        if let Some(&k) = self.names.get(s) {
            return k;
        }
        let k = self.names.len() as u32;
        self.names.insert(s.to_string(), k);
        let m = s.split(' ').next().unwrap_or("").to_string();
        let mk = if m == s { k } else { self.intern(&m) };
        if self.mnemonic.len() <= k as usize {
            self.mnemonic.resize(k as usize + 1, 0);
        }
        self.mnemonic[k as usize] = mk;
        k
    }

    /// Returns the tokens of the function at f, cached per function.
    fn tokens(&mut self, f: u32) -> Vec<u32> {
        if let Some(t) = self.tokens.get(&f) {
            return t.clone();
        }
        let end = self.bounds(f).min(f + 4 * 3000);
        let i = (f.wrapping_sub(BASE) >> 2) as usize;
        let n = (end.saturating_sub(f) >> 2) as usize;
        let ws: Vec<u32> = self.words.get(i..(i + n).min(self.words.len())).unwrap_or(&[]).to_vec();
        let t: Vec<u32> = ws.iter().map(|&w| self.intern(&arm_token(w))).collect();
        self.tokens.insert(f, t.clone());
        t
    }

    /// Returns the count of each mnemonic in the token list t.
    fn histogram(&self, t: &[u32]) -> HashMap<u32, usize> {
        let mut h = HashMap::new();
        for &x in t {
            *h.entry(self.mnemonic[x as usize]).or_insert(0) += 1;
        }
        h
    }

    /// Functions most like the template, best first.
    fn shape(&mut self, name: &str, pool: Option<&[u32]>) -> Found<u32> {
        let template = TEMPLATES.iter().find(|(n, _)| *n == name).map(|(_, t)| *t).ok_or_else(|| LocateError(name.into()))?;
        let t: Vec<u32> = template.iter().map(|s| self.intern(s)).collect();
        let h = self.histogram(&t);
        let candidates: Vec<u32> = pool.map(|p| p.to_vec()).unwrap_or_else(|| self.starts.clone());
        let mut best: Option<(f64, u32)> = None;
        for f in candidates {
            let ct = self.tokens(f);
            if pool.is_none() {
                let (n, m) = (t.len() as f64, ct.len() as f64);
                if !(0.6 * n <= m && m <= 1.6 * n + 4.0) {
                    continue;
                }
                let hc = self.histogram(&ct);
                let common: usize = h.iter().map(|(k, &v)| v.min(hc.get(k).copied().unwrap_or(0))).sum();
                if (common as f64) / (t.len().max(ct.len()) as f64) < 0.5 {
                    continue;
                }
            }
            let r = ratio(&t, &ct);
            if best.is_none_or(|(br, bf)| r > br || (r == br && f > bf)) {
                best = Some((r, f));
            }
        }
        best.map(|b| b.1).ok_or_else(|| LocateError(name.into()))
    }
}

// instruction fields

/// Returns the immediate operand of a data processing instruction, or None.
fn dp_imm(w: u32) -> Option<u32> {
    if w >> 25 & 1 != 0 {
        return Some((w & 0xFF).rotate_right((w >> 8 & 0xF) * 2));
    }
    if w & 0x10 == 0 && w >> 7 & 31 != 0 {
        return Some(w >> 7 & 31); // a shift by an immediate
    }
    None
}

/// Returns true when w is a data processing instruction with the given opcode.
fn is_dp(w: u32, opcode: u32) -> bool {
    w >> 28 != 15 && w & 0x0C00_0000 == 0 && w >> 21 & 15 == opcode && w & 0x0200_0090 != 0x90 && w & 0x0190_0000 != 0x0100_0000
}

/// Returns the destination and value of an unconditional mov with an immediate, or None.
fn mov_imm(w: u32) -> Option<(u32, u32)> {
    (w & 0x0FF0_0000 == 0x03A0_0000 && w >> 28 == 14).then(|| (w >> 12 & 15, (w & 0xFF).rotate_right((w >> 8 & 0xF) * 2)))
}

/// Returns the destination and source registers of an unconditional register mov, or None.
fn mov_reg(w: u32) -> Option<(u32, u32)> {
    (w & 0x0FFF_0FF0 == 0x01A0_0000 && w >> 28 == 14).then_some((w >> 12 & 15, w & 15))
}

/// Returns the source, base register and offset of an unconditional str without writeback, or None.
fn str_imm(w: u32, byte: bool) -> Option<(u32, u32, u32)> {
    (w >> 28 == 14 && w & 0x0F70_0000 == if byte { 0x0540_0000 } else { 0x0500_0000 } && w >> 23 & 1 != 0).then_some((
        w >> 12 & 15,
        w >> 16 & 15,
        w & 0xFFF,
    ))
}

/// Returns the offset of an unconditional strb with an immediate offset, or None.
fn strb_offset(w: u32) -> Option<i64> {
    if w >> 28 == 14 && w & 0x0E50_0000 == 0x0440_0000 && !(w >> 24 & 1 != 0 && (w >> 21 & 1 != 0 || w & 0xFFF == 0)) {
        let o = i64::from(w & 0xFFF);
        return Some(if w >> 23 & 1 != 0 { o } else { -o });
    }
    None
}

/// Returns true when w pops registers, under any condition or only the unconditional one.
fn is_pop(w: u32, any_condition: bool) -> bool {
    (if any_condition { w >> 28 != 15 } else { w >> 28 == 14 }) && (w & 0x0FFF_0000 == 0x08BD_0000 || w & 0x0FFF_0FFF == 0x049D_0004)
}

/// Returns true when w pops the return address into pc.
fn pops_pc(w: u32) -> bool {
    (w & 0x0FFF_0000 == 0x08BD_0000 && w & 0x8000 != 0) || w & 0x0FFF_FFFF == 0x049D_F004
}

/// Returns true when w is a call or a return through a register.
fn is_return_or_call(w: u32) -> bool {
    w >> 24 == 0xEB || w >> 25 == 0x7D || (w >> 28 == 14 && (w & 0x0FFF_FFF0 == 0x012F_FF10 || w & 0x0FFF_FFF0 == 0x012F_FF30))
}

// the driver

/// Returns the address, base and last case of every jump table.
fn jump_tables(code: &Code) -> Vec<(u32, Option<u32>, Option<u32>)> {
    let mut out = Vec::new();
    for (i, &w) in code.words.iter().enumerate() {
        if w & 0x0FFF_FFF0 != 0x079F_F100 {
            continue;
        }
        let reg = w & 0xF;
        let (mut base, mut lim) = (None, None);
        for back in 1..7 {
            if i < back {
                break;
            }
            let p = code.words[i - back];
            if p >> 28 == 15 {
                continue;
            }
            if is_dp(p, 10) && p >> 16 & 15 == reg && lim.is_none() {
                lim = dp_imm(p);
            }
            if is_dp(p, 2) && p >> 12 & 15 == reg && base.is_none() {
                base = dp_imm(p);
            }
        }
        out.push((BASE + 4 * i as u32, base, lim));
    }
    out
}

/// Locates the sequence interpreter, the driver frame and the sound system initialization into out.
fn locate_driver(code: &Code, out: &mut Addresses) -> Found<()> {
    let found = jump_tables(code);
    let mut interpreter = None;
    // function holding the 0x80 command table
    for &(a, b, l) in &found {
        if b == Some(0x80) && l.is_some_and(|l| l >= 9) {
            if let Some(f) = code.func_start(a) {
                if found.iter().any(|t| f <= t.0 && t.0 < f + 0x1000 && matches!(t.1, Some(0xC0 | 0xC1 | 0xCD | 0xDA))) {
                    interpreter = Some(f);
                }
            }
        }
    }
    out.interpreter = interpreter.ok_or_else(|| LocateError("sequence interpreter".into()))?;
    // command processor, switching on the id byte at +4
    let mut procs = Vec::new();
    for &(a, b, l) in &found {
        if b.is_none() && l.is_some_and(|l| (40..=90).contains(&l)) {
            if let Some(f) = code.func_start(a) {
                if a - f <= 0x40 && (f..a).step_by(4).any(|x| code.word(x) & 0xFFF0_0FFF == 0xE5D0_0004) {
                    procs.push(f);
                }
            }
        }
    }
    let mut frames = Vec::new();
    for f in procs {
        let callers = code.callers_of(f);
        if callers.len() != 1 {
            continue;
        }
        let got = code.callers_of(callers[0]);
        if !got.is_empty() {
            frames = got;
        }
    }
    let Some(&frame) = frames.first() else { return missing("driver frame") };
    out.frame = (frame, code.bounds(frame));
    // the call that steps the driver's random generator
    let end = code.bounds(out.interpreter);
    let steps: HashSet<u32> = code.literal_users(LCG_MULTIPLIER).into_iter().map(|u| code.real_start(u)).collect();
    let draws: BTreeSet<u32> =
        code.calls.iter().filter(|(t, sites)| steps.contains(t) && sites.iter().any(|&c| out.interpreter <= c && c < end)).map(|(t, _)| *t).collect();
    if draws.len() != 1 {
        return missing("random draw");
    }
    out.random = draws.into_iter().next().unwrap_or(0);
    // per-frame entry called by the sound thread
    let mut wrappers: Vec<u32> = (frame - 0x80..frame).step_by(4).filter(|&a| code.text(a) & 0xFFFF_4000 == 0xE92D_4000).collect();
    wrappers.extend(code.branches.get(&frame).into_iter().flatten().filter_map(|&c| code.func_start(c)));
    for w in wrappers {
        let users = code.literal_users(w);
        if let Some(&u) = users.first() {
            if let Some(creator) = code.func_start(u) {
                if let Some(&init) = code.callers_of(creator).first() {
                    out.system_init = init;
                    return Ok(());
                }
            }
            break;
        }
    }
    missing("sound system initialization")
}

/// Returns the start-up calls of the sound library after the dsp::DSP connection.
fn snd_start(code: &Code, span: u32) -> Found<Vec<u32>> {
    let needle = b"dsp::DSP\x00";
    let mut users = BTreeSet::new();
    for at in (0..code.data.len().saturating_sub(needle.len() - 1)).filter(|&at| &code.data[at..at + needle.len()] == needle) {
        for u in code.literal_users(BASE + at as u32) {
            users.insert(code.owner(u));
        }
    }
    let Some(&connect) = users.first() else { return missing("dsp::DSP connection") };
    let Some(&site) = code.branches.get(&connect).and_then(|s| s.iter().min()) else { return missing("dsp::DSP connection call") };
    let mut seq = vec![connect];
    let mut written = false;
    for a in (site + 4..site + 4 + 4 * span).step_by(4) {
        let w = code.word(a);
        if w >> 24 == 0xEB {
            if !written {
                seq.push(branch_target(w, a));
            }
            written = false;
        } else if (w >> 28 == 14 && (w & 0x0FFF_FFF0 == 0x012F_FF10 || w & 0x0FFF_FFF0 == 0x012F_FF30))
            || w >> 25 == 0x7D
            || (is_pop(w, true) && pops_pc(w))
        {
            break;
        } else if is_pop(w, true) {
            // frame popped without a return, a tail call
            let mut nxt = a + 4;
            while code.word(nxt) == 0xE1A0_0000 {
                nxt += 4; // mov r0, r0
            }
            let n = code.word(nxt);
            if n & 0xFF00_0000 == 0xEA00_0000 {
                seq.push(branch_target(n, nxt));
            } else if code.starts.binary_search(&nxt).is_ok() {
                seq.push(nxt);
            }
            break;
        } else if arm_first_reg(w).is_some_and(|r| r < 4) {
            written = true;
        }
    }
    Ok(seq)
}

/// Returns the command id stored at +4 of the command that the call at site returns, or None when there is none.
fn command_id_after(code: &Code, site: u32) -> Option<u32> {
    let mut regs: HashMap<u32, u32> = HashMap::new();
    let mut cmd: HashSet<u32> = HashSet::from([0]);
    for a in (site + 4..site + 4 + 4 * 20).step_by(4) {
        let w = code.word(a);
        if let Some((d, v)) = mov_imm(w) {
            regs.insert(d, v);
        } else if let Some((d, m)) = mov_reg(w) {
            if cmd.contains(&m) {
                cmd.insert(d);
            }
        }
        if let Some((t, n, off)) = str_imm(w, true) {
            if cmd.contains(&n) && off == 4 {
                if let Some(&v) = regs.get(&t) {
                    return Some(v);
                }
            }
        }
        if is_return_or_call(w) || is_pop(w, false) {
            return None;
        }
    }
    None
}

/// Returns the senders of each driver command, by command id.
fn command_map(code: &Code) -> Found<HashMap<u32, Vec<u32>>> {
    let mut best: Option<(usize, usize, Vec<Option<u32>>)> = None;
    for (k, (_target, calls)) in code.calls.iter().enumerate() {
        if calls.len() < 15 {
            continue;
        }
        let ids: Vec<Option<u32>> = calls.iter().map(|&c| command_id_after(code, c)).collect();
        let hits = ids.iter().filter(|x| x.is_some()).count();
        if best.as_ref().is_none_or(|b| hits > b.0) {
            best = Some((hits, k, ids));
        }
    }
    let Some((_, k, ids)) = best else { return missing("driver commands") };
    let mut senders: HashMap<u32, BTreeSet<u32>> = HashMap::new();
    for (&c, id) in code.calls[k].1.iter().zip(ids) {
        if let (Some(id), Some(f)) = (id, code.func_start(c)) {
            senders.entry(id).or_default().insert(f);
        }
    }
    Ok(senders.into_iter().map(|(k, v)| (k, v.into_iter().collect())).collect())
}

/// Returns the candidates for StartSound, the first call after a virtual call through slot +8.
fn start_sound(code: &Code, candidates: &[(u32, i64)]) -> Vec<(u32, i64)> {
    let mut found = std::collections::BTreeSet::new();
    for &(f, _) in candidates {
        for c in code.callers_of(f) {
            // registers holding the entry r0
            let mut this: HashSet<u32> = HashSet::from([0]);
            let (mut table, mut func) = (None, None);
            let mut virtual_call = false;
            let mut a = c;
            while a < code.bounds(c) {
                let w = code.word(a);
                a += 4;
                if let Some((rd, rm)) = mov_reg(w) {
                    if this.contains(&rm) {
                        this.insert(rd);
                    } else {
                        this.remove(&rd);
                    }
                }
                // ldr rd, [rn, #+imm]
                if !virtual_call && w >> 28 == 14 && w & 0x0F70_0000 == 0x0510_0000 && w >> 23 & 1 != 0 {
                    let (rd, rn, off) = (w >> 12 & 15, w >> 16 & 15, w & 0xFFF);
                    if this.contains(&rn) && off == 0 {
                        table = Some(rd);
                    } else if Some(rn) == table && off == 8 {
                        func = Some(rd);
                    }
                }
                if func.is_some() && w >> 28 != 15 && w & 0x0FFF_FFF0 == 0x012F_FF30 && Some(w & 15) == func {
                    virtual_call = true;
                    continue;
                }
                if virtual_call && w >> 28 != 15 && (w >> 24 & 15) == 0xB {
                    // the first call after the virtual one
                    let t = branch_target(w, a - 4);
                    if let Some(j) = candidates.iter().position(|&(g, _)| g == t) {
                        found.insert(j);
                    }
                    break;
                }
            }
        }
    }
    found.into_iter().map(|j| candidates[j]).collect()
}

/// Returns the candidates for StartPrepared, tiny functions that set a byte to 1.
fn start_prepared(code: &Code) -> Found<Vec<(u32, i64)>> {
    let senders = command_map(code)?;
    let Some(&init) = senders.get(&3).and_then(|s| s.first()) else { return missing("sound initialization command") };
    let mut cleared = HashSet::new();
    for a in (init..init + 0x400).step_by(4) {
        let w = code.word(a);
        if let Some(off) = strb_offset(w) {
            cleared.insert(off);
        }
        if w >> 28 == 14 && pops_pc(w) {
            break;
        }
    }
    let mut found = Vec::new();
    for &f in &code.starts {
        if (f + 24) as usize > BASE as usize + code.data.len() {
            continue;
        }
        let mut body = Vec::new();
        let mut ends = false;
        for a in (f..f + 24).step_by(4) {
            let w = code.word(a);
            body.push(w);
            if w == 0xE12F_FF1E {
                ends = true;
                break;
            }
        }
        if !ends {
            continue;
        }
        let sets_one = body.iter().any(|&w| {
            w >> 28 != 15
                && ((w & 0x0DE0_0000 == 0x01A0_0000 && w >> 25 & 1 != 0 && dp_imm(w) == Some(1))
                    || (w & 0x0FB0_0000 == 0x0300_0000 && w & 0xFFF == 1 && w >> 16 & 15 == 0))
        });
        let stores: Vec<i64> = body
            .iter()
            .filter(|&&w| w >> 28 != 15 && w & 0x0F70_0000 == 0x0540_0000 && w >> 16 & 15 == 0 && w & 0xFFF != 0)
            .map(|&w| if w >> 23 & 1 != 0 { i64::from(w & 0xFFF) } else { -i64::from(w & 0xFFF) })
            .collect();
        if sets_one && stores.len() == 1 && cleared.contains(&stores[0]) && stores[0] != 4 {
            found.push((f, stores[0]));
        }
    }
    Ok(found)
}

/// Returns the field offset that a function stores argument reg into, through register moves, or None when there is none.
fn stored_arg(code: &Code, f: u32, reg: u32, span: u32) -> Option<u32> {
    let mut moved = HashSet::from([reg]);
    for a in (f..f + span).step_by(4) {
        let w = code.word(a);
        if let Some((d, m)) = mov_reg(w) {
            if moved.contains(&m) {
                moved.insert(d);
            }
        }
        if let Some((t, _n, off)) = str_imm(w, false) {
            if moved.contains(&t) && off != 0 {
                return Some(off);
            }
        }
    }
    None
}

/// Returns the small functions whose code uses one of the offsets as an immediate.
fn ctor_candidates(code: &Code, offsets: &[u32], max_instr: u32) -> Vec<u32> {
    let mut out = Vec::new();
    for (k, &f) in code.starts.iter().enumerate() {
        let end = code.starts.get(k + 1).copied().unwrap_or(f + 0x100);
        if end - f > 4 * max_instr {
            continue;
        }
        let i = (f.wrapping_sub(BASE) >> 2) as usize;
        let n = ((end - f) >> 2) as usize;
        let hit = code.words.get(i..(i + n).min(code.words.len())).unwrap_or(&[]).iter().any(|&w| arm_imm(w).is_some_and(|v| offsets.contains(&v)));
        if hit {
            out.push(f);
            // a literal loaded just before the prologue is part of the function
            if code.word(f - 4) & 0xFFFF_0000 == 0xE59F_0000 {
                out.push(f - 4);
            }
        }
    }
    out
}

/// Returns the data manager and in-memory archive constructors, found by running candidates on a probe object.
fn probe_ctors(code: &Code, console: &mut Console, dm_init: u32, archive_init: u32) -> Found<(u32, u32)> {
    let (_ta, _ts, ra, rs, ..) = code.layout;
    let (lo, hi) = (ra, ra + rs + 0x10_0000);
    console.map(PROBE, 0x1_0000);
    let mut probe = |f: u32| -> Option<Vec<u8>> {
        console.write(PROBE, &[0xAA; 0x400]).ok()?;
        console.call(&mut NoHooks, f, &[PROBE], 200_000).ok()??;
        console.read(PROBE, 0x400).ok()
    };
    let word = |b: &[u8], o: u32| u32::from_le_bytes([b[o as usize], b[o as usize + 1], b[o as usize + 2], b[o as usize + 3]]);
    let (Some(x), Some(y)) = (stored_arg(code, dm_init, 2, 0x100), stored_arg(code, archive_init, 1, 0x200)) else {
        return missing("object fields");
    };
    let mut dm = Vec::new();
    for f in ctor_candidates(code, &[x, x.wrapping_sub(0xC)], 40) {
        if let Some(obj) = probe(f) {
            if (lo..hi).contains(&word(&obj, 0))
                && word(&obj, 0xC) == word(&obj, 0).wrapping_add(0x20)
                && (x as usize + 4 > obj.len() || word(&obj, x) == 0)
            {
                dm.push(f);
            }
        }
    }
    let mut arc = Vec::new();
    for f in ctor_candidates(code, &[y, y.wrapping_sub(4), y + 4], 40) {
        if let Some(obj) = probe(f) {
            if (lo..hi).contains(&word(&obj, 0)) && (y as usize + 4 > obj.len() || word(&obj, y) == 0) {
                arc.push(f);
            }
        }
    }
    let (Some(&d), Some(&a)) = (dm.iter().min(), arc.iter().min_by_key(|&&f| f.abs_diff(archive_init))) else {
        return missing("constructors");
    };
    Ok((d, a))
}

/// Returns true when w loads from memory based at r1.
fn loads_from_r1(w: u32) -> bool {
    if w >> 28 == 15 || (w >> 16 & 15) != 1 {
        return false;
    }
    (w & 0x0C10_0000 == 0x0410_0000 && w & 0x0200_0010 != 0x0200_0010 && w >> 22 & 1 == 0)
        || w & 0x0E10_00F0 == 0x0000_00D0
        || w & 0x0F30_0E00 == 0x0D10_0A00
}

/// Returns every address the player needs, or an error naming the item that is missing.
pub fn locate(image: &Image) -> Found<Addresses> {
    let mut code = Code::new(image);
    let mut out = Addresses::default();
    locate_driver(&code, &mut out)?;
    out.snd_start = snd_start(&code, 48)?;
    // device memory and the getters of the global it fills
    out.set_device_memory = code.shape("set_device_memory", None)?;
    let mut glob = None;
    let mut regs: HashMap<u32, u32> = HashMap::new();
    for a in (out.set_device_memory..out.set_device_memory + 0x200).step_by(4) {
        let w = code.word(a);
        if w & 0x0F7F_0000 == 0x051F_0000 && (w >> 23) & 1 != 0 {
            regs.insert((w >> 12) & 0xF, code.literal(a));
        } else if w & 0x0FF0_0FFF == 0x0580_0004 && regs.contains_key(&((w >> 16) & 0xF)) {
            glob = regs.get(&((w >> 16) & 0xF)).copied();
            break;
        }
    }
    let (mut base, mut size) = (None, None);
    for &f in &code.starts {
        if code.word(f) == 0xE59F_0004 && Some(code.word(f + 12)) == glob {
            match code.word(f + 4) {
                0xE590_0000 => base = Some(f),
                0xE590_0004 => size = Some(f),
                _ => {}
            }
        }
    }
    let (Some(base), Some(size)) = (base, size) else { return missing("device memory") };
    out.linear_base = base;
    out.linear_size = size;
    // archive player: initialization checks its stream buffer against device memory
    let sizers: BTreeSet<u32> = code.callers(size).into_iter().collect();
    let both: Vec<u32> = code.callers(base).into_iter().filter(|f| sizers.contains(f)).collect();
    out.sap_init = code.shape("sap_init", Some(&both))?;
    // newer versions take one parameter structure, loaded first
    out.sap_init_struct = (out.sap_init..out.sap_init + 0x30).step_by(4).any(|a| loads_from_r1(code.word(a)));
    out.sap_mem = code.shape("sap_mem", None)?;
    // stream buffer size, computed from the stream count
    let mut strm = Vec::new();
    for &f in &code.starts {
        let e = code.bounds(f);
        if !(e > f && e - f <= 0x60) {
            continue;
        }
        let ws: Vec<u32> = (f..e).step_by(4).map(|a| code.word(a)).collect();
        if ws.windows(2).any(|p| p[0] & 0xFFF0_0FF0 == 0xE080_0100 && p[1] & 0xFFFF_0FF0 == 0xE1A0_0680) {
            strm.push(f);
        }
    }
    let sap_init = out.sap_init;
    out.sap_strm = *strm.iter().min_by_key(|&&f| f.abs_diff(sap_init)).ok_or_else(|| LocateError("stream buffer size".into()))?;
    // vtable of the CSEQ parser, interpreter then note-on
    let interp = out.interpreter;
    let pv = ((code.tsize & !3)..(code.data.len() as u32).saturating_sub(4)).step_by(4).map(|o| BASE + o).find(|&a| code.word(a) == interp);
    let Some(pv) = pv else { return missing("parser table") };
    out.note_on = code.word(pv + 4);
    // archive player constructor stores the parser table, newer versions with two destructor slots first
    let holder = [0, 4, 8].iter().find_map(|&back| code.literal_users(pv - back).first().copied());
    let Some(holder) = holder else { return missing("archive player constructor") };
    out.sap_ctor = code.real_start(holder);
    let mut regs: HashMap<u32, u32> = HashMap::new();
    let mut vtable = None;
    for a in (out.sap_ctor..out.sap_ctor + 0x80).step_by(4) {
        let w = code.word(a);
        if w >> 28 == 14 && w & 0x0F7F_0000 == 0x051F_0000 {
            let off = w & 0xFFF;
            let at = if w >> 23 & 1 != 0 { a + 8 + off } else { a + 8 - off };
            regs.insert(w >> 12 & 15, code.word(at));
            continue;
        }
        if let Some((t, n, off)) = str_imm(w, false) {
            if n == 0 && off == 0 {
                if let Some(&v) = regs.get(&t) {
                    vtable = Some(v);
                    break;
                }
            }
        }
        if w >> 28 != 15 && w & 0x0E30_0000 == 0x0800_0000 && w >> 16 & 15 == 0 && w & 0xFFFF != 0 {
            let first = (w & 0xFFFF).trailing_zeros();
            if let Some(&v) = regs.get(&first) {
                vtable = Some(v);
                break;
            }
        }
    }
    let Some(vtable) = vtable else { return missing("archive player table") };
    out.setup_sound = code.word(vtable + 8);
    // per-frame update: the only non-forced caller of the command flush
    let flush = code.shape("flush", None)?;
    let zero: BTreeSet<u32> = code
        .branches
        .get(&flush)
        .into_iter()
        .flatten()
        .filter(|&&c| [4, 8, 12].iter().any(|&k| code.word(c - k) == 0xE3A0_1000))
        .map(|&c| code.owner(c))
        .collect();
    let zero: Vec<u32> = zero.into_iter().collect();
    out.sap_update = code.shape("sap_update", Some(&zero))?;
    out.dm_init = code.shape("dm_init", None)?;
    out.mem_archive_init = code.shape("mem_archive_init", None)?;
    let mut console = boot(image).map_err(|e| LocateError(e.0))?;
    let (dm, arc) = probe_ctors(&code, &mut console, out.dm_init, out.mem_archive_init)?;
    out.dm_ctor = dm;
    out.mem_archive_ctor = arc;
    // the one StartSound calls once the sound is set up
    out.start_candidates = start_sound(&code, &start_prepared(&code)?);
    if out.start_candidates.is_empty() {
        return missing("start function");
    }
    Ok(out)
}
