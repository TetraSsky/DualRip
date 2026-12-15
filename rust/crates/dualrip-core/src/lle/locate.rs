//! Locates the sound driver's entry points in an ARM7 program.

use std::collections::HashMap;

use super::decode::{decode, decode_table, Insn, Kind, Mode};

/// Constant pool bytes of the random number generator, used as the locator's anchor.
const RNG_POOL: [u8; 8] = [0x0D, 0x66, 0x19, 0x00, 0x5F, 0xF3, 0x6E, 0x3C];
/// Number of instructions read after a compare when looking for its switch table.
const WINDOW: usize = 8;

/// Entry points of the sound driver, with bit 0 set for Thumb functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// True when the driver functions are Thumb code.
    pub thumb: bool,
    /// Address of the sound thread function.
    pub snd_thread: u32,
    /// Address of the call site that ends initialization.
    pub init_until: u32,
    /// Address of the extended channel update function.
    pub update_ex_channel: u32,
    /// Address of the sequence main function.
    pub seq_main: u32,
    /// Address of the extended channel main function.
    pub ex_channel_main: u32,
    /// Address of the random number function.
    pub calc_random: u32,
    /// Address of the sequence start function.
    pub start_seq: u32,
    /// Address of the player table.
    pub players: u32,
    /// Address of the shared memory pointer.
    pub shared_ptr: u32,
}

/// Sections of an ARM7 program, addressed by RAM address.
pub(crate) struct Code<'a> {
    /// RAM address and bytes of each section.
    pub(crate) secs: Vec<(u32, &'a [u8])>,
}

impl<'a> Code<'a> {
    /// Returns the base and bytes of the section containing addr, or None when there is none.
    pub(crate) fn section(&self, addr: u32) -> Option<(u32, &'a [u8])> {
        self.secs.iter().copied().find(|&(base, data)| addr >= base && ((addr - base) as usize) < data.len())
    }

    /// Returns the instruction at addr, or None when it cannot be decoded.
    pub(crate) fn decode(&self, mode: Mode, addr: u32) -> Option<Insn> {
        let (base, data) = self.section(addr)?;
        let mut x = decode(data, mode, i64::from(addr - base))?;
        x.addr += i64::from(base);
        if let Some(t) = x.target.as_mut() {
            *t += i64::from(base);
        }
        Some(x)
    }

    /// Returns the instructions from start up to end, stopping at the first undecodable one.
    pub(crate) fn run(&self, mode: Mode, start: u32, end: u32) -> Vec<Insn> {
        let mut out = Vec::new();
        let mut a = start;
        while a < end {
            let Some(x) = self.decode(mode, a) else { break };
            a += x.size as u32;
            out.push(x);
        }
        out
    }

    /// Returns the little-endian word at addr, or None when it is out of range.
    fn word(&self, addr: u32) -> Option<u32> {
        let (base, data) = self.section(addr)?;
        let at = (addr - base) as usize;
        data.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// Returns the value a pc-relative load reads.
    pub(crate) fn literal(&self, mode: Mode, x: &Insn) -> Option<u32> {
        match mode {
            Mode::Arm => {
                if x.kind == Kind::Load && x.rn == 15 && x.width == 4 && x.raw & 0x0E00_0000 == 0x0400_0000 {
                    self.word((x.addr + 8 + x.imm?) as u32)
                } else {
                    None
                }
            }
            Mode::Thumb => {
                if x.size == 2 && x.raw & 0xF800 == 0x4800 {
                    self.word(((x.addr as u32 + 4) & !3) + (x.raw & 0xFF) * 4)
                } else {
                    None
                }
            }
        }
    }

    /// Returns the bl calls of both instruction sets, keyed by target.
    pub(crate) fn calls(&self) -> HashMap<u32, Vec<(Mode, u32)>> {
        let mut out: HashMap<u32, Vec<(Mode, u32)>> = HashMap::new();
        for &(base, data) in &self.secs {
            let mut off = 0;
            while off + 4 <= data.len() {
                let w = u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]);
                if w & 0xFF00_0000 == 0xEB00_0000 {
                    let rel = ((((w & 0xFF_FFFF) << 8) as i32) >> 6) as u32;
                    let t = (base + off as u32).wrapping_add(8).wrapping_add(rel);
                    out.entry(t).or_default().push((Mode::Arm, base + off as u32));
                }
                off += 4;
            }
            let mut off = 0;
            while off + 4 <= data.len() {
                let h = u32::from(u16::from_le_bytes([data[off], data[off + 1]]));
                let h2 = u32::from(u16::from_le_bytes([data[off + 2], data[off + 3]]));
                if h >> 11 == 0x1E && h2 >> 11 == 0x1F {
                    let hi = ((((h & 0x7FF) << 21) as i32) >> 9) as u32;
                    let t = (base + off as u32).wrapping_add(4).wrapping_add(hi).wrapping_add((h2 & 0x7FF) << 1);
                    out.entry(t).or_default().push((Mode::Thumb, base + off as u32));
                }
                off += 2;
            }
        }
        out
    }
}

/// Returns the address of the push that opens the function containing site, or None when there is none within 0x200 bytes.
fn func_start(code: &Code, mode: Mode, site: u32) -> Option<u32> {
    let step = if mode == Mode::Arm { 4 } else { 2 };
    let mut a = site;
    while a > site.saturating_sub(0x200) {
        if let Some(x) = code.decode(mode, a) {
            if x.kind == Kind::Push && (mode == Mode::Thumb || x.always()) {
                return Some(a);
            }
        }
        a = a.checked_sub(step)?;
    }
    None
}

/// Returns the (site, target) pair of each call between start and end.
fn bl_sites(code: &Code, mode: Mode, start: u32, end: u32) -> Vec<(u32, u32)> {
    code.run(mode, start, end).iter().filter(|x| x.kind == Kind::Call).filter_map(|x| Some((x.addr as u32, x.target? as u32))).collect()
}

/// Calls of a function in order: site and target.
type Calls = Vec<(u32, u32)>;

/// Returns the sound thread function and the call sites of its main loop, found from the random number generator's constants.
fn thread(code: &Code) -> Option<(Mode, u32, Calls)> {
    let calls = code.calls();
    let mut found = None;
    'pools: for &(base, data) in &code.secs {
        let mut from = 0;
        while let Some(p) = data[from..].windows(8).position(|w| w == RNG_POOL).map(|p| p + from) {
            from = p + 4;
            let pool = base + p as u32;
            let mut near: Vec<u32> = calls.keys().copied().filter(|&t| t >= pool.saturating_sub(0x40) && t < pool).collect();
            near.sort_unstable_by(|a, b| b.cmp(a));
            for t in near {
                for &(mode, site) in &calls[&t] {
                    let Some(start) = func_start(code, mode, site) else { continue };
                    let seq = bl_sites(code, mode, start, site + 4);
                    if seq.len() >= 15 && seq.last().map(|s| s.1) == Some(t) {
                        found = Some((mode, start, seq));
                        break 'pools;
                    }
                }
            }
        }
    }
    found
}

/// Returns the case targets of the switch on the command number in the command processing function at cp.
fn command_table(code: &Code, mode: Mode, cp: u32) -> Option<Vec<u32>> {
    let ins = code.run(mode, cp, cp + 0x200);
    for (i, c) in ins.iter().enumerate() {
        let (Kind::Cmp, Some(lim)) = (c.kind, c.imm) else { continue };
        let Some((sbase, sdata)) = code.section(c.addr as u32) else { continue };
        let win: Vec<Insn> =
            ins[i + 1..ins.len().min(i + 1 + WINDOW)].iter().filter_map(|x| decode(sdata, mode, x.addr - i64::from(sbase))).collect();
        if let Some((targets, _)) = decode_table(sdata, mode, &win, lim) {
            let targets: Vec<u32> = targets.iter().map(|&t| (t + i64::from(sbase)) as u32).collect();
            // the first case starts a sequence, which calls a function
            if !bl_sites(code, mode, targets[0], targets[0] + 0x40).is_empty() {
                return Some(targets);
            }
        }
    }
    None
}

/// Returns the case targets of the driver's command switch, by command number, and whether the driver is Thumb code.
pub(crate) fn command_cases(sections: &[(u32, Vec<u8>)]) -> Option<(bool, Vec<u32>)> {
    let code = Code { secs: sections.iter().filter(|(_, d)| !d.is_empty()).map(|(b, d)| (*b, d.as_slice())).collect() };
    let (mode, _, seq) = thread(&code)?;
    let cp = seq[seq.len() - 7..].get(2)?.1;
    Some((mode == Mode::Thumb, command_table(&code, mode, cp)?))
}

/// Returns the driver entry points of an ARM7 program, or None when they cannot be found.
pub fn locate(sections: &[(u32, Vec<u8>)]) -> Option<Entry> {
    let code = Code { secs: sections.iter().filter(|(_, d)| !d.is_empty()).map(|(b, d)| (*b, d.as_slice())).collect() };
    let (mode, start, seq) = thread(&code)?;
    let thumb = u32::from(mode == Mode::Thumb);
    let lp: Vec<u32> = seq[seq.len() - 7..].iter().map(|s| s.1).collect();
    let cp = lp[2];
    let cases = command_table(&code, mode, cp)?;
    let start_seq = bl_sites(&code, mode, cases[0], cases[0] + 0x40).first()?.1;
    let first_literal = |at: u32| code.run(mode, at, at + 0x60).iter().find_map(|x| code.literal(mode, x));
    let players = first_literal(start_seq)?;
    let shared_ptr = code.run(mode, lp[5], lp[5] + 0x40).iter().find_map(|x| code.literal(mode, x))?;
    Some(Entry {
        thumb: mode == Mode::Thumb,
        snd_thread: start | thumb,
        init_until: seq[seq.len() - 7].0,
        update_ex_channel: lp[1] | thumb,
        seq_main: lp[3] | thumb,
        ex_channel_main: lp[4] | thumb,
        calc_random: lp[6] | thumb,
        start_seq: start_seq | thumb,
        players,
        shared_ptr,
    })
}
