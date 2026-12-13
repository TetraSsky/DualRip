//! Locates the game engine's loop decisions in the ARM9 program by the shape of its code.
//!
//! The bank files carry a loop region but no loop switch: the engine passes it at each play.
//! The engine is found from the table naming the bank files: its stream opener reads that table, and its bank player reads the codec at 0xF and the loop region at 0x10 and 0x14 of a header.
//! Loops then come from three places: the sound table the bank player reads its sample and loop switch from, the layer routines that pass a constant switch, and the compare that sets the switch of a streamed file's entries.

use crate::lle::cpu::{Bus, Cpu, CpuResult};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Base of main RAM.
const MAIN: u32 = 0x0200_0000;
/// Bytes of main RAM.
const MAIN_SIZE: u32 = 0x0040_0000;
/// Return address that ends a run.
const RET: u32 = 0x0F00_0000;
/// Initial stack pointer of a run.
const STACK_TOP: u32 = 0x023F_F000;
/// Instruction budget of one run.
const BUDGET: u64 = 200_000;
/// Bytes searched back for the push that opens a function.
const FUNCTION_REACH: u32 = 0x800;
/// Bytes of a layer record of the engine's layered sounds.
const LAYER_SIZE: u32 = 0x28;
/// Offset of the sample number in a layer record.
const LAYER_SAMPLE: u32 = 2;
/// Most layers in a layered sound.
const MAX_LAYERS: u32 = 32;
/// Bytes after a base address an object of a layered sound may start.
const OBJECT_REACH: u32 = 0x1000;
/// Most rows read from a sound table.
const MAX_ROWS: u32 = 4096;
/// Header offset of the codec field.
const FIELD_CODEC: u32 = 0xF;
/// Header offset of the loop start field.
const FIELD_LOOP_START: u32 = 0x10;
/// Header offset of the length field.
const FIELD_LENGTH: u32 = 0x14;
/// Condition code of an unconditional instruction.
const AL: u32 = 0xE;
/// Condition code lower or same.
const LS: u32 = 0x9;
/// Condition code higher.
const HI: u32 = 0x8;

/// Loop decisions of the engine, by bank file path.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Decisions {
    /// True when the engine was found in the program.
    pub found: bool,
    /// Paths of the files the engine streams rather than loads.
    pub streamed: BTreeSet<String>,
    /// Entries played looping, by file path.
    pub loops: BTreeMap<String, BTreeSet<usize>>,
}

/// A value the straight-line evaluator knows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Val {
    /// A constant.
    Const(u32),
    /// A load from base indexed by a register shifted left by shift.
    Table(u32, u32),
}

/// The ARM9 program at its RAM address.
struct Image<'a> {
    /// RAM address of the first byte.
    base: u32,
    /// Bytes of the program.
    code: &'a [u8],
}

impl Image<'_> {
    /// Returns the address just past the program.
    fn end(&self) -> u32 {
        self.base + self.code.len() as u32
    }

    /// Returns true when the word at a lies inside the program.
    fn holds(&self, a: u32) -> bool {
        a >= self.base && a.checked_add(4).is_some_and(|e| e <= self.end())
    }

    /// Returns the word at a, or 0 outside the program.
    fn word(&self, a: u32) -> u32 {
        if !self.holds(a) {
            return 0;
        }
        let at = (a - self.base) as usize;
        u32::from_le_bytes([self.code[at], self.code[at + 1], self.code[at + 2], self.code[at + 3]])
    }

    /// Returns the halfword at a, or 0 outside the program.
    fn half(&self, a: u32) -> u32 {
        let at = a.wrapping_sub(self.base) as usize;
        self.code.get(at..at + 2).map_or(0, |b| u32::from(u16::from_le_bytes([b[0], b[1]])))
    }

    /// Returns the printable text at a up to its terminating zero, or None.
    fn text(&self, a: u32) -> Option<&str> {
        let at = a.checked_sub(self.base)? as usize;
        let rest = self.code.get(at..)?;
        let len = rest.iter().position(|&b| b == 0)?;
        let s = &rest[..len];
        (len > 0 && s.iter().all(|&b| (32..127).contains(&b))).then(|| std::str::from_utf8(s).ok()).flatten()
    }

    /// Returns the register and value of a pc-relative literal load at a.
    fn literal(&self, a: u32) -> Option<(u32, u32)> {
        let x = self.word(a);
        if x & 0x0F7F_0000 != 0x051F_0000 {
            return None;
        }
        let off = x & 0xFFF;
        let at = if x & 0x0080_0000 != 0 { a + 8 + off } else { (a + 8).wrapping_sub(off) };
        Some(((x >> 12) & 15, self.word(at)))
    }

    /// Returns the target of an unconditional bl at a.
    fn call(&self, a: u32) -> Option<u32> {
        let x = self.word(a);
        if x & 0xFF00_0000 != 0xEB00_0000 {
            return None;
        }
        let rel = (((x & 0xFF_FFFF) << 8) as i32) >> 6;
        Some((a + 8).wrapping_add(rel as u32))
    }

    /// Returns the call sites of every bl target.
    fn calls(&self) -> HashMap<u32, Vec<u32>> {
        let mut out: HashMap<u32, Vec<u32>> = HashMap::new();
        for a in (self.base..self.end().saturating_sub(3)).step_by(4) {
            if let Some(t) = self.call(a) {
                out.entry(t).or_default().push(a);
            }
        }
        out
    }

    /// Returns true when the word at a pushes the link register.
    fn opens(&self, a: u32) -> bool {
        self.word(a) & 0xFFFF_4000 == 0xE92D_4000
    }

    /// Returns the push that opens the function holding a.
    fn start_of(&self, a: u32) -> Option<u32> {
        (0..FUNCTION_REACH / 4).map(|k| a.wrapping_sub(4 * k)).take_while(|&b| self.holds(b)).find(|&b| self.opens(b))
    }

    /// Returns the address of the next function after start, or start plus the search reach.
    fn end_of(&self, start: u32) -> u32 {
        (1..FUNCTION_REACH / 4).map(|k| start + 4 * k).find(|&b| !self.holds(b) || self.opens(b)).unwrap_or(start + FUNCTION_REACH)
    }

    /// Returns the bytes a function's push and stack reservation take.
    fn frame(&self, start: u32) -> u32 {
        let mut size = (self.word(start) & 0xFFFF).count_ones() * 4;
        let next = self.word(start + 4);
        if next & 0xFFFF_F000 == 0xE24D_D000 {
            size += imm12(next);
        }
        size
    }

    /// Returns the register and stack values at site, walking from start in a straight line.
    fn evaluate(&self, start: u32, site: u32) -> (HashMap<u32, Val>, HashMap<u32, Val>) {
        let mut reg: HashMap<u32, Val> = HashMap::new();
        let mut stack: HashMap<u32, Val> = HashMap::new();
        for a in (start..site).step_by(4) {
            let x = self.word(a);
            let always = x >> 28 == AL;
            let rd = (x >> 12) & 15;
            if let Some((rd, v)) = self.literal(a) {
                set(&mut reg, rd, always.then_some(Val::Const(v)));
            } else if x & 0x0FE0_0000 == 0x03A0_0000 {
                set(&mut reg, rd, always.then_some(Val::Const(imm12(x))));
            } else if x & 0x0FE0_0000 == 0x03E0_0000 {
                set(&mut reg, rd, always.then_some(Val::Const(!imm12(x))));
            } else if x & 0x0FFF_0000 == 0x058D_0000 && always {
                match reg.get(&rd) {
                    Some(&v) => stack.insert(x & 0xFFF, v),
                    None => stack.remove(&(x & 0xFFF)),
                };
            } else if x & 0x0FFF_0000 == 0x059D_0000 && always {
                set(&mut reg, rd, stack.get(&(x & 0xFFF)).copied());
            } else if x & 0x0FE0_0FF0 == 0x01A0_0000 {
                let v = reg.get(&(x & 15)).copied();
                set(&mut reg, rd, if always { v } else { None });
            } else if x & 0x0FF0_0070 == 0x0790_0000 {
                // ldr rd, [rn, rm, lsl #s]
                let base = match reg.get(&((x >> 16) & 15)) {
                    Some(&Val::Const(b)) if always => Some(Val::Table(b, (x >> 7) & 31)),
                    _ => None,
                };
                set(&mut reg, rd, base);
            } else if x & 0x0F00_0000 == 0x0B00_0000 {
                for k in [0, 1, 2, 3, 12] {
                    reg.remove(&k);
                }
            } else if x & 0x0C00_0000 == 0 || x & 0x0C10_0000 == 0x0410_0000 {
                reg.remove(&rd);
            }
        }
        (reg, stack)
    }
}

/// Sets or forgets a register value.
fn set(reg: &mut HashMap<u32, Val>, rd: u32, v: Option<Val>) {
    match v {
        Some(v) => reg.insert(rd, v),
        None => reg.remove(&rd),
    };
}

/// Returns the rotated immediate of a data processing instruction.
fn imm12(x: u32) -> u32 {
    (x & 0xFF).rotate_right(((x >> 8) & 15) * 2)
}

/// Memory of a run: main RAM holding the program, everything else reading zero.
struct Run<'a> {
    /// Main RAM bytes.
    ram: Vec<u8>,
    /// Entry of the run, which is not skipped.
    entry: u32,
    /// Call targets, skipped and recorded.
    targets: &'a HashMap<u32, Vec<u32>>,
    /// Target, r0 and r1 of each skipped call, in order.
    seen: Vec<(u32, u32, u32)>,
}

impl Run<'_> {
    /// Returns the RAM offset of the n bytes at a, or None outside main RAM.
    fn at(&self, a: u32, n: u32) -> Option<usize> {
        (a >= MAIN && a + n <= MAIN + MAIN_SIZE).then(|| (a - MAIN) as usize)
    }

    /// Returns the n bytes at a as a little-endian value, 0 outside main RAM.
    fn load(&self, a: u32, n: u32) -> u32 {
        self.at(a, n).map_or(0, |at| (0..n as usize).fold(0, |v, k| v | u32::from(self.ram[at + k]) << (8 * k)))
    }

    /// Stores the n low bytes of v at a, ignored outside main RAM.
    fn store(&mut self, a: u32, n: u32, v: u32) {
        if let Some(at) = self.at(a, n) {
            for k in 0..n as usize {
                self.ram[at + k] = (v >> (8 * k)) as u8;
            }
        }
    }
}

impl Bus for Run<'_> {
    fn ld32(&mut self, a: u32) -> CpuResult<u32> {
        Ok(self.load(a, 4))
    }
    fn ld16(&mut self, a: u32) -> CpuResult<u32> {
        Ok(self.load(a, 2))
    }
    fn ld8(&mut self, a: u32) -> CpuResult<u32> {
        Ok(self.load(a, 1))
    }
    fn st32(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.store(a, 4, v);
        Ok(())
    }
    fn st16(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.store(a, 2, v);
        Ok(())
    }
    fn st8(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.store(a, 1, v);
        Ok(())
    }
    fn swi(&mut self, _n: u32, _r: &mut [u32; 16]) -> CpuResult<()> {
        Ok(())
    }
    fn hook(&mut self, pc: u32, r: &mut [u32; 16], _thumb: &mut bool) -> Option<u32> {
        if pc != self.entry && self.targets.contains_key(&pc) {
            self.seen.push((pc, r[0], r[1]));
            r[0] = 0;
            return Some(r[14]);
        }
        None
    }
}

/// Returns the calls a function makes with their first two arguments, its own callees skipped.
fn calls_made(image: &Image, targets: &HashMap<u32, Vec<u32>>, entry: u32) -> Vec<(u32, u32, u32)> {
    let mut ram = vec![0u8; MAIN_SIZE as usize];
    if let Some(at) = image.base.checked_sub(MAIN) {
        let at = at as usize;
        if at + image.code.len() <= ram.len() {
            ram[at..at + image.code.len()].copy_from_slice(image.code);
        }
    }
    let mut bus = Run { ram, entry, targets, seen: Vec::new() };
    let mut cpu = Cpu::default();
    cpu.r[13] = STACK_TOP;
    cpu.r[14] = RET;
    // a run that strays ends with what it saw so far
    let _ = cpu.run(&mut bus, entry, RET, BUDGET);
    bus.seen
}

/// Returns the address of the table of string pointers naming the bank files, with the index of each path.
fn name_table(image: &Image, paths: &[String]) -> Option<(u32, HashMap<String, u32>)> {
    let mut strings = HashMap::new();
    for path in paths {
        let mut needle = path.as_bytes().to_vec();
        needle.push(0);
        if let Some(at) = image.code.windows(needle.len()).position(|w| w == needle.as_slice()) {
            strings.insert(image.base + at as u32, path.clone());
        }
    }
    let first = (image.base..image.end().saturating_sub(3)).step_by(4).find(|&a| strings.contains_key(&image.word(a)))?;
    let mut table = first;
    while image.holds(table - 4) && image.text(image.word(table - 4)).is_some() {
        table -= 4;
    }
    let mut index = HashMap::new();
    let mut a = table;
    while image.holds(a) && image.text(image.word(a)).is_some() {
        if let Some(path) = strings.get(&image.word(a)) {
            index.insert(path.clone(), (a - table) / 4);
        }
        a += 4;
    }
    Some((table, index))
}

/// Returns the engine's loop decisions for the bank files, given each path with its entry count.
pub fn locate(base: u32, code: &[u8], banks: &[(String, usize)]) -> Decisions {
    let image = Image { base, code };
    let mut out = Decisions::default();
    let paths: Vec<String> = banks.iter().map(|(p, _)| p.clone()).collect();
    let Some((table, index)) = name_table(&image, &paths) else { return out };
    let by_index: HashMap<u32, &String> = index.iter().map(|(p, &i)| (i, p)).collect();
    let count_of = |path: &str| banks.iter().find(|(p, _)| p == path).map_or(0, |(_, n)| *n);
    let targets = image.calls();

    // the getter reads the table at the index in r0
    let getter = (base..image.end().saturating_sub(11)).step_by(4).find(|&a| {
        image.literal(a).is_some_and(|(_, v)| v == table)
            && image.word(a + 4) & 0x0FF0_0FF0 == 0x0790_0100
            && image.word(a + 8) & 0x0FFF_FFF0 == 0x012F_FF10
    });
    let Some(getter) = getter else { return out };
    let openers: BTreeSet<u32> = targets.get(&getter).into_iter().flatten().filter_map(|&c| image.start_of(c)).collect();

    // the stream opener takes the file index in r1
    let mut stream_sites: Vec<(u32, String)> = Vec::new();
    for &opener in &openers {
        for &site in targets.get(&opener).into_iter().flatten() {
            let Some(start) = image.start_of(site) else { continue };
            if let Some(&Val::Const(i)) = image.evaluate(start, site).0.get(&1) {
                if let Some(path) = by_index.get(&i) {
                    out.streamed.insert((*path).clone());
                    stream_sites.push((start, (*path).clone()));
                }
            }
        }
    }

    // the bank player reads the codec and the loop region of one header
    let mut players = BTreeSet::new();
    for a in (base..image.end().saturating_sub(3)).step_by(4) {
        let x = image.word(a);
        if x & 0x0FF0_0FFF != 0x05D0_0000 | FIELD_CODEC {
            continue;
        }
        let ry = (x >> 16) & 15;
        let Some(start) = image.start_of(a) else { continue };
        if openers.contains(&start) {
            continue;
        }
        let near = |field: u32| (a.saturating_sub(0x60)..a + 0x60).step_by(4).any(|b| image.word(b) & 0x0FFF_0FFF == 0x0590_0000 | ry << 16 | field);
        if near(FIELD_LOOP_START) && near(FIELD_LENGTH) {
            players.insert(start);
        }
    }
    let mut players = players.into_iter();
    let (Some(player), None) = (players.next(), players.next()) else { return out };

    // the loop switch is the stack argument whose bit 31 marks a header pointer
    let frame = image.frame(player);
    let mut slot = None;
    let mut loads: HashMap<u32, u32> = HashMap::new();
    for a in (player..player + 0x80).step_by(4) {
        let x = image.word(a);
        if x & 0x0FFF_0000 == 0x059D_0000 {
            loads.insert((x >> 12) & 15, (x & 0xFFF).wrapping_sub(frame));
        }
        if matches!(x & 0x0FF0_0FFF, 0x0210_0102 | 0x0310_0102) {
            slot = loads.get(&((x >> 16) & 15)).copied();
            break;
        }
    }
    let Some(slot) = slot else { return out };
    out.found = true;

    // the bank the player plays from is the one whose count the sound table is compared with
    let loaded: Vec<&(String, usize)> = banks.iter().filter(|(p, _)| !out.streamed.contains(p) && index.contains_key(p)).collect();
    let mut current: Option<String> = None;
    let mut routines: HashMap<u32, u32> = HashMap::new();
    let mut table_users = BTreeSet::new();
    for &site in targets.get(&player).into_iter().flatten() {
        let Some(start) = image.start_of(site) else { continue };
        let (reg, stack) = image.evaluate(start, site);
        match (reg.get(&0), stack.get(&slot)) {
            (Some(&Val::Table(samples, 3)), Some(&Val::Table(switches, 3))) if switches == samples + 4 => {
                let compared = (start..site).step_by(4).map(|a| image.word(a)).filter(|x| x & 0x0FF0_F000 == 0x0350_0000).map(imm12);
                let Some((path, count)) = compared.filter_map(|n| loaded.iter().find(|(_, c)| *c == n as usize)).map(|(p, c)| (p.clone(), *c)).next()
                else {
                    continue;
                };
                table_users.insert(start);
                for k in 0..MAX_ROWS {
                    let (sample, switch) = (image.word(samples + 8 * k) as i32, image.word(samples + 8 * k + 4));
                    if !image.holds(samples + 8 * k + 4) || switch > 1 || sample < -1 {
                        break;
                    }
                    if switch == 1 && sample >= 0 && (sample as usize) < count {
                        out.loops.entry(path.clone()).or_default().insert(sample as usize);
                    }
                }
                current = Some(path);
            }
            (_, Some(&Val::Const(v))) => {
                routines.insert(start, v);
            }
            _ => {}
        }
    }
    let current = current.or_else(|| loaded.iter().max_by_key(|(_, c)| *c).map(|(p, _)| p.clone()));

    // layered sounds: objects get their layer list at init and are passed to a routine with a constant switch
    if let Some(current) = &current {
        let count = count_of(current);
        let mut bases: BTreeMap<u32, Option<u32>> = BTreeMap::new();
        let mut users = BTreeSet::new();
        for (&routine, &switch) in &routines {
            for &site in targets.get(&routine).into_iter().flatten() {
                let Some(start) = image.start_of(site) else { continue };
                if routines.contains_key(&start) || table_users.contains(&start) {
                    continue;
                }
                users.insert(start);
                for a in (start..image.end_of(start)).step_by(4) {
                    let Some((_, v)) = image.literal(a) else { continue };
                    if v >= image.end() && v < MAIN + MAIN_SIZE {
                        let e = bases.entry(v).or_insert(Some(switch));
                        if *e != Some(switch) {
                            *e = None;
                        }
                    }
                }
            }
        }
        let mut inits = BTreeSet::new();
        for a in (base..image.end().saturating_sub(3)).step_by(4) {
            if image.literal(a).is_some_and(|(_, v)| bases.contains_key(&v)) {
                if let Some(start) = image.start_of(a) {
                    if !users.contains(&start) && !routines.contains_key(&start) {
                        inits.insert(start);
                    }
                }
            }
        }
        for init in inits {
            for (_, object, descriptor) in calls_made(&image, &targets, init) {
                let Some((&b, &switch)) = bases.range(..=object).next_back() else { continue };
                if object - b >= OBJECT_REACH || switch != Some(1) || !image.holds(descriptor) {
                    continue;
                }
                let list = image.word(descriptor);
                let (layers, records) = (image.word(list), image.word(list + 4));
                if !image.holds(list) || layers == 0 || layers > MAX_LAYERS || !image.holds(records) {
                    continue;
                }
                for k in 0..layers {
                    let sample = image.half(records + LAYER_SIZE * k + LAYER_SAMPLE) as usize;
                    if sample < count {
                        out.loops.entry(current.clone()).or_default().insert(sample);
                    }
                }
            }
        }
    }

    // a streamed file's switch: a table value compared with a constant before the call that opens the file
    for a in (base..image.end().saturating_sub(15)).step_by(4) {
        let x = image.word(a);
        // ldr r0, [rn, r0, lsl #2]
        if x & 0xFFF0_FFFF != 0xE790_0100 {
            continue;
        }
        let cmp = image.word(a + 4);
        if cmp & 0xFFFF_F000 != 0xE350_0000 {
            continue;
        }
        let limit = imm12(cmp) as usize;
        let set = image.word(a + 8);
        if set & 0x0FFF_F000 != 0x03A0_1000 {
            continue;
        }
        let (cond, value) = (set >> 28, imm12(set));
        let Some(callee) = image.call(a + 12) else { continue };
        let default = match image.evaluate(image.start_of(a).unwrap_or(a), a).0.get(&1) {
            Some(&Val::Const(v)) => v,
            _ => continue,
        };
        let opened = (callee..callee + 0x40).step_by(4).filter_map(|b| image.call(b)).find_map(|w| stream_sites.iter().find(|(s, _)| *s == w));
        let Some((_, path)) = opened else { continue };
        for k in 0..count_of(path) {
            let switch = match cond {
                LS if k <= limit => value,
                HI if k > limit => value,
                LS | HI => default,
                _ => continue,
            };
            if switch == 1 {
                out.loops.entry(path.clone()).or_default().insert(k);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotated_immediates_are_read() {
        assert_eq!(imm12(0x0000_0102), 0x8000_0000);
        assert_eq!(imm12(0x0000_0048), 0x48);
    }

    #[test]
    fn a_program_without_the_name_table_has_no_engine() {
        let decisions = locate(MAIN, &[0u8; 64], &[("data/a.bin".into(), 3)]);
        assert!(!decisions.found);
        assert!(decisions.loops.is_empty());
    }

    #[test]
    fn literal_loads_read_the_pool() {
        // ldr r1, [pc, #0] then the pool word two words later
        let mut code = vec![0u8; 16];
        code[0..4].copy_from_slice(&0xE59F_1000u32.to_le_bytes());
        code[8..12].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        let image = Image { base: MAIN, code: &code };
        assert_eq!(image.literal(MAIN), Some((1, 0x1234_5678)));
    }
}
