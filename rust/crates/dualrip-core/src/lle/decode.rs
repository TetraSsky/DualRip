//! Decodes ARM and Thumb instructions of the ARM7 program for the driver locator.

/// Condition field value of an unconditional instruction.
const AL: u32 = 14;

/// Instruction set of a code address, ARM or Thumb.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Arm,
    Thumb,
}

/// Instruction classes the driver locator distinguishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Other,
    Sub,
    Cmp,
    Add,
    Mov,
    Mul,
    Neg,
    Branch,
    Call,
    Ret,
    Bx,
    Push,
    Load,
    Store,
    Asr,
}

/// A decoded instruction, with the fields the driver locator reads.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Insn {
    /// Address of the instruction.
    pub(crate) addr: i64,
    /// Size in bytes.
    pub(crate) size: i64,
    /// Instruction class.
    pub(crate) kind: Kind,
    /// Condition field, AL when unconditional.
    pub(crate) cond: u32,
    /// Destination register, or -1 when there is none.
    pub(crate) rd: i32,
    /// Base or source register, or -1 when there is none.
    pub(crate) rn: i32,
    /// Immediate operand, when the instruction has one.
    pub(crate) imm: Option<i64>,
    /// Branch or call target, when known.
    pub(crate) target: Option<i64>,
    /// Access width in bytes of a load or store.
    pub(crate) width: u32,
    /// Encoding as read from the code.
    pub(crate) raw: u32,
}

impl Insn {
    /// Returns an unclassified instruction of the given size at addr.
    fn new(addr: i64, size: i64, raw: u32) -> Insn {
        Insn { addr, size, kind: Kind::Other, cond: AL, rd: -1, rn: -1, imm: None, target: None, width: 4, raw }
    }

    /// Returns true when the instruction is unconditional.
    pub(crate) fn always(&self) -> bool {
        self.cond == AL
    }
}

/// Returns the low bits of v read as a two's complement value.
fn signed(v: u32, bits: u32) -> i64 {
    let v = i64::from(v);
    if v & (1 << (bits - 1)) != 0 {
        v - (1 << bits)
    } else {
        v
    }
}

/// Returns the little-endian word at offset at, or None when it is out of range.
fn word(code: &[u8], at: i64) -> Option<u32> {
    let at = usize::try_from(at).ok()?;
    let b = code.get(at..at + 4)?;
    Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Returns the little-endian halfword at offset at, or None when it is out of range.
fn half(code: &[u8], at: i64) -> Option<u32> {
    let at = usize::try_from(at).ok()?;
    let b = code.get(at..at + 2)?;
    Some(u32::from(u16::from_le_bytes([b[0], b[1]])))
}

/// Returns the instruction at addr read as ARM, or None when the bytes are missing.
fn decode_arm(code: &[u8], addr: i64) -> Option<Insn> {
    let w = word(code, addr)?;
    let mut x = Insn::new(addr, 4, w);
    x.cond = w >> 28;
    let reg = |shift: u32| ((w >> shift) & 15) as i32;
    if w & 0x0E00_0000 == 0x0A00_0000 {
        x.kind = if w & 0x0100_0000 != 0 || x.cond == 0xF { Kind::Call } else { Kind::Branch };
        x.target = Some(addr + 8 + signed(w & 0xFF_FFFF, 24) * 4);
    } else if w & 0x0FFF_FFF0 == 0x012F_FF10 {
        x.kind = Kind::Bx;
        x.rn = (w & 15) as i32;
    } else if (w & 0x0E10_0000 == 0x0810_0000 && w & 0x8000 != 0) || w & 0x0FFF_FFFF == 0x049D_F004 {
        x.kind = Kind::Ret;
    } else if w & 0x0FFF_4000 == 0x092D_4000 {
        x.kind = Kind::Push;
    } else if w & 0x0FC0_00F0 == 0x0000_0090 {
        x.kind = Kind::Mul;
    } else if w & 0x0E00_0090 == 0x0000_0090 && w & 0x60 != 0 && w & 0x0040_0000 != 0 {
        x.kind = if w & 0x0010_0000 != 0 { Kind::Load } else { Kind::Store };
        x.rd = reg(12);
        x.rn = reg(16);
        let off = i64::from(((w >> 4) & 0xF0) | (w & 0xF));
        x.imm = Some(if w & 0x0080_0000 != 0 { off } else { -off });
        x.width = if matches!(w & 0x60, 0x20 | 0x60) { 2 } else { 1 };
    } else if w & 0x0C00_0000 == 0x0400_0000 && w & 0x0200_0000 == 0 {
        x.kind = if w & 0x0010_0000 != 0 { Kind::Load } else { Kind::Store };
        x.rd = reg(12);
        x.rn = reg(16);
        let off = i64::from(w & 0xFFF);
        x.imm = Some(if w & 0x0080_0000 != 0 { off } else { -off });
        x.width = if w & 0x0040_0000 != 0 { 1 } else { 4 };
    } else if w & 0x0C00_0000 == 0 {
        x.rd = reg(12);
        x.rn = reg(16);
        if w & 0x0200_0000 != 0 {
            x.imm = Some(i64::from((w & 0xFF).rotate_right(((w >> 8) & 0xF) * 2)));
        }
        x.kind = match (w >> 21) & 0xF {
            2 => Kind::Sub,
            3 if x.imm == Some(0) => Kind::Neg,
            4 => Kind::Add,
            10 => Kind::Cmp,
            13 => Kind::Mov,
            _ => Kind::Other,
        };
    }
    Some(x)
}

/// Returns the instruction at addr read as Thumb, or None when the bytes are missing.
fn decode_thumb(code: &[u8], addr: i64) -> Option<Insn> {
    let h = half(code, addr)?;
    let mut x = Insn::new(addr, 2, h);
    let low = |shift: u32| ((h >> shift) & 7) as i32;
    if h >> 11 == 0x1E {
        if let Some(h2) = half(code, addr + 2) {
            if matches!(h2 & 0xF800, 0xF800 | 0xE800) {
                x.size = 4;
                x.kind = Kind::Call;
                let mut target = addr + 4 + (signed(h & 0x7FF, 11) << 12) + i64::from((h2 & 0x7FF) << 1);
                if h2 & 0xF800 == 0xE800 {
                    target &= !3;
                }
                x.target = Some(target);
                return Some(x);
            }
        }
    }
    if h & 0xF000 == 0xD000 && (h >> 8) & 0xF < 0xE {
        x.kind = Kind::Branch;
        x.cond = (h >> 8) & 0xF;
        x.target = Some(addr + 4 + signed(h & 0xFF, 8) * 2);
    } else if h & 0xF800 == 0xE000 {
        x.kind = Kind::Branch;
        x.target = Some(addr + 4 + signed(h & 0x7FF, 11) * 2);
    } else if h & 0xFF87 == 0x4700 {
        x.kind = Kind::Bx;
        x.rn = ((h >> 3) & 15) as i32;
    } else if h & 0xFF00 == 0xBD00 {
        x.kind = Kind::Ret;
    } else if h & 0xFF00 == 0xB500 {
        x.kind = Kind::Push;
    } else if h & 0xFFC0 == 0x4340 {
        x.kind = Kind::Mul;
    } else if h & 0xFFC0 == 0x4240 {
        x.kind = Kind::Neg;
    } else if h & 0xE000 == 0x2000 {
        x.kind = [Kind::Mov, Kind::Cmp, Kind::Add, Kind::Sub][((h >> 11) & 3) as usize];
        x.rd = low(8);
        x.rn = x.rd;
        x.imm = Some(i64::from(h & 0xFF));
    } else if h & 0xFC00 == 0x1C00 {
        x.kind = if h & 0x200 != 0 { Kind::Sub } else { Kind::Add };
        x.rd = low(0);
        x.rn = low(3);
        x.imm = Some(i64::from((h >> 6) & 7));
    } else if h & 0xFC00 == 0x1800 {
        x.kind = if h & 0x200 != 0 { Kind::Sub } else { Kind::Add };
        x.rd = low(0);
        x.rn = low(3);
    } else if h & 0xFF00 == 0x4400 {
        x.kind = Kind::Add;
        x.rd = ((h & 7) | ((h >> 4) & 8)) as i32;
    } else if h & 0xF800 == 0x1000 {
        x.kind = Kind::Asr;
        x.rd = low(0);
        x.rn = low(3);
        x.imm = Some(i64::from((h >> 6) & 0x1F));
    } else if h & 0xE000 == 0x6000 || h & 0xF000 == 0x8000 {
        x.kind = if h & 0x800 != 0 { Kind::Load } else { Kind::Store };
        x.rd = low(0);
        x.rn = low(3);
        x.width = if h & 0xF000 == 0x8000 {
            2
        } else if h & 0x1000 != 0 {
            1
        } else {
            4
        };
        x.imm = Some(i64::from((h >> 6) & 0x1F) * i64::from(x.width));
    } else if h & 0xF000 == 0x9000 {
        x.kind = if h & 0x800 != 0 { Kind::Load } else { Kind::Store };
        x.rd = low(8);
        x.rn = 13;
        x.imm = Some(i64::from(h & 0xFF) * 4);
    }
    Some(x)
}

/// Returns the instruction at addr, or None when addr is out of bounds.
pub(crate) fn decode(code: &[u8], mode: Mode, addr: i64) -> Option<Insn> {
    if addr < 0 {
        return None;
    }
    match mode {
        Mode::Arm => decode_arm(code, addr),
        Mode::Thumb => decode_thumb(code, addr),
    }
}

/// Returns the branch targets of a switch table and its default target, or None when no table is found.
pub(crate) fn decode_table(code: &[u8], mode: Mode, win: &[Insn], lim: i64) -> Option<(Vec<i64>, Option<i64>)> {
    let first = win.first()?;
    if mode == Mode::Arm && first.raw & 0xFFFF_FFF0 == 0x908F_F100 {
        let mut out = Vec::new();
        for k in 0..=lim {
            let b = decode(code, Mode::Arm, first.addr + 8 + 4 * k)?;
            if b.kind != Kind::Branch || !b.always() {
                return None;
            }
            out.push(b.target?);
        }
        let default = decode(code, Mode::Arm, first.addr + 4).filter(|d| d.kind == Kind::Branch && d.always()).and_then(|d| d.target);
        return Some((out, default));
    }
    let mut default = None;
    let mut tbase = None;
    let mut entry = None;
    let mut is_signed = false;
    for y in win {
        if y.kind == Kind::Branch && default.is_none() && y.cond != 9 && (y.cond == 8 || y.cond == AL) {
            default = y.target;
        }
        match mode {
            Mode::Arm => {
                if y.raw & 0xFFFF_0FF0 == 0xE08F_0080 {
                    tbase = Some(y.addr + 8);
                } else if tbase.is_some() && y.raw & 0xFFF0_00F0 == 0xE1D0_00B0 {
                    entry = y.imm;
                } else if let (Some(base), Some(off)) = (tbase, entry) {
                    if y.raw & 0xFFFF_FFF0 == 0xE08F_F000 {
                        return Some((halfwords(code, base + off, lim, is_signed, y.addr + 8)?, default));
                    }
                }
            }
            Mode::Thumb => {
                if y.raw & 0xFF78 == 0x4478 {
                    tbase = Some(y.addr + 4);
                } else if tbase.is_some() && y.raw & 0xF800 == 0x8800 {
                    entry = y.imm;
                } else if y.kind == Kind::Asr && y.imm == Some(16) {
                    is_signed = true;
                } else if let (Some(base), Some(off)) = (tbase, entry) {
                    if y.raw & 0xFF87 == 0x4487 {
                        return Some((halfwords(code, base + off, lim, is_signed, y.addr + 4)?, default));
                    }
                }
            }
        }
    }
    None
}

/// Returns the branch targets of the halfword table at at, or None when the table runs past the code.
fn halfwords(code: &[u8], at: i64, lim: i64, is_signed: bool, pc: i64) -> Option<Vec<i64>> {
    let mut out = Vec::new();
    for k in 0..=lim {
        let h = half(code, at + 2 * k)?;
        out.push(pc + if is_signed { signed(h, 16) } else { i64::from(h) });
    }
    Some(out)
}

/// Condition suffixes indexed by the condition field.
const CC: [&str; 16] = ["eq", "ne", "hs", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "", ""];
/// Data processing mnemonics indexed by the opcode field.
const DP: [&str; 16] = ["and", "eor", "sub", "rsb", "add", "adc", "sbc", "rsc", "tst", "teq", "cmp", "cmn", "orr", "mov", "bic", "mvn"];
/// Shift mnemonics indexed by the shift type field.
const SH: [&str; 4] = ["lsl", "lsr", "asr", "ror"];
/// Block transfer suffixes indexed by the P and U bits.
const AM: [&str; 4] = ["da", "ia", "db", "ib"];

/// Returns the registers of a bit mask as comma separated names.
fn regs(w: u32) -> String {
    (0..16).filter(|i| w >> i & 1 != 0).map(|i| format!("r{i}")).collect::<Vec<_>>().join(",")
}

/// Returns the shape of a data processing second operand.
fn operand2(w: u32) -> String {
    if w >> 25 & 1 != 0 {
        return "#".into();
    }
    let (rm, kind) = (w & 15, SH[(w >> 5 & 3) as usize]);
    if w >> 4 & 1 != 0 {
        return format!("r{rm} {kind} r{}", w >> 8 & 15);
    }
    if w >> 7 & 31 == 0 {
        return if kind == "lsl" { format!("r{rm}") } else { format!("r{rm} {}", if kind == "ror" { "rrx" } else { kind }) };
    }
    format!("r{rm} {kind}#")
}

/// Returns the addressing shape of a single transfer with the given offset text.
fn address(w: u32, offset: &str) -> String {
    let (pre, back, rn) = (w >> 24 & 1 != 0, w >> 21 & 1 != 0, w >> 16 & 15);
    if pre {
        format!("[r{rn},{offset}]{}", if back { "!" } else { "" })
    } else {
        format!("[r{rn}],{offset}")
    }
}

/// Returns the shape of an ARM instruction, without its immediates.
pub fn arm_token(w: u32) -> String {
    let c = w >> 28;
    if c == 15 {
        return if w & 0x0E00_0000 == 0x0A00_0000 { "blx #".into() } else { format!("u{:02x}", w >> 20 & 0xFF) };
    }
    let cc = CC[c as usize];
    let op = w >> 25 & 7;
    let (rd, rn) = (w >> 12 & 15, w >> 16 & 15);
    if op == 5 {
        return format!("{}{cc} #", if w >> 24 & 1 != 0 { "bl" } else { "b" });
    }
    if op == 4 {
        let (load, back, pu) = (w >> 20 & 1 != 0, w >> 21 & 1 != 0, w >> 23 & 3);
        if rn == 13 && back && pu == if load { 1 } else { 2 } {
            return format!("{}{cc} {}", if load { "pop" } else { "push" }, regs(w & 0xFFFF));
        }
        return format!("{}{}{cc} r{rn}{},{}", if load { "ldm" } else { "stm" }, AM[pu as usize], if back { "!" } else { "" }, regs(w & 0xFFFF));
    }
    if op == 3 && w & 0x10 != 0 {
        return format!("media{:02x}.{}{cc} r{rd},r{rn},r{}", w >> 20 & 0x1F, w >> 5 & 7, w & 15);
    }
    if op == 2 || op == 3 {
        if w & 0x0FFF_0FFF == 0x049D_0004 {
            return format!("pop{cc} r{rd}");
        }
        if w & 0x0FFF_0FFF == 0x052D_0004 {
            return format!("push{cc} r{rd}");
        }
        let name = format!("{}{}", if w >> 20 & 1 != 0 { "ldr" } else { "str" }, if w >> 22 & 1 != 0 { "b" } else { "" });
        let off = if op == 2 { "#".to_string() } else { operand2(w & !0x0200_0000) };
        return format!("{name}{cc} r{rd},{}", address(w, &off));
    }
    if op == 6 {
        let (cp, load, back, pu) = (w >> 8 & 15, w >> 20 & 1 != 0, w >> 21 & 1 != 0, w >> 23 & 3);
        if cp != 10 && cp != 11 {
            return format!("{}{cc} p{cp}", if load { "ldc" } else { "stc" });
        }
        if rn == 13 && back && pu == if load { 1 } else { 2 } {
            return format!("{}{cc}.{cp}", if load { "vpop" } else { "vpush" });
        }
        if !back && (pu == 2 || pu == 3) {
            return format!("{}{cc}.{cp} [r{rn}]", if load { "vldr" } else { "vstr" });
        }
        return format!("{}{}{cc}.{cp} r{rn}", if load { "vldm" } else { "vstm" }, AM[pu as usize]);
    }
    if op == 7 {
        if w >> 24 & 1 != 0 {
            return format!("svc{cc} #");
        }
        let cp = w >> 8 & 15;
        if w & 0x10 == 0 {
            return format!("cdp{cc}.{:x}.{}.{cp}", w >> 20 & 0xB, w >> 6 & 1);
        }
        let name = if w >> 20 & 1 != 0 { "mrc" } else { "mcr" };
        if cp == 10 || cp == 11 {
            return format!("v{name}{cc}.{}.{cp} r{rd}", w >> 21 & 7);
        }
        return format!("{name}{cc} p{cp},c{rn},c{},{}", w & 15, w >> 5 & 7);
    }
    if op == 0 && w & 0x90 == 0x90 {
        if w & 0x60 == 0 {
            if w >> 24 & 1 != 0 {
                return format!("sync{:x}{cc} r{rd},r{rn},r{}", w >> 20 & 0xF, w & 15);
            }
            return format!("mul{:x}{cc} r{rn},r{rd},r{},r{}", w >> 20 & 0xF, w & 15, w >> 8 & 15);
        }
        let name = match (w >> 5 & 3, w >> 20 & 1) {
            (1, 0) => "strh",
            (1, _) => "ldrh",
            (2, 0) => "ldrd",
            (2, _) => "ldrsb",
            (_, 0) => "strd",
            _ => "ldrsh",
        };
        let off = if w >> 22 & 1 != 0 { "#".to_string() } else { format!("r{}", w & 15) };
        return format!("{name}{cc} r{rd},{}", address(w, &off));
    }
    if w & 0x0190_0000 == 0x0100_0000 {
        if op == 1 {
            return if w >> 21 & 1 != 0 { format!("msr{cc} #") } else { format!("{}{cc} r{rd},#", if w >> 22 & 1 != 0 { "movt" } else { "movw" }) };
        }
        if w & 0x0FFF_FFF0 == 0x012F_FF10 {
            return format!("bx{cc} r{}", w & 15);
        }
        if w & 0x0FFF_FFF0 == 0x012F_FF30 {
            return format!("blx{cc} r{}", w & 15);
        }
        return format!("misc{:02x}.{:x}{cc} r{rd},r{rn},r{}", w >> 20 & 0x1F, w >> 4 & 0xF, w & 15);
    }
    let opcode = w >> 21 & 15;
    let name = format!("{}{}{cc}", DP[opcode as usize], if w >> 20 & 1 != 0 && !(8..=11).contains(&opcode) { "s" } else { "" });
    if (8..=11).contains(&opcode) {
        return format!("{name} r{rn},{}", operand2(w));
    }
    if opcode == 13 || opcode == 15 {
        return format!("{name} r{rd},{}", operand2(w));
    }
    format!("{name} r{rd},r{rn},{}", operand2(w))
}

/// Returns the register an ARM instruction shows first, or None.
pub fn arm_first_reg(w: u32) -> Option<u32> {
    if w >> 28 == 15 {
        return None;
    }
    let op = w >> 25 & 7;
    let (rd, rn) = (w >> 12 & 15, w >> 16 & 15);
    match op {
        // block transfers name their base register first
        4 => return if rn == 13 && w >> 21 & 1 != 0 { None } else { Some(rn) },
        5 | 6 => return None,
        // a move from the floating point unit
        7 => return (w >> 24 & 1 == 0 && w & 0x10 != 0 && w >> 20 & 1 != 0 && matches!(w >> 8 & 15, 10 | 11)).then_some(rd),
        3 if w & 0x10 != 0 => return Some(rd),
        2 | 3 => return (w >> 20 & 1 != 0 && w & 0x0FFF_0FFF != 0x049D_0004).then_some(rd),
        _ => {}
    }
    if op == 0 && w & 0x90 == 0x90 {
        if w & 0x60 == 0 {
            if w >> 24 & 1 != 0 {
                // swap and load exclusive, not store exclusive
                return if w >> 23 & 1 != 0 && w >> 20 & 1 == 0 { None } else { Some(rd) };
            }
            // short multiplies name their destination in bits 16-19, long ones their low word in bits 12-15
            return Some(if w >> 23 & 1 == 0 && (w >> 21 & 7) != 2 { rn } else { rd });
        }
        return (w >> 20 & 1 != 0 || (w >> 5 & 3) == 2).then_some(rd);
    }
    if w & 0x0190_0000 == 0x0100_0000 {
        if op == 1 {
            return if w >> 21 & 1 != 0 { None } else { Some(rd) };
        }
        if w & 0x0FFF_FFF0 == 0x012F_FF10 || w & 0x0FFF_FFF0 == 0x012F_FF30 {
            return None;
        }
        if w & 0x90 == 0x80 {
            return Some(rn); // signed halfword multiplies
        }
        if w >> 21 & 1 != 0 && w & 0xF0 == 0 {
            return None; // msr
        }
        return Some(rd);
    }
    match w >> 21 & 15 {
        8 | 10 => None,
        9 | 11 => Some(rn),
        _ => Some(rd),
    }
}

/// Returns the immediate operand of an ARM instruction, or None.
pub fn arm_imm(w: u32) -> Option<u32> {
    let op = w >> 25 & 7;
    if w >> 28 == 15 || matches!(op, 4 | 5 | 7) {
        return None;
    }
    match op {
        1 => {
            if w & 0x0190_0000 == 0x0100_0000 {
                return if w >> 21 & 1 != 0 { None } else { Some((w >> 4 & 0xF000) | (w & 0xFFF)) };
            }
            Some((w & 0xFF).rotate_right((w >> 8 & 0xF) * 2))
        }
        2 => Some(w & 0xFFF),
        6 => Some((w & 0xFF) * 4),
        0 if w & 0x90 == 0x90 => (w & 0x60 != 0 && w >> 22 & 1 != 0).then_some((w >> 4 & 0xF0) | (w & 0xF)),
        _ => (w & 0x10 == 0 && w >> 7 & 31 != 0 && (op == 0 || op == 3)).then_some(w >> 7 & 31),
    }
}
