//! ARM interpreter for the ARMv4T and ARMv6K cores.

use std::fmt;

use super::vfp::Vfp;

mod v6;

/// Why the processor stopped, as a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CpuError(pub String);

impl fmt::Display for CpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CpuError {}

/// Result of a processor operation.
pub type CpuResult<T> = Result<T, CpuError>;

/// What the processor reads, writes and calls.
pub trait Bus {
    /// Returns the word at address a.
    fn ld32(&mut self, a: u32) -> CpuResult<u32>;
    /// Returns the halfword at address a.
    fn ld16(&mut self, a: u32) -> CpuResult<u32>;
    /// Returns the byte at address a.
    fn ld8(&mut self, a: u32) -> CpuResult<u32>;
    /// Stores the word v at address a.
    fn st32(&mut self, a: u32, v: u32) -> CpuResult<()>;
    /// Stores the low halfword of v at address a.
    fn st16(&mut self, a: u32, v: u32) -> CpuResult<()>;
    /// Stores the low byte of v at address a.
    fn st8(&mut self, a: u32, v: u32) -> CpuResult<()>;
    /// A BIOS call, which may change r0 to r3.
    fn swi(&mut self, n: u32, r: &mut [u32; 16]) -> CpuResult<()>;
    /// Returns the address to continue at instead of running pc, or None.
    fn hook(&mut self, _pc: u32, _r: &mut [u32; 16], _thumb: &mut bool) -> Option<u32> {
        None
    }
}

/// Returns an error with the message msg.
fn err<T>(msg: String) -> CpuResult<T> {
    Err(CpuError(msg))
}

/// Registers, flags and state of an ARM core.
#[derive(Clone, Debug)]
pub struct Cpu {
    /// General purpose registers r0 to r15.
    pub r: [u32; 16],
    /// Negative flag.
    pub n: bool,
    /// Zero flag.
    pub z: bool,
    /// Carry flag.
    pub c: bool,
    /// Overflow flag.
    pub v: bool,
    /// True when the processor executes Thumb code.
    pub thumb: bool,
    /// Mode and interrupt mask bits of the status register.
    pub ctrl: u32,
    /// Whether ARMv6 instructions are enabled.
    pub v6: bool,
    /// Saturation flag.
    pub q: bool,
    /// Greater-or-equal flags of the parallel instructions.
    pub ge: u32,
    /// CP15 c13 user read-only thread register.
    pub tls: u32,
    /// Exclusive monitor address, size and loaded value.
    pub excl: Option<(u32, u32, u64)>,
    /// Floating point unit state.
    pub vfp: Vfp,
}

impl Default for Cpu {
    fn default() -> Self {
        Cpu {
            r: [0; 16],
            n: false,
            z: false,
            c: false,
            v: false,
            thumb: false,
            ctrl: 0xDF,
            v6: false,
            q: false,
            ge: 0,
            tls: 0,
            excl: None,
            vfp: Vfp::default(),
        }
    }
}

/// Returns v rotated right by s, with s taken modulo 32.
fn ror(v: u32, s: u32) -> u32 {
    v.rotate_right(s & 31)
}

impl Cpu {
    /// Returns an ARM11 core in user mode.
    pub fn arm11() -> Cpu {
        Cpu { v6: true, ctrl: 0x10, ..Cpu::default() }
    }

    /// Returns the program status register.
    pub fn cpsr(&self) -> u32 {
        (u32::from(self.n) << 31)
            | (u32::from(self.z) << 30)
            | (u32::from(self.c) << 29)
            | (u32::from(self.v) << 28)
            | (u32::from(self.q) << 27)
            | (self.ge << 16)
            | (u32::from(self.thumb) << 5)
            | self.ctrl
    }

    /// Sets the flags, Thumb state and control bits from the program status register value v.
    pub fn set_cpsr(&mut self, v: u32) {
        self.n = v >> 31 & 1 != 0;
        self.z = v >> 30 & 1 != 0;
        self.c = v >> 29 & 1 != 0;
        self.v = v >> 28 & 1 != 0;
        self.q = v >> 27 & 1 != 0;
        self.ge = (v >> 16) & 0xF;
        self.thumb = v >> 5 & 1 != 0;
        self.ctrl = v & 0xDF;
    }

    /// Runs the instruction at pc and returns the next address.
    pub fn step<B: Bus>(&mut self, bus: &mut B, pc: u32) -> CpuResult<u32> {
        if self.thumb {
            self.thumb_step(bus, pc)
        } else {
            self.arm_step(bus, pc)
        }
    }

    /// Returns the address a load into pc goes to, switching to Thumb on bit 0 on ARMv6.
    fn load_pc(&mut self, t: u32) -> u32 {
        if self.v6 && t & 1 != 0 {
            self.thumb = true;
            return t & !1;
        }
        t & !3
    }

    /// Returns true when condition code c passes for the current flags.
    fn cond(&self, c: u32) -> bool {
        match c {
            0 => self.z,
            1 => !self.z,
            2 => self.c,
            3 => !self.c,
            4 => self.n,
            5 => !self.n,
            6 => self.v,
            7 => !self.v,
            8 => self.c && !self.z,
            9 => !self.c || self.z,
            10 => self.n == self.v,
            11 => self.n != self.v,
            12 => !self.z && self.n == self.v,
            13 => self.z || self.n != self.v,
            14 => true,
            _ => false,
        }
    }

    /// Runs from pc until pc reaches until, returning the instruction count, or an error when the budget is spent.
    pub fn run<B: Bus>(&mut self, bus: &mut B, pc: u32, until: u32, budget: u64) -> CpuResult<u64> {
        let mut pc = pc;
        if pc & 1 != 0 {
            self.thumb = true;
            pc &= !1;
        }
        let mut done = 0u64;
        while pc != until {
            if let Some(to) = bus.hook(pc, &mut self.r, &mut self.thumb) {
                pc = to;
                continue;
            }
            pc = if self.thumb { self.thumb_step(bus, pc)? } else { self.arm_step(bus, pc)? };
            done += 1;
            if done > budget {
                return err(format!("instruction budget spent at {pc:#x}"));
            }
        }
        Ok(done)
    }

    /// Sets the N and Z flags from res.
    fn set_nz(&mut self, res: u32) {
        self.n = res >> 31 != 0;
        self.z = res == 0;
    }

    /// Returns the result and carry of an immediate shift of v by s.
    fn shift_imm(&self, kind: u32, v: u32, s: u32) -> (u32, bool) {
        match (kind, s) {
            (0, 0) => (v, self.c),
            (0, s) => (v << s, (v >> (32 - s)) & 1 != 0),
            (1, 0) => (0, v >> 31 != 0),
            (1, s) => (v >> s, (v >> (s - 1)) & 1 != 0),
            (2, 0) => (if v >> 31 != 0 { u32::MAX } else { 0 }, v >> 31 != 0),
            (2, s) => (((v as i32) >> s) as u32, (v >> (s - 1)) & 1 != 0),
            (_, 0) => ((u32::from(self.c) << 31) | (v >> 1), v & 1 != 0),
            (_, s) => (ror(v, s), (v >> (s - 1)) & 1 != 0),
        }
    }

    /// Returns the result and carry of a register shift of v by s.
    fn shift_reg(&self, kind: u32, v: u32, s: u32) -> (u32, bool) {
        if s == 0 {
            return (v, self.c);
        }
        match kind {
            0 => {
                if s < 32 {
                    (v << s, (v >> (32 - s)) & 1 != 0)
                } else if s == 32 {
                    (0, v & 1 != 0)
                } else {
                    (0, false)
                }
            }
            1 => {
                if s < 32 {
                    (v >> s, (v >> (s - 1)) & 1 != 0)
                } else if s == 32 {
                    (0, v >> 31 != 0)
                } else {
                    (0, false)
                }
            }
            2 => {
                if s < 32 {
                    (((v as i32) >> s) as u32, (v >> (s - 1)) & 1 != 0)
                } else {
                    (if v >> 31 != 0 { u32::MAX } else { 0 }, v >> 31 != 0)
                }
            }
            _ => {
                let s = s & 31;
                if s == 0 {
                    (v, v >> 31 != 0)
                } else {
                    (ror(v, s), (v >> (s - 1)) & 1 != 0)
                }
            }
        }
    }

    /// Returns the result of ALU operation op, or None for the compare and test operations.
    fn alu(&mut self, op: u32, a: u32, b: u32, s: bool, carry: bool) -> Option<u32> {
        let sub = |a: u32, b: u32, cin: u32| -> (u32, bool, bool) {
            let wide = i64::from(a) - i64::from(b) - 1 + i64::from(cin);
            let res = wide as u32;
            (res, wide >= 0, ((a ^ b) & (a ^ res)) >> 31 != 0)
        };
        let add = |a: u32, b: u32, cin: u32| -> (u32, bool, bool) {
            let wide = u64::from(a) + u64::from(b) + u64::from(cin);
            let res = wide as u32;
            (res, wide >> 32 != 0, ((a ^ res) & (b ^ res)) >> 31 != 0)
        };
        let logical = |cpu: &mut Cpu, res: u32| {
            if s {
                cpu.set_nz(res);
                cpu.c = carry;
            }
            res
        };
        let arith = |cpu: &mut Cpu, (res, c, v): (u32, bool, bool)| {
            if s {
                cpu.set_nz(res);
                cpu.c = c;
                cpu.v = v;
            }
            res
        };
        let cin = u32::from(self.c);
        match op {
            0 => Some(logical(self, a & b)),
            1 => Some(logical(self, a ^ b)),
            2 => Some(arith(self, sub(a, b, 1))),
            3 => Some(arith(self, sub(b, a, 1))),
            4 => Some(arith(self, add(a, b, 0))),
            5 => Some(arith(self, add(a, b, cin))),
            6 => Some(arith(self, sub(a, b, cin))),
            7 => Some(arith(self, sub(b, a, cin))),
            8 => {
                logical(self, a & b);
                None
            }
            9 => {
                logical(self, a ^ b);
                None
            }
            10 => {
                arith(self, sub(a, b, 1));
                None
            }
            11 => {
                arith(self, add(a, b, 0));
                None
            }
            12 => Some(logical(self, a | b)),
            13 => Some(logical(self, b)),
            14 => Some(logical(self, a & !b)),
            _ => Some(logical(self, !b)),
        }
    }

    /// Writes the fields of v selected by mask to the status register, ignoring SPSR writes.
    fn msr(&mut self, v: u32, mask: u32, spsr: bool) -> CpuResult<()> {
        if spsr {
            return Ok(());
        }
        if mask & 8 != 0 {
            self.n = v >> 31 & 1 != 0;
            self.z = v >> 30 & 1 != 0;
            self.c = v >> 29 & 1 != 0;
            self.v = v >> 28 & 1 != 0;
            if self.v6 {
                self.q = v >> 27 & 1 != 0;
            }
        }
        if mask & 4 != 0 && self.v6 {
            self.ge = (v >> 16) & 0xF;
        }
        if mask & 1 != 0 {
            if self.v6 && self.ctrl & 0x1F == 0x10 {
                return Ok(()); // user mode cannot change its control bits
            }
            if v & 0x1F != self.ctrl & 0x1F {
                return err(format!("mode change to {:#x}", v & 0x1F));
            }
            self.ctrl = v & 0xDF;
        }
        Ok(())
    }

    /// Returns the word at a, rotated as ARMv4T does for an unaligned address.
    fn ldw<B: Bus>(&self, bus: &mut B, a: u32) -> CpuResult<u32> {
        if self.v6 {
            return bus.ld32(a);
        }
        Ok(ror(bus.ld32(a & !3)?, (a & 3) * 8))
    }

    /// Returns the halfword at a, rotated as ARMv4T does for an odd address.
    fn ldh<B: Bus>(&self, bus: &mut B, a: u32) -> CpuResult<u32> {
        if self.v6 {
            return bus.ld16(a);
        }
        let v = bus.ld16(a & !1)?;
        Ok(if a & 1 != 0 { ror(v, 8) } else { v })
    }

    /// Returns the sign extended byte at a.
    fn ldsb<B: Bus>(bus: &mut B, a: u32) -> CpuResult<u32> {
        Ok(bus.ld8(a)? as u8 as i8 as i32 as u32)
    }

    /// Returns the sign extended halfword at a.
    fn ldsh<B: Bus>(&self, bus: &mut B, a: u32) -> CpuResult<u32> {
        if a & 1 != 0 && !self.v6 {
            return Self::ldsb(bus, a);
        }
        Ok(bus.ld16(a)? as u16 as i16 as i32 as u32)
    }

    /// Returns register n, with pc plus extra when n is r15.
    fn reg(&self, n: u32, pc: u32, extra: u32) -> u32 {
        if n == 15 {
            pc.wrapping_add(extra)
        } else {
            self.r[n as usize]
        }
    }

    /// Runs the ARM instruction at pc and returns the next address.
    fn arm_step<B: Bus>(&mut self, bus: &mut B, pc: u32) -> CpuResult<u32> {
        let ins = bus.ld32(pc)?;
        let next = pc.wrapping_add(4);
        if self.v6 && ins >> 28 == 0xF {
            return self.arm_uncond(ins, pc);
        }
        if !self.cond(ins >> 28) {
            return Ok(next);
        }
        let top = (ins >> 25) & 7;
        if ins & 0x0FFF_FFF0 == 0x012F_FF10 {
            let t = self.reg(ins & 0xF, pc, 8);
            if t & 1 != 0 {
                self.thumb = true;
                return Ok(t & !1);
            }
            return Ok(t & !3);
        }
        if self.v6 && ins & 0x0FFF_FFF0 == 0x012F_FF30 {
            let t = self.reg(ins & 0xF, pc, 8);
            self.r[14] = next;
            if t & 1 != 0 {
                self.thumb = true;
                return Ok(t & !1);
            }
            return Ok(t & !3);
        }
        match top {
            5 => {
                let off = (((ins & 0xFF_FFFF) << 8) as i32 >> 6) as u32;
                if ins & (1 << 24) != 0 {
                    self.r[14] = next;
                }
                Ok(pc.wrapping_add(8).wrapping_add(off))
            }
            7 => {
                if ins & (1 << 24) != 0 {
                    self.r[15] = next;
                    let mut r = self.r;
                    bus.swi(if self.v6 { ins & 0xFF } else { (ins >> 16) & 0xFF }, &mut r)?;
                    self.r = r;
                    Ok(next)
                } else if self.v6 {
                    self.arm_coproc(ins, pc)
                } else {
                    err(format!("coprocessor at {pc:#x}"))
                }
            }
            6 if self.v6 => self.arm_coproc_mem(bus, ins, pc),
            6 => err(format!("coprocessor at {pc:#x}")),
            4 => self.arm_block(bus, ins, pc),
            2 | 3 => {
                if top == 3 && ins & 0x10 != 0 {
                    if self.v6 {
                        return self.arm_media(ins, pc);
                    }
                    return err(format!("undefined at {pc:#x}"));
                }
                self.arm_single(bus, ins, pc)
            }
            _ => {
                if top == 0 {
                    if self.v6 {
                        if let Some(got) = self.arm_v6_misc(bus, ins, pc) {
                            return got;
                        }
                    }
                    if ins & 0x0FC0_00F0 == 0x0000_0090 {
                        return self.arm_mul(ins, next);
                    }
                    if ins & 0x0F80_00F0 == 0x0080_0090 {
                        return self.arm_mull(ins, next);
                    }
                    if ins & 0x0FB0_0FF0 == 0x0100_0090 {
                        let (n, d, m) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xF);
                        let a = self.r[n as usize];
                        let src = self.r[m as usize];
                        let t = if ins & (1 << 22) != 0 {
                            let t = bus.ld8(a)?;
                            bus.st8(a, src)?;
                            t
                        } else {
                            let t = self.ldw(bus, a)?;
                            bus.st32(a & !3, src)?;
                            t
                        };
                        if d == 15 {
                            return Ok(t & !3);
                        }
                        self.r[d as usize] = t;
                        return Ok(next);
                    }
                    if ins & 0x0E00_0090 == 0x0000_0090 && ins & 0x60 != 0 {
                        return self.arm_half(bus, ins, pc);
                    }
                }
                if ins & 0x0FBF_0FFF == 0x010F_0000 {
                    self.r[((ins >> 12) & 0xF) as usize] = self.cpsr();
                    return Ok(next);
                }
                if ins & 0x0DB0_F000 == 0x0120_F000 {
                    let mask = (ins >> 16) & 0xF;
                    let v = if ins & (1 << 25) != 0 { ror(ins & 0xFF, ((ins >> 8) & 0xF) * 2) } else { self.r[(ins & 0xF) as usize] };
                    self.msr(v, mask, ins & (1 << 22) != 0)?;
                    return Ok(next);
                }
                self.arm_dp(ins, pc)
            }
        }
    }

    /// Runs a data processing instruction and returns the next address.
    fn arm_dp(&mut self, ins: u32, pc: u32) -> CpuResult<u32> {
        let op = (ins >> 21) & 0xF;
        let s = ins & (1 << 20) != 0;
        let (n, d) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF);
        let (b, carry, extra) = if ins & (1 << 25) != 0 {
            let rot = ((ins >> 8) & 0xF) * 2;
            let v = ror(ins & 0xFF, rot);
            (v, if rot != 0 { v >> 31 != 0 } else { self.c }, 8)
        } else if ins & 0x10 != 0 {
            let rm = self.reg(ins & 0xF, pc, 12);
            let amount = self.r[((ins >> 8) & 0xF) as usize] & 0xFF;
            let (v, c) = self.shift_reg((ins >> 5) & 3, rm, amount);
            (v, c, 12)
        } else {
            let rm = self.reg(ins & 0xF, pc, 8);
            let (v, c) = self.shift_imm((ins >> 5) & 3, rm, (ins >> 7) & 0x1F);
            (v, c, 8)
        };
        let a = self.reg(n, pc, extra);
        match self.alu(op, a, b, s, carry) {
            Some(res) if d == 15 => {
                if s {
                    return err(format!("exception return at {pc:#x}"));
                }
                Ok(res & !3)
            }
            Some(res) => {
                self.r[d as usize] = res;
                Ok(pc.wrapping_add(4))
            }
            None => Ok(pc.wrapping_add(4)),
        }
    }

    /// Runs a multiply instruction and returns the next address.
    fn arm_mul(&mut self, ins: u32, next: u32) -> CpuResult<u32> {
        let (d, n, s, m) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF);
        let mut res = self.r[m as usize].wrapping_mul(self.r[s as usize]);
        if ins & (1 << 21) != 0 {
            res = res.wrapping_add(self.r[n as usize]);
        }
        self.r[d as usize] = res;
        if ins & (1 << 20) != 0 {
            self.set_nz(res);
        }
        Ok(next)
    }

    /// Runs a long multiply instruction and returns the next address.
    fn arm_mull(&mut self, ins: u32, next: u32) -> CpuResult<u32> {
        let (hi, lo, s, m) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF);
        let (rm, rs) = (self.r[m as usize], self.r[s as usize]);
        let mut x = if ins & (1 << 22) != 0 { (i64::from(rm as i32) * i64::from(rs as i32)) as u64 } else { u64::from(rm) * u64::from(rs) };
        if ins & (1 << 21) != 0 {
            x = x.wrapping_add((u64::from(self.r[hi as usize]) << 32) | u64::from(self.r[lo as usize]));
        }
        self.r[lo as usize] = x as u32;
        self.r[hi as usize] = (x >> 32) as u32;
        if ins & (1 << 20) != 0 {
            self.n = x >> 63 != 0;
            self.z = x == 0;
        }
        Ok(next)
    }

    /// Runs a word or byte transfer and returns the next address.
    fn arm_single<B: Bus>(&mut self, bus: &mut B, ins: u32, pc: u32) -> CpuResult<u32> {
        let (p, u, byte, w, load) = (ins >> 24 & 1 != 0, ins >> 23 & 1 != 0, ins >> 22 & 1 != 0, ins >> 21 & 1 != 0, ins >> 20 & 1 != 0);
        let (n, d) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF);
        let off = if ins & (1 << 25) != 0 {
            let rm = self.reg(ins & 0xF, pc, 8);
            self.shift_imm((ins >> 5) & 3, rm, (ins >> 7) & 0x1F).0
        } else {
            ins & 0xFFF
        };
        let base = self.reg(n, pc, 8);
        let moved = if u { base.wrapping_add(off) } else { base.wrapping_sub(off) };
        let a = if p { moved } else { base };
        let wb = !p || w;
        if load {
            let t = if byte { bus.ld8(a)? } else { self.ldw(bus, a)? };
            if wb {
                self.r[n as usize] = moved;
            }
            if d == 15 {
                return Ok(self.load_pc(t));
            }
            self.r[d as usize] = t;
        } else {
            let val = self.reg(d, pc, if self.v6 { 8 } else { 12 });
            if byte {
                bus.st8(a, val)?;
            } else {
                bus.st32(if self.v6 { a } else { a & !3 }, val)?;
            }
            if wb {
                self.r[n as usize] = moved;
            }
        }
        Ok(pc.wrapping_add(4))
    }

    /// Runs a halfword, signed or doubleword transfer and returns the next address.
    fn arm_half<B: Bus>(&mut self, bus: &mut B, ins: u32, pc: u32) -> CpuResult<u32> {
        let (p, u, imm, w, load) = (ins >> 24 & 1 != 0, ins >> 23 & 1 != 0, ins >> 22 & 1 != 0, ins >> 21 & 1 != 0, ins >> 20 & 1 != 0);
        let (n, d, sh) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 5) & 3);
        let off = if imm { ((ins >> 4) & 0xF0) | (ins & 0xF) } else { self.r[(ins & 0xF) as usize] };
        let base = self.reg(n, pc, 8);
        let moved = if u { base.wrapping_add(off) } else { base.wrapping_sub(off) };
        let a = if p { moved } else { base };
        let wb = !p || w;
        if self.v6 && !load && sh >= 2 {
            // LDRD and STRD
            if sh == 2 {
                let (t, u2) = (bus.ld32(a)?, bus.ld32(a.wrapping_add(4))?);
                if wb {
                    self.r[n as usize] = moved;
                }
                self.r[d as usize] = t;
                self.r[(d as usize + 1) & 15] = u2;
            } else {
                bus.st32(a, self.r[d as usize])?;
                bus.st32(a.wrapping_add(4), self.r[(d as usize + 1) & 15])?;
                if wb {
                    self.r[n as usize] = moved;
                }
            }
            return Ok(pc.wrapping_add(4));
        }
        if load {
            let t = match sh {
                1 => self.ldh(bus, a)?,
                2 => Self::ldsb(bus, a)?,
                _ => self.ldsh(bus, a)?,
            };
            if wb {
                self.r[n as usize] = moved;
            }
            if d == 15 {
                return Ok(t & !3);
            }
            self.r[d as usize] = t;
        } else {
            if sh != 1 {
                return err(format!("doubleword at {pc:#x}"));
            }
            let val = self.reg(d, pc, if self.v6 { 8 } else { 12 });
            bus.st16(if self.v6 { a } else { a & !1 }, val & 0xFFFF)?;
            if wb {
                self.r[n as usize] = moved;
            }
        }
        Ok(pc.wrapping_add(4))
    }

    /// Runs a block transfer and returns the next address.
    fn arm_block<B: Bus>(&mut self, bus: &mut B, ins: u32, pc: u32) -> CpuResult<u32> {
        let (p, u, user, w, load) = (ins >> 24 & 1 != 0, ins >> 23 & 1 != 0, ins >> 22 & 1 != 0, ins >> 21 & 1 != 0, ins >> 20 & 1 != 0);
        let n = (ins >> 16) & 0xF;
        let list = ins & 0xFFFF;
        if list == 0 || user {
            return err(format!("block transfer form at {pc:#x}"));
        }
        let k = list.count_ones();
        let b = self.r[n as usize];
        let start = match (p, u) {
            (false, true) => b,
            (true, true) => b.wrapping_add(4),
            (false, false) => b.wrapping_sub(4 * k).wrapping_add(4),
            (true, false) => b.wrapping_sub(4 * k),
        } & !3;
        let mut new_pc = None;
        let mut i = 0;
        for reg in 0..16u32 {
            if list & (1 << reg) == 0 {
                continue;
            }
            let at = start.wrapping_add(4 * i);
            i += 1;
            if load {
                let v = bus.ld32(at)?;
                if reg == 15 {
                    new_pc = Some(v);
                } else {
                    self.r[reg as usize] = v;
                }
            } else {
                let v = if reg == 15 {
                    pc.wrapping_add(if self.v6 { 8 } else { 12 })
                } else if reg == n {
                    b
                } else {
                    self.r[reg as usize]
                };
                bus.st32(at, v)?;
            }
        }
        if w && !(load && list & (1 << n) != 0) {
            self.r[n as usize] = if u { b.wrapping_add(4 * k) } else { b.wrapping_sub(4 * k) };
        }
        Ok(match new_pc {
            Some(t) => self.load_pc(t),
            None => pc.wrapping_add(4),
        })
    }

    /// Runs the Thumb instruction at pc and returns the next address.
    fn thumb_step<B: Bus>(&mut self, bus: &mut B, pc: u32) -> CpuResult<u32> {
        let ins = bus.ld16(pc)?;
        let next = pc.wrapping_add(2);
        let hi = ins >> 11;
        let lo = |x: u32| (x & 7) as usize;
        if hi < 3 {
            let (res, c) = self.shift_imm(hi, self.r[lo(ins >> 3)], (ins >> 6) & 0x1F);
            self.r[lo(ins)] = res;
            self.set_nz(res);
            self.c = c;
            return Ok(next);
        }
        if hi == 3 {
            let x = (ins >> 6) & 7;
            let b = if ins & 0x400 != 0 { x } else { self.r[x as usize] };
            let a = self.r[lo(ins >> 3)];
            let res = self.alu(if ins & 0x200 != 0 { 2 } else { 4 }, a, b, true, self.c).unwrap_or(0);
            self.r[lo(ins)] = res;
            return Ok(next);
        }
        if hi < 8 {
            let op = (ins >> 11) & 3;
            let d = lo(ins >> 8);
            let alu = [13, 10, 4, 2][op as usize];
            if let Some(res) = self.alu(alu, self.r[d], ins & 0xFF, true, self.c) {
                self.r[d] = res;
            }
            return Ok(next);
        }
        if ins >> 10 == 0x10 {
            let op = (ins >> 6) & 0xF;
            let (s, d) = (lo(ins >> 3), lo(ins));
            let (a, b) = (self.r[d], self.r[s]);
            match op {
                2 | 3 | 4 | 7 => {
                    let kind = match op {
                        2 => 0,
                        3 => 1,
                        4 => 2,
                        _ => 3,
                    };
                    let (res, c) = self.shift_reg(kind, a, b & 0xFF);
                    self.r[d] = res;
                    self.set_nz(res);
                    self.c = c;
                }
                9 => {
                    self.r[d] = self.alu(3, b, 0, true, self.c).unwrap_or(0);
                }
                13 => {
                    let res = a.wrapping_mul(b);
                    self.r[d] = res;
                    self.set_nz(res);
                }
                _ => {
                    if let Some(res) = self.alu(op, a, b, true, self.c) {
                        self.r[d] = res;
                    }
                }
            }
            return Ok(next);
        }
        if ins >> 10 == 0x11 {
            let op = (ins >> 8) & 3;
            let d = (ins & 7) | ((ins >> 4) & 8);
            let s = (ins >> 3) & 0xF;
            let src = self.reg(s, pc, 4);
            if op == 3 {
                if self.v6 && ins & 0x80 != 0 {
                    self.r[14] = next | 1; // BLX
                }
                if src & 1 == 0 {
                    self.thumb = false;
                    return Ok(src & !3);
                }
                return Ok(src & !1);
            }
            let dst = self.reg(d, pc, 4);
            match op {
                1 => {
                    self.alu(10, dst, src, true, self.c);
                    Ok(next)
                }
                _ => {
                    let res = if op == 0 { dst.wrapping_add(src) } else { src };
                    if d == 15 {
                        return Ok(res & !1);
                    }
                    self.r[d as usize] = res;
                    Ok(next)
                }
            }
        } else if hi == 9 {
            let a = (pc.wrapping_add(4) & !3).wrapping_add((ins & 0xFF) * 4);
            self.r[lo(ins >> 8)] = bus.ld32(a)?;
            Ok(next)
        } else if ins >> 12 == 5 {
            let (op, m, n, d) = ((ins >> 9) & 7, lo(ins >> 6), lo(ins >> 3), lo(ins));
            let a = self.r[n].wrapping_add(self.r[m]);
            match op {
                0 => bus.st32(if self.v6 { a } else { a & !3 }, self.r[d])?,
                1 => bus.st16(if self.v6 { a } else { a & !1 }, self.r[d] & 0xFFFF)?,
                2 => bus.st8(a, self.r[d] & 0xFF)?,
                3 => self.r[d] = Self::ldsb(bus, a)?,
                4 => self.r[d] = self.ldw(bus, a)?,
                5 => self.r[d] = self.ldh(bus, a)?,
                6 => self.r[d] = bus.ld8(a)?,
                _ => self.r[d] = self.ldsh(bus, a)?,
            }
            Ok(next)
        } else if ins >> 13 == 3 {
            let byte = ins & 0x1000 != 0;
            let imm = (ins >> 6) & 0x1F;
            let a = self.r[lo(ins >> 3)].wrapping_add(if byte { imm } else { imm * 4 });
            let d = lo(ins);
            if ins & 0x800 != 0 {
                self.r[d] = if byte { bus.ld8(a)? } else { self.ldw(bus, a)? };
            } else if byte {
                bus.st8(a, self.r[d] & 0xFF)?;
            } else {
                bus.st32(if self.v6 { a } else { a & !3 }, self.r[d])?;
            }
            Ok(next)
        } else if ins >> 12 == 8 {
            let a = self.r[lo(ins >> 3)].wrapping_add(((ins >> 6) & 0x1F) * 2);
            let d = lo(ins);
            if ins & 0x800 != 0 {
                self.r[d] = self.ldh(bus, a)?;
            } else {
                bus.st16(if self.v6 { a } else { a & !1 }, self.r[d] & 0xFFFF)?;
            }
            Ok(next)
        } else if ins >> 12 == 9 {
            let a = self.r[13].wrapping_add((ins & 0xFF) * 4);
            let d = lo(ins >> 8);
            if ins & 0x800 != 0 {
                self.r[d] = self.ldw(bus, a)?;
            } else {
                bus.st32(if self.v6 { a } else { a & !3 }, self.r[d])?;
            }
            Ok(next)
        } else if ins >> 12 == 10 {
            let imm = (ins & 0xFF) * 4;
            self.r[lo(ins >> 8)] = if ins & 0x800 != 0 { self.r[13].wrapping_add(imm) } else { (pc.wrapping_add(4) & !3).wrapping_add(imm) };
            Ok(next)
        } else if ins >> 8 == 0xB0 {
            let imm = (ins & 0x7F) * 4;
            self.r[13] = if ins & 0x80 != 0 { self.r[13].wrapping_sub(imm) } else { self.r[13].wrapping_add(imm) };
            Ok(next)
        } else if let Some(got) = self.thumb_v6(ins, next) {
            Ok(got)
        } else if ins >> 12 == 0xB && (ins >> 9) & 3 == 2 {
            let list = ins & 0xFF;
            if ins & 0x800 != 0 {
                let mut a = self.r[13];
                let mut new_pc = None;
                for reg in 0..8 {
                    if list & (1 << reg) != 0 {
                        self.r[reg] = bus.ld32(a)?;
                        a = a.wrapping_add(4);
                    }
                }
                if ins & 0x100 != 0 {
                    let t = bus.ld32(a)?;
                    new_pc = Some(if self.v6 && t & 1 == 0 {
                        self.thumb = false;
                        t & !3
                    } else {
                        t & !1
                    });
                    a = a.wrapping_add(4);
                }
                self.r[13] = a;
                Ok(new_pc.unwrap_or(next))
            } else {
                let k = list.count_ones() + u32::from(ins & 0x100 != 0);
                let base = self.r[13].wrapping_sub(4 * k);
                let mut a = base;
                for reg in 0..8 {
                    if list & (1 << reg) != 0 {
                        bus.st32(a, self.r[reg])?;
                        a = a.wrapping_add(4);
                    }
                }
                if ins & 0x100 != 0 {
                    bus.st32(a, self.r[14])?;
                }
                self.r[13] = base;
                Ok(next)
            }
        } else if ins >> 12 == 0xC {
            let n = lo(ins >> 8);
            let list = ins & 0xFF;
            if list == 0 {
                return err(format!("empty list at {pc:#x}"));
            }
            let mut a = self.r[n] & !3;
            for reg in 0..8 {
                if list & (1 << reg) == 0 {
                    continue;
                }
                if ins & 0x800 != 0 {
                    self.r[reg] = bus.ld32(a)?;
                } else {
                    bus.st32(a, self.r[reg])?;
                }
                a = a.wrapping_add(4);
            }
            if !(ins & 0x800 != 0 && list & (1 << n) != 0) {
                self.r[n] = a;
            }
            Ok(next)
        } else if ins >> 12 == 0xD {
            let cond = (ins >> 8) & 0xF;
            if cond == 0xF {
                self.r[15] = next;
                let mut r = self.r;
                bus.swi(ins & 0xFF, &mut r)?;
                self.r = r;
                return Ok(next);
            }
            if cond == 0xE {
                return err(format!("undefined at {pc:#x}"));
            }
            if self.cond(cond) {
                let off = ((ins & 0xFF) as u8 as i8 as i32 * 2) as u32;
                return Ok(pc.wrapping_add(4).wrapping_add(off));
            }
            Ok(next)
        } else if hi == 0x1C {
            let off = ((((ins & 0x7FF) << 21) as i32) >> 20) as u32;
            Ok(pc.wrapping_add(4).wrapping_add(off))
        } else if hi == 0x1E {
            let off = ((((ins & 0x7FF) << 21) as i32) >> 9) as u32;
            self.r[14] = pc.wrapping_add(4).wrapping_add(off);
            Ok(next)
        } else if hi == 0x1F {
            let t = self.r[14].wrapping_add((ins & 0x7FF) << 1);
            self.r[14] = next | 1;
            Ok(t & !1)
        } else if self.v6 && hi == 0x1D && ins & 1 == 0 {
            // BLX, second half: to ARM
            let t = self.r[14].wrapping_add((ins & 0x7FF) << 1) & !3;
            self.r[14] = next | 1;
            self.thumb = false;
            Ok(t)
        } else {
            err(format!("undefined thumb {ins:#06x} at {pc:#x}"))
        }
    }
}
