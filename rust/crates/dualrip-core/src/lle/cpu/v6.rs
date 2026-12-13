//! ARMv5TE and ARMv6 instruction handlers of the ARM11.

use super::{err, ror, Bus, Cpu, CpuResult};
use crate::lle::vfp::{Op, Un};

/// Returns v read as a signed word.
fn s32(v: u32) -> i64 {
    i64::from(v as i32)
}

/// Returns the low halfword of v read as signed.
fn s16(v: u32) -> i64 {
    i64::from(v as u16 as i16)
}

/// Returns the low byte of v read as signed.
fn s8(v: u32) -> i64 {
    i64::from(v as u8 as i8)
}

/// Returns v clamped to lo and hi, and whether it was clamped.
fn sat(v: i64, lo: i64, hi: i64) -> (i64, bool) {
    if v < lo {
        (lo, true)
    } else if v > hi {
        (hi, true)
    } else {
        (v, false)
    }
}

/// Returns the result of an ARMv6 parallel add or subtract, with its GE bits when the operation sets them.
fn parallel(op1: u32, op2: u32, a: u32, b: u32) -> (u32, Option<u32>) {
    let signed = matches!(op1, 1..=3);
    let kind = op1 & 3; // 1 modulo, 2 saturating, 3 halving
    let (n, size, sums): (usize, u32, Vec<i64>) = if op2 == 4 || op2 == 7 {
        let lane = |v: u32, i: u32| if signed { s8(v >> (8 * i)) } else { i64::from((v >> (8 * i)) & 0xFF) };
        (4, 8, (0..4).map(|i| if op2 == 4 { lane(a, i) + lane(b, i) } else { lane(a, i) - lane(b, i) }).collect())
    } else {
        let (al, ah, bl, bh) = if signed {
            (s16(a), s16(a >> 16), s16(b), s16(b >> 16))
        } else {
            (i64::from(a & 0xFFFF), i64::from(a >> 16), i64::from(b & 0xFFFF), i64::from(b >> 16))
        };
        let sums = match op2 {
            0 => vec![al + bl, ah + bh],
            1 => vec![al - bh, ah + bl],
            2 => vec![al + bh, ah - bl],
            _ => vec![al - bl, ah - bh],
        };
        (2, 16, sums)
    };
    let mut res = 0u32;
    let mut ge = 0u32;
    for (i, &x) in sums.iter().enumerate() {
        let v = match kind {
            1 => {
                let g = if signed {
                    x >= 0
                } else if op2 == 4 || op2 == 0 || (op2 == 1 && i == 1) || (op2 == 2 && i == 0) {
                    x >= 1 << size
                } else {
                    x >= 0
                };
                if g {
                    ge |= ((1 << (4 / n)) - 1) << (i * 4 / n);
                }
                x
            }
            2 => {
                let (lo, hi) = if signed { (-(1i64 << (size - 1)), (1i64 << (size - 1)) - 1) } else { (0, (1i64 << size) - 1) };
                x.clamp(lo, hi)
            }
            _ => x >> 1,
        };
        res |= ((v as u32) & ((1u32 << size) - 1)) << (i as u32 * size);
    }
    (res, if kind == 1 { Some(ge) } else { None })
}

impl Cpu {
    /// Runs an unconditional instruction and returns the next address, or an error when it is undefined.
    pub(super) fn arm_uncond(&mut self, ins: u32, pc: u32) -> CpuResult<u32> {
        if ins & 0xFE00_0000 == 0xFA00_0000 {
            // BLX to Thumb
            let off = (((ins & 0xFF_FFFF) << 8) as i32 >> 6) as u32;
            let target = pc.wrapping_add(8).wrapping_add(off).wrapping_add(((ins >> 24) & 1) * 2);
            self.r[14] = pc.wrapping_add(4);
            self.thumb = true;
            return Ok(target);
        }
        if ins & 0xFD70_F000 == 0xF550_F000 || ins & 0xFFF1_FE20 == 0xF100_0000 {
            return Ok(pc.wrapping_add(4)); // PLD, CPS as a no-op in user mode
        }
        if ins == 0xF57F_F01F {
            self.excl = None; // CLREX
            return Ok(pc.wrapping_add(4));
        }
        err(format!("undefined {ins:#010x} at {pc:#x}"))
    }

    /// Loads size bytes at a, sets the exclusive monitor and returns the value.
    fn ldrex<B: Bus>(&mut self, bus: &mut B, size: u32, a: u32) -> CpuResult<u64> {
        let v = match size {
            4 => u64::from(bus.ld32(a)?),
            2 => u64::from(bus.ld16(a)?),
            1 => u64::from(bus.ld8(a)?),
            _ => u64::from(bus.ld32(a)?) | (u64::from(bus.ld32(a.wrapping_add(4))?) << 32),
        };
        self.excl = Some((a, size, v));
        Ok(v)
    }

    /// Stores when the monitor still holds this address, and returns 0 on success or 1 otherwise.
    fn strex<B: Bus>(&mut self, bus: &mut B, size: u32, a: u32, v: u64) -> CpuResult<u32> {
        let ex = self.excl.take();
        let Some((at, sz, old)) = ex else { return Ok(1) };
        if at != a || sz != size {
            return Ok(1);
        }
        if self.ldrex(bus, size, a)? != old {
            self.excl = None;
            return Ok(1);
        }
        self.excl = None;
        match size {
            8 => {
                bus.st32(a, v as u32)?;
                bus.st32(a.wrapping_add(4), (v >> 32) as u32)?;
            }
            4 => bus.st32(a, v as u32)?,
            2 => bus.st16(a, (v as u32) & 0xFFFF)?,
            _ => bus.st8(a, (v as u32) & 0xFF)?,
        }
        Ok(0)
    }

    /// Runs an ARMv5TE or ARMv6 instruction and returns the next address, or None when ins is not one of them.
    pub(super) fn arm_v6_misc<B: Bus>(&mut self, bus: &mut B, ins: u32, pc: u32) -> Option<CpuResult<u32>> {
        let next = pc.wrapping_add(4);
        let r = |cpu: &Cpu, i: u32| cpu.r[i as usize];
        if ins & 0x0FFF_0FF0 == 0x016F_0F10 {
            // CLZ
            self.r[((ins >> 12) & 0xF) as usize] = r(self, ins & 0xF).leading_zeros();
            return Some(Ok(next));
        }
        if ins & 0x0F90_0FF0 == 0x0100_0050 {
            // QADD QSUB QDADD QDSUB
            let (op, n, d, m) = ((ins >> 21) & 3, (ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xF);
            let a = s32(r(self, m));
            let mut b = s32(r(self, n));
            if op & 2 != 0 {
                let (v, q) = sat(2 * b, -0x8000_0000, 0x7FFF_FFFF);
                b = v;
                if q {
                    self.q = true;
                }
            }
            let (v, q) = sat(if op & 1 != 0 { a - b } else { a + b }, -0x8000_0000, 0x7FFF_FFFF);
            if q {
                self.q = true;
            }
            self.r[d as usize] = v as u32;
            return Some(Ok(next));
        }
        if ins & 0x0F90_0090 == 0x0100_0080 {
            // SMLAxy SMLAWy SMULWy SMLALxy SMULxy
            let (op, d, a_, s_, m) = ((ins >> 21) & 3, (ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF);
            let (x, y) = ((ins >> 5) & 1, (ins >> 6) & 1);
            let hn = if x != 0 { s16(r(self, m) >> 16) } else { s16(r(self, m)) };
            let hm = if y != 0 { s16(r(self, s_) >> 16) } else { s16(r(self, s_)) };
            match op {
                0 => {
                    let v = hn * hm + s32(r(self, a_));
                    self.r[d as usize] = v as u32;
                    if v != s32(v as u32) {
                        self.q = true;
                    }
                }
                1 => {
                    let mut v = (s32(r(self, m)) * hm) >> 16;
                    if x == 0 {
                        v += s32(r(self, a_));
                        if v != s32(v as u32) {
                            self.q = true;
                        }
                    }
                    self.r[d as usize] = v as u32;
                }
                2 => {
                    let acc = (u64::from(r(self, d)) << 32) | u64::from(r(self, a_));
                    let v = acc.wrapping_add((hn * hm) as u64);
                    self.r[a_ as usize] = v as u32;
                    self.r[d as usize] = (v >> 32) as u32;
                }
                _ => self.r[d as usize] = (hn * hm) as u32,
            }
            return Some(Ok(next));
        }
        if ins & 0x0FF0_00F0 == 0x0040_0090 {
            // UMAAL
            let (hi, lo, s_, m) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF);
            let v = u64::from(r(self, m)) * u64::from(r(self, s_)) + u64::from(r(self, hi)) + u64::from(r(self, lo));
            self.r[lo as usize] = v as u32;
            self.r[hi as usize] = (v >> 32) as u32;
            return Some(Ok(next));
        }
        if ins & 0x0F80_0FF0 == 0x0180_0F90 {
            // LDREX and STREX families
            let (kind, n, d, m) = ((ins >> 21) & 3, (ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xF);
            let size = [4, 8, 1, 2][kind as usize];
            let a = r(self, n);
            let got = if (ins >> 20) & 1 != 0 {
                self.ldrex(bus, size, a).map(|v| {
                    self.r[d as usize] = v as u32;
                    if size == 8 {
                        self.r[(d as usize + 1) & 15] = (v >> 32) as u32;
                    }
                })
            } else {
                let v = if size == 8 { u64::from(r(self, m)) | (u64::from(self.r[(m as usize + 1) & 15]) << 32) } else { u64::from(r(self, m)) };
                self.strex(bus, size, a, v).map(|res| self.r[d as usize] = res)
            };
            return Some(got.map(|_| next));
        }
        if ins & 0x0FF0_00F0 == 0x0120_0070 {
            return Some(err(format!("breakpoint at {pc:#x}")));
        }
        None
    }

    /// Runs an ARMv6 media instruction and returns the next address.
    pub(super) fn arm_media(&mut self, ins: u32, pc: u32) -> CpuResult<u32> {
        let next = pc.wrapping_add(4);
        let (n, d, m) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xF);
        let rn = self.r[n as usize];
        let rm = self.r[m as usize];
        let undefined = || err(format!("undefined media {ins:#010x} at {pc:#x}"));
        if ins & 0x0F80_0010 == 0x0600_0010 {
            // parallel add and subtract
            let (op1, op2) = ((ins >> 20) & 7, (ins >> 5) & 7);
            if op1 == 0 || op1 == 4 || op2 == 5 || op2 == 6 {
                return err(format!("undefined at {pc:#x}"));
            }
            let (res, ge) = parallel(op1, op2, rn, rm);
            if let Some(g) = ge {
                self.ge = g;
            }
            self.r[d as usize] = res;
            return Ok(next);
        }
        if ins & 0x0FF0_0030 == 0x0680_0010 {
            // PKHBT PKHTB
            let imm = (ins >> 7) & 0x1F;
            self.r[d as usize] = if ins & 0x40 != 0 {
                let sh = (s32(rm) >> if imm == 0 { 32 } else { imm }) as u32 & 0xFFFF;
                (rn & 0xFFFF_0000) | sh
            } else {
                (rn & 0xFFFF) | (rm.wrapping_shl(imm) & 0xFFFF_0000)
            };
            return Ok(next);
        }
        if ins & 0x0FA0_0030 == 0x06A0_0010 {
            // SSAT USAT
            let (sat_imm, imm, asr) = ((ins >> 16) & 0x1F, (ins >> 7) & 0x1F, (ins >> 6) & 1);
            let src = if asr != 0 { s32(rm) >> if imm == 0 { 32 } else { imm } } else { s32(rm.wrapping_shl(imm)) };
            let (lo, hi) = if ins & (1 << 22) != 0 { (0, (1i64 << sat_imm) - 1) } else { (-(1i64 << sat_imm), (1i64 << sat_imm) - 1) };
            let (v, q) = sat(src, lo, hi);
            if q {
                self.q = true;
            }
            self.r[d as usize] = v as u32;
            return Ok(next);
        }
        if ins & 0x0FB0_0FF0 == 0x06A0_0F30 {
            // SSAT16 USAT16
            let sat_imm = (ins >> 16) & 0xF;
            let (lo, hi) = if ins & (1 << 22) != 0 { (0, (1i64 << sat_imm) - 1) } else { (-(1i64 << sat_imm), (1i64 << sat_imm) - 1) };
            let (a, q1) = sat(s16(rm), lo, hi);
            let (b, q2) = sat(s16(rm >> 16), lo, hi);
            if q1 || q2 {
                self.q = true;
            }
            self.r[d as usize] = (a as u32 & 0xFFFF) | ((b as u32 & 0xFFFF) << 16);
            return Ok(next);
        }
        if ins & 0x0F80_03F0 == 0x0680_0070 {
            // extend, with add
            let (op, rot) = ((ins >> 20) & 7, ((ins >> 10) & 3) * 8);
            let v = ror(rm, rot);
            if op == 0 || op == 4 {
                // SXTB16 SXTAB16 UXTB16 UXTAB16
                let (mut l, mut h) = if op == 0 { (s8(v) as u32 & 0xFFFF, s8(v >> 16) as u32 & 0xFFFF) } else { (v & 0xFF, (v >> 16) & 0xFF) };
                if n != 15 {
                    l = l.wrapping_add(rn) & 0xFFFF;
                    h = h.wrapping_add(rn >> 16) & 0xFFFF;
                }
                self.r[d as usize] = l | (h << 16);
                return Ok(next);
            }
            let ext = match op {
                2 => s8(v) as u32,
                3 => s16(v) as u32,
                6 => v & 0xFF,
                7 => v & 0xFFFF,
                _ => return err(format!("undefined at {pc:#x}")),
            };
            self.r[d as usize] = if n != 15 { rn.wrapping_add(ext) } else { ext };
            return Ok(next);
        }
        if ins & 0x0FF0_0FF0 == 0x0680_0FB0 {
            // SEL
            let mut k = 0u32;
            for i in 0..4 {
                if self.ge & (1 << i) != 0 {
                    k |= 0xFF << (8 * i);
                }
            }
            self.r[d as usize] = (rn & k) | (rm & !k);
            return Ok(next);
        }
        if ins & 0x0FFF_0FF0 == 0x06BF_0F30 {
            self.r[d as usize] = rm.swap_bytes(); // REV
            return Ok(next);
        }
        if ins & 0x0FFF_0FF0 == 0x06BF_0FB0 {
            self.r[d as usize] = ((rm & 0x00FF_00FF) << 8) | ((rm >> 8) & 0x00FF_00FF); // REV16
            return Ok(next);
        }
        if ins & 0x0FFF_0FF0 == 0x06FF_0FB0 {
            // REVSH
            let h = ((rm & 0xFF) << 8) | ((rm >> 8) & 0xFF);
            self.r[d as usize] = if rm & 0x80 != 0 { h | 0xFFFF_0000 } else { h };
            return Ok(next);
        }
        if ins & 0x0F80_0010 == 0x0700_0010 {
            // signed multiplies, the destination in bits 16-19
            let (op1, op2) = ((ins >> 20) & 7, (ins >> 5) & 7);
            let (dd, a_, mm, nn) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF);
            let (rnn, rmm, ra, rd) = (self.r[nn as usize], self.r[mm as usize], self.r[a_ as usize], self.r[dd as usize]);
            let sw = if op2 & 1 != 0 { ror(rmm, 16) } else { rmm };
            let p1 = s16(rnn) * s16(sw);
            let p2 = s16(rnn >> 16) * s16(sw >> 16);
            if op1 == 0 && op2 < 4 {
                let mut v = if op2 < 2 { p1 + p2 } else { p1 - p2 };
                if a_ != 15 {
                    v += s32(ra);
                }
                self.r[dd as usize] = v as u32;
                if v != s32(v as u32) {
                    self.q = true;
                }
                return Ok(next);
            }
            if op1 == 4 && op2 < 4 {
                let comb = if op2 < 2 { p1 + p2 } else { p1 - p2 };
                let v = ((u64::from(rd) << 32) | u64::from(ra)).wrapping_add(comb as u64);
                self.r[a_ as usize] = v as u32;
                self.r[dd as usize] = (v >> 32) as u32;
                return Ok(next);
            }
            if op1 == 5 && matches!(op2, 0 | 1 | 6 | 7) {
                let rnd: i128 = if op2 & 1 != 0 { 0x8000_0000 } else { 0 };
                let prod = i128::from(s32(rnn)) * i128::from(s32(rmm));
                let acc = if op2 >= 6 {
                    (i128::from(s32(ra)) << 32) - prod
                } else if a_ != 15 {
                    (i128::from(s32(ra)) << 32) + prod
                } else {
                    prod
                };
                self.r[dd as usize] = ((acc + rnd) >> 32) as u32;
                return Ok(next);
            }
            return undefined();
        }
        if ins & 0x0FF0_00F0 == 0x0780_0010 {
            // USAD8 USADA8
            let (dd, a_, mm, nn) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF);
            let (x, y) = (self.r[nn as usize], self.r[mm as usize]);
            let mut v: u32 = (0..4).map(|i| (((x >> (8 * i)) & 0xFF) as i32 - ((y >> (8 * i)) & 0xFF) as i32).unsigned_abs()).sum();
            if a_ != 15 {
                v = v.wrapping_add(self.r[a_ as usize]);
            }
            self.r[dd as usize] = v;
            return Ok(next);
        }
        undefined()
    }

    /// MRC, MCR, and VFP data processing and register transfers.
    pub(super) fn arm_coproc(&mut self, ins: u32, pc: u32) -> CpuResult<u32> {
        let next = pc.wrapping_add(4);
        let cp = (ins >> 8) & 0xF;
        let t = ((ins >> 12) & 0xF) as usize;
        if ins & 0x10 != 0 {
            let (opc1, load, crn, opc2, crm) = ((ins >> 21) & 7, (ins >> 20) & 1 != 0, (ins >> 16) & 0xF, (ins >> 5) & 7, ins & 0xF);
            if cp == 15 {
                if load {
                    if t == 15 || (crn, opc1, crm, opc2) != (13, 0, 0, 3) {
                        return err(format!("mrc p15 c{crn} {opc1} c{crm} {opc2} at {pc:#x}"));
                    }
                    self.r[t] = self.tls;
                    return Ok(next);
                }
                if crn == 7 {
                    return Ok(next); // barriers and cache maintenance
                }
                return err(format!("mcr p15 c{crn} {opc1} c{crm} {opc2} at {pc:#x}"));
            }
            if cp == 10 && opc1 == 7 {
                // VMRS VMSR
                if load {
                    if t == 15 {
                        let f = self.vfp.fpscr;
                        self.n = f >> 31 != 0;
                        self.z = (f >> 30) & 1 != 0;
                        self.c = (f >> 29) & 1 != 0;
                        self.v = (f >> 28) & 1 != 0;
                        return Ok(next);
                    }
                    self.r[t] = match crn {
                        1 => self.vfp.fpscr,
                        8 => self.vfp.fpexc,
                        0 => 0x4101_20B4, // FPSID of the ARM11 MPCore VFP
                        _ => return err(format!("vmrs {crn} at {pc:#x}")),
                    };
                    return Ok(next);
                }
                match crn {
                    1 => self.vfp.fpscr = self.r[t],
                    8 => self.vfp.fpexc = self.r[t],
                    _ => return err(format!("vmsr {crn} at {pc:#x}")),
                }
                return Ok(next);
            }
            if cp == 10 && opc1 == 0 {
                // vmov between a core and a single register
                let s = ((crn << 1) | ((ins >> 7) & 1)) as usize;
                if load {
                    self.r[t] = self.vfp.w[s];
                } else {
                    self.vfp.w[s] = self.r[t];
                }
                return Ok(next);
            }
            if cp == 11 && opc1 & 6 == 0 {
                // vmov between a core register and half a double
                let w = (2 * (crn | (((ins >> 7) & 1) << 4)) + (opc1 & 1)) as usize;
                if load {
                    self.r[t] = self.vfp.w[w];
                } else {
                    self.vfp.w[w] = self.r[t];
                }
                return Ok(next);
            }
            return err(format!("coprocessor transfer {ins:#010x} at {pc:#x}"));
        }
        if cp != 10 && cp != 11 {
            return err(format!("cdp at {pc:#x}"));
        }
        let dbl = cp == 11;
        let (dbit, nbit, mbit) = ((ins >> 22) & 1, (ins >> 7) & 1, (ins >> 5) & 1);
        let (vd, vn, vm) = ((ins >> 12) & 0xF, (ins >> 16) & 0xF, ins & 0xF);
        let (d, n, m) =
            if dbl { (vd | (dbit << 4), vn | (nbit << 4), vm | (mbit << 4)) } else { ((vd << 1) | dbit, (vn << 1) | nbit, (vm << 1) | mbit) };
        let (d, n, m) = (d as usize, n as usize, m as usize);
        let o = (((ins >> 23) & 1) << 2) | ((ins >> 20) & 3);
        let op = (ins >> 6) & 1;
        let vfp_err = || err(format!("vfp {ins:#010x} at {pc:#x}"));
        if o <= 4 {
            let name = match (o, op) {
                (0, 0) => Op::Mla,
                (0, 1) => Op::Mls,
                (1, 0) => Op::Nmls,
                (1, 1) => Op::Nmla,
                (2, 0) => Op::Mul,
                (2, 1) => Op::Nmul,
                (3, 0) => Op::Add,
                (3, 1) => Op::Sub,
                (4, 0) => Op::Div,
                _ => return vfp_err(),
            };
            if !self.vfp.dp(name, dbl, d, n, m) {
                return err(format!("VFP short vectors at {pc:#x}"));
            }
            return Ok(next);
        }
        if o != 7 || (ins >> 6) & 1 == 0 {
            return vfp_err();
        }
        let (opc2, e) = (vn, (ins >> 7) & 1 != 0);
        match opc2 {
            0 => self.vfp.un(if e { Un::Abs } else { Un::Mov }, dbl, d, m),
            1 => self.vfp.un(if e { Un::Sqrt } else { Un::Neg }, dbl, d, m),
            4 | 5 => self.vfp.cmp(dbl, d, if opc2 == 5 { None } else { Some(m) }),
            7 if e => {
                // between single and double
                let dd = if dbl { (vd << 1) | dbit } else { vd | (dbit << 4) };
                self.vfp.cvt_sd(dd as usize, m, !dbl);
            }
            8 => self.vfp.cvt_from_int(d, dbl, ((vm << 1) | mbit) as usize, e),
            12 | 13 => self.vfp.cvt_to_int(((vd << 1) | dbit) as usize, dbl, m, opc2 == 13, e),
            _ => return vfp_err(),
        }
        Ok(next)
    }

    /// VFP loads, stores and transfers of two core registers.
    pub(super) fn arm_coproc_mem<B: Bus>(&mut self, bus: &mut B, ins: u32, pc: u32) -> CpuResult<u32> {
        let next = pc.wrapping_add(4);
        let cp = (ins >> 8) & 0xF;
        if cp != 10 && cp != 11 {
            return err(format!("coprocessor memory at {pc:#x}"));
        }
        let dbl = cp == 11;
        let (p, u, dbit, w, load) = ((ins >> 24) & 1 != 0, (ins >> 23) & 1 != 0, (ins >> 22) & 1, (ins >> 21) & 1 != 0, (ins >> 20) & 1 != 0);
        let (n, vd, imm) = ((ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xFF);
        if ins & 0x0FE0_0000 == 0x0C40_0000 {
            // vmov of two core registers
            let (t, t2, vm, mb) = (vd as usize, n as usize, ins & 0xF, (ins >> 5) & 1);
            let at = if dbl { 2 * (vm | (mb << 4)) } else { (vm << 1) | mb } as usize;
            if load {
                self.r[t] = self.vfp.w[at & 31];
                self.r[t2] = self.vfp.w[(at + 1) & 31];
            } else {
                self.vfp.w[at & 31] = self.r[t];
                self.vfp.w[(at + 1) & 31] = self.r[t2];
            }
            return Ok(next);
        }
        let first = if dbl { 2 * (vd | (dbit << 4)) } else { (vd << 1) | dbit } as usize;
        let base = if n == 15 { pc.wrapping_add(8) & !3 } else { self.r[n as usize] };
        let (a, words) = if p && !w {
            // VLDR VSTR
            (if u { base.wrapping_add(imm * 4) } else { base.wrapping_sub(imm * 4) }, if dbl { 2 } else { 1 })
        } else if (!p && u) || (p && !u && w) {
            // VLDM VSTM
            let a = if p { base.wrapping_sub(imm * 4) } else { base };
            if w {
                self.r[n as usize] = if u { a.wrapping_add(imm * 4) } else { a };
            }
            (a, imm)
        } else {
            return err(format!("vfp memory form at {pc:#x}"));
        };
        for i in 0..words as usize {
            let at = a.wrapping_add(4 * i as u32);
            if load {
                self.vfp.w[(first + i) & 31] = bus.ld32(at)?;
            } else {
                bus.st32(at, self.vfp.w[(first + i) & 31])?;
            }
        }
        Ok(next)
    }

    /// Returns the next address for a Thumb instruction added by ARMv6 (extends, byte reversals, CPS), or None for any other.
    pub(super) fn thumb_v6(&mut self, ins: u32, next: u32) -> Option<u32> {
        if !self.v6 {
            return None;
        }
        let (op, m, d) = ((ins >> 6) & 3, ((ins >> 3) & 7) as usize, (ins & 7) as usize);
        if ins >> 8 == 0xB2 {
            let v = self.r[m];
            self.r[d] = match op {
                0 => s16(v) as u32,
                1 => s8(v) as u32,
                2 => v & 0xFFFF,
                _ => v & 0xFF,
            };
            return Some(next);
        }
        if ins >> 8 == 0xBA && op != 2 {
            let v = self.r[m];
            self.r[d] = match op {
                0 => v.swap_bytes(),
                1 => ((v & 0x00FF_00FF) << 8) | ((v >> 8) & 0x00FF_00FF),
                _ => {
                    let h = ((v & 0xFF) << 8) | ((v >> 8) & 0xFF);
                    if h & 0x8000 != 0 {
                        h | 0xFFFF_0000
                    } else {
                        h
                    }
                }
            };
            return Some(next);
        }
        if ins & 0xFFE8 == 0xB660 {
            return Some(next); // CPS
        }
        None
    }
}
