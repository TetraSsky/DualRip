//! Decodes ARM and Thumb instructions into the operations the code reader follows.
//!
//! As on the processor, bit 0 of a code address marks Thumb code: an instruction read at an odd address is Thumb.

/// Condition field value of an unconditional instruction.
pub const AL: u8 = 14;
/// Register number of the stack pointer.
pub const SP: u8 = 13;
/// Register number of the link register.
pub const LR: u8 = 14;
/// Register number of the program counter.
pub const PC: u8 = 15;

/// Shift applied to a register operand.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shift {
    /// Logical shift left.
    Lsl,
    /// Logical shift right.
    Lsr,
    /// Arithmetic shift right.
    Asr,
    /// Rotate right.
    Ror,
}

/// Amount of a shift: an immediate, or the low byte of a register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Amount {
    /// Fixed number of bits.
    Imm(u32),
    /// Number of bits held by a register.
    Reg(u8),
}

/// Second operand of a data processing instruction, or the offset of a transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Operand {
    /// Immediate value.
    Imm(u32),
    /// Register, shifted.
    Reg(u8, Shift, Amount),
}

/// Data processing operation, numbered as in the opcode field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Alu {
    /// Bitwise and.
    And,
    /// Bitwise exclusive or.
    Eor,
    /// Subtraction.
    Sub,
    /// Reverse subtraction.
    Rsb,
    /// Addition.
    Add,
    /// Addition with carry.
    Adc,
    /// Subtraction with carry.
    Sbc,
    /// Reverse subtraction with carry.
    Rsc,
    /// Bit test.
    Tst,
    /// Equality test.
    Teq,
    /// Comparison.
    Cmp,
    /// Comparison with the negated operand.
    Cmn,
    /// Bitwise or.
    Orr,
    /// Move.
    Mov,
    /// Bit clear.
    Bic,
    /// Move of the complement.
    Mvn,
}

/// Data processing operations by opcode field.
const ALU: [Alu; 16] = [
    Alu::And,
    Alu::Eor,
    Alu::Sub,
    Alu::Rsb,
    Alu::Add,
    Alu::Adc,
    Alu::Sbc,
    Alu::Rsc,
    Alu::Tst,
    Alu::Teq,
    Alu::Cmp,
    Alu::Cmn,
    Alu::Orr,
    Alu::Mov,
    Alu::Bic,
    Alu::Mvn,
];

/// What an instruction does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Branch to a fixed target, with link for a call.
    Branch {
        /// Target address.
        target: u32,
        /// True for a call.
        link: bool,
    },
    /// Branch to the address held by a register, with link for a call.
    BranchReg {
        /// Register holding the target.
        rm: u8,
        /// True for a call.
        link: bool,
    },
    /// Data processing.
    Data {
        /// Operation.
        alu: Alu,
        /// True when the flags are set.
        flags: bool,
        /// Destination register.
        rd: u8,
        /// First operand register.
        rn: u8,
        /// Second operand.
        op2: Operand,
    },
    /// Multiplication, with an accumulator for a multiply-add.
    Mul {
        /// Destination register.
        rd: u8,
        /// First factor.
        rm: u8,
        /// Second factor.
        rs: u8,
        /// Register added to the product.
        acc: Option<u8>,
    },
    /// Load or store of one value.
    Transfer {
        /// True for a load.
        load: bool,
        /// Bytes moved.
        width: u8,
        /// True when a load sign-extends.
        signed: bool,
        /// Register loaded or stored.
        rd: u8,
        /// Base register.
        rn: u8,
        /// Offset from the base.
        offset: Operand,
        /// True when the offset is subtracted.
        down: bool,
        /// True when the offset applies before the access.
        pre: bool,
        /// True when the base is written back.
        back: bool,
    },
    /// Load or store of several registers.
    Block {
        /// True for a load.
        load: bool,
        /// Base register.
        rn: u8,
        /// Registers moved, as a bit mask.
        regs: u16,
        /// True when the address moves before each access.
        pre: bool,
        /// True when addresses go up.
        up: bool,
        /// True when the base is written back.
        back: bool,
    },
    /// Anything else, with the register it may write.
    Other {
        /// Register written, when the instruction has a destination.
        rd: Option<u8>,
    },
}

/// A decoded instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Insn {
    /// Address of the instruction, with bit 0 set for Thumb.
    pub addr: u32,
    /// Address of the next instruction, with bit 0 set for Thumb.
    pub next: u32,
    /// Value the instruction reads from the program counter.
    pub pc: u32,
    /// Condition field.
    pub cond: u8,
    /// What it does.
    pub op: Op,
}

/// Returns the low bits of v read as a two's complement value.
fn signed(v: u32, bits: u32) -> i32 {
    ((v << (32 - bits)) as i32) >> (32 - bits)
}

/// Returns the register operand encoded in the low twelve bits of w.
fn shifted(w: u32) -> Operand {
    let rm = (w & 15) as u8;
    let shift = [Shift::Lsl, Shift::Lsr, Shift::Asr, Shift::Ror][(w >> 5 & 3) as usize];
    if w >> 4 & 1 != 0 {
        return Operand::Reg(rm, shift, Amount::Reg((w >> 8 & 15) as u8));
    }
    let n = w >> 7 & 31;
    // a zero amount means 32 for the right shifts
    let n = if n == 0 && matches!(shift, Shift::Lsr | Shift::Asr) { 32 } else { n };
    Operand::Reg(rm, shift, Amount::Imm(n))
}

/// Returns the instruction word w at addr, decoded.
pub fn decode(w: u32, addr: u32) -> Insn {
    let cond = (w >> 28) as u8;
    let reg = |shift: u32| (w >> shift & 15) as u8;
    let op = if cond == 0xF {
        if w & 0x0E00_0000 == 0x0A00_0000 {
            // blx to a Thumb target, the H bit adding a halfword
            let target = addr.wrapping_add(8).wrapping_add((signed(w & 0xFF_FFFF, 24) * 4) as u32).wrapping_add(w >> 23 & 2);
            Op::Branch { target: target | 1, link: true }
        } else {
            Op::Other { rd: None }
        }
    } else if w & 0x0E00_0000 == 0x0A00_0000 {
        Op::Branch { target: addr.wrapping_add(8).wrapping_add((signed(w & 0xFF_FFFF, 24) * 4) as u32), link: w & 0x0100_0000 != 0 }
    } else if w & 0x0FFF_FFD0 == 0x012F_FF10 {
        Op::BranchReg { rm: (w & 15) as u8, link: w & 0x20 != 0 }
    } else if w & 0x0FC0_00F0 == 0x0000_0090 {
        Op::Mul { rd: reg(16), rm: reg(0), rs: reg(8), acc: (w & 0x0020_0000 != 0).then(|| reg(12)) }
    } else if w & 0x0E00_0090 == 0x0000_0090 && w & 0x60 != 0 {
        let load = w & 0x0010_0000 != 0;
        let (width, signed) = match (w >> 5 & 3, load) {
            (1, _) => (2, false),
            (2, true) => (1, true),
            (3, true) => (2, true),
            _ => (8, false),
        };
        let offset = if w & 0x0040_0000 != 0 { Operand::Imm((w >> 4 & 0xF0) | (w & 0xF)) } else { Operand::Reg(reg(0), Shift::Lsl, Amount::Imm(0)) };
        if width == 8 {
            Op::Other { rd: None }
        } else {
            let pre = w & 0x0100_0000 != 0;
            Op::Transfer {
                load,
                width,
                signed,
                rd: reg(12),
                rn: reg(16),
                offset,
                down: w & 0x0080_0000 == 0,
                pre,
                back: !pre || w & 0x0020_0000 != 0,
            }
        }
    } else if w & 0x0C00_0000 == 0x0400_0000 && !(w & 0x0200_0000 != 0 && w & 0x10 != 0) {
        let offset = if w & 0x0200_0000 == 0 { Operand::Imm(w & 0xFFF) } else { shifted(w) };
        let pre = w & 0x0100_0000 != 0;
        Op::Transfer {
            load: w & 0x0010_0000 != 0,
            width: if w & 0x0040_0000 != 0 { 1 } else { 4 },
            signed: false,
            rd: reg(12),
            rn: reg(16),
            offset,
            down: w & 0x0080_0000 == 0,
            pre,
            back: !pre || w & 0x0020_0000 != 0,
        }
    } else if w & 0x0E00_0000 == 0x0800_0000 {
        Op::Block {
            load: w & 0x0010_0000 != 0,
            rn: reg(16),
            regs: (w & 0xFFFF) as u16,
            pre: w & 0x0100_0000 != 0,
            up: w & 0x0080_0000 != 0,
            back: w & 0x0020_0000 != 0,
        }
    } else if w & 0x0C00_0000 == 0 && !(w & 0x0190_0000 == 0x0100_0000) {
        let alu = ALU[(w >> 21 & 15) as usize];
        let op2 = if w & 0x0200_0000 != 0 { Operand::Imm((w & 0xFF).rotate_right((w >> 8 & 15) * 2)) } else { shifted(w) };
        Op::Data { alu, flags: w & 0x0010_0000 != 0, rd: reg(12), rn: reg(16), op2 }
    } else if w & 0x0F00_0000 == 0x0E00_0000 && w & 0x0010_0010 == 0x0010_0010 {
        // a coprocessor read writes its register
        Op::Other { rd: Some(reg(12)) }
    } else {
        Op::Other { rd: None }
    };
    Insn { addr, next: addr.wrapping_add(4), pc: addr.wrapping_add(8), cond, op }
}

/// Returns a register operand, unshifted.
fn plain(rm: u8) -> Operand {
    Operand::Reg(rm, Shift::Lsl, Amount::Imm(0))
}

/// Returns a load or store with a fixed offset, without write back.
fn transfer(load: bool, width: u8, signed: bool, rd: u8, rn: u8, offset: Operand) -> Op {
    Op::Transfer { load, width, signed, rd, rn, offset, down: false, pre: true, back: false }
}

/// Returns the Thumb instruction h at addr, decoded, with next the halfword after it for the two halves of a call.
pub fn decode_thumb(h: u16, next: u16, addr: u32) -> Insn {
    let addr = addr & !1;
    let h = u32::from(h);
    let r = |shift: u32| (h >> shift & 7) as u8;
    let data = |alu: Alu, flags: bool, rd: u8, rn: u8, op2: Operand| Op::Data { alu, flags, rd, rn, op2 };
    let mut size = 2;
    let mut cond = AL;
    let op = match h >> 11 {
        // shifts by an immediate
        0..=2 => {
            let shift = [Shift::Lsl, Shift::Lsr, Shift::Asr][(h >> 11) as usize];
            let n = h >> 6 & 31;
            let n = if n == 0 && shift != Shift::Lsl { 32 } else { n };
            data(Alu::Mov, true, r(0), 0, Operand::Reg(r(3), shift, Amount::Imm(n)))
        }
        // additions and subtractions of a register or a three bit immediate
        3 => {
            let op2 = if h & 0x400 != 0 { Operand::Imm(h >> 6 & 7) } else { plain(r(6)) };
            data(if h & 0x200 != 0 { Alu::Sub } else { Alu::Add }, true, r(0), r(3), op2)
        }
        // moves, comparisons, additions and subtractions of an eight bit immediate
        4..=7 => {
            let alu = [Alu::Mov, Alu::Cmp, Alu::Add, Alu::Sub][(h >> 11 & 3) as usize];
            data(alu, true, if alu == Alu::Cmp { 0 } else { r(8) }, r(8), Operand::Imm(h & 0xFF))
        }
        8 if h & 0x400 == 0 => {
            let (rd, rs) = (r(0), r(3));
            let shift = |sh: Shift| Operand::Reg(rd, sh, Amount::Reg(rs));
            match h >> 6 & 15 {
                0 => data(Alu::And, true, rd, rd, plain(rs)),
                1 => data(Alu::Eor, true, rd, rd, plain(rs)),
                2 => data(Alu::Mov, true, rd, 0, shift(Shift::Lsl)),
                3 => data(Alu::Mov, true, rd, 0, shift(Shift::Lsr)),
                4 => data(Alu::Mov, true, rd, 0, shift(Shift::Asr)),
                5 => data(Alu::Adc, true, rd, rd, plain(rs)),
                6 => data(Alu::Sbc, true, rd, rd, plain(rs)),
                7 => data(Alu::Mov, true, rd, 0, shift(Shift::Ror)),
                8 => data(Alu::Tst, true, 0, rd, plain(rs)),
                9 => data(Alu::Rsb, true, rd, rs, Operand::Imm(0)),
                10 => data(Alu::Cmp, true, 0, rd, plain(rs)),
                11 => data(Alu::Cmn, true, 0, rd, plain(rs)),
                12 => data(Alu::Orr, true, rd, rd, plain(rs)),
                13 => Op::Mul { rd, rm: rd, rs, acc: None },
                14 => data(Alu::Bic, true, rd, rd, plain(rs)),
                _ => data(Alu::Mvn, true, rd, 0, plain(rs)),
            }
        }
        // operations on the high registers, and branches through a register
        8 if h & 0x300 != 0x300 => {
            let rd = (h & 7 | (h >> 4 & 8)) as u8;
            let rm = (h >> 3 & 15) as u8;
            match h >> 8 & 3 {
                0 => data(Alu::Add, false, rd, rd, plain(rm)),
                1 => data(Alu::Cmp, true, 0, rd, plain(rm)),
                _ => data(Alu::Mov, false, rd, 0, plain(rm)),
            }
        }
        8 => Op::BranchReg { rm: (h >> 3 & 15) as u8, link: h & 0x80 != 0 },
        // a load relative to the word holding the program counter
        9 => transfer(true, 4, false, r(8), 15, Operand::Imm((h & 0xFF) * 4)),
        10 | 11 if h & 0x200 == 0 => {
            let (load, width) = [(false, 4), (false, 1), (true, 4), (true, 1)][(h >> 10 & 3) as usize];
            transfer(load, width, false, r(0), r(3), plain(r(6)))
        }
        10 | 11 => {
            let (load, width, signed) = [(false, 2, false), (true, 1, true), (true, 2, false), (true, 2, true)][(h >> 10 & 3) as usize];
            transfer(load, width, signed, r(0), r(3), plain(r(6)))
        }
        12 | 13 => transfer(h & 0x800 != 0, 4, false, r(0), r(3), Operand::Imm((h >> 6 & 31) * 4)),
        14 | 15 => transfer(h & 0x800 != 0, 1, false, r(0), r(3), Operand::Imm(h >> 6 & 31)),
        16 | 17 => transfer(h & 0x800 != 0, 2, false, r(0), r(3), Operand::Imm((h >> 6 & 31) * 2)),
        18 | 19 => transfer(h & 0x800 != 0, 4, false, r(8), SP, Operand::Imm((h & 0xFF) * 4)),
        20 | 21 => data(Alu::Add, false, r(8), if h & 0x800 != 0 { SP } else { PC }, Operand::Imm((h & 0xFF) * 4)),
        22 | 23 if h & 0x0F00 == 0 => {
            let alu = if h & 0x80 != 0 { Alu::Sub } else { Alu::Add };
            data(alu, false, SP, SP, Operand::Imm((h & 0x7F) * 4))
        }
        // pushes with the link register and pops with the program counter
        22 | 23 if h & 0x0600 == 0x0400 => {
            let load = h & 0x800 != 0;
            let extra = if h & 0x100 == 0 {
                0
            } else if load {
                1 << PC
            } else {
                1 << LR
            };
            Op::Block { load, rn: SP, regs: (h & 0xFF) as u16 | extra, pre: !load, up: load, back: true }
        }
        24 | 25 => Op::Block { load: h & 0x800 != 0, rn: r(8), regs: (h & 0xFF) as u16, pre: false, up: true, back: true },
        // conditional branches, the last two conditions being undefined and the software interrupt
        26 | 27 if h >> 8 & 15 < 14 => {
            cond = (h >> 8 & 15) as u8;
            Op::Branch { target: addr.wrapping_add(4).wrapping_add((signed(h & 0xFF, 8) * 2) as u32) | 1, link: false }
        }
        28 => Op::Branch { target: addr.wrapping_add(4).wrapping_add((signed(h & 0x7FF, 11) * 2) as u32) | 1, link: false },
        // the first half of a call, followed by its second half staying in Thumb or going to ARM
        30 if next >> 11 == 31 || (next >> 11 == 29 && next & 1 == 0) => {
            size = 4;
            let base = addr.wrapping_add(4).wrapping_add((signed(((h & 0x7FF) << 12) | (u32::from(next) & 0x7FF) << 1, 23)) as u32);
            Op::Branch { target: if next >> 11 == 31 { base | 1 } else { base & !3 }, link: true }
        }
        _ => Op::Other { rd: None },
    };
    // the program counter reads as the word holding the instruction plus four, as loads and address computations see it
    Insn { addr: addr | 1, next: addr.wrapping_add(size) | 1, pc: addr.wrapping_add(4) & !3, cond, op }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_the_common_forms() {
        assert_eq!(decode(0xEB00_0001, 0x100).op, Op::Branch { target: 0x10C, link: true });
        assert_eq!(decode(0xE12F_FF1E, 0).op, Op::BranchReg { rm: LR, link: false });
        assert_eq!(decode(0xE3A0_0005, 0).op, Op::Data { alu: Alu::Mov, flags: false, rd: 0, rn: 0, op2: Operand::Imm(5) });
        // ldrh r1, [r3, #0x38]
        let Op::Transfer { load, width, rd, rn, offset, .. } = decode(0xE1D3_13B8, 0).op else { panic!() };
        assert_eq!((load, width, rd, rn, offset), (true, 2, 1, 3, Operand::Imm(0x38)));
        // push {r4, lr}
        assert_eq!(decode(0xE92D_4010, 0).op, Op::Block { load: false, rn: SP, regs: 0x4010, pre: true, up: false, back: true });
    }

    #[test]
    fn decodes_the_common_thumb_forms() {
        // push {r4, lr} and pop {r4, pc}
        assert_eq!(decode_thumb(0xB510, 0, 0x101).op, Op::Block { load: false, rn: SP, regs: 0x4010, pre: true, up: false, back: true });
        assert_eq!(decode_thumb(0xBD10, 0, 0x101).op, Op::Block { load: true, rn: SP, regs: 0x8010, pre: false, up: true, back: true });
        // bl staying in Thumb and blx going to ARM, both four bytes long
        let bl = decode_thumb(0xF000, 0xF802, 0x100);
        assert_eq!((bl.op, bl.addr, bl.next), (Op::Branch { target: 0x109, link: true }, 0x101, 0x105));
        assert_eq!(decode_thumb(0xF000, 0xE802, 0x100).op, Op::Branch { target: 0x108, link: true });
        // ldr r0, [pc, #4] reads from the word holding the instruction plus four
        let ldr = decode_thumb(0x4801, 0, 0x102);
        assert_eq!(
            (ldr.op, ldr.pc),
            (
                Op::Transfer { load: true, width: 4, signed: false, rd: 0, rn: PC, offset: Operand::Imm(4), down: false, pre: true, back: false },
                0x104
            )
        );
        // ldrh r0, [r1, #0x38]
        let Op::Transfer { load, width, rd, rn, offset, .. } = decode_thumb(0x8F08, 0, 0).op else { panic!() };
        assert_eq!((load, width, rd, rn, offset), (true, 2, 0, 1, Operand::Imm(0x38)));
        // bne back by four bytes, and bx r3
        let bne = decode_thumb(0xD1FC, 0, 0x110);
        assert_eq!((bne.cond, bne.op), (1, Op::Branch { target: 0x10D, link: false }));
        assert_eq!(decode_thumb(0x4718, 0, 0).op, Op::BranchReg { rm: 3, link: false });
    }
}
