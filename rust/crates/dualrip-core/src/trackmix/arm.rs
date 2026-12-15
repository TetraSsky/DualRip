//! Decodes ARM instructions into the operations the code reader follows.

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
    /// Address of the instruction.
    pub addr: u32,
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
    Insn { addr, cond, op }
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
}
