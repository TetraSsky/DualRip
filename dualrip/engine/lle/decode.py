"""ARM and Thumb instruction decoding for the driver locator."""

import struct
from dataclasses import dataclass

ARM, THUMB = 'arm', 'thumb'

@dataclass
class Insn:
    """A decoded instruction."""
    addr: int
    size: int
    kind: str = '' # 'sub', 'cmp', 'add', 'mov', 'mul', 'neg', 'b', 'bl', 'ret', 'push', 'ldr', 'str'
    cond: int = 14
    rd: int = -1 # destination, or the register a load/store transfers
    rn: int = -1 # first source, or the base register of a load/store
    imm: int = None # immediate operand, or the offset of a load/store
    target: int = None # branch target
    width: int = 4 # bytes moved by a load/store
    rm: int = -1 # second source register
    raw: int = 0

def _ror(v, r):
    return ((v >> r) | (v << (32 - r))) & 0xFFFFFFFF if r else v

def _s(v, bits):
    return v - (1 << bits) if v & (1 << (bits - 1)) else v

def decode_arm(code, addr):
    """Decoded ARM instruction at addr."""
    w = struct.unpack_from('<I', code, addr)[0]
    x = Insn(addr, 4, cond=w >> 28, raw=w)
    if (w & 0x0E000000) == 0x0A000000:
        x.kind = 'bl' if w & 0x01000000 else 'b'
        if x.cond == 0xF: # blx to Thumb
            x.kind = 'bl'
        x.target = addr + 8 + _s(w & 0xFFFFFF, 24) * 4
    elif (w & 0x0FFFFFF0) == 0x012FFF10:
        x.kind, x.rn = 'bx', w & 0xF
    elif (w & 0x0E100000) == 0x08100000 and w & 0x8000:
        x.kind = 'ret' # load multiple into pc
    elif (w & 0x0FFFFFFF) == 0x049DF004:
        x.kind = 'ret' # single pop into pc
    elif (w & 0x0FFF4000) == 0x092D4000:
        x.kind = 'push'
    elif (w & 0x0FC000F0) == 0x00000090:
        x.kind = 'mul'
    elif (w & 0x0E000090) == 0x00000090 and (w & 0x60) and w & 0x00400000:
        # halfword and signed transfers, immediate offset
        x.kind = 'ldr' if w & 0x00100000 else 'str'
        x.rd, x.rn = (w >> 12) & 15, (w >> 16) & 15
        off = ((w >> 4) & 0xF0) | (w & 0xF)
        x.imm = off if w & 0x00800000 else -off
        x.width = 2 if (w & 0x60) in (0x20, 0x60) else 1
    elif (w & 0x0C000000) == 0x04000000 and not w & 0x02000000:
        x.kind = 'ldr' if w & 0x00100000 else 'str'
        x.rd, x.rn = (w >> 12) & 15, (w >> 16) & 15
        off = w & 0xFFF
        x.imm = off if w & 0x00800000 else -off
        x.width = 1 if w & 0x00400000 else 4
    elif (w & 0x0C000000) == 0x00000000:
        op = (w >> 21) & 0xF
        x.rd, x.rn = (w >> 12) & 15, (w >> 16) & 15
        if w & 0x02000000:
            x.imm = _ror(w & 0xFF, ((w >> 8) & 0xF) * 2)
        else:
            x.rm = w & 0xF
        names = {2: 'sub', 3: 'rsb', 4: 'add', 10: 'cmp', 13: 'mov'}
        x.kind = names.get(op, '')
        if x.kind == 'rsb' and x.imm == 0:
            x.kind = 'neg'
    return x

def decode_thumb(code, addr):
    """Decoded Thumb instruction at addr."""
    h = struct.unpack_from('<H', code, addr)[0]
    x = Insn(addr, 2, raw=h)
    top5 = h >> 11
    if top5 == 0x1E and addr + 4 <= len(code):
        h2 = struct.unpack_from('<H', code, addr + 2)[0]
        if (h2 & 0xF800) in (0xF800, 0xE800):
            x.size, x.kind = 4, 'bl'
            x.target = addr + 4 + (_s(h & 0x7FF, 11) << 12) + ((h2 & 0x7FF) << 1)
            if (h2 & 0xF800) == 0xE800:
                x.target &= ~3
            return x
    if (h & 0xF000) == 0xD000 and (h >> 8) & 0xF < 0xE:
        x.kind, x.cond, x.target = 'b', (h >> 8) & 0xF, addr + 4 + _s(h & 0xFF, 8) * 2
    elif (h & 0xF800) == 0xE000:
        x.kind, x.target = 'b', addr + 4 + _s(h & 0x7FF, 11) * 2
    elif (h & 0xFF87) == 0x4700:
        x.kind, x.rn = 'bx', (h >> 3) & 15
    elif (h & 0xFF00) == 0xBD00:
        x.kind = 'ret'
    elif (h & 0xFF00) == 0xB500:
        x.kind = 'push'
    elif (h & 0xFFC0) == 0x4340:
        x.kind = 'mul'
    elif (h & 0xFFC0) == 0x4240:
        x.kind = 'neg'
    elif (h & 0xE000) == 0x2000: # mov, cmp, add, sub with an 8-bit immediate
        x.kind = ('mov', 'cmp', 'add', 'sub')[(h >> 11) & 3]
        x.rd = x.rn = (h >> 8) & 7
        x.imm = h & 0xFF
    elif (h & 0xFC00) == 0x1C00: # add, sub with a 3-bit immediate
        x.kind = 'sub' if h & 0x200 else 'add'
        x.rd, x.rn, x.imm = h & 7, (h >> 3) & 7, (h >> 6) & 7
    elif (h & 0xFC00) == 0x1800: # add, sub of registers
        x.kind = 'sub' if h & 0x200 else 'add'
        x.rd, x.rn, x.rm = h & 7, (h >> 3) & 7, (h >> 6) & 7
    elif (h & 0xFF00) == 0x4400: # add with high registers
        x.kind = 'add'
        x.rd = (h & 7) | ((h >> 4) & 8)
        x.rm = (h >> 3) & 15
    elif (h & 0xF800) == 0x1000:
        x.kind, x.rd, x.rn, x.imm = 'asr', h & 7, (h >> 3) & 7, (h >> 6) & 0x1F
    elif (h & 0xE000) == 0x6000 or (h & 0xF000) == 0x8000:
        x.kind = 'ldr' if h & 0x800 else 'str'
        x.rd, x.rn = h & 7, (h >> 3) & 7
        x.width = 2 if (h & 0xF000) == 0x8000 else (1 if h & 0x1000 else 4)
        x.imm = ((h >> 6) & 0x1F) * x.width
    elif (h & 0xF000) == 0x9000:
        x.kind = 'ldr' if h & 0x800 else 'str'
        x.rd, x.rn, x.imm = (h >> 8) & 7, 13, (h & 0xFF) * 4
    return x

def decode(code, mode, addr):
    """Decoded instruction at addr, or None when addr is out of bounds."""
    if addr < 0 or addr + (4 if mode == ARM else 2) > len(code):
        return None
    return decode_arm(code, addr) if mode == ARM else decode_thumb(code, addr)

def _al(x):
    return x.cond == 14

def decode_table(code, mode, win, lim):
    """Branch targets of a jump table found in a window of instructions, or None."""
    if not win:
        return None
    first = win[0]
    if mode == ARM and (first.raw & 0xFFFFFFF0) == 0x908FF100:
        out = []
        for k in range(lim + 1):
            b = decode(code, ARM, first.addr + 8 + 4 * k)
            if b is None or b.kind != 'b' or not _al(b):
                return None
            out.append(b.target)
        d = decode(code, ARM, first.addr + 4)
        return out, (d.target if d is not None and d.kind == 'b' and _al(d) else None)
    default = tbase = entry = None
    signed = False
    for y in win:
        if y.kind == 'b' and default is None and y.cond != 9: # not 'ls'
            if y.cond in (8, 14):
                default = y.target
        if mode == ARM:
            if (y.raw & 0xFFFF0FF0) == 0xE08F0080: # add rT, pc, rX, lsl #1
                tbase = y.addr + 8
            elif tbase is not None and (y.raw & 0xFFF000F0) == 0xE1D000B0: # ldrh rT, [rT, #off]
                entry = y.imm
            elif tbase is not None and entry is not None and (y.raw & 0xFFFFFFF0) == 0xE08FF000: # add pc, pc, rT
                return _halfwords(code, tbase + entry, lim, signed, y.addr + 8), default
        else:
            if (y.raw & 0xFF78) == 0x4478: # add rT, pc
                tbase = y.addr + 4
            elif tbase is not None and (y.raw & 0xF800) == 0x8800: # ldrh rT, [rT, #off]
                entry = y.imm
            elif y.kind == 'asr' and y.imm == 16:
                signed = True
            elif tbase is not None and entry is not None and (y.raw & 0xFF87) == 0x4487: # add pc, rT
                return _halfwords(code, tbase + entry, lim, signed, y.addr + 4), default
    return None

def _halfwords(code, at, lim, signed, pc):
    """Branch targets of the halfword table at at, relative to pc, or None when out of bounds."""
    if at < 0 or at + 2 * (lim + 1) > len(code):
        return None
    return [pc + struct.unpack_from('<h' if signed else '<H', code, at + 2 * k)[0] for k in range(lim + 1)]

# s tokens of ARM words, one per instruction, with the first named register and the immediates left out

_CC = ('eq', 'ne', 'hs', 'lo', 'mi', 'pl', 'vs', 'vc', 'hi', 'ls', 'ge', 'lt', 'gt', 'le', '', '')
_DP = ('and', 'eor', 'sub', 'rsb', 'add', 'adc', 'sbc', 'rsc', 'tst', 'teq', 'cmp', 'cmn', 'orr', 'mov', 'bic', 'mvn')
_SH = ('lsl', 'lsr', 'asr', 'ror')
_AM = ('da', 'ia', 'db', 'ib')
_EXTRA = {(1, 0): 'strh', (1, 1): 'ldrh', (2, 0): 'ldrd', (2, 1): 'ldrsb', (3, 0): 'strd', (3, 1): 'ldrsh'}

def _regs(w):
    return ','.join(f'r{i}' for i in range(16) if w >> i & 1)

def _operand2(w):
    """Shape of the second operand, '#' for an immediate, a register, or a shifted register."""
    if w >> 25 & 1:
        return '#'
    rm, kind = w & 15, _SH[w >> 5 & 3]
    if w >> 4 & 1:
        return f'r{rm} {kind} r{w >> 8 & 15}'
    if not w >> 7 & 31:
        return f'r{rm}' if kind == 'lsl' else f'r{rm} {kind if kind != "ror" else "rrx"}'
    return f'r{rm} {kind}#'

def _address(w, offset):
    pre, back, rn = w >> 24 & 1, w >> 21 & 1, w >> 16 & 15
    return f'[r{rn},{offset}]' + ('!' if back else '') if pre else f'[r{rn}],{offset}'

def arm_token(w):
    """Shape of an ARM instruction with registers and operand kinds, immediates left out."""
    c = w >> 28
    if c == 15:
        return 'blx #' if w & 0x0E000000 == 0x0A000000 else f'u{w >> 20 & 0xFF:02x}'
    cc = _CC[c]
    op = w >> 25 & 7
    rd, rn = w >> 12 & 15, w >> 16 & 15
    if op == 5:
        return ('bl' if w >> 24 & 1 else 'b') + cc + ' #'
    if op == 4:
        load, back, pu = w >> 20 & 1, w >> 21 & 1, w >> 23 & 3
        if rn == 13 and back and pu == (1 if load else 2):
            return ('pop' if load else 'push') + cc + ' ' + _regs(w & 0xFFFF)
        return ('ldm' if load else 'stm') + _AM[pu] + cc + f' r{rn}{"!" if back else ""},' + _regs(w & 0xFFFF)
    if op == 3 and w & 0x10:
        return f'media{w >> 20 & 0x1F:02x}.{w >> 5 & 7}{cc} r{rd},r{rn},r{w & 15}'
    if op in (2, 3):
        if w & 0x0FFF0FFF == 0x049D0004:
            return 'pop' + cc + f' r{rd}'
        if w & 0x0FFF0FFF == 0x052D0004:
            return 'push' + cc + f' r{rd}'
        name = ('ldr' if w >> 20 & 1 else 'str') + ('b' if w >> 22 & 1 else '')
        return f'{name}{cc} r{rd},' + _address(w, '#' if op == 2 else _operand2(w & ~0x02000000))
    if op == 6:
        cp, load, back, pu = w >> 8 & 15, w >> 20 & 1, w >> 21 & 1, w >> 23 & 3
        if cp not in (10, 11):
            return ('ldc' if load else 'stc') + cc + f' p{cp}'
        if rn == 13 and back and pu == (1 if load else 2):
            return ('vpop' if load else 'vpush') + cc + f'.{cp}'
        if not back and pu in (2, 3):
            return ('vldr' if load else 'vstr') + cc + f'.{cp} [r{rn}]'
        return ('vldm' if load else 'vstm') + _AM[pu] + cc + f'.{cp} r{rn}'
    if op == 7:
        if w >> 24 & 1:
            return 'svc' + cc + ' #'
        cp = w >> 8 & 15
        if not w & 0x10:
            return f'cdp{cc}.{w >> 20 & 0xB:x}.{w >> 6 & 1}.{cp}'
        name = 'mrc' if w >> 20 & 1 else 'mcr'
        if cp in (10, 11):
            return f'v{name}{cc}.{w >> 21 & 7}.{cp} r{rd}'
        return f'{name}{cc} p{cp},c{rn},c{w & 15},{w >> 5 & 7}'
    if op == 0 and w & 0x90 == 0x90:
        if w & 0x60 == 0:
            if w >> 24 & 1:
                return f'sync{w >> 20 & 0xF:x}{cc} r{rd},r{rn},r{w & 15}'
            return f'mul{w >> 20 & 0xF:x}{cc} r{rn},r{rd},r{w & 15},r{w >> 8 & 15}'
        name = _EXTRA[(w >> 5 & 3, w >> 20 & 1)]
        return f'{name}{cc} r{rd},' + _address(w, '#' if w >> 22 & 1 else f'r{w & 15}')
    if w & 0x01900000 == 0x01000000:
        if op == 1:
            return 'msr' + cc + ' #' if w >> 21 & 1 else ('movt' if w >> 22 & 1 else 'movw') + cc + f' r{rd},#'
        if w & 0x0FFFFFF0 == 0x012FFF10:
            return 'bx' + cc + f' r{w & 15}'
        if w & 0x0FFFFFF0 == 0x012FFF30:
            return 'blx' + cc + f' r{w & 15}'
        return f'misc{w >> 20 & 0x1F:02x}.{w >> 4 & 0xF:x}{cc} r{rd},r{rn},r{w & 15}'
    opcode = w >> 21 & 15
    name = _DP[opcode] + ('s' if w >> 20 & 1 and not 8 <= opcode <= 11 else '') + cc
    if 8 <= opcode <= 11:
        return f'{name} r{rn},{_operand2(w)}'
    if opcode in (13, 15):
        return f'{name} r{rd},{_operand2(w)}'
    return f'{name} r{rd},r{rn},{_operand2(w)}'

def arm_first_reg(w):
    """First operand register of an ARM instruction, or None for branches, stores, pushes, cmp and tst."""
    if w >> 28 == 15:
        return None
    op = w >> 25 & 7
    rd, rn = w >> 12 & 15, w >> 16 & 15
    if op == 4:
        # block transfer names its base register first, push and pop name none
        return None if rn == 13 and w >> 21 & 1 else rn
    if op in (5, 6):
        return None
    if op == 7:
        # move from the floating point unit
        return rd if not w >> 24 & 1 and w & 0x10 and w >> 20 & 1 and (w >> 8 & 15) in (10, 11) else None
    if op == 3 and w & 0x10:
        return rd
    if op in (2, 3):
        return rd if w >> 20 & 1 and w & 0x0FFF0FFF != 0x049D0004 else None
    if op == 0 and w & 0x90 == 0x90:
        if w & 0x60 == 0:
            if w >> 24 & 1:
                return None if w >> 23 & 1 and not w >> 20 & 1 else rd # store exclusive names no register
            # short multiplies name the destination in bits 16-19, long ones in bits 12-15
            return rn if not w >> 23 & 1 and (w >> 21 & 7) != 2 else rd
        return rd if w >> 20 & 1 or (w >> 5 & 3) == 2 else None
    if w & 0x01900000 == 0x01000000:
        if op == 1:
            return None if w >> 21 & 1 else rd
        if w & 0x0FFFFFF0 in (0x012FFF10, 0x012FFF30):
            return None
        if w & 0x90 == 0x80:
            return rn # signed halfword multiplies
        if w >> 21 & 1 and not w & 0xF0:
            return None # msr
        return rd
    opcode = w >> 21 & 15
    return None if opcode in (8, 10) else (rn if opcode in (9, 11) else rd)

def arm_imms(w):
    """Immediate operands of an ARM instruction, data values, offsets and shift amounts."""
    op = w >> 25 & 7
    if w >> 28 == 15 or op in (4, 5, 7):
        return ()
    if op == 1:
        if w & 0x01900000 == 0x01000000:
            return () if w >> 21 & 1 else ((w >> 4 & 0xF000) | (w & 0xFFF),)
        return (_ror(w & 0xFF, (w >> 8 & 0xF) * 2),)
    if op == 2:
        return (w & 0xFFF,)
    if op == 6:
        return ((w & 0xFF) * 4,)
    if op == 0 and w & 0x90 == 0x90:
        return ((w >> 4 & 0xF0) | (w & 0xF),) if w & 0x60 and w >> 22 & 1 else ()
    if not w & 0x10 and w >> 7 & 31 and (op == 0 or op == 3):
        return (w >> 7 & 31,)
    return ()
