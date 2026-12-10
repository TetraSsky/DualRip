"""ARM interpreter that compiles instruction blocks to Python, ARMv4T or ARMv6K with VFPv2."""
import struct
import types

from .vfp import Vfp

M = 0xFFFFFFFF
_U32 = struct.Struct('<I')
_U16 = struct.Struct('<H')

class CpuError(Exception):
    pass

class Memory:
    """Sparse memory of 64 KiB pages, with optional IO hooks."""

    def __init__(self):
        self.pages = {} # page number -> (bytearray, base address, io)
        self.allowed = [] # (first page, end page)
        self.alias = {} # page number -> page number it shows
        self.watch_lo = self.watch_hi = 0 # stores in this range are reported to watch(addr, value, size)
        self.watch = None

    def map(self, base, size, io=None):
        first, end = base >> 16, (base + size + 0xFFFF) >> 16
        if io is not None:
            buf = bytearray(size)
            for p in range(first, end):
                self.pages[p] = (buf, base, io)
            return buf
        self.allowed.append((first, end))
        return None

    def mirror(self, base, size, target):
        """Maps [base, base + size) to the memory mapped at target."""
        for k in range(0, size, 0x10000):
            self.alias[(base + k) >> 16] = (target + k) >> 16

    def _page(self, a):
        p = a >> 16
        try:
            return self.pages[p]
        except KeyError:
            pass
        if p in self.alias:
            page = self._page(self.alias[p] << 16)
            page = self.pages[p] = (page[0], p << 16, None)
            return page
        if any(f <= p < e for f, e in self.allowed):
            page = self.pages[p] = (bytearray(0x10000), p << 16, None)
            return page
        raise CpuError(f'unmapped access at {a:#x}')

    def write(self, a, data):
        data = memoryview(bytes(data))
        while data:
            buf, base, _ = self._page(a)
            k = min(len(data), 0x10000 - (a & 0xFFFF))
            buf[a - base:a - base + k] = data[:k]
            data, a = data[k:], a + k

    def read(self, a, n):
        out = bytearray()
        while n > 0:
            buf, base, _ = self._page(a)
            k = min(n, 0x10000 - (a & 0xFFFF))
            out += buf[a - base:a - base + k]
            n, a = n - k, a + k
        return bytes(out)

    def save(self, previous=None):
        """Snapshot of the pages, reusing the entries of previous for unchanged pages."""
        out = {}
        for p, (buf, _base, io) in self.pages.items():
            if io is not None or p in self.alias:
                continue
            data = bytes(buf)
            old = previous.get(p) if previous else None
            out[p] = old if old == data else data
        return out

    def restore(self, saved):
        self.pages = {p: v for p, v in self.pages.items() if v[2] is not None}
        for p, data in saved.items():
            self.pages[p] = (bytearray(data), p << 16, None)

    def ld32(self, a):
        buf, base, io = self._page(a)
        if io is not None:
            return io.read(a, 4)
        if (a & 0xFFFF) > 0xFFFC: # unaligned word across two pages
            return _U32.unpack(self.read(a, 4))[0]
        return _U32.unpack_from(buf, a - base)[0]

    def ld16(self, a):
        buf, base, io = self._page(a)
        if io is not None:
            return io.read(a, 2)
        if (a & 0xFFFF) == 0xFFFF:
            return _U16.unpack(self.read(a, 2))[0]
        return _U16.unpack_from(buf, a - base)[0]

    def ld8(self, a):
        buf, base, io = self._page(a)
        if io is not None:
            return io.read(a, 1)
        return buf[a - base]

    def st32(self, a, v):
        buf, base, io = self._page(a)
        if io is not None:
            io.write(a, 4, v)
        elif (a & 0xFFFF) > 0xFFFC:
            self.write(a, _U32.pack(v & M))
        else:
            _U32.pack_into(buf, a - base, v & M)
            if self.watch_lo <= a < self.watch_hi:
                self.watch(a, v & M, 4)

    def st16(self, a, v):
        buf, base, io = self._page(a)
        if io is not None:
            io.write(a, 2, v & 0xFFFF)
        elif (a & 0xFFFF) == 0xFFFF:
            self.write(a, _U16.pack(v & 0xFFFF))
        else:
            _U16.pack_into(buf, a - base, v & 0xFFFF)
            if self.watch_lo <= a < self.watch_hi:
                self.watch(a, v & 0xFFFF, 2)

    def st8(self, a, v):
        buf, base, io = self._page(a)
        if io is not None:
            io.write(a, 1, v & 0xFF)
        else:
            buf[a - base] = v & 0xFF
            if self.watch_lo <= a < self.watch_hi:
                self.watch(a, v & 0xFF, 1)

COND = ['F[1]', 'not F[1]', 'F[2]', 'not F[2]', 'F[0]', 'not F[0]', 'F[3]', 'not F[3]',
        'F[2] and not F[1]', 'not F[2] or F[1]', 'F[0] == F[3]', 'F[0] != F[3]',
        'not F[1] and F[0] == F[3]', 'F[1] or F[0] != F[3]', None, 'False']

def _sh_reg(kind, v, s, c):
    """Shift by a register value, returns the result and the carry out."""
    if s == 0:
        return v, c
    if kind == 0:
        if s < 32:
            return (v << s) & M, (v >> (32 - s)) & 1
        return 0, (v & 1) if s == 32 else 0
    if kind == 1:
        if s < 32:
            return v >> s, (v >> (s - 1)) & 1
        return 0, (v >> 31) if s == 32 else 0
    if kind == 2:
        if s < 32:
            return (((v ^ 0x80000000) - 0x80000000) >> s) & M, (v >> (s - 1)) & 1
        return (M if v >> 31 else 0), v >> 31
    s &= 31
    if s == 0:
        return v, v >> 31
    return ((v >> s) | (v << (32 - s))) & M, (v >> (s - 1)) & 1

def _sh_imm(kind, rm, s):
    """Source expressions of an immediate shift, value and carry."""
    if kind == 0:
        if s == 0:
            return rm, 'F[2]'
        return f'(({rm} << {s}) & M)', f'(({rm} >> {32 - s}) & 1)'
    if kind == 1:
        if s == 0:
            return '0', f'({rm} >> 31)'
        return f'({rm} >> {s})', f'(({rm} >> {s - 1}) & 1)'
    if kind == 2:
        if s == 0:
            return f'(M if {rm} >> 31 else 0)', f'({rm} >> 31)'
        return f'((((({rm}) ^ 0x80000000) - 0x80000000) >> {s}) & M)', f'(({rm} >> {s - 1}) & 1)'
    if s == 0:
        return f'((F[2] << 31) | ({rm} >> 1))', f'({rm} & 1)'
    return f'((({rm} >> {s}) | ({rm} << {32 - s})) & M)', f'(({rm} >> {s - 1}) & 1)'

def _alu(op, a, b, s, carry):
    """Code lines computing res for an ALU op on expressions a and b, and whether it writes res."""
    L = [f'a = {a}', f'b = {b}']
    logical = op in (0, 1, 8, 9, 12, 13, 14, 15)
    if logical and s and carry != 'F[2]':
        L.append(f'_c = {carry}')
    if op in (0, 8):
        L.append('res = a & b')
    elif op in (1, 9):
        L.append('res = a ^ b')
    elif op == 12:
        L.append('res = a | b')
    elif op == 13:
        L.append('res = b')
    elif op == 14:
        L.append('res = a & ~b & M')
    elif op == 15:
        L.append('res = ~b & M')
    elif op in (2, 10):
        L.append('res = (a - b) & M')
        if s:
            L += ['F[2] = 1 if a >= b else 0', 'F[3] = ((a ^ b) & (a ^ res)) >> 31']
    elif op == 3:
        L.append('res = (b - a) & M')
        if s:
            L += ['F[2] = 1 if b >= a else 0', 'F[3] = ((b ^ a) & (b ^ res)) >> 31']
    elif op in (4, 11):
        L.append('x = a + b')
        L.append('res = x & M')
        if s:
            L += ['F[2] = x >> 32', 'F[3] = ((a ^ res) & (b ^ res)) >> 31']
    elif op == 5:
        L.append('x = a + b + F[2]')
        L.append('res = x & M')
        if s:
            L += ['F[2] = x >> 32', 'F[3] = ((a ^ res) & (b ^ res)) >> 31']
    elif op == 6:
        L.append('x = a - b - 1 + F[2]')
        L.append('res = x & M')
        if s:
            L += ['F[2] = 1 if x >= 0 else 0', 'F[3] = ((a ^ b) & (a ^ res)) >> 31']
    elif op == 7:
        L.append('x = b - a - 1 + F[2]')
        L.append('res = x & M')
        if s:
            L += ['F[2] = 1 if x >= 0 else 0', 'F[3] = ((b ^ a) & (b ^ res)) >> 31']
    if s:
        L += ['F[0] = res >> 31', 'F[1] = 1 if res == 0 else 0']
        if logical and carry != 'F[2]':
            L.append('F[2] = _c')
    return L, op not in (8, 9, 10, 11)

def _s32(v):
    return v - 0x100000000 if v & 0x80000000 else v

def _s16(v):
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v

def _s8(v):
    v &= 0xFF
    return v - 0x100 if v & 0x80 else v

def _sat(v, lo, hi):
    """Saturated value and whether it saturated."""
    if v < lo:
        return lo, 1
    if v > hi:
        return hi, 1
    return v, 0

def _ror(v, s):
    return ((v >> s) | (v << (32 - s))) & M if s else v

def _parallel(op1, op2, a, b):
    """ARMv6 parallel add and subtract, returns the result and the GE bits or None."""
    signed = op1 in (1, 2, 3)
    kind = op1 & 3 # 1 modulo, 2 saturating, 3 halving
    if op2 in (4, 7): # 8-bit lanes
        n, size = 4, 8
        if signed:
            xa = [_s8(a >> (8 * i)) for i in range(4)]
            xb = [_s8(b >> (8 * i)) for i in range(4)]
        else:
            xa = [(a >> (8 * i)) & 0xFF for i in range(4)]
            xb = [(b >> (8 * i)) & 0xFF for i in range(4)]
        sums = [x + y if op2 == 4 else x - y for x, y in zip(xa, xb)]
    else:
        n, size = 2, 16
        if signed:
            al, ah, bl, bh = _s16(a), _s16(a >> 16), _s16(b), _s16(b >> 16)
        else:
            al, ah, bl, bh = a & 0xFFFF, a >> 16, b & 0xFFFF, b >> 16
        sums = {0: [al + bl, ah + bh], 1: [al - bh, ah + bl], 2: [al + bh, ah - bl], 3: [al - bl, ah - bh]}[op2]
    lanes, ge = [], 0
    for i, x in enumerate(sums):
        if kind == 1:
            if signed:
                g = x >= 0
            elif op2 in (4, 0) or (op2 == 1 and i == 1) or (op2 == 2 and i == 0):
                g = x >= (1 << size)
            else:
                g = x >= 0
            if g:
                ge |= ((1 << (4 // n)) - 1) << (i * 4 // n)
            v = x
        elif kind == 2:
            lo, hi = (-(1 << (size - 1)), (1 << (size - 1)) - 1) if signed else (0, (1 << size) - 1)
            v = lo if x < lo else hi if x > hi else x
        else:
            v = x >> 1
        lanes.append(v & ((1 << size) - 1))
    res = 0
    for i, v in enumerate(lanes):
        res |= v << (i * size)
    return res, ge if kind == 1 else None

class Cpu:
    MAX_BLOCK = 48

    def __init__(self, mem, codes=None, arch=4):
        self.mem = mem
        self.v6 = arch >= 6
        self.r = [0] * 16
        self.F = [0, 0, 0, 0, 0] # N Z C V Q
        self.S = [0, 0x10 if self.v6 else 0xDF, 0] # thumb, control bits of the CPSR, GE bits
        self.swi = None # called with the SWI number
        self.cache = {}
        self.codes = {} if codes is None else codes # compiled blocks, shared by runs of the same program
        self.stops = set()
        self.hooks = {} # address to callback(pc), run before the code there, returns the address to continue at
        self.executed = 0
        self.tls = 0 # CP15 c13 user read-only thread register
        self.excl = None # exclusive monitor, (address, size, loaded value)
        self.vfp = Vfp()
        self.env = {
            'M': M, 'r': self.r, 'F': self.F, 'S': self.S,
            'ld32': mem.ld32, 'ld16': mem.ld16, 'ld8': mem.ld8,
            'st32': mem.st32, 'st16': mem.st16, 'st8': mem.st8,
            'ldw': self._ldw, 'ldh': self._ldh, 'ldsh': self._ldsh, 'ldsb': self._ldsb,
            'shr': _sh_reg, 'SWI': self._swi, 'CPSR': self._cpsr, 'MSR': self._msr, 'CpuError': CpuError,
        }
        if self.v6:
            self.env.update({
                'ldw': mem.ld32, 'ldh': mem.ld16, 'ldsh': self._ldsh6,
                'LDREX': self._ldrex, 'STREX': self._strex, 'CP15R': self._cp15r, 'CP15W': self._cp15w,
                'V': self.vfp, 'VW': self.vfp.r.w, 'VMRS': self._vmrs, 'VMSR': self._vmsr,
                'CLREX': self._clrex, 'sat': _sat, 's16': _s16, 's8': _s8, 's32': _s32, 'ror': _ror, 'PAR': self._par,
            })

    def _ldw(self, a):
        v = self.mem.ld32(a & ~3)
        s = (a & 3) * 8
        return ((v >> s) | (v << (32 - s))) & M if s else v

    def _ldh(self, a):
        v = self.mem.ld16(a & ~1)
        return ((v >> 8) | (v << 24)) & M if a & 1 else v

    def _ldsh(self, a):
        if a & 1: # ARM7 loads a signed byte from an odd address
            return self._ldsb(a)
        v = self.mem.ld16(a)
        return (v - 0x10000) & M if v & 0x8000 else v

    def _ldsh6(self, a):
        v = self.mem.ld16(a)
        return (v - 0x10000) & M if v & 0x8000 else v

    def _ldsb(self, a):
        v = self.mem.ld8(a)
        return (v - 0x100) & M if v & 0x80 else v

    def _ldrex(self, size, a):
        v = (self.mem.ld32, self.mem.ld16, self.mem.ld8)[{4: 0, 2: 1, 1: 2}[size]](a) if size != 8 else self.mem.ld32(a) | (self.mem.ld32(a + 4) << 32)
        self.excl = (a, size, v)
        return v

    def _clrex(self):
        self.excl = None

    def _strex(self, size, a, v):
        """Stores if the monitor still holds this address and value, returns 0 on success."""
        ex, self.excl = self.excl, None
        if ex is None or ex[0] != a or ex[1] != size:
            return 1
        if self._ldrex(size, a) != ex[2]:
            self.excl = None
            return 1
        self.excl = None
        if size == 8:
            self.mem.st32(a, v & M)
            self.mem.st32(a + 4, v >> 32)
        else:
            {4: self.mem.st32, 2: self.mem.st16, 1: self.mem.st8}[size](a, v)
        return 0

    def _cp15r(self, crn, opc1, crm, opc2):
        if (crn, opc1, crm, opc2) == (13, 0, 0, 3):
            return self.tls
        raise CpuError(f'mrc p15 c{crn} {opc1} c{crm} {opc2}')

    def _cp15w(self, crn, opc1, crm, opc2, v):
        if crn == 7: # barriers and cache maintenance
            return
        raise CpuError(f'mcr p15 c{crn} {opc1} c{crm} {opc2}')

    def _vmrs(self, reg):
        if reg == 1:
            return self.vfp.fpscr
        if reg == 8:
            return self.vfp.fpexc
        if reg == 0:
            return 0x410120B4 # FPSID of the VFP unit
        raise CpuError(f'vmrs {reg}')

    def _vmsr(self, reg, v):
        if reg == 1:
            self.vfp.fpscr = v
        elif reg == 8:
            self.vfp.fpexc = v
        else:
            raise CpuError(f'vmsr {reg}')

    def _par(self, op1, op2, a, b):
        res, ge = _parallel(op1, op2, a, b)
        if ge is not None:
            self.S[2] = ge
        return res

    def _swi(self, n):
        if self.swi is None:
            raise CpuError(f'SWI {n:#x}')
        self.swi(n)

    def _cpsr(self):
        F = self.F
        return (F[0] << 31) | (F[1] << 30) | (F[2] << 29) | (F[3] << 28) | (F[4] << 27) | (self.S[2] << 16) | (self.S[0] << 5) | self.S[1]

    def _msr(self, v, mask, spsr):
        if spsr:
            return # no exception modes, saved status is not used
        if mask & 8:
            self.F[0], self.F[1], self.F[2], self.F[3] = v >> 31 & 1, v >> 30 & 1, v >> 29 & 1, v >> 28 & 1
            if self.v6:
                self.F[4] = v >> 27 & 1
        if mask & 4 and self.v6:
            self.S[2] = (v >> 16) & 0xF
        if mask & 1:
            if self.v6 and (self.S[1] & 0x1F) == 0x10:
                return
            if (v & 0x1F) != (self.S[1] & 0x1F):
                raise CpuError(f'mode change to {v & 0x1F:#x}')
            self.S[1] = (v & 0xDF)

    def add_stop(self, addr):
        if addr not in self.stops:
            self.stops.add(addr)
            self.cache.clear()

    def run(self, pc, until, count=5_000_000):
        """Run from pc (bit 0 = Thumb) until pc reaches until."""
        if pc & 1:
            self.S[0] = 1
            pc &= ~1
        self.add_stop(until)
        cache = self.cache
        S = self.S
        done = 0
        hooks = self.hooks
        while pc != until:
            if hooks:
                h = hooks.get(pc)
                if h is not None:
                    to = h(pc)
                    if to != pc:
                        pc = to
                        continue
            key = pc * 2 + S[0]
            blk = cache.get(key)
            if blk is None:
                blk = cache[key] = self._compile(pc, S[0])
            pc = blk[0]()
            done += blk[1]
            if done > count:
                raise CpuError(f'instruction budget spent at {pc:#x}')
        self.executed += done
        return pc

    def _compile(self, pc, thumb):
        key = (pc, thumb, frozenset(self.stops))
        got = self.codes.get(key)
        if got is None:
            got = self.codes[key] = self._build(pc, thumb)
        return types.FunctionType(got[0], self.env), got[1]

    def _build(self, pc, thumb, limit=None):
        lines, n, at = [], 0, pc
        while True:
            body, ends = (self._thumb if thumb else self._arm)(at)
            lines += body
            n += 1
            at += 2 if thumb else 4
            if ends or n >= (limit or self.MAX_BLOCK) or at in self.stops:
                break
        if not ends:
            lines.append(f'return {at}')
        src = 'def blk():\n' + ''.join('    ' + ln + '\n' for ln in lines)
        try:
            module = compile(src, f'<arm {pc:#x}>', 'exec')
        except SyntaxError as exc:
            raise CpuError(f'bad code at {pc:#x}') from exc
        return next(c for c in module.co_consts if isinstance(c, types.CodeType)), n

    def _load_pc(self, var):
        """Lines branching to a loaded address, switching to Thumb on bit 0 from ARMv5."""
        if self.v6:
            return [f'if {var} & 1:', '    S[0] = 1', f'    return {var} & ~1', f'return {var} & ~3']
        return [f'return {var} & ~3']

    def _arm(self, pc):
        ins = self.mem.ld32(pc)
        if self.v6 and ins >> 28 == 0xF:
            return self._arm_uncond(ins, pc)
        cond = COND[ins >> 28]
        body, ends = self._arm_body(ins, pc)
        if cond is None:
            return body, ends
        if cond == 'False':
            return [], False
        out = [f'if {cond}:'] + ['    ' + b for b in (body or ['pass'])]
        if ends:
            out.append(f'return {pc + 4}') # condition not met
        return out, ends

    def _arm_uncond(self, ins, pc):
        if (ins & 0xFE000000) == 0xFA000000: # BLX to Thumb
            off = ins & 0xFFFFFF
            if off & 0x800000:
                off -= 0x1000000
            target = (pc + 8 + (off << 2) + ((ins >> 24) & 1) * 2) & M
            return [f'r[14] = {pc + 4}', 'S[0] = 1', f'return {target}'], True
        if (ins & 0xFD70F000) == 0xF550F000: # PLD
            return [], False
        if ins == 0xF57FF01F: # CLREX
            return ['CLREX()'], False
        if (ins & 0xFFF1FE20) == 0xF1000000: # CPS, no effect in user mode
            return [], False
        return [f'raise CpuError("undefined {ins:#010x} at {pc:#x}")'], True

    def _arm_body(self, ins, pc):
        nxt = pc + 4
        v6 = self.v6

        def R(n, extra=8):
            return str(pc + extra) if n == 15 else f'r[{n}]'

        top = (ins >> 25) & 7
        if (ins & 0x0FFFFFF0) == 0x012FFF10: # BX
            m = ins & 0xF
            return [f'_t = {R(m)}', 'if _t & 1:', '    S[0] = 1', '    return _t & ~1', 'return _t & ~3'], True
        if v6 and (ins & 0x0FFFFFF0) == 0x012FFF30: # BLX register
            m = ins & 0xF
            return [f'_t = {R(m)}', f'r[14] = {nxt}', 'if _t & 1:', '    S[0] = 1', '    return _t & ~1', 'return _t & ~3'], True
        if top == 5:
            off = ins & 0xFFFFFF
            if off & 0x800000:
                off -= 0x1000000
            target = (pc + 8 + (off << 2)) & M
            if ins & (1 << 24):
                return [f'r[14] = {nxt}', f'return {target}'], True
            return [f'return {target}'], True
        if top == 7:
            if ins & (1 << 24):
                n = ins & 0xFF if v6 else (ins >> 16) & 0xFF
                return [f'r[15] = {nxt}', f'SWI({n})', f'return {nxt}'], True
            if v6:
                return self._arm_coproc(ins, pc)
            return [f'raise CpuError("coprocessor at {pc:#x}")'], True
        if top == 6:
            if v6:
                return self._arm_coproc_mem(ins, pc)
            return [f'raise CpuError("coprocessor at {pc:#x}")'], True
        if top == 4:
            return self._arm_block(ins, pc)
        if top in (2, 3):
            if top == 3 and ins & 0x10:
                if v6:
                    return self._arm_media(ins, pc)
                return [f'raise CpuError("undefined at {pc:#x}")'], True
            return self._arm_single(ins, pc)
        if top == 0:
            if v6:
                got = self._arm_v6_misc(ins, pc)
                if got is not None:
                    return got
            if (ins & 0x0FC000F0) == 0x00000090:
                return self._arm_mul(ins)
            if (ins & 0x0F8000F0) == 0x00800090:
                return self._arm_mull(ins)
            if (ins & 0x0FB00FF0) == 0x01000090:
                n, d, m = (ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xF
                if ins & (1 << 22):
                    return [f'a = r[{n}]', '_t = ld8(a)', f'st8(a, r[{m}])', f'r[{d}] = _t'], d == 15
                return [f'a = r[{n}]', '_t = ldw(a)', f'st32(a & ~3, r[{m}])', f'r[{d}] = _t'], d == 15
            if (ins & 0x0E000090) == 0x00000090 and ins & 0x60:
                return self._arm_half(ins, pc)
        if (ins & 0x0FBF0FFF) == 0x010F0000: # MRS
            d = (ins >> 12) & 0xF
            if ins & (1 << 22):
                return [f'r[{d}] = CPSR()'], False # no saved status outside exceptions
            return [f'r[{d}] = CPSR()'], False
        if (ins & 0x0DB0F000) == 0x0120F000: # MSR
            mask = (ins >> 16) & 0xF
            if ins & (1 << 25):
                rot = ((ins >> 8) & 0xF) * 2
                v = ((ins & 0xFF) >> rot | (ins & 0xFF) << (32 - rot)) & M if rot else ins & 0xFF
                src = str(v)
            else:
                src = f'r[{ins & 0xF}]'
            if mask & 1: # a control change ends the block
                return [f'MSR({src}, {mask}, {(ins >> 22) & 1})', f'return {pc + 4}'], True
            return [f'MSR({src}, {mask}, {(ins >> 22) & 1})'], False
        return self._arm_dp(ins, pc)

    def _arm_v6_misc(self, ins, pc):
        """ARMv5TE and ARMv6 encodings in the data processing space, or None."""
        if (ins & 0x0FFF0FF0) == 0x016F0F10: # CLZ
            d, m = (ins >> 12) & 0xF, ins & 0xF
            return [f'r[{d}] = 32 - r[{m}].bit_length()'], False
        if (ins & 0x0F900FF0) == 0x01000050: # QADD QSUB QDADD QDSUB
            op, n, d, m = (ins >> 21) & 3, (ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xF
            L = [f'_a = s32(r[{m}])', f'_b = s32(r[{n}])']
            if op & 2:
                L += ['_b, _q = sat(2 * _b, -0x80000000, 0x7FFFFFFF)', 'if _q: F[4] = 1']
            L += [f'_v, _q = sat(_a {"-" if op & 1 else "+"} _b, -0x80000000, 0x7FFFFFFF)', 'if _q: F[4] = 1', f'r[{d}] = _v & M']
            return L, False
        if (ins & 0x0F900090) == 0x01000080: # SMLAxy SMLAWy SMULWy SMLALxy SMULxy
            op, d, a_, s_, m = (ins >> 21) & 3, (ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF
            x, y = (ins >> 5) & 1, (ins >> 6) & 1
            hn = f's16(r[{m}] >> 16)' if x else f's16(r[{m}])'
            hm = f's16(r[{s_}] >> 16)' if y else f's16(r[{s_}])'
            if op == 0:
                return [f'_v = {hn} * {hm} + s32(r[{a_}])', f'r[{d}] = _v & M', 'if _v != s32(_v & M): F[4] = 1'], False
            if op == 1:
                L = [f'_v = (s32(r[{m}]) * {hm}) >> 16']
                if x: # SMULWy
                    return L + [f'r[{d}] = _v & M'], False
                return L + [f'_v += s32(r[{a_}])', f'r[{d}] = _v & M', 'if _v != s32(_v & M): F[4] = 1'], False
            if op == 2:
                return [f'_v = ((r[{d}] << 32) | r[{a_}]) + {hn} * {hm}', '_v &= 0xFFFFFFFFFFFFFFFF', f'r[{a_}] = _v & M', f'r[{d}] = _v >> 32'], False
            return [f'r[{d}] = ({hn} * {hm}) & M'], False
        if (ins & 0x0FF000F0) == 0x00400090: # UMAAL
            hi, lo, s_, m = (ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF
            return [f'_v = r[{m}] * r[{s_}] + r[{hi}] + r[{lo}]', f'r[{lo}] = _v & M', f'r[{hi}] = _v >> 32'], False
        if (ins & 0x0F800FF0) == 0x01800F90: # LDREX and STREX families
            kind, n, d, m = (ins >> 21) & 3, (ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xF
            if (ins >> 20) & 1:
                if kind == 1:
                    return [f'_v = LDREX(8, r[{n}])', f'r[{d}] = _v & M', f'r[{d + 1}] = _v >> 32'], False
                return [f'r[{d}] = LDREX({(4, 8, 1, 2)[kind]}, r[{n}])'], False
            if kind == 1:
                return [f'r[{d}] = STREX(8, r[{n}], r[{m}] | (r[{m + 1}] << 32))'], False
            return [f'r[{d}] = STREX({(4, 8, 1, 2)[kind]}, r[{n}], r[{m}])'], False
        if (ins & 0x0FFFFFF0) == 0x01200070 or (ins & 0x0FF000F0) == 0x01200070: # BKPT
            return [f'raise CpuError("breakpoint at {pc:#x}")'], True
        return None

    def _arm_media(self, ins, pc):
        """ARMv6 media instructions."""
        n, d, m = (ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xF
        rs = (ins >> 8) & 0xF
        if (ins & 0x0F800010) == 0x06000010: # parallel add and subtract
            op1, op2 = (ins >> 20) & 7, (ins >> 5) & 7
            if op1 in (0, 4) or op2 in (5, 6):
                return [f'raise CpuError("undefined at {pc:#x}")'], True
            return [f'r[{d}] = PAR({op1}, {op2}, r[{n}], r[{m}])'], False
        if (ins & 0x0FF00030) == 0x06800010: # PKHBT PKHTB
            imm = (ins >> 7) & 0x1F
            if ins & 0x40:
                sh = f'((s32(r[{m}]) >> {imm or 32}) & 0xFFFF)'
                return [f'r[{d}] = (r[{n}] & 0xFFFF0000) | {sh}'], False
            return [f'r[{d}] = (r[{n}] & 0xFFFF) | ((r[{m}] << {imm}) & 0xFFFF0000)'], False
        if (ins & 0x0FA00030) == 0x06A00010: # SSAT USAT
            sat_imm, imm, asr = (ins >> 16) & 0x1F, (ins >> 7) & 0x1F, (ins >> 6) & 1
            src = f'(s32(r[{m}]) >> {imm or 32})' if asr else f's32((r[{m}] << {imm}) & M)'
            if ins & (1 << 22):
                lo, hi = 0, (1 << sat_imm) - 1
            else:
                lo, hi = -(1 << sat_imm), (1 << sat_imm) - 1
            return [f'_v, _q = sat({src}, {lo}, {hi})', 'if _q: F[4] = 1', f'r[{d}] = _v & M'], False
        if (ins & 0x0FB00FF0) == 0x06A00F30: # SSAT16 USAT16
            sat_imm = (ins >> 16) & 0xF
            if ins & (1 << 22):
                lo, hi = 0, (1 << sat_imm) - 1
            else:
                lo, hi = -(1 << sat_imm), (1 << (sat_imm)) - 1
            return [f'_a, _q1 = sat(s16(r[{m}]), {lo}, {hi})', f'_b, _q2 = sat(s16(r[{m}] >> 16), {lo}, {hi})', 'if _q1 or _q2: F[4] = 1', f'r[{d}] = (_a & 0xFFFF) | ((_b & 0xFFFF) << 16)'], False
        if (ins & 0x0F8003F0) == 0x06800070: # extend, with add
            op, rot = (ins >> 20) & 7, ((ins >> 10) & 3) * 8
            v = f'ror(r[{m}], {rot})'
            if op == 0: # SXTB16 SXTAB16
                L = [f'_v = {v}', '_l = s8(_v) & 0xFFFF', '_h = s8(_v >> 16) & 0xFFFF']
                if n != 15:
                    L += [f'_l = (_l + r[{n}]) & 0xFFFF', f'_h = (_h + (r[{n}] >> 16)) & 0xFFFF']
                return L + [f'r[{d}] = _l | (_h << 16)'], False
            if op == 4: # UXTB16 UXTAB16
                L = [f'_v = {v}', '_l = _v & 0xFF', '_h = (_v >> 16) & 0xFF']
                if n != 15:
                    L += [f'_l = (_l + r[{n}]) & 0xFFFF', f'_h = (_h + (r[{n}] >> 16)) & 0xFFFF']
                return L + [f'r[{d}] = _l | (_h << 16)'], False
            ext = {2: f's8({v})', 3: f's16({v})', 6: f'({v} & 0xFF)', 7: f'({v} & 0xFFFF)'}.get(op)
            if ext is None:
                return [f'raise CpuError("undefined at {pc:#x}")'], True
            if n != 15:
                ext = f'(r[{n}] + {ext})'
            return [f'r[{d}] = {ext} & M'], False
        if (ins & 0x0FF00FF0) == 0x06800FB0: # SEL
            mask = '((0xFF if S[2] & 1 else 0) | (0xFF00 if S[2] & 2 else 0) | (0xFF0000 if S[2] & 4 else 0) | (0xFF000000 if S[2] & 8 else 0))'
            return [f'_k = {mask}', f'r[{d}] = (r[{n}] & _k) | (r[{m}] & ~_k & M)'], False
        if (ins & 0x0FFF0FF0) == 0x06BF0F30: # REV
            return [f'_v = r[{m}]', f'r[{d}] = ((_v & 0xFF) << 24) | ((_v & 0xFF00) << 8) | ((_v >> 8) & 0xFF00) | (_v >> 24)'], False
        if (ins & 0x0FFF0FF0) == 0x06BF0FB0: # REV16
            return [f'_v = r[{m}]', f'r[{d}] = ((_v & 0x00FF00FF) << 8) | ((_v >> 8) & 0x00FF00FF)'], False
        if (ins & 0x0FFF0FF0) == 0x06FF0FB0: # REVSH
            return [f'_v = r[{m}]', f'r[{d}] = (((_v & 0xFF) << 8) | ((_v >> 8) & 0xFF)) if not _v & 0x80 else ((((_v & 0xFF) << 8) | ((_v >> 8) & 0xFF)) | 0xFFFF0000)'], False
        if (ins & 0x0F800010) == 0x07000010: # signed multiplies, destination in bits 16-19
            op1, op2 = (ins >> 20) & 7, (ins >> 5) & 7
            dd, a_, mm, nn = (ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF
            sw = f'ror(r[{mm}], 16)' if op2 & 1 else f'r[{mm}]'
            prods = [f'_p1 = s16(r[{nn}]) * s16(_m)', f'_p2 = s16(r[{nn}] >> 16) * s16(_m >> 16)']
            if op1 == 0 and op2 in (0, 1, 2, 3):
                comb = '_p1 + _p2' if op2 < 2 else '_p1 - _p2'
                L = [f'_m = {sw}'] + prods + [f'_v = {comb}']
                if a_ != 15:
                    L.append(f'_v += s32(r[{a_}])')
                return L + [f'r[{dd}] = _v & M', 'if _v != s32(_v & M): F[4] = 1'], False
            if op1 == 4 and op2 in (0, 1, 2, 3):
                comb = '_p1 + _p2' if op2 < 2 else '_p1 - _p2'
                return [f'_m = {sw}'] + prods + [f'_v = ((r[{dd}] << 32) | r[{a_}]) + {comb}', '_v &= 0xFFFFFFFFFFFFFFFF', f'r[{a_}] = _v & M', f'r[{dd}] = _v >> 32'], False
            if op1 == 5 and op2 in (0, 1, 6, 7):
                rnd = '0x80000000' if op2 & 1 else '0'
                prod = f's32(r[{nn}]) * s32(r[{mm}])'
                if op2 >= 6:
                    acc = f'(s32(r[{a_}]) << 32) - {prod}'
                elif a_ != 15:
                    acc = f'(s32(r[{a_}]) << 32) + {prod}'
                else:
                    acc = prod
                return [f'r[{dd}] = (({acc} + {rnd}) >> 32) & M'], False
            return [f'raise CpuError("undefined media {ins:#010x} at {pc:#x}")'], True
        if (ins & 0x0FF000F0) == 0x07800010: # USAD8 USADA8
            dd, a_, mm, nn = (ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF
            L = [f'_v = sum(abs(((r[{nn}] >> s) & 0xFF) - ((r[{mm}] >> s) & 0xFF)) for s in (0, 8, 16, 24))']
            if a_ != 15:
                L.append(f'_v += r[{a_}]')
            return L + [f'r[{dd}] = _v & M'], False
        return [f'raise CpuError("undefined media {ins:#010x} at {pc:#x}")'], True

    def _arm_coproc(self, ins, pc):
        """MRC, MCR and VFP data processing and register transfers."""
        cp = (ins >> 8) & 0xF
        t = (ins >> 12) & 0xF
        if ins & 0x10:
            opc1, L, crn, opc2, crm = (ins >> 21) & 7, (ins >> 20) & 1, (ins >> 16) & 0xF, (ins >> 5) & 7, ins & 0xF
            if cp == 15:
                if L:
                    if t == 15:
                        return [f'raise CpuError("mrc to flags at {pc:#x}")'], True
                    return [f'r[{t}] = CP15R({crn}, {opc1}, {crm}, {opc2})'], False
                return [f'CP15W({crn}, {opc1}, {crm}, {opc2}, {"%d" % (pc + 8) if t == 15 else "r[%d]" % t})'], False
            if cp == 10 and opc1 == 7: # VMRS VMSR
                if L:
                    if t == 15:
                        return ['_f = VMRS(1)', 'F[0], F[1], F[2], F[3] = _f >> 31, (_f >> 30) & 1, (_f >> 29) & 1, (_f >> 28) & 1'], False
                    return [f'r[{t}] = VMRS({crn})'], False
                return [f'VMSR({crn}, r[{t}])'], False
            if cp == 10 and opc1 == 0: # VMOV between a core and a single register
                s = (crn << 1) | ((ins >> 7) & 1)
                return [f'r[{t}] = VW[{s}]'] if L else [f'VW[{s}] = r[{t}]'], False
            if cp == 11 and (opc1 & 6) == 0: # VMOV between a core register and half a double
                w = 2 * (crn | (((ins >> 7) & 1) << 4)) + (opc1 & 1)
                return [f'r[{t}] = VW[{w}]'] if L else [f'VW[{w}] = r[{t}]'], False
            return [f'raise CpuError("coprocessor transfer {ins:#010x} at {pc:#x}")'], True
        if cp not in (10, 11):
            return [f'raise CpuError("cdp at {pc:#x}")'], True
        dbl = cp == 11
        D, N, Mb = (ins >> 22) & 1, (ins >> 7) & 1, (ins >> 5) & 1
        vd, vn, vm = (ins >> 12) & 0xF, (ins >> 16) & 0xF, ins & 0xF
        if dbl:
            d, n, m = vd | (D << 4), vn | (N << 4), vm | (Mb << 4)
        else:
            d, n, m = (vd << 1) | D, (vn << 1) | N, (vm << 1) | Mb
        o = (((ins >> 23) & 1) << 2) | ((ins >> 20) & 3)
        op = (ins >> 6) & 1
        if o < 4 or o == 4:
            name = {(0, 0): 'mla', (0, 1): 'mls', (1, 0): 'nmls', (1, 1): 'nmla', (2, 0): 'mul', (2, 1): 'nmul', (3, 0): 'add', (3, 1): 'sub', (4, 0): 'div'}.get((o, op))
            if name is None:
                return [f'raise CpuError("vfp {ins:#010x} at {pc:#x}")'], True
            return [f'V.dp("{name}", {dbl}, {d}, {n}, {m})'], False
        if o != 7 or not (ins >> 6) & 1:
            return [f'raise CpuError("vfp {ins:#010x} at {pc:#x}")'], True
        opc2, e = vn, (ins >> 7) & 1
        if opc2 == 0:
            return [f'V.un("{"abs" if e else "mov"}", {dbl}, {d}, {m})'], False
        if opc2 == 1:
            return [f'V.un("{"sqrt" if e else "neg"}", {dbl}, {d}, {m})'], False
        if opc2 in (4, 5):
            return [f'V.cmp({dbl}, {d}, {None if opc2 == 5 else m})'], False
        if opc2 == 7 and e: # between single and double
            dd = ((vd << 1) | D) if dbl else (vd | (D << 4))
            return [f'V.cvt_sd({dd}, {m}, {not dbl})'], False
        if opc2 == 8: # integer to floating point, source in a single register
            mi = (vm << 1) | Mb
            return [f'V.cvt_from_int({d}, {dbl}, {mi}, {bool(e)})'], False
        if opc2 in (12, 13): # floating point to integer, result in a single register
            di = (vd << 1) | D
            return [f'V.cvt_to_int({di}, {dbl}, {m}, {opc2 == 13}, {bool(e)})'], False
        return [f'raise CpuError("vfp {ins:#010x} at {pc:#x}")'], True

    def _arm_coproc_mem(self, ins, pc):
        """VFP loads, stores and transfers of two core registers."""
        cp = (ins >> 8) & 0xF
        if cp not in (10, 11):
            return [f'raise CpuError("coprocessor memory at {pc:#x}")'], True
        dbl = cp == 11
        P, U, D, W, L = (ins >> 24) & 1, (ins >> 23) & 1, (ins >> 22) & 1, (ins >> 21) & 1, (ins >> 20) & 1
        n, vd, imm = (ins >> 16) & 0xF, (ins >> 12) & 0xF, ins & 0xFF
        if (ins & 0x0FE00000) == 0x0C400000: # VMOV of two core registers
            t, t2, vm, Mb = vd, n, ins & 0xF, (ins >> 5) & 1
            if dbl:
                w = 2 * (vm | (Mb << 4))
            else:
                w = (vm << 1) | Mb
            if L:
                return [f'r[{t}] = VW[{w}]', f'r[{t2}] = VW[{w + 1}]'], False
            return [f'VW[{w}] = r[{t}]', f'VW[{w + 1}] = r[{t2}]'], False
        first = 2 * (vd | (D << 4)) if dbl else (vd << 1) | D
        base = f'({(pc + 8) & ~3})' if n == 15 else f'r[{n}]'
        if P and not W: # VLDR VSTR
            words = 2 if dbl else 1
            L_ = [f'a = ({base} {"+" if U else "-"} {imm * 4}) & M']
        elif not P and U or P and not U and W: # VLDM VSTM
            words = imm
            if P:
                L_ = [f'a = ({base} - {imm * 4}) & M']
            else:
                L_ = [f'a = {base}']
            if W:
                L_.append(f'r[{n}] = (a + {imm * 4}) & M' if U else f'r[{n}] = a')
        else:
            return [f'raise CpuError("vfp memory form at {pc:#x}")'], True
        for i in range(words):
            at = f'(a + {4 * i}) & M'
            if L:
                L_.append(f'VW[{first + i}] = ld32({at})')
            else:
                L_.append(f'st32({at}, VW[{first + i}])')
        return L_, False

    def _arm_dp(self, ins, pc):
        op, s = (ins >> 21) & 0xF, (ins >> 20) & 1
        n, d = (ins >> 16) & 0xF, (ins >> 12) & 0xF
        if ins & (1 << 25):
            rot = ((ins >> 8) & 0xF) * 2
            imm = ins & 0xFF
            v = ((imm >> rot) | (imm << (32 - rot))) & M if rot else imm
            b, carry = str(v), (str(v >> 31) if rot else 'F[2]')
            extra = 8
        elif ins & 0x10:
            m, rs, kind = ins & 0xF, (ins >> 8) & 0xF, (ins >> 5) & 3
            extra = 12
            rm = str(pc + 12) if m == 15 else f'r[{m}]'
            pre = [f'_v, _c = shr({kind}, {rm}, r[{rs}] & 0xFF, F[2])']
            b, carry = '_v', '_c'
        else:
            m, kind, amt = ins & 0xF, (ins >> 5) & 3, (ins >> 7) & 0x1F
            extra = 8
            rm = str(pc + 8) if m == 15 else f'r[{m}]'
            b, carry = _sh_imm(kind, rm, amt)
        a = str(pc + extra) if n == 15 else f'r[{n}]'
        lines, writes = _alu(op, a, b, s, carry)
        if not (ins & (1 << 25)) and ins & 0x10:
            lines = pre + lines
        if writes:
            if d == 15:
                if s:
                    return lines + [f'raise CpuError("exception return at {pc:#x}")'], True
                return lines + ['return res & ~3'], True
            lines.append(f'r[{d}] = res')
        return lines, False

    def _arm_mul(self, ins):
        d, n, s_, m = (ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF
        expr = f'r[{m}] * r[{s_}]' + (f' + r[{n}]' if ins & (1 << 21) else '')
        L = [f'res = ({expr}) & M', f'r[{d}] = res']
        if ins & (1 << 20):
            L += ['F[0] = res >> 31', 'F[1] = 1 if res == 0 else 0']
        return L, False

    def _arm_mull(self, ins):
        hi, lo, s_, m = (ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 8) & 0xF, ins & 0xF
        if ins & (1 << 22):
            L = [f'x = ((r[{m}] ^ 0x80000000) - 0x80000000) * ((r[{s_}] ^ 0x80000000) - 0x80000000)']
        else:
            L = [f'x = r[{m}] * r[{s_}]']
        if ins & (1 << 21):
            L.append(f'x += (r[{hi}] << 32) | r[{lo}]')
        L += ['x &= 0xFFFFFFFFFFFFFFFF', f'r[{lo}] = x & M', f'r[{hi}] = x >> 32']
        if ins & (1 << 20):
            L += ['F[0] = (x >> 63) & 1', 'F[1] = 1 if x == 0 else 0']
        return L, False

    def _arm_single(self, ins, pc):
        P, U, B, W, Lb = (ins >> 24) & 1, (ins >> 23) & 1, (ins >> 22) & 1, (ins >> 21) & 1, (ins >> 20) & 1
        n, d = (ins >> 16) & 0xF, (ins >> 12) & 0xF
        if ins & (1 << 25):
            m, kind, amt = ins & 0xF, (ins >> 5) & 3, (ins >> 7) & 0x1F
            off, _ = _sh_imm(kind, str(pc + 8) if m == 15 else f'r[{m}]', amt)
        else:
            off = str(ins & 0xFFF)
        base = str(pc + 8) if n == 15 else f'r[{n}]'
        sign = '+' if U else '-'
        L = [f'b = {base}', f'o = {off}']
        if P:
            L.append(f'a = (b {sign} o) & M')
        else:
            L.append('a = b')
        wb = (not P) or W
        if Lb:
            L.append('_t = ld8(a)' if B else '_t = ldw(a)')
            if wb:
                L.append(f'r[{n}] = (b {sign} o) & M' if not P else f'r[{n}] = a')
            if d == 15:
                return L + self._load_pc('_t'), True
            L.append(f'r[{d}] = _t')
            return L, False
        val = str(pc + (8 if self.v6 else 12)) if d == 15 else f'r[{d}]'
        L.append(f'st8(a, {val})' if B else (f'st32(a, {val})' if self.v6 else f'st32(a & ~3, {val})'))
        if wb:
            L.append(f'r[{n}] = (b {sign} o) & M' if not P else f'r[{n}] = a')
        return L, False

    def _arm_half(self, ins, pc):
        P, U, I, W, Lb = (ins >> 24) & 1, (ins >> 23) & 1, (ins >> 22) & 1, (ins >> 21) & 1, (ins >> 20) & 1
        n, d, sh = (ins >> 16) & 0xF, (ins >> 12) & 0xF, (ins >> 5) & 3
        off = str(((ins >> 4) & 0xF0) | (ins & 0xF)) if I else f'r[{ins & 0xF}]'
        base = str(pc + 8) if n == 15 else f'r[{n}]'
        sign = '+' if U else '-'
        L = [f'b = {base}', f'o = {off}', f'a = (b {sign} o) & M' if P else 'a = b']
        wb = (not P) or W
        wbl = (f'r[{n}] = (b {sign} o) & M' if not P else f'r[{n}] = a') if wb else None
        if self.v6 and not Lb and sh in (2, 3): # LDRD STRD
            if sh == 2:
                L += [f'_t = ld32(a)', f'_u = ld32((a + 4) & M)']
                if wbl:
                    L.append(wbl)
                return L + [f'r[{d}] = _t', f'r[{d + 1}] = _u'], False
            L += [f'st32(a, r[{d}])', f'st32((a + 4) & M, r[{d + 1}])']
            if wbl:
                L.append(wbl)
            return L, False
        if Lb:
            L.append({1: '_t = ldh(a)', 2: '_t = ldsb(a)', 3: '_t = ldsh(a)'}[sh])
            if wbl:
                L.append(wbl)
            if d == 15:
                return L + ['return _t & ~3'], True
            L.append(f'r[{d}] = _t')
            return L, False
        if sh != 1:
            return [f'raise CpuError("doubleword at {pc:#x}")'], True
        val = str(pc + (8 if self.v6 else 12)) if d == 15 else f'r[{d}]'
        L.append(f'st16(a, {val})' if self.v6 else f'st16(a & ~1, {val})')
        if wbl:
            L.append(wbl)
        return L, False

    def _arm_block(self, ins, pc):
        P, U, Sb, W, Lb = (ins >> 24) & 1, (ins >> 23) & 1, (ins >> 22) & 1, (ins >> 21) & 1, (ins >> 20) & 1
        n = (ins >> 16) & 0xF
        regs = [i for i in range(16) if ins & (1 << i)]
        if not regs or Sb:
            return [f'raise CpuError("block transfer form at {pc:#x}")'], True
        k = len(regs)
        start = {(0, 1): 0, (1, 1): 4, (0, 0): -4 * k + 4, (1, 0): -4 * k}[(P, U)]
        L = [f'b = r[{n}]', f'a = (b + {start}) & ~3']
        ends = False
        for i, reg in enumerate(regs):
            at = f'(a + {4 * i}) & M'
            if Lb:
                if reg == 15:
                    L.append(f'_pc = ld32({at})')
                    ends = True
                else:
                    L.append(f'r[{reg}] = ld32({at})')
            else:
                val = str(pc + (8 if self.v6 else 12)) if reg == 15 else ('b' if reg == n else f'r[{reg}]')
                L.append(f'st32({at}, {val})')
        if W and not (Lb and n in regs):
            L.append(f'r[{n}] = (b {"+" if U else "-"} {4 * k}) & M')
        if ends:
            L += self._load_pc('_pc')
        return L, ends

    def _thumb(self, pc):
        ins = self.mem.ld16(pc)
        nxt = pc + 2
        hi = ins >> 11
        v6 = self.v6

        def lo(x):
            return f'r[{x & 7}]'

        if hi < 3: # shift by immediate
            kind, amt, s_, d = hi, (ins >> 6) & 0x1F, (ins >> 3) & 7, ins & 7
            v, c = _sh_imm(kind, f'r[{s_}]', amt)
            L = [f'_c = {c}', f'res = {v}', f'r[{d}] = res', 'F[0] = res >> 31', 'F[1] = 1 if res == 0 else 0', 'F[2] = _c']
            return L, False
        if hi == 3: # add / sub
            d, s_, x = ins & 7, (ins >> 3) & 7, (ins >> 6) & 7
            b = str(x) if ins & 0x400 else f'r[{x}]'
            L, _ = _alu(2 if ins & 0x200 else 4, f'r[{s_}]', b, 1, 'F[2]')
            return L + [f'r[{d}] = res'], False
        if hi < 8: # mov / cmp / add / sub immediate
            op, d, imm = (ins >> 11) & 3, (ins >> 8) & 7, ins & 0xFF
            alu = (13, 10, 4, 2)[op]
            L, w = _alu(alu, f'r[{d}]', str(imm), 1, 'F[2]')
            return L + ([f'r[{d}] = res'] if w else []), False
        if (ins >> 10) == 0x10: # ALU
            op, s_, d = (ins >> 6) & 0xF, (ins >> 3) & 7, ins & 7
            a, b = f'r[{d}]', f'r[{s_}]'
            if op in (2, 3, 4, 7): # shifts by register
                kind = {2: 0, 3: 1, 4: 2, 7: 3}[op]
                L = [f'res, _c = shr({kind}, {a}, {b} & 0xFF, F[2])', f'r[{d}] = res', 'F[0] = res >> 31', 'F[1] = 1 if res == 0 else 0', 'F[2] = _c']
                return L, False
            if op == 9: # neg
                L, _ = _alu(3, a, '0', 1, 'F[2]')
                L[0], L[1] = f'a = {b}', 'b = 0'
                return L + [f'r[{d}] = res'], False
            if op == 13: # mul
                return [f'res = ({a} * {b}) & M', f'r[{d}] = res', 'F[0] = res >> 31', 'F[1] = 1 if res == 0 else 0'], False
            alu = {0: 0, 1: 1, 5: 5, 6: 6, 8: 8, 10: 10, 11: 11, 12: 12, 14: 14, 15: 15}[op]
            L, w = _alu(alu, a, b, 1, 'F[2]')
            return L + ([f'r[{d}] = res'] if w else []), False
        if (ins >> 10) == 0x11: # hi register operations, BX
            op = (ins >> 8) & 3
            d = (ins & 7) | ((ins >> 4) & 8)
            s_ = (ins >> 3) & 0xF
            src = str(pc + 4) if s_ == 15 else f'r[{s_}]'
            if op == 3:
                link = [f'r[14] = {nxt | 1}'] if v6 and ins & 0x80 else [] # BLX
                return [f'_t = {src}'] + link + ['if not _t & 1:', '    S[0] = 0', '    return _t & ~3', 'return _t & ~1'], True
            dst = str(pc + 4) if d == 15 else f'r[{d}]'
            if op == 1:
                L, _ = _alu(10, dst, src, 1, 'F[2]')
                return L, False
            res = f'({dst} + {src}) & M' if op == 0 else src
            if d == 15:
                return [f'return ({res}) & ~1'], True
            return [f'r[{d}] = {res}'], False
        if hi == 9: # ldr pc-relative
            d = (ins >> 8) & 7
            return [f'r[{d}] = ld32({((pc + 4) & ~3) + (ins & 0xFF) * 4})'], False
        if (ins >> 12) == 5: # register offset
            op, m, n, d = (ins >> 9) & 7, (ins >> 6) & 7, (ins >> 3) & 7, ins & 7
            a = f'a = (r[{n}] + r[{m}]) & M'
            w4, w2 = ('a', 'a') if v6 else ('a & ~3', 'a & ~1')
            ops = [f'st32({w4}, r[{d}])', f'st16({w2}, r[{d}])', f'st8(a, r[{d}])', f'r[{d}] = ldsb(a)', f'r[{d}] = ldw(a)', f'r[{d}] = ldh(a)', f'r[{d}] = ld8(a)', f'r[{d}] = ldsh(a)']
            return [a, ops[op]], False
        if (ins >> 13) == 3: # immediate offset, word or byte
            Bb, Lb, imm, n, d = (ins >> 12) & 1, (ins >> 11) & 1, (ins >> 6) & 0x1F, (ins >> 3) & 7, ins & 7
            off = imm if Bb else imm * 4
            L = [f'a = (r[{n}] + {off}) & M']
            if Lb:
                L.append(f'r[{d}] = ' + ('ld8(a)' if Bb else 'ldw(a)'))
            else:
                L.append(f'st8(a, r[{d}])' if Bb else (f'st32(a, r[{d}])' if v6 else f'st32(a & ~3, r[{d}])'))
            return L, False
        if (ins >> 12) == 8: # halfword immediate
            Lb, imm, n, d = (ins >> 11) & 1, (ins >> 6) & 0x1F, (ins >> 3) & 7, ins & 7
            L = [f'a = (r[{n}] + {imm * 2}) & M']
            L.append(f'r[{d}] = ldh(a)' if Lb else (f'st16(a, r[{d}])' if v6 else f'st16(a & ~1, r[{d}])'))
            return L, False
        if (ins >> 12) == 9: # sp-relative
            Lb, d, imm = (ins >> 11) & 1, (ins >> 8) & 7, (ins & 0xFF) * 4
            L = [f'a = (r[13] + {imm}) & M']
            L.append(f'r[{d}] = ldw(a)' if Lb else (f'st32(a, r[{d}])' if v6 else f'st32(a & ~3, r[{d}])'))
            return L, False
        if (ins >> 12) == 10: # address from pc or sp
            d, imm = (ins >> 8) & 7, (ins & 0xFF) * 4
            if ins & 0x800:
                return [f'r[{d}] = (r[13] + {imm}) & M'], False
            return [f'r[{d}] = {((pc + 4) & ~3) + imm}'], False
        if (ins >> 8) == 0xB0: # sp adjust
            imm = (ins & 0x7F) * 4
            return [f'r[13] = (r[13] {"-" if ins & 0x80 else "+"} {imm}) & M'], False
        if v6 and (ins >> 8) == 0xB2: # extend
            op, m, d = (ins >> 6) & 3, (ins >> 3) & 7, ins & 7
            return [[f'r[{d}] = s16(r[{m}]) & M', f'r[{d}] = s8(r[{m}]) & M', f'r[{d}] = r[{m}] & 0xFFFF', f'r[{d}] = r[{m}] & 0xFF'][op]], False
        if v6 and (ins >> 8) == 0xBA: # byte reversal
            op, m, d = (ins >> 6) & 3, (ins >> 3) & 7, ins & 7
            if op == 0:
                return [f'_v = r[{m}]', f'r[{d}] = ((_v & 0xFF) << 24) | ((_v & 0xFF00) << 8) | ((_v >> 8) & 0xFF00) | (_v >> 24)'], False
            if op == 1:
                return [f'_v = r[{m}]', f'r[{d}] = ((_v & 0x00FF00FF) << 8) | ((_v >> 8) & 0x00FF00FF)'], False
            if op == 3:
                return [f'_v = r[{m}]', f'_h = ((_v & 0xFF) << 8) | ((_v >> 8) & 0xFF)', f'r[{d}] = _h | 0xFFFF0000 if _h & 0x8000 else _h'], False
        if v6 and (ins & 0xFFE8) == 0xB660: # CPS
            return [], False
        if (ins >> 12) == 0xB and ((ins >> 9) & 3) == 2: # push / pop
            regs = [i for i in range(8) if ins & (1 << i)]
            if ins & 0x800: # pop
                if ins & 0x100:
                    regs.append(15)
                L = ['a = r[13]']
                for i, reg in enumerate(regs):
                    L.append(f'_pc = ld32((a + {4 * i}) & M)' if reg == 15 else f'r[{reg}] = ld32((a + {4 * i}) & M)')
                L.append(f'r[13] = (a + {4 * len(regs)}) & M')
                if 15 in regs:
                    if v6:
                        return L + ['if not _pc & 1:', '    S[0] = 0', '    return _pc & ~3', 'return _pc & ~1'], True
                    return L + ['return _pc & ~1'], True
                return L, False
            if ins & 0x100:
                regs.append(14)
            k = len(regs)
            L = [f'a = (r[13] - {4 * k}) & M']
            for i, reg in enumerate(regs):
                L.append(f'st32((a + {4 * i}) & M, r[{reg}])')
            L.append('r[13] = a')
            return L, False
        if (ins >> 12) == 0xC: # ldmia / stmia
            Lb, n = (ins >> 11) & 1, (ins >> 8) & 7
            regs = [i for i in range(8) if ins & (1 << i)]
            if not regs:
                return [f'raise CpuError("empty list at {pc:#x}")'], True
            L = [f'a = r[{n}] & ~3']
            for i, reg in enumerate(regs):
                if Lb:
                    L.append(f'r[{reg}] = ld32((a + {4 * i}) & M)')
                else:
                    L.append(f'st32((a + {4 * i}) & M, r[{reg}])')
            if not (Lb and n in regs):
                L.append(f'r[{n}] = (a + {4 * len(regs)}) & M')
            return L, False
        if (ins >> 12) == 0xD:
            cond = (ins >> 8) & 0xF
            if cond == 0xF:
                return [f'r[15] = {nxt}', f'SWI({ins & 0xFF})', f'return {nxt}'], True
            if cond == 0xE:
                return [f'raise CpuError("undefined at {pc:#x}")'], True
            off = ins & 0xFF
            if off & 0x80:
                off -= 0x100
            target = (pc + 4 + off * 2) & M
            return [f'if {COND[cond]}:', f'    return {target}', f'return {nxt}'], True
        if hi == 0x1C: # b
            off = ins & 0x7FF
            if off & 0x400:
                off -= 0x800
            return [f'return {(pc + 4 + off * 2) & M}'], True
        if hi == 0x1E: # bl, first half
            off = ins & 0x7FF
            if off & 0x400:
                off -= 0x800
            return [f'r[14] = {(pc + 4 + (off << 12)) & M}'], False
        if hi == 0x1F: # bl, second half
            off = (ins & 0x7FF) << 1
            return [f'_t = (r[14] + {off}) & M', f'r[14] = {nxt | 1}', 'return _t & ~1'], True
        if v6 and hi == 0x1D and not ins & 1: # blx, second half, to ARM
            off = (ins & 0x7FF) << 1
            return [f'_t = (r[14] + {off}) & ~3 & M', f'r[14] = {nxt | 1}', 'S[0] = 0', 'return _t'], True
        return [f'raise CpuError("undefined thumb {ins:#06x} at {pc:#x}")'], True
