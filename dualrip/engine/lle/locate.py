"""Entry points of the sound driver in an ARM7 program, ARM or Thumb."""
import struct
from .decode import ARM, THUMB, decode, decode_table

RNG_POOL = struct.pack('<II', 1664525, 1013904223) # random generator multiplier and increment of the driver
WINDOW = 8

class Code:
    """Program sections addressed by RAM address."""

    def __init__(self, sections):
        self.secs = [(base, bytes(data)) for base, data in sections if data]

    def section(self, addr):
        for base, data in self.secs:
            if base <= addr < base + len(data):
                return base, data
        return None, None

    def decode(self, mode, addr):
        base, data = self.section(addr)
        if data is None:
            return None
        x = decode(data, mode, addr - base)
        if x is None:
            return None
        x.addr += base
        if x.target is not None:
            x.target += base
        return x

    def run(self, mode, start, end):
        out, a = [], start
        while a < end:
            x = self.decode(mode, a)
            if x is None:
                break
            out.append(x)
            a += x.size
        return out

    def word(self, addr):
        base, data = self.section(addr)
        if data is None or addr + 4 > base + len(data):
            return None
        return struct.unpack_from('<I', data, addr - base)[0]

    def literal(self, mode, x):
        """Value a pc-relative load reads, or None."""
        if mode == ARM:
            if x.kind == 'ldr' and x.rn == 15 and x.width == 4 and x.raw & 0x0E000000 == 0x04000000:
                return self.word(x.addr + 8 + x.imm)
            return None
        if (x.raw & 0xF800) == 0x4800 and x.size == 2:
            return self.word(((x.addr + 4) & ~3) + (x.raw & 0xFF) * 4)
        return None

    def calls(self):
        """Calls in both instruction sets as {target: [(mode, site)]}."""
        out = {}
        for base, data in self.secs:
            for off in range(0, len(data) - 3, 4):
                w = struct.unpack_from('<I', data, off)[0]
                if (w & 0xFF000000) == 0xEB000000:
                    out.setdefault(base + off + 8 + ((((w & 0xFFFFFF) ^ 0x800000) - 0x800000) << 2), []).append((ARM, base + off))
            for off in range(0, len(data) - 3, 2):
                h, h2 = struct.unpack_from('<HH', data, off)
                if h >> 11 == 0x1E and h2 >> 11 == 0x1F:
                    t = base + off + 4 + ((((h & 0x7FF) ^ 0x400) - 0x400) << 12) + ((h2 & 0x7FF) << 1)
                    out.setdefault(t, []).append((THUMB, base + off))
        return out

def _func_start(code, mode, site, span=0x200):
    step = 4 if mode == ARM else 2
    a = site
    while a > site - span:
        x = code.decode(mode, a)
        if x is not None and x.kind == 'push' and (mode == THUMB or x.cond == 14):
            return a
        a -= step
    return None

def _bl_sites(code, mode, start, end):
    return [(x.addr, x.target) for x in code.run(mode, start, end) if x.kind == 'bl']

def locate(sections):
    """Dict of driver entry point addresses, bit 0 set for Thumb functions."""
    code = Code(sections)
    calls = code.calls()
    rng = None
    for base, data in code.secs:
        p = data.find(RNG_POOL)
        while p != -1 and rng is None:
            pool = base + p
            near = [t for t in calls if pool - 0x40 <= t < pool]
            for t in sorted(near, reverse=True):
                for mode, site in calls[t]:
                    start = _func_start(code, mode, site)
                    if start is None:
                        continue
                    seq = _bl_sites(code, mode, start, site + 4)
                    if len(seq) >= 15 and seq[-1][1] == t:
                        rng, thread, mode_ = t, (start, seq), mode
                        break
                if rng is not None:
                    break
            p = data.find(RNG_POOL, p + 4)
    if rng is None:
        raise LookupError('sound thread not found')
    mode = mode_
    start, seq = thread
    loop = [t for _, t in seq[-7:]]
    thumb = 1 if mode == THUMB else 0
    e = {
        'mode': mode, 'SndThread': start | thumb, 'InitUntil': seq[-7][0],
        'UpdateExChannel': loop[1] | thumb, 'CommandProc': loop[2] | thumb, 'SeqMain': loop[3] | thumb,
        'ExChannelMain': loop[4] | thumb, 'UpdateSharedWork': loop[5] | thumb, 'CalcRandom': loop[6] | thumb,
    }
    # StartSeq is the first call of case 0 of the command switch
    ins = code.run(mode, loop[2], loop[2] + 0x200)
    for i, c in enumerate(ins):
        if c.kind != 'cmp' or c.imm is None:
            continue
        base, data = code.section(c.addr)
        win = [code.decode(mode, x.addr) for x in ins[i + 1:i + 1 + WINDOW]]
        local = [decode(data, mode, x.addr - base) for x in win]
        table = decode_table(data, mode, local, c.imm)
        if table:
            case0 = table[0][0] + base
            first = next((t for _, t in _bl_sites(code, mode, case0, case0 + 0x40)), None)
            if first is not None:
                e['StartSeq'] = first | thumb
                break
    if 'StartSeq' not in e:
        raise LookupError('command switch not found')
    # players is the first address loaded by the start function, shared_ptr the first one loaded by the shared work update
    for x in code.run(mode, e['StartSeq'] & ~1, (e['StartSeq'] & ~1) + 0x60):
        v = code.literal(mode, x)
        if v is not None:
            e['players'] = v
            break
    for x in code.run(mode, loop[5], loop[5] + 0x40):
        v = code.literal(mode, x)
        if v is not None:
            e['shared_ptr'] = v
            break
    return e
