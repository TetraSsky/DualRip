"""Addresses the player needs, located in the game's code."""

import bisect
import re
import struct
from array import array
from collections import Counter, defaultdict
from difflib import SequenceMatcher

from ..lle.decode import arm_token, arm_first_reg, arm_imms
from .templates import TEMPLATES

BASE = 0x100000
PROBE = 0x23000000 # scratch object for running constructors
ARGS = (0, 1, 2, 3)

LCG_MULTIPLIER = 1664525 # multiplier of the driver's random generator

class LocateError(LookupError):
    pass

def _branch_target(w, site):
    imm = w & 0xFFFFFF
    if imm & 0x800000:
        imm -= 1 << 24
    return site + 8 + imm * 4

class Code:
    """Code section of a program with its function starts and branch sites."""

    def __init__(self, image):
        self.data = image.code
        self.tsize = image.text_size
        self.layout = image.layout
        self.words = words = array('I')
        words.frombytes(self.data[:self.tsize & ~3])
        self.branches = defaultdict(list) # target -> b and bl sites, any condition
        self.calls = defaultdict(list) # target -> unconditional bl sites
        starts = set()
        end = BASE + self.tsize
        for i, w in enumerate(words):
            if (w >> 25) & 7 == 5 and w >> 28 != 15:
                site = BASE + 4 * i
                t = _branch_target(w, site)
                self.branches[t].append(site)
                if w >> 24 & 1:
                    if BASE <= t < end:
                        starts.add(t)
                    if w >> 28 == 14:
                        self.calls[t].append(site)
            elif w & 0xFFFF4000 == 0xE92D4000:
                starts.add(BASE + 4 * i)
        # functions reached only through tables (vtables, callbacks)
        rest = array('I')
        rest.frombytes(self.data[self.tsize & ~3:(len(self.data) - 4) & ~3])
        for v in rest:
            if BASE <= v < end and not v & 3:
                starts.add(v)
        self.starts = sorted(starts)
        self._tokens = {}
        self._token_of = {}

    def word(self, a):
        return struct.unpack_from('<I', self.data, a - BASE)[0]

    def owner(self, a):
        return self.starts[bisect.bisect_right(self.starts, a) - 1]

    def bounds(self, f):
        k = bisect.bisect_right(self.starts, f)
        end = self.starts[k] if k < len(self.starts) else f + 0x400
        return min(end, f + 0x4000, BASE + self.tsize)

    def func_start(self, a):
        """Nearest prologue that saves lr at or before a."""
        i = (a - BASE) >> 2
        while i > 0:
            if self.words[i] & 0xFFFF4000 == 0xE92D4000:
                return BASE + 4 * i
            i -= 1
        return None

    def real_start(self, a):
        """Start of the function containing a."""
        i = (a - BASE) >> 2
        while i > 0:
            i -= 1
            w = self.words[i]
            if w == 0xE12FFF1E or w & 0xFFFF8000 == 0xE8BD8000:
                break
        last = BASE + 4 * i
        k = bisect.bisect_right(self.starts, last)
        return self.starts[k] if k < len(self.starts) and self.starts[k] <= a else last + 4

    def literal_users(self, value):
        """Addresses of 'ldr rX, [pc, #imm]' whose literal is value."""
        out = []
        pattern = struct.pack('<I', value)
        at = self.data.find(pattern, 0, self.tsize)
        while at != -1:
            if not at & 3:
                for back in range(4, 4096, 4):
                    o = at - back
                    if o < 0:
                        break
                    w = self.words[o >> 2]
                    if w & 0x0F7F0000 == 0x051F0000 and (w >> 23) & 1 and o + 8 + (w & 0xFFF) == at:
                        out.append(BASE + o)
            at = self.data.find(pattern, at + 1, self.tsize)
        return out

    def literal(self, a):
        """Literal value loaded by the pc-relative ldr at a."""
        w = self.word(a)
        return self.word(a + 8 + (w & 0xFFF))

    def callers(self, f):
        """Functions holding a branch to f."""
        return sorted({self.owner(c) for c in self.branches.get(f, ())})

    def callers_of(self, f):
        """Functions calling f or the guard placed before it."""
        entries = [f]
        # optional guard 'cmp r0, #0 / bxeq lr' before the prologue
        if self.word(f - 8) == 0xE3500000:
            entries.append(f - 8)
        return sorted({self.func_start(c) for e in entries for c in self.branches.get(e, ())})

    def token(self, w):
        t = self._token_of.get(w)
        if t is None:
            t = self._token_of[w] = arm_token(w)
        return t

    def tokens(self, f, limit=3000):
        got = self._tokens.get(f)
        if got is None:
            end = min(self.bounds(f), f + 4 * limit)
            i = (f - BASE) >> 2
            got = self._tokens[f] = [self.token(w) for w in self.words[i:i + ((end - f) >> 2)]]
        return got

    def shape(self, name, pool=None):
        """Functions most like the template, best first."""
        t = TEMPLATES[name]
        h = Counter(x.split()[0] for x in t)
        scored = []
        for f in (pool if pool is not None else self.starts):
            ct = self.tokens(f)
            if pool is None:
                if not 0.6 * len(t) <= len(ct) <= 1.6 * len(t) + 4:
                    continue
                if sum((h & Counter(x.split()[0] for x in ct)).values()) / max(len(t), len(ct)) < 0.5:
                    continue
            scored.append((SequenceMatcher(None, t, ct, autojunk=False).ratio(), f))
        if not scored:
            raise LocateError(name)
        return sorted(scored, reverse=True)

# instruction fields

def _dp_imm(w):
    """Immediate operand of a data processing instruction, or None."""
    if w >> 25 & 1:
        r = (w >> 8 & 0xF) * 2
        v = w & 0xFF
        return ((v >> r) | (v << (32 - r))) & 0xFFFFFFFF if r else v
    if not w & 0x10 and w >> 7 & 31:
        return w >> 7 & 31 # a shift by an immediate
    return None

def _is_dp(w, opcode):
    return w >> 28 != 15 and w & 0x0C000000 == 0 and w >> 21 & 15 == opcode and not (w & 0x02000090 == 0x90) and w & 0x01900000 != 0x01000000

def _mov_imm(w):
    """(rd, value) of an unconditional 'mov rd, #value'."""
    if w & 0x0FF00000 == 0x03A00000 and w >> 28 == 14:
        r = (w >> 8 & 0xF) * 2
        v = w & 0xFF
        return w >> 12 & 15, ((v >> r) | (v << (32 - r))) & 0xFFFFFFFF if r else v
    return None

def _mov_reg(w):
    """(rd, rm) of an unconditional 'mov rd, rm'."""
    if w & 0x0FFF0FF0 == 0x01A00000 and w >> 28 == 14:
        return w >> 12 & 15, w & 15
    return None

def _str_imm(w, byte):
    """(rt, rn, offset) of an unconditional 'str[b] rt, [rn, #offset]' without writeback."""
    if w >> 28 == 14 and w & 0x0F700000 == (0x05400000 if byte else 0x05000000) and w >> 23 & 1:
        return w >> 12 & 15, w >> 16 & 15, w & 0xFFF
    return None

def _strb_offset(w):
    """Signed offset of an unconditional 'strb' with an immediate offset."""
    if w >> 28 == 14 and w & 0x0E500000 == 0x04400000 and not (w >> 24 & 1 and (w >> 21 & 1 or not w & 0xFFF)):
        return w & 0xFFF if w >> 23 & 1 else -(w & 0xFFF)
    return None

def _is_pop(w, any_condition=False):
    return (w >> 28 != 15 if any_condition else w >> 28 == 14) and (w & 0x0FFF0000 == 0x08BD0000 or w & 0x0FFF0FFF == 0x049D0004)

def _pops_pc(w):
    return (w & 0x0FFF0000 == 0x08BD0000 and w & 0x8000) or w & 0x0FFFFFFF == 0x049DF004

def _is_bx_lr(w):
    return w == 0xE12FFF1E

# the driver

def jump_tables(code):
    """(address, base subtracted, last case) of every 'ldr pc, [pc, rX, lsl #2]' table."""
    out = []
    for i, w in enumerate(code.words):
        if w & 0x0FFFFFF0 != 0x079FF100:
            continue
        reg = w & 0xF
        base = lim = None
        for back in range(1, 7):
            if i - back < 0:
                break
            p = code.words[i - back]
            if p >> 28 == 15:
                continue
            if _is_dp(p, 10) and p >> 16 & 15 == reg and lim is None:
                lim = _dp_imm(p)
            if _is_dp(p, 2) and p >> 12 & 15 == reg and base is None:
                base = _dp_imm(p)
        out.append((BASE + 4 * i, base, lim))
    return out

def locate_driver(code):
    """Addresses of the driver's interpreter, frame, random draw and system initialization."""
    found = jump_tables(code)
    out = {}
    # function holding the 0x80 command table, other command tables nearby
    for a, b, l in found:
        if b == 0x80 and l is not None and l >= 9:
            f = code.func_start(a)
            if any(f <= t[0] < f + 0x1000 and t[1] in (0xC0, 0xC1, 0xCD, 0xDA) for t in found):
                out['interpreter'] = f
    if 'interpreter' not in out:
        raise LocateError('sequence interpreter')
    # command processor, a switch of about sixty cases on the id byte at +4
    procs = []
    for a, b, l in found:
        if b is None and l is not None and 40 <= l <= 90:
            f = code.func_start(a)
            if a - f <= 0x40 and any(code.word(x) & 0xFFF00FFF == 0xE5D00004 for x in range(f, a, 4)):
                procs.append(f)
    frames = None
    for f in procs:
        callers = code.callers_of(f)
        if len(callers) != 1:
            continue
        got = code.callers_of(callers[0])
        if got:
            frames = got
    if not frames:
        raise LocateError('driver frame')
    frame = frames[0]
    out['frame'] = [frame, code.bounds(frame)]
    # random draw: the interpreter's call that steps the driver's generator
    end = code.bounds(out['interpreter'])
    steps = {code.real_start(u) for u in code.literal_users(LCG_MULTIPLIER)}
    draws = sorted({t for t, sites in code.calls.items() if t in steps and any(out['interpreter'] <= s < end for s in sites)})
    if len(draws) != 1:
        raise LocateError('random draw')
    out['random'] = draws[0]
    # per-frame entry called by the sound thread, falling through or branching into the frame
    wrappers = [BASE + o for o in range(frame - BASE - 0x80, frame - BASE, 4) if code.words[o >> 2] & 0xFFFF4000 == 0xE92D4000]
    wrappers += [code.func_start(c) for c in code.branches.get(frame, ())]
    for w in wrappers:
        users = code.literal_users(w)
        if users:
            inits = code.callers_of(code.func_start(users[0]))
            if inits:
                out['system_init'] = inits[0]
            break
    if 'system_init' not in out:
        raise LocateError('sound system initialization')
    return out

def snd_start(code, span=48):
    """Calls of the nn::snd start-up after its dsp::DSP connection."""
    users = {code.owner(u) for m in re.finditer(rb'dsp::DSP\x00', code.data) for u in code.literal_users(BASE + m.start())}
    if not users:
        raise LocateError('dsp::DSP connection')
    connect = min(users)
    site = min(code.branches[connect])
    seq, written = [connect], False
    for a in range(site + 4, site + 4 + 4 * span, 4):
        w = code.word(a)
        if w >> 24 == 0xEB:
            if not written:
                seq.append(_branch_target(w, a))
            written = False
        elif w & 0x0FFFFFF0 in (0x012FFF10, 0x012FFF30) and w >> 28 == 14 or w >> 25 == 0x7D or (_is_pop(w, True) and _pops_pc(w)):
            break
        elif _is_pop(w, True):
            # frame popped without return, a tail call by branch or fall-through
            nxt = a + 4
            while code.word(nxt) == 0xE1A00000: # mov r0, r0, a no-op
                nxt += 4
            n = code.word(nxt)
            if n & 0xFF000000 == 0xEA000000:
                seq.append(_branch_target(n, nxt))
            elif nxt in code.starts:
                seq.append(nxt)
            break
        elif arm_first_reg(w) in ARGS:
            written = True
    return seq

def command_map(code):
    """Command allocator and the functions that build each command id."""
    best = None
    for target, calls in code.calls.items():
        if len(calls) < 15:
            continue
        ids = [_command_id_after(code, c) for c in calls]
        hits = sum(1 for x in ids if x is not None)
        if best is None or hits > best[0]:
            best = (hits, target, calls, ids)
    if best is None:
        raise LocateError('driver commands')
    _hits, alloc, calls, ids = best
    senders = defaultdict(set)
    for c, cid in zip(calls, ids):
        if cid is not None:
            senders[cid].add(code.func_start(c))
    return alloc, {k: sorted(v) for k, v in senders.items()}

def _command_id_after(code, site):
    """Command id stored at +4 of the command returned by the call."""
    regs, cmd = {}, {0}
    for a in range(site + 4, site + 4 + 4 * 20, 4):
        w = code.word(a)
        mi, mr = _mov_imm(w), _mov_reg(w)
        if mi:
            regs[mi[0]] = mi[1]
        elif mr and mr[1] in cmd:
            cmd.add(mr[0])
        s = _str_imm(w, True)
        if s and s[1] in cmd and s[2] == 4 and s[0] in regs:
            return regs[s[0]]
        if w >> 24 == 0xEB or w >> 25 == 0x7D or (w >> 28 == 14 and w & 0x0FFFFFF0 in (0x012FFF10, 0x012FFF30)) or _is_pop(w):
            return None
    return None

def start_prepared(code):
    """Candidates for StartPrepared, tiny functions that set a byte cleared by the initialization command."""
    _alloc, senders = command_map(code)
    if 3 not in senders:
        raise LocateError('sound initialization command')
    init = senders[3][0]
    cleared = set()
    for a in range(init, init + 0x400, 4):
        w = code.word(a)
        off = _strb_offset(w)
        if off is not None:
            cleared.add(off)
        if w >> 28 == 14 and _pops_pc(w):
            break
    found = []
    for f in code.starts:
        if f + 24 > BASE + len(code.data):
            continue
        body = []
        for a in range(f, f + 24, 4):
            body.append(code.word(a))
            if _is_bx_lr(body[-1]):
                break
        else:
            continue
        sets_one = any(w >> 28 != 15 and ((w & 0x0DE00000 == 0x01A00000 and w >> 25 & 1 and _dp_imm(w) == 1) or (w & 0x0FB00000 == 0x03000000 and (w & 0xFFF) == 1 and not w >> 16 & 15)) for w in body)
        stores = [w & 0xFFF if w >> 23 & 1 else -(w & 0xFFF) for w in body if w >> 28 != 15 and w & 0x0F700000 == 0x05400000 and w >> 16 & 15 == 0 and w & 0xFFF]
        if sets_one and len(stores) == 1 and stores[0] in cleared and stores[0] != 4:
            found.append((f, stores[0]))
    return found

def start_sound(code, candidates):
    """Candidates that StartSound calls through a virtual call at table slot +8."""
    targets = {f: k for k, (f, _off) in enumerate(candidates)}
    found = set()
    for f in targets:
        for c in code.callers_of(f):
            this = {0} # registers that hold the entry r0
            table = fn = None
            virtual = False
            for a in range(c, code.bounds(c), 4):
                w = code.word(a)
                mr = _mov_reg(w)
                if mr:
                    rd, rm = mr
                    if rm in this:
                        this.add(rd)
                    else:
                        this.discard(rd)
                # ldr rd, [rn, #+imm]
                if not virtual and w >> 28 == 14 and w & 0x0F700000 == 0x05100000 and w >> 23 & 1:
                    rd, rn, off = w >> 12 & 15, w >> 16 & 15, w & 0xFFF
                    if rn in this and off == 0:
                        table = rd
                    elif rn == table and off == 8:
                        fn = rd
                if fn is not None and w >> 28 != 15 and w & 0x0FFFFFF0 == 0x012FFF30 and (w & 15) == fn:
                    virtual = True
                    continue
                if virtual and w >> 28 != 15 and (w >> 24 & 15) == 0xB:
                    # the first call after the virtual one
                    if _branch_target(w, a) in targets:
                        found.add(targets[_branch_target(w, a)])
                    break
    return [candidates[k] for k in sorted(found)]

def _stored_arg(code, f, reg, span):
    """Field offset that the function stores argument reg into."""
    moved = {reg}
    for a in range(f, f + span, 4):
        w = code.word(a)
        mr = _mov_reg(w)
        if mr and mr[1] in moved:
            moved.add(mr[0])
        s = _str_imm(w, False)
        if s and s[0] in moved and s[2]:
            return s[2]
    return None

def _ctor_candidates(code, offsets, max_instr=40):
    """Small functions whose code has one of the offsets as an immediate."""
    out = []
    want = set(offsets)
    for k, f in enumerate(code.starts):
        end = code.starts[k + 1] if k + 1 < len(code.starts) else f + 0x100
        if end - f > 4 * max_instr:
            continue
        i = (f - BASE) >> 2
        if any(want.intersection(arm_imms(w)) for w in code.words[i:i + ((end - f) >> 2)]):
            out.append(f)
            # a literal loaded just before the prologue belongs to the function
            if code.word(f - 4) & 0xFFFF0000 == 0xE59F0000:
                out.append(f - 4)
    return out

def probe_ctors(code, console, dm_init, archive_init):
    """Data manager and in-memory archive constructors, found by probing an object."""
    _ta, _ts, ra, rs = code.layout[:4]
    lo, hi = ra, ra + rs + 0x100000
    console.m.map(PROBE, 0x10000)

    def probe(f):
        console.m.write(PROBE, b'\xaa' * 0x400)
        if console.call(f, (PROBE,), limit=200_000) is None:
            return None
        return console.m.read(PROBE, 0x400)

    word = lambda b, o: struct.unpack_from('<I', b, o)[0]
    x = _stored_arg(code, dm_init, 2, 0x100)
    y = _stored_arg(code, archive_init, 1, 0x200)
    if x is None or y is None:
        raise LocateError('object fields')
    dm, arc = [], []
    for f in _ctor_candidates(code, (x, x - 0xC)):
        obj = probe(f)
        if obj and lo <= word(obj, 0) < hi and word(obj, 0xC) == word(obj, 0) + 0x20 and word(obj, x) == 0:
            dm.append(f)
    for f in _ctor_candidates(code, (y, y - 4, y + 4)):
        obj = probe(f)
        if obj and lo <= word(obj, 0) < hi and word(obj, y) == 0:
            arc.append(f)
    if not dm or not arc:
        raise LocateError('constructors')
    return min(dm), min(arc, key=lambda f: abs(f - archive_init))

def locate(image, boot):
    """Addresses the player needs, probed on a console from boot()."""
    code = Code(image)
    out = locate_driver(code)
    out['snd_start'] = snd_start(code)
    # device memory and the getters of the global it fills
    out['set_device_memory'] = code.shape('set_device_memory')[0][1]
    glob, regs = None, {}
    for a in range(out['set_device_memory'], out['set_device_memory'] + 0x200, 4):
        w = code.word(a)
        if w & 0x0F7F0000 == 0x051F0000 and (w >> 23) & 1:
            regs[(w >> 12) & 0xF] = code.literal(a)
        elif w & 0x0FF00FFF == 0x05800004 and (w >> 16) & 0xF in regs:
            glob = regs[(w >> 16) & 0xF]
            break
    for f in code.starts:
        if code.word(f) == 0xE59F0004 and code.word(f + 12) == glob:
            if code.word(f + 4) == 0xE5900000:
                out['linear_base'] = f
            elif code.word(f + 4) == 0xE5900004:
                out['linear_size'] = f
    if 'linear_base' not in out or 'linear_size' not in out:
        raise LocateError('device memory')
    # archive player, its initialization checks the stream buffer against device memory
    both = sorted(set(code.callers(out['linear_base'])) & set(code.callers(out['linear_size'])))
    out['sap_init'] = code.shape('sap_init', both)[0][1]
    # newer versions load from a single parameter structure first
    out['sap_init_struct'] = int(any(_loads_from_r1(code.word(a)) for a in range(out['sap_init'], out['sap_init'] + 0x30, 4)))
    out['sap_mem'] = code.shape('sap_mem')[0][1]
    # stream buffer size, written as multiply by 5 then shift by 13
    strm = []
    for k, f in enumerate(code.starts):
        e = code.bounds(f)
        if not 0 < e - f <= 0x60:
            continue
        ws = [code.word(a) for a in range(f, e, 4)]
        if any(a & 0xFFF00FF0 == 0xE0800100 and b & 0xFFFF0FF0 == 0xE1A00680 for a, b in zip(ws, ws[1:])):
            strm.append(f)
    if not strm:
        raise LocateError('stream buffer size')
    out['sap_strm'] = min(strm, key=lambda f: abs(f - out['sap_init']))
    # the CSEQ parser's vtable: the interpreter, then its note-on
    pv = next((BASE + o for o in range(code.tsize & ~3, len(code.data) - 4, 4) if code.word(BASE + o) == out['interpreter']), None)
    if pv is None:
        raise LocateError('parser table')
    out['note_on'] = code.word(pv + 4)
    # archive player constructor stores the parser table, newer versions put two destructor slots first
    holder = next((u for back in (0, 4, 8) for u in code.literal_users(pv - back)), None)
    if holder is None:
        raise LocateError('archive player constructor')
    out['sap_ctor'] = code.real_start(holder)
    regs, vtable = {}, None
    for a in range(out['sap_ctor'], out['sap_ctor'] + 0x80, 4):
        w = code.word(a)
        if w >> 28 == 14 and w & 0x0F7F0000 == 0x051F0000:
            regs[w >> 12 & 15] = code.word(a + 8 + ((w & 0xFFF) if w >> 23 & 1 else -(w & 0xFFF)))
            continue
        s = _str_imm(w, False)
        if s and s[1] == 0 and s[2] == 0 and s[0] in regs:
            vtable = regs[s[0]]
            break
        if w >> 28 != 15 and w & 0x0E300000 == 0x08000000 and w >> 16 & 15 == 0:
            first = (w & -w & 0xFFFF).bit_length() - 1 if w & 0xFFFF else None
            if first in regs:
                vtable = regs[first]
                break
    if vtable is None:
        raise LocateError('archive player table')
    out['setup_sound'] = code.word(vtable + 8)
    # per-frame update, the caller of the flush that is not forced
    flush = code.shape('flush')[0][1]
    zero = sorted({code.owner(c) for c in code.branches.get(flush, ()) if any(code.word(c - k) == 0xE3A01000 for k in (4, 8, 12))})
    out['sap_update'] = code.shape('sap_update', zero)[0][1]
    out['dm_init'] = code.shape('dm_init')[0][1]
    out['mem_archive_init'] = code.shape('mem_archive_init')[0][1]
    out['dm_ctor'], out['mem_archive_ctor'] = probe_ctors(code, boot(), out['dm_init'], out['mem_archive_init'])
    # function that StartSound calls once the sound is set up
    out['start_candidates'] = start_sound(code, start_prepared(code))
    if not out['start_candidates']:
        raise LocateError('start function')
    return out

def _loads_from_r1(w):
    """Whether w loads from a base in r1 (word, doubleword or floating point)."""
    if w >> 28 == 15 or (w >> 16 & 15) != 1:
        return False
    if w & 0x0C100000 == 0x04100000 and not (w & 0x02000010 == 0x02000010) and not w >> 22 & 1:
        return True # ldr
    if w & 0x0E1000F0 == 0x000000D0:
        return True # ldrd
    if w & 0x0F300E00 == 0x0D100A00:
        return True # vldr
    return False
