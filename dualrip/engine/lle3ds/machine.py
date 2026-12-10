"""ARM11 core with memory store watches and code hooks."""

import ctypes
import types

from ..lle.cpu import Memory, Cpu, CpuError

M = 0xFFFFFFFF

class WatchedMemory(Memory):
    """Guest memory with store watches over address ranges."""

    def __init__(self):
        super().__init__()
        self.watchers = [] # (lo, hi, callback(address, size, value))
        self.wlo, self.whi = 1, 0

    def _bounds(self):
        self.wlo = min((w[0] for w in self.watchers), default=1)
        self.whi = max((w[1] for w in self.watchers), default=0)

    def _fire(self, a, n, v):
        for lo, hi, cb in list(self.watchers):
            if lo <= a <= hi:
                cb(a, n, v)

    def st32(self, a, v):
        if self.wlo <= a <= self.whi:
            self._fire(a, 4, v & M)
        super().st32(a, v)

    def st16(self, a, v):
        if self.wlo <= a <= self.whi:
            self._fire(a, 2, v & 0xFFFF)
        super().st16(a, v)

    def st8(self, a, v):
        if self.wlo <= a <= self.whi:
            self._fire(a, 1, v & 0xFF)
        super().st8(a, v)

    def map_buffer(self, base, size, buf):
        """Backs the pages from base onward with a host buffer of bytes."""
        for p in range(base >> 16, (base + size + 0xFFFF) >> 16):
            self.pages[p] = (buf, base, None)

class Machine:
    """ARM11 core with its memory, code hooks, store hooks and supervisor calls."""

    def __init__(self):
        self.mem = WatchedMemory()
        self.cpu = Cpu(self.mem, arch=6)
        self.cpu.swi = self._swi
        self.pc = 0
        self.stopped = False
        self.code_at = {} # address -> [(handle, callback)]
        self.code_all = [] # (handle, callback) pairs run before every instruction
        self.on_svc = None
        self.next_handle = 1
        self.handles = {}
        self.single = {} # compiled one-instruction blocks

    def map(self, address, size):
        self.mem.map(address, size)

    def read(self, address, size):
        return bytes(self.mem.read(address, size))

    def write(self, address, data):
        self.mem.write(address, data)

    def word(self, address):
        return self.mem.ld32(address)

    @property
    def r(self):
        return self.cpu.r

    def set_pc(self, v):
        self.pc = v & ~1 & M
        if v & 1:
            self.cpu.S[0] = 1

    def set_cpsr(self, v):
        c = self.cpu
        c.F[:] = [v >> 31 & 1, v >> 30 & 1, v >> 29 & 1, v >> 28 & 1, v >> 27 & 1]
        c.S[0], c.S[1], c.S[2] = v >> 5 & 1, v & 0xDF, (v >> 16) & 0xF

    def thumb(self):
        return bool(self.cpu.S[0])

    def save(self):
        c = self.cpu
        return (list(c.r), list(c.F), list(c.S), self.pc, bytes(c.vfp.r), c.vfp.fpscr, c.vfp.fpexc, c.tls)

    def restore(self, ctx):
        c = self.cpu
        r, F, S, pc, vregs, fpscr, fpexc, tls = ctx
        c.r[:], c.F[:], c.S[:] = r, F, S
        self.pc = pc
        ctypes.memmove(ctypes.addressof(c.vfp.r), vregs, len(vregs))
        c.vfp.fpscr, c.vfp.fpexc, c.tls, c.excl = fpscr, fpexc, tls, None

    def hook_code(self, address, callback):
        """Registers a callback run before the instruction at address (every one if None), returns its handle."""
        h = self.next_handle
        self.next_handle += 1
        if address is None:
            self.code_all.append((h, callback))
        else:
            self.code_at.setdefault(address, []).append((h, callback))
            self.cpu.add_stop(address)
        self.handles[h] = ('code', address)
        return h

    def hook_store(self, lo, hi, callback):
        """Registers a callback(address, size, value) run before a guest store into [lo, hi] lands, returns its handle."""
        h = self.next_handle
        self.next_handle += 1
        self.mem.watchers.append((lo, hi, callback))
        self.mem._bounds()
        self.handles[h] = ('store', callback)
        return h

    def unhook(self, h):
        kind, key = self.handles.pop(h)
        if kind == 'code':
            if key is None:
                self.code_all = [x for x in self.code_all if x[0] != h]
            else:
                self.code_at[key] = [x for x in self.code_at[key] if x[0] != h]
                if not self.code_at[key]:
                    del self.code_at[key]
        else:
            self.mem.watchers = [x for x in self.mem.watchers if x[2] is not key]
            self.mem._bounds()

    def _swi(self, n):
        self.pc = self.cpu.r[15]
        self.on_svc()

    def stop(self):
        self.stopped = True

    def _one(self, pc, thumb):
        key = (pc, thumb)
        code = self.single.get(key)
        if code is None:
            code = self.single[key] = self.cpu._build(pc, thumb, limit=1)[0]
        return types.FunctionType(code, self.cpu.env)

    def run(self, begin, until, count=0):
        """Runs from begin until the pc reaches until, count instructions pass, or a hook stops the core."""
        c = self.cpu
        S = c.S
        if begin & 1:
            S[0] = 1
        pc = begin & ~1 & M
        self.stopped = False
        left = count if count else 1 << 62
        cache = c.cache
        c.add_stop(until)
        try:
            while pc != until and left > 0:
                self.pc = pc
                hooks = self.code_at.get(pc)
                if hooks:
                    for _h, cb in list(hooks):
                        cb()
                if self.code_all:
                    for _h, cb in list(self.code_all):
                        cb()
                if self.stopped:
                    break
                if self.code_all:
                    pc = self._one(pc, S[0])()
                    left -= 1
                else:
                    key = pc * 2 + S[0]
                    blk = cache.get(key)
                    if blk is None:
                        blk = cache[key] = c._compile(pc, S[0])
                    if blk[1] > left:
                        pc = self._one(pc, S[0])()
                        left -= 1
                    else:
                        pc = blk[0]()
                        left -= blk[1]
                        c.executed += blk[1]
                if self.stopped:
                    break
        except CpuError:
            self.pc = pc
            raise
        self.pc = pc
