"""ARM7 sound driver of a ROM, run frame by frame on the CPU interpreter."""
import struct

from .cpu import Memory, Cpu, CpuError
from .image import arm7_sections
from .locate import locate

from ..sdat.tables import GETPITCHTBL, GETVOLTBL

MAIN, MAIN_SIZE = 0x02000000, 0x01000000
WRAM, WRAM_SIZE = 0x037F8000, 0x00018000
IO, IO_SIZE = 0x04000000, 0x00010000
VRAM, VRAM_SIZE = 0x06000000, 0x00040000 # ARM7 VRAM banks C and D can hold driver code
SOUND_REGS = 0x04000400
RET = 0x0F000000 # return address that ends a call
DRAWN = RET + 0x10 # return address of a sequence draw, which passes its value to the renderer
STACK_TOP = 0x0380FF00
DATA = 0x02200000 # base of the sequence, bank and wave archives
SHARED = 0x02180000 # work area shared with the game

class SoundProgram:
    """ARM7 program of a ROM with its sound driver entry points."""

    def __init__(self, sections, entry):
        self.sections = sections
        self.entry = entry
        self.codes = {}

    @classmethod
    def from_rom(cls, rom):
        """Sound driver of a ROM, or None when its code is not found."""
        try:
            sections = arm7_sections(rom)
            found = cls(sections, locate(sections))
        except (LookupError, struct.error, ValueError):
            return None
        return found

class _Io:
    """IO page, plain memory except the sound registers, whose start bits follow the channels."""

    def __init__(self, drv):
        self.drv = drv
        self.buf = None

    def read(self, a, n):
        d = self.drv
        if SOUND_REGS <= a < SOUND_REGS + 0x120:
            off = a - SOUND_REGS
            for ch in range(16):
                b = d.regs[ch * 0x10 + 3]
                d.regs[ch * 0x10 + 3] = (b | 0x80) if d.voices[ch].active else (b & 0x7F)
            return int.from_bytes(d.regs[off:off + n], 'little')
        o = a - IO
        return int.from_bytes(self.buf[o:o + n], 'little')

    def write(self, a, n, v):
        o = a - IO
        data = (v & ((1 << 8 * n) - 1)).to_bytes(n, 'little')
        self.buf[o:o + n] = data
        if SOUND_REGS <= a < SOUND_REGS + 0x120:
            self.drv._sound_write(a - SOUND_REGS, n, data)

class Driver:
    """Driver in its own memory, with 16 channels."""

    def __init__(self, program, voices, on_start, on_random):
        self.program = program
        self.e = program.entry
        self.voices = voices
        self.on_start = on_start # called with the channel whose start bit was set
        self.on_random = on_random # called with the value of a sequence draw, returns the replacement value
        self._back = None
        self.mem = mem = Memory()
        for base, size in ((MAIN, MAIN_SIZE), (WRAM, WRAM_SIZE), (RET, 0x1000), (VRAM, VRAM_SIZE)):
            mem.map(base, size)
        # 64 KiB of ARM7 work RAM mirrors up to the end of its region
        for alias in range(0x03810000, 0x04000000, 0x10000):
            mem.mirror(alias, 0x10000, 0x03800000)
        io = _Io(self)
        io.buf = mem.map(IO, IO_SIZE, io)
        for base, data in program.sections:
            if data:
                mem.write(base, data)
        self.cpu = Cpu(mem, program.codes)
        self.cpu.swi = self._swi
        self.cpu.hooks[self.e['CalcRandom'] & ~1] = self._draw
        self.cpu.hooks[DRAWN] = self._drawn
        self.regs = bytearray(0x120)

    def _draw(self, pc):
        # frame draw returns to the frame caller, sequence draws return through DRAWN
        r = self.cpu.r
        if r[14] != RET:
            self._back, r[14] = r[14], DRAWN
        return pc

    def _drawn(self, pc):
        r = self.cpu.r
        r[0] = self.on_random(r[0])
        self.cpu.S[0] = self._back & 1
        return self._back & ~1

    def _sound_write(self, off, n, data):
        self.regs[off:off + n] = data
        if off < 0x100:
            ch, r = divmod(off, 0x10)
            if r <= 3 < r + n: # control byte holding the start bit
                started = self.regs[ch * 0x10 + 3] & 0x80
                if started and not self.voices[ch].active:
                    self.on_start(ch)
                elif not started:
                    self.voices[ch].active = False

    def _swi(self, n):
        """Handles the BIOS calls of the driver, pitch and volume tables and sound bias."""
        r = self.cpu.r
        if n == 0x1B:
            r[0] = GETPITCHTBL[r[0]]
        elif n == 0x1C:
            r[0] = GETVOLTBL[r[0]]
        elif n not in (0x08, 0x0A): # sound bias
            raise CpuError(f'BIOS call {n:#x}')

    def call(self, addr, *args):
        r = self.cpu.r
        for i, v in enumerate(args):
            r[i] = v & 0xFFFFFFFF
        r[13] = STACK_TOP
        r[14] = RET
        self.cpu.S[0] = 0
        self.cpu.run(addr, RET)
        return r[0]

    def init(self):
        """Runs the sound thread setup up to its first frame wait, with a shared work area."""
        e = self.e
        r = self.cpu.r
        r[13] = STACK_TOP
        r[14] = RET
        self.cpu.run(e['SndThread'], e['InitUntil'])
        self.cpu.S[0] = 0
        # sequence variables start at -1, tick counters at 0
        shared = bytearray(0x280)
        for at in range(0x20, 0x280, 2):
            if at < 0x260 and (at - 0x20) % 0x24 >= 0x20:
                continue
            shared[at:at + 2] = b'\xff\xff'
        self.mem.write(SHARED, bytes(shared))
        self.mem.write(e['shared_ptr'], struct.pack('<I', SHARED))

    def load(self, blob, bank, swars):
        """Addresses of the sequence, bank and wave archives after placement."""
        at = DATA
        placed = {}
        for name, data in (('seq', blob), ('bank', bank)) + tuple((f'swar{i}', w) for i, w in enumerate(swars)):
            if data is None:
                continue
            placed[name] = at
            self.mem.write(at, bytes(data))
            at = (at + len(data) + 0x1F) & ~0x1F
        for i in range(4):
            w = placed.get(f'swar{i}', 0)
            self.mem.write(placed['bank'] + 0x18 + 8 * i, struct.pack('<II', w, 0))
        return placed

    def start(self, seq_addr, offset, bank_addr, volume, prio):
        e = self.e
        self.call(e['UpdateExChannel'])
        self.call(e['StartSeq'], 0, seq_addr, offset, bank_addr)
        player = e['players']
        # channel priority and volume in decibels, as player parameters
        self.mem.write(player + 4, bytes([prio & 0xFF]))
        self.mem.write(player + 6, struct.pack('<h', volume))

    def step(self, first=False):
        """One driver frame."""
        e = self.e
        if not first:
            self.call(e['UpdateExChannel'])
        self.call(e['SeqMain'], 1)
        self.call(e['ExChannelMain'], 1)
        self.call(e['CalcRandom'])
