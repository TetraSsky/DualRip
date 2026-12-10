"""Sound hardware channels, rendered from their registers."""
import struct

import numpy as np

from ..period import first_start, log_starts, nearest_start, plays_loop, wave_period
from ..sdat.channel import Reg
from ..sdat.cprims import ARM7_CLOCK
from ..sdat.tables import WAVEDUTYTBL
from ...formats.sdat.swar import decode_adpcm

class Wave:
    """Samples of one wave as read from memory by the hardware."""
    __slots__ = ('data', 'loopStart', 'length')

    def __init__(self, raw, fmt, pnt, length):
        if fmt == 0:
            self.data = np.frombuffer(raw, dtype=np.int8).astype(np.int32) << 8
            self.loopStart, self.length = pnt * 4, length * 4
        elif fmt == 1:
            self.data = np.frombuffer(raw[:len(raw) & ~1], dtype='<i2').astype(np.int32)
            self.loopStart, self.length = pnt * 2, length * 2
        else: # IMA-ADPCM, first word is the header
            self.data = decode_adpcm(raw)
            self.loopStart, self.length = ((pnt - 1) * 8 if pnt else 0), length * 8

class Voice:
    """One hardware channel."""

    def __init__(self, ch):
        self.ch = ch
        self.reg = Reg()
        self.active = False
        self.loop_pass_sample = None
        self.since = None # output sample at which the note started
        self.starts = [] # output samples where the loop restarted since the note started

    def start(self, regs, mem, waves, now):
        """Latches the source and restarts playback at output sample now."""
        cnt, sad, tmr, pnt, length = struct.unpack_from('<IIHHI', regs, 0)
        reg = self.reg
        fmt = (cnt >> 29) & 3
        reg.samplePosition = -3.0
        self.loop_pass_sample = None
        self.since, self.starts = now, []
        if fmt == 3: # tones and noise start one step later than waves
            reg.samplePosition = -1.0
            reg.psgX, reg.psgLast, reg.psgLastCount = 0x7FFF, 0, 0
            reg.source = None
        else:
            sad &= 0x07FFFFFC
            length &= 0x3FFFFF
            key = (sad, fmt, pnt, length)
            w = waves.get(key)
            if w is None:
                w = waves[key] = Wave(mem.read(sad, (pnt + length) * 4), fmt, pnt, length)
            reg.source = w
            reg.loopStart, reg.length = w.loopStart, w.length
            reg.totalLength = w.loopStart + w.length
        self.active = True

    def period(self):
        return wave_period(self.reg, self.ch)

    def in_loop(self):
        return plays_loop(self.reg, self.ch, self.loop_pass_sample)

    def heads_to_loop(self):
        """True when the voice plays its loop or its playhead reaches one."""
        return self.in_loop() or self.period() > 0

    def loop_since(self):
        """Output sample from which the loop plays."""
        return self.since if self.reg.format == 3 else self.loop_pass_sample

    def first_start(self, t, upto):
        return first_start(self, self.reg, self.ch, t, upto)

    def nearest_start(self, t, tol, upto):
        return nearest_start(self, self.reg, self.ch, t, tol, upto)

    def apply(self, regs, rate):
        """Applies the control and timer registers of this frame to the channel."""
        cnt, _sad, tmr = struct.unpack_from('<IIH', regs, 0)
        reg = self.reg
        reg.set_cr(cnt)
        reg.enable = self.active
        reg.timer = tmr
        reg.sampleIncrease = (ARM7_CLOCK / (rate * 2.0)) / (0x10000 - tmr)

    def block(self, n, produce, owner):
        """Advances n output samples, returns (left, right) int64 arrays when produce is set."""
        reg = self.reg
        inc = reg.sampleIncrease
        pos0 = reg.samplePosition
        if inc <= 0:
            return None
        positions = pos0 + inc * np.arange(n, dtype=np.float64)
        samples = None
        log_starts(self, reg, self.ch, pos0, n, owner.emitted)
        if reg.format != 3:
            totalLen = reg.totalLength
            loopStart = reg.loopStart
            loopLen = reg.length
            fpos = np.floor(positions)
            if produce:
                data = reg.source.data
                idx0 = fpos.astype(np.int64)
                valid = idx0 >= 0
                if reg.repeatMode == 1 and loopLen > 0:
                    big = idx0 >= totalLen
                    if big.any():
                        idx0 = np.where(big, loopStart + (idx0 - loopStart) % loopLen, idx0)
                    idx1 = idx0 + 1
                    big1 = idx1 >= totalLen
                    if big1.any():
                        idx1 = np.where(big1, loopStart + (idx1 - loopStart) % loopLen, idx1)
                else:
                    valid &= idx0 < totalLen
                    idx1 = np.minimum(idx0 + 1, totalLen - 1)
                hi = len(data) - 1
                d0 = data[np.minimum(np.maximum(idx0, 0), hi)]
                d1 = data[np.minimum(np.maximum(idx1, 0), hi)]
                frac = positions - fpos
                samples = (d0 + frac * (d1 - d0)).astype(np.int64)
                samples[~valid] = 0
            if reg.repeatMode == 1 and self.loop_pass_sample is None:
                # first sample where the playhead enters the loop
                if pos0 + inc * n > loopStart:
                    k0 = 0 if pos0 >= loopStart else int(np.ceil((loopStart - pos0) / inc))
                    if k0 < n:
                        self.loop_pass_sample = owner.emitted + k0
            new_pos = pos0 + inc * n
            if reg.repeatMode == 1 and loopLen > 0:
                while new_pos >= totalLen:
                    new_pos -= loopLen
            reg.samplePosition = new_pos
            if reg.repeatMode != 1 and new_pos >= totalLen:
                self.active = False # end of a one-shot wave stops the channel
        elif self.ch < 8:
            if produce:
                samples = np.zeros(n, dtype=np.int64)
            reg.samplePosition = pos0 + inc * n
        elif self.ch < 14:
            if produce:
                duty = np.asarray(WAVEDUTYTBL[reg.waveDuty * 8:reg.waveDuty * 8 + 8], dtype=np.int64)
                idx = np.floor(positions).astype(np.int64)
                samples = duty[idx & 0x7]
                samples[idx < 0] = 0
            reg.samplePosition = pos0 + inc * n
        else:
            if produce:
                samples = np.zeros(n, dtype=np.int64)
            psgX, psgLast, psgLastCount = reg.psgX, reg.psgLast, reg.psgLastCount
            fl = np.floor(positions).astype(np.int64)
            for k in range(n):
                cur = fl[k]
                if cur < 0:
                    continue
                if psgLastCount != cur:
                    for _ in range(cur - psgLastCount):
                        if psgX & 1:
                            psgX = (psgX >> 1) ^ 0x6000
                            psgLast = -0x7FFF
                        else:
                            psgX >>= 1
                            psgLast = 0x7FFF
                    psgLastCount = cur
                if produce:
                    samples[k] = psgLast
            reg.psgX, reg.psgLast, reg.psgLastCount = psgX, psgLast, psgLastCount
            reg.samplePosition = pos0 + inc * n
        if not produce:
            return None
        datashift = 4 if reg.volumeDiv == 3 else reg.volumeDiv
        if reg.volumeMul != 127:
            samples = (samples * reg.volumeMul) >> 7
        samples >>= datashift
        panning = reg.panning
        left = samples if panning == 0 else (samples * (127 - panning)) >> 7
        right = samples if panning == 127 else (samples * panning) >> 7
        if panning == 0:
            right = np.zeros_like(samples)
        elif panning == 127:
            left = np.zeros_like(samples)
        return left, right
