"""Computes DSP audio frames from the shared memory protocol, without the DSP firmware."""

import array
import os
import struct

from ..period import first_logged, nearest_logged
from .tables import TAPS

SOURCES = 24
FRAME = 160
REGION_STRIDE = 0x10000 # words between the two shared regions
CONFIG_BYTES, STATUS_BYTES = 192, 12
SCALE = 1 << 24 # resampling position fraction
NIBBLES = [0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1]
# DSP data word addresses of the structures, in protocol order
STRUCTURES = [0xBFFF, 0x9E8E, 0x8680, 0xA78E, 0x9430, 0x8400, 0x8540, 0x948E, 0x8710, 0x8410, 0xA90E, 0xAA0E, 0xAACE, 0xAC4E, 0xAC58]
CURVE = array.array('h') # limiter output for every 16-bit input
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'limiter.bin'), 'rb') as _f:
    CURVE.frombytes(_f.read())
MIN_RATE = 1 / 160 # at least one input sample per frame
PHQ = 128 # phase steps the firmware tells apart

def _limit(v):
    """Output stage value of v, soft limited and clamped to 16 bits."""
    if -32768 <= v <= 32767:
        return CURVE[v + 32768]
    u = max(-1.45, min(1.45, v / 32768))
    return _clamp16(int((u - 0.1476 * u * u * u) * 32768))

def _clamp16(v):
    return -32768 if v < -32768 else 32767 if v > 32767 else v

def _f32(b, o):
    return struct.unpack_from('<f', b, o)[0]

def _u32dsp(b, o):
    hi, lo = struct.unpack_from('<HH', b, o)
    return (hi << 16) | lo

class Buffer:
    __slots__ = ('address', 'length', 'adpcm_ps', 'adpcm_yn', 'adpcm_dirty', 'looping', 'buffer_id', 'stereo', 'fmt', 'from_queue', 'play_position', 'played')

    def __init__(self, address, length, adpcm_ps, adpcm_yn, adpcm_dirty, looping, buffer_id, stereo, fmt, from_queue, play_position):
        self.address, self.length, self.adpcm_ps, self.adpcm_yn = address, length, adpcm_ps, adpcm_yn
        self.adpcm_dirty, self.looping, self.buffer_id, self.stereo, self.fmt = adpcm_dirty, looping, buffer_id, stereo, fmt
        self.from_queue, self.play_position, self.played = from_queue, play_position, False

class Source:
    def __init__(self, dsp, index):
        self.dsp, self.index = dsp, index
        self.reset()

    def reset(self):
        self.enabled = False
        self.sync_count = 0
        self.rate = 1.0
        self.interpolation = 0
        self.poly = TAPS[0]
        self.gain = [[0.0] * 4 for _ in range(3)]
        self.prev_gain = None # gains at the end of the last frame, the start of the ramp
        self.coeffs = [0] * 16
        self.yn1 = self.yn2 = 0
        self.stereo = False
        self.fmt = 0
        self.queue = [] # buffers waiting, the lowest id first
        self.current = [] # decoded stereo samples left in the playing buffer
        self.current_id = 0
        self.buffer_update = False
        self.wrapped = False # the playing buffer looped back to its start
        self.heard = False # the source could put something into a mix at the last frame's gains
        self.quiet = 0 # consecutive frames without being heard
        self.wave_peak = 0 # loudest sample of the playing buffer
        self.loop_len = 0 # samples of the looping buffer
        self.since = None # output sample its playback started at, for buffers handed afresh
        self.starts = [] # output samples where its looping buffer started
        self.fresh = False # buffers handed in the frame being made
        self.base = 0 # output sample of the frame being made
        self._out_pos = 0
        self.sample_number = self.next_sample = 0
        self.xn1 = self.xn2 = (0, 0)
        self.hist = [(0, 0)] * 3 # three samples before the current one, for the polyphase filter
        self.fposition = 0
        self.simple, self.biquad = False, False
        self.simple_b0, self.simple_a1 = 1 << 15, 0
        self.bq = [1 << 14, 0, 0, 0, 0] # b0 b1 b2 a1 a2
        self.simple_y = [0, 0]
        self.bq_x1 = [0, 0]; self.bq_x2 = [0, 0]; self.bq_y1 = [0, 0]; self.bq_y2 = [0, 0]
        self.frame = None

    def parse(self, c, coeffs):
        """Applies the dirty parts of a 192-byte configuration block, then clears its flags."""
        dirty = struct.unpack_from('<I', c, 0)[0]
        if not dirty:
            return
        if dirty & (1 << 29): # reset
            self.reset()
            self.fresh = True
        if dirty & (1 << 4): # partial reset, the queue is dropped
            self.queue = []
            self.fresh = True
        if dirty & (1 << 16):
            self.enabled = c[160] != 0
        if dirty & (1 << 28):
            self.sync_count = struct.unpack_from('<H', c, 162)[0]
        if dirty & (1 << 18):
            self.rate = _f32(c, 52)
        if dirty & (1 << 2):
            self.coeffs = list(struct.unpack_from('<16h', coeffs, 0))
        for k in range(3):
            if dirty & (1 << (25 + k)):
                self.gain[k] = list(struct.unpack_from('<4f', c, 4 + 16 * k))
        if dirty & (1 << 22):
            fe = struct.unpack_from('<H', c, 58)[0]
            self.simple, self.biquad = bool(fe & 1), bool(fe & 2)
            if not self.simple:
                self.simple_b0, self.simple_a1, self.simple_y = 1 << 15, 0, [0, 0]
            if not self.biquad:
                self.bq = [1 << 14, 0, 0, 0, 0]
                self.bq_x1, self.bq_x2, self.bq_y1, self.bq_y2 = [0, 0], [0, 0], [0, 0], [0, 0]
        if dirty & (1 << 23):
            self.simple_b0, self.simple_a1 = struct.unpack_from('<hh', c, 60)
        if dirty & (1 << 24):
            a2, a1, b2, b1, b0 = struct.unpack_from('<5h', c, 64)
            self.bq = [b0, b1, b2, a1, a2]
        if dirty & (1 << 17):
            self.interpolation = c[56]
            self.poly = TAPS[min(c[57], 2)] # index clamped to the three polyphase kernels
        flags1 = struct.unpack_from('<H', c, 180)[0]
        if dirty & ((1 << 0) | (1 << 30)):
            self.fmt = (flags1 >> 2) & 3
        if dirty & ((1 << 1) | (1 << 30)):
            self.stereo = (flags1 & 3) == 2
        play_position = 0
        if dirty & (1 << 21):
            play_position = _u32dsp(c, 164)
        if dirty & ((1 << 30) | (1 << 19)):
            self.fresh = True
        if dirty & (1 << 30): # embedded buffer
            flags2 = struct.unpack_from('<H', c, 188)[0]
            self.queue.append(Buffer(_u32dsp(c, 172), _u32dsp(c, 176), struct.unpack_from('<H', c, 182)[0], struct.unpack_from('<hh', c, 184), bool(flags2 & 1), bool(flags2 & 2), struct.unpack_from('<H', c, 190)[0], self.stereo, self.fmt, False, play_position))
        if dirty & (1 << 19): # buffer queue
            mask = struct.unpack_from('<H', c, 74)[0]
            for i in range(4):
                if mask & (1 << i):
                    o = 76 + 20 * i
                    self.queue.append(Buffer(_u32dsp(c, o), _u32dsp(c, o + 4), struct.unpack_from('<H', c, o + 8)[0], struct.unpack_from('<hh', c, o + 10), c[o + 14] != 0, c[o + 15] != 0, struct.unpack_from('<H', c, o + 16)[0], self.stereo, self.fmt, True, 0))
            struct.pack_into('<H', c, 74, 0)
        self.queue.sort(key=lambda b: b.buffer_id)
        struct.pack_into('<I', c, 0, 0)

    def _decode(self, b):
        data = self.dsp.physical(b.address, b.length * (2 if b.fmt == 1 else 1) * (2 if b.stereo else 1) if b.fmt != 2 else (b.length + 13) // 14 * 8)
        n = b.length
        if b.fmt == 1:
            if b.stereo:
                v = struct.unpack_from(f'<{2 * n}h', data)
                return [(v[2 * i], v[2 * i + 1]) for i in range(n)]
            v = struct.unpack_from(f'<{n}h', data)
            return [(x, x) for x in v]
        if b.fmt == 0:
            if b.stereo:
                v = struct.unpack_from(f'<{2 * n}b', data)
                return [(v[2 * i] << 8, v[2 * i + 1] << 8) for i in range(n)]
            v = struct.unpack_from(f'<{n}b', data)
            return [(x << 8, x << 8) for x in v]
        # ADPCM frames of 8 bytes, a header and 14 nibbles
        out = []
        yn1, yn2, co = self.yn1, self.yn2, self.coeffs
        for f in range((n + 13) // 14):
            head = data[8 * f]
            scale = 1 << (head & 0xF)
            idx = (head >> 4) & 7
            c1, c2 = co[2 * idx], co[2 * idx + 1]
            for k in range(14):
                if len(out) >= n:
                    break
                byte = data[8 * f + 1 + k // 2]
                nib = NIBBLES[byte >> 4 if k % 2 == 0 else byte & 0xF]
                val = ((nib * scale) << 11) + 0x400 + c1 * yn1 + c2 * yn2
                val = _clamp16(val >> 11)
                yn2, yn1 = yn1, val
                out.append((val, val))
        self.yn1, self.yn2 = yn1, yn2
        return out

    def dequeue(self):
        if not self.queue:
            return False
        b = self.queue.pop(0)
        if b.adpcm_dirty:
            self.yn1, self.yn2 = b.adpcm_yn
        self.current = self._decode(b)
        self.wave_peak = max((max(abs(l), abs(r)) for l, r in self.current), default=0)
        self.wrapped = b.played
        if b.looping:
            self.loop_len = b.length
            self.starts.append(self.base + self._out_pos)
        self.sample_number = b.play_position if not b.played else 0
        self.next_sample = self.sample_number
        self.current_id = b.buffer_id
        self.buffer_update = b.from_queue and not b.played
        if b.looping:
            b.played = True
            self.queue.append(b)
            self.queue.sort(key=lambda x: x.buffer_id)
        if self.sample_number:
            del self.current[:self.sample_number]
        return True

    def _next(self, pos):
        """Takes the next buffer at output position pos, False when none is queued."""
        self._out_pos = pos
        return self.dequeue()

    def inputs(self):
        """Settings the application set for the source, None when disabled."""
        if not self.enabled:
            return None
        return (self.rate, self.interpolation, id(self.poly), tuple(map(tuple, self.gain)), self.simple, self.biquad, self.simple_b0, self.simple_a1, tuple(self.bq), self.fmt, self.stereo, tuple(self.coeffs), tuple((b.address, b.length, b.looping, b.buffer_id) for b in self.queue))

    def in_loop(self):
        """True when the source plays a looping buffer with nothing else queued."""
        return bool(self.queue) and all(b.looping and b.played for b in self.queue) and self.current_id == self.queue[0].buffer_id

    def heads_to_loop(self):
        """True when the source plays a looping buffer or its last queued buffer loops."""
        return self.in_loop() or (bool(self.queue) and self.queue[-1].looping)

    def loop_since(self):
        """Output sample from which it plays its looping buffer."""
        return self.starts[0] if self.starts else None

    def first_start(self, t, upto):
        """First output sample from t before upto where the looping buffer started, or None."""
        return first_logged(self.starts, t, upto)

    def nearest_start(self, t, tol, upto):
        """Output sample nearest t, within tol, before upto, where its looping buffer started, or None."""
        return nearest_logged(self.starts, t, tol, upto)

    def period(self):
        """Output samples of the looping buffer, or 0 without one."""
        return self.loop_len / self.rate if self.loop_len and self.rate > 0 else 0

    def generate(self):
        """One frame of stereo samples, or None when silent."""
        out = [(0, 0)] * FRAME
        if not self.current and not self._next(0):
            self.enabled = False
            self.buffer_update = True
            self.current_id = 0
            self.frame = None
            return
        pos = 0
        self.sample_number = self.next_sample
        while pos < FRAME:
            if not self.current and not self._next(pos):
                break
            pos = self._step(out, pos)
        self.next_sample += pos
        self._filter(out)
        self.frame = out

    def _step(self, out, outi):
        if self.interpolation == 0:
            return self._polyphase(out, outi)
        return self._linear(out, outi)

    def _polyphase(self, out, outi):
        """Resamples the current buffer with the four-tap polyphase filter."""
        inp = self.hist + self.current
        step = int(max(self.rate, MIN_RATE) * SCALE)
        fpos = self.fposition
        i = 0
        while outi < FRAME:
            i = fpos >> 24
            if i + 3 >= len(inp):
                i = len(inp) - 3
                break
            w0, w1, w2, w3 = self.poly[((fpos & (SCALE - 1)) * PHQ) >> 24]
            a, b, c, d = inp[i], inp[i + 1], inp[i + 2], inp[i + 3]
            out[outi] = (_clamp16(round(w0 * a[0] + w1 * b[0] + w2 * c[0] + w3 * d[0])), _clamp16(round(w0 * a[1] + w1 * b[1] + w2 * c[1] + w3 * d[1])))
            outi += 1
            fpos += step
        self.hist = inp[i:i + 3]
        self.fposition = fpos - i * SCALE
        self.current = inp[i + 3:]
        return outi

    def _linear(self, out, outi):
        """Resamples the current buffer into out from outi, linearly or without interpolation."""
        inp = [self.xn2, self.xn1] + self.current
        step = int(self.rate * SCALE)
        fpos = self.fposition
        inputi = 0
        linear = self.interpolation != 2
        while outi < FRAME:
            inputi = fpos >> 24
            if inputi + 2 >= len(inp):
                inputi = len(inp) - 2
                break
            x0, x1 = inp[inputi], inp[inputi + 1]
            if linear:
                frac = fpos & (SCALE - 1)
                d0 = _clamp16(x1[0] - x0[0])
                d1 = _clamp16(x1[1] - x0[1])
                out[outi] = (_s16(x0[0] + _tdiv(frac * d0, SCALE)), _s16(x0[1] + _tdiv(frac * d1, SCALE)))
            else:
                out[outi] = x0
            outi += 1
            fpos += step
        self.xn2, self.xn1 = inp[inputi], inp[inputi + 1]
        self.fposition = fpos - inputi * SCALE
        self.current = inp[inputi + 2:]
        return outi

    def _filter(self, out):
        if not self.simple and not self.biquad:
            return
        for i, (l, r) in enumerate(out):
            x = [l, r]
            if self.simple:
                y = [_clamp16((self.simple_b0 * x[k] + self.simple_a1 * self.simple_y[k]) >> 15) for k in (0, 1)]
                self.simple_y = y
                x = y
            if self.biquad:
                b0, b1, b2, a1, a2 = self.bq
                y = [_clamp16((b0 * x[k] + b1 * self.bq_x1[k] + b2 * self.bq_x2[k] + a1 * self.bq_y1[k] + a2 * self.bq_y2[k]) >> 14) for k in (0, 1)]
                self.bq_x2, self.bq_x1 = self.bq_x1, x
                self.bq_y2, self.bq_y1 = self.bq_y1, y
                x = y
            out[i] = (x[0], x[1])

    def status(self):
        st = struct.pack('<BBH', 1 if self.enabled else 0, 1 if self.buffer_update else 0, self.sync_count)
        st += struct.pack('<HHHH', self.sample_number >> 16, self.sample_number & 0xFFFF, self.current_id, 0)
        self.buffer_update = False
        return st

def _s16(v):
    v &= 0xFFFF
    return v - 0x10000 if v & 0x8000 else v

def _tdiv(a, b):
    """Integer division truncated toward zero."""
    q = abs(a) // b
    return q if a >= 0 else -q

class HleDsp:
    """Mixer of 24 sources, three intermediate mixes and the final mix, output at 32728 Hz."""

    def __init__(self, dsp_mem, physical, structures=None):
        self.S = list(structures or STRUCTURES)
        self.mem = dsp_mem # 512 KiB DSP memory, data half at +0x40000
        self.physical = physical # (physical address, size) -> bytes
        self.sources = [Source(self, i) for i in range(SOURCES)]
        self.pcm = array.array('h')
        self.pending = [] # samples of the frame being played out
        self.on = False
        self.mixer_volume = [1.0, 1.0, 1.0] # unity until set by the application
        self.mixer_enabled = [False, False]
        self.output_format = 1
        self.clipping = 1 # soft limiter on the output
        self.aux = [None, None]

    def inputs(self):
        """Settings the application set for the mixer."""
        return tuple(self.mixer_volume), tuple(self.mixer_enabled), self.output_format, self.clipping

    def _addr(self, waddr, region):
        return 0x40000 + 2 * (waddr + region * REGION_STRIDE)

    def _region(self):
        """Index of the region last written, the one with the higher frame counter."""
        m = self.mem
        c0 = struct.unpack_from('<H', m, self._addr(self.S[0], 0))[0]
        c1 = struct.unpack_from('<H', m, self._addr(self.S[0], 1))[0]
        if c0 == 0xFFFF and c1 != 0xFFFE:
            return 1
        if c1 == 0xFFFF and c0 != 0xFFFE:
            return 0
        return 0 if c0 > c1 else 1

    def frame(self):
        """Computes one frame and queues its 160 samples for output."""
        m = self.mem
        r = self._region()
        w = 1 - r # statuses and results go to the other region
        cfg = self._addr(self.S[1], r)
        coeffs = self._addr(self.S[3], r)
        stat = self._addr(self.S[2], w)
        mixes = [[[0, 0, 0, 0] for _ in range(FRAME)] for _ in range(3)]
        base = len(self.pcm) // 2 + len(self.pending)
        for i, s in enumerate(self.sources):
            c = bytearray(m[cfg + CONFIG_BYTES * i:cfg + CONFIG_BYTES * (i + 1)])
            was = s.enabled
            s.fresh = False
            s.parse(c, m[coeffs + 32 * i:coeffs + 32 * (i + 1)])
            m[cfg + CONFIG_BYTES * i:cfg + CONFIG_BYTES * (i + 1)] = c
            if s.enabled and (not was or s.fresh or s.since is None):
                s.since, s.starts = base, []
            s.frame = None
            s.heard = False
            s.base = base
            if s.enabled:
                s.generate()
            m[stat + STATUS_BYTES * i:stat + STATUS_BYTES * (i + 1)] = s.status()
        for i, s in enumerate(self.sources):
            if s.enabled and s.frame is not None:
                prev = s.prev_gain or s.gain
                # each product is truncated to an integer, below 1 it adds nothing
                gmax = max(abs(x) for g in (s.gain, prev) for gk in g for x in gk)
                peak = 32768 if any(not b.played for b in s.queue) else s.wave_peak
                s.heard = gmax * peak >= 1
                for k in range(3):
                    n0, n1, n2, n3 = s.gain[k]
                    p0, p1, p2, p3 = prev[k]
                    if not (n0 or n1 or n2 or n3 or p0 or p1 or p2 or p3):
                        continue
                    mix = mixes[k]
                    # gain ramps linearly from the previous frame's value
                    for j, (l, rr) in enumerate(s.frame):
                        t = (j + 1) / FRAME
                        q = mix[j]
                        q[0] += int((p0 + (n0 - p0) * t) * l); q[1] += int((p1 + (n1 - p1) * t) * rr)
                        q[2] += int((p2 + (n2 - p2) * t) * l); q[3] += int((p3 + (n3 - p3) * t) * rr)
            s.quiet = s.quiet + 1 if s.enabled and not s.heard else 0
            s.prev_gain = [list(g) for g in s.gain] if s.enabled else None
        self._mixer_config(r)
        out = self._final(mixes, r, w)
        fin = self._addr(self.S[6], w)
        m[fin:fin + 4 * FRAME] = struct.pack(f'<{2 * FRAME}h', *[v for lr in out for v in lr])
        self.pending.extend(out)

    def _mixer_config(self, r):
        m = self.mem
        a = self._addr(self.S[4], r)
        dirty = struct.unpack_from('<I', m, a)[0]
        if not dirty:
            return
        if dirty & (1 << 8):
            self.mixer_enabled[0] = struct.unpack_from('<H', m, a + 40)[0] != 0
        if dirty & (1 << 9):
            self.mixer_enabled[1] = struct.unpack_from('<H', m, a + 42)[0] != 0
        # master volume and the return volumes of the two auxiliary buses
        for k, bit in enumerate((16, 24, 25)):
            if dirty & (1 << bit):
                self.mixer_volume[k] = _f32(m, a + 4 + 4 * k)
        if dirty & (1 << 26):
            self.output_format = struct.unpack_from('<H', m, a + 22)[0]
        if dirty & (1 << 27):
            self.clipping = struct.unpack_from('<H', m, a + 24)[0]
        struct.pack_into('<I', m, a, 0)

    def _final(self, mixes, r, w):
        m = self.mem
        back_at, send_at = self._addr(self.S[7], r), self._addr(self.S[7], w)
        # auxiliary mixes are sent to the application and return a frame later
        for k in (1, 2):
            if not self.mixer_enabled[k - 1]:
                mixes[k] = [[0, 0, 0, 0] for _ in range(FRAME)]
                continue
            if self.mixer_enabled[k - 1]:
                off = (k - 1) * 4 * FRAME * 4
                back = [[struct.unpack_from('<i', m, back_at + off + 4 * (ch * FRAME + j))[0] for ch in range(4)] for j in range(FRAME)]
                for j in range(FRAME):
                    for ch in range(4):
                        struct.pack_into('<i', m, send_at + off + 4 * (ch * FRAME + j), mixes[k][j][ch])
                mixes[k] = back
        out = [[0, 0] for _ in range(FRAME)]
        for k in range(3):
            gvol = self.mixer_volume[k]
            mix = mixes[k]
            for j in range(FRAME):
                q = mix[j]
                o = out[j]
                if self.output_format == 0:
                    mono = int((gvol * q[0] + gvol * q[1] + gvol * q[2] + gvol * q[3]) / 2)
                    o[0] += mono
                    o[1] += mono
                else:
                    o[0] += int(gvol * q[0] + gvol * q[2])
                    o[1] += int(gvol * q[1] + gvol * q[3])
        if not self.clipping:
            return [(_clamp16(l), _clamp16(r)) for l, r in out]
        return [(_limit(l), _limit(r)) for l, r in out]

    def play(self, samples):
        """Moves up to the given number of computed samples to the output."""
        n = min(samples, len(self.pending))
        for l, r in self.pending[:n]:
            self.pcm.append(l)
            self.pcm.append(r)
        del self.pending[:n]
