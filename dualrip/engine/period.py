"""Loop period detection from the frames the hardware takes."""

import bisect

import numpy as np

HASH_MOD = (1 << 61) - 1 # rolling hash modulus
HASH_BASE = 0x5DEECE66D

class Repetition:
    """Detector for the period of the frames the hardware takes."""

    def __init__(self, rounding):
        self.rounding = rounding # phase error allowed per frame add, in turns
        self._numbers = {} # what the hardware took in a frame -> its number
        self.seq = []
        self._seen_at = {} # number -> frames that took it
        self._hash = [0] # hash of the first i numbers
        self._power = [1] # HASH_BASE ** i
        self._ticked = [0] # frames among the first i that a tick ran in
        self.period = None
        self.periodic_from = None
        self.phases = [] # each frame's audible LFOs: id -> phase in turns
        self._speeds = None # the audible LFOs and their speeds in the last frame
        self._rejected = set() # periods ruled out while those speeds hold

    def feed(self, key, phases, speeds, ticked):
        """Adds one frame from its key, audible LFO phases, LFO speeds and tick flag."""
        if speeds != self._speeds:
            self._speeds, self._rejected = speeds, set()
        self.phases.append(phases)
        x = self._numbers.setdefault(key, len(self._numbers))
        seq, n = self.seq, len(self.seq)
        seq.append(x)
        self._hash.append((self._hash[-1] * HASH_BASE + x + 1) % HASH_MOD)
        self._power.append(self._power[-1] * HASH_BASE % HASH_MOD)
        self._ticked.append(self._ticked[-1] + bool(ticked))
        seen = self._seen_at.setdefault(x, [])
        if self.period is not None:
            if seq[n - self.period] == x:
                seen.append(n)
                return
            self.period = self.periodic_from = None
        # candidate periods, shortest first
        for k in reversed(seen):
            P = n - k
            if 2 * P > n + 1:
                break
            if P in self._rejected or not self._repeats(n - P + 1, n + 1, P):
                continue
            a = n - P + 1
            while a > P and seq[a - 1] == seq[a - 1 - P]:
                a -= 1
            if self._ticked[n + 1] == self._ticked[a]:
                continue # no tick in the repeat
            if not self._whole_turns(P):
                # an LFO phase drifts across the repeat, P is not a period
                self._rejected.add(P)
                continue
            self.period, self.periodic_from = P, a - P
            break
        seen.append(n)

    def _segment(self, i, j):
        return (self._hash[j] - self._hash[i] * self._power[j - i]) % HASH_MOD

    def _repeats(self, i, j, P):
        """True when frames i to j, j excluded, match the frames P before them."""
        return self._segment(i, j) == self._segment(i - P, j - P) and self.seq[i:j] == self.seq[i - P:j - P]

    def _whole_turns(self, P):
        """True when each audible LFO phase matches its phase P frames earlier, within rounding."""
        now, then = self.phases[-1], self.phases[-1 - P]
        if now.keys() != then.keys():
            return False
        for k, ph in now.items():
            d = (ph - then[k]) % 1
            if min(d, 1 - d) > P * self.rounding:
                return False
        return True

class TrackPasses:
    """Loop pass state of one track."""
    __slots__ = ('passes', 'span', 'period', 'longest', 'tick', 'drew_at')

    def __init__(self):
        self.passes = 0
        self.span = None # (first, last output sample) of the last pass
        self.period = 0 # ticks of the last pass
        self.longest = 0 # ticks of the longest loop pass, the first two passes count alone
        self.tick = None # tick count at the last pass end
        self.drew_at = None # output sample of the last draw of its own

class Passes:
    """Loop passes of all tracks as the sequence plays them."""

    def __init__(self):
        self.tracks = {}
        self.draws, self.drawn, self.count = {}, {}, {}
        self.sound_passes = 0
        self.lead = None # the track whose passes the draws follow
        self.entered = {} # what held at the end of each pass -> where the first such pass ended
        self.loop_from = None # start of the sound's loop once found, the end of the repeating pass

    def restart(self, t):
        self.tracks[t] = TrackPasses()

    def ended(self, t, start, now, tick, ends, running, alive, at):
        """True when track t ends the pass that closes the sound's loop."""
        tr = self.tracks[t]
        tr.passes += 1
        tr.span = (start[0], now)
        tr.period = tick - start[1] if tick is not None and start[1] is not None else 0
        tr.tick = tick
        tr.longest = max(tr.period, tr.longest if tr.passes > 2 else 0)
        loops = [self.tracks[u] for u in running if u in self.tracks]
        if not all(u.passes for u in loops) or tr.longest < max(u.longest for u in loops):
            return False
        if self.lead != t:
            # the current lead keeps the passes while alive and at least as long
            if self.lead in alive and self.lead in self.tracks and self.tracks[self.lead].longest >= tr.longest:
                return False
            self.lead, self.sound_passes, self.entered = t, 0, {}
        # the next pass of the lead draws what this pass drew
        self.draws, self.drawn, self.count = (self.drawn if self.sound_passes else {}), {}, {}
        self.sound_passes += 1
        # a pass ending as an earlier one did closes the loop
        key = (at, ends) # read position and what held at the end
        if key in self.entered:
            self.loop_from = self.entered[key]
            return True
        self.entered[key] = now
        return False

    def draw(self, t, at, value, now):
        """Value of a draw of track t at read position at, replayed from the lead pass when recorded."""
        n = self.count[t, at] = self.count.get((t, at), 0) + 1
        if (t, at, n) in self.draws:
            value = self.draws[t, at, n]
        elif t in self.tracks:
            self.tracks[t].drew_at = now
        self.drawn[t, at, n] = value
        return value

    def replayed(self, t, start):
        """True when the last pass of track t started at or after start and drew nothing of its own."""
        tr = self.tracks.get(t)
        return (tr is not None and tr.span is not None and tr.span[0] >= start and (tr.drew_at is None or tr.drew_at < tr.span[0]))

def starts(pos0, inc, n, first, every):
    """Sample offsets in a block of n where a playhead hits a loop start, first then every period."""
    positions = pos0 + inc * np.arange(n, dtype=np.float64)
    out = []
    t = first
    while True:
        k = int(np.searchsorted(positions, t, 'left'))
        if k >= n:
            return out
        out.append(k)
        t += every

# loop helpers shared by the DS mixers

# a noise channel has no loop, any step counts as a start
NOISE_STEPS = 1

def loop_steps(reg, ch, pos0):
    """(first position where the channel's loop starts over, positions per loop) from pos0, or None when it has no loop."""
    if reg.format != 3:
        return (reg.totalLength, reg.length) if reg.repeatMode == 1 and reg.length > 0 else None
    # tone duty cycle: 8 steps
    every = 8 if ch < 14 else NOISE_STEPS
    return every * (int(np.floor(pos0 / every)) + 1), every

def wave_period(reg, ch):
    """Output samples of the channel's loop, 0 when it has none."""
    inc = reg.sampleIncrease
    if inc <= 0:
        return 0
    if reg.format != 3:
        return reg.length / inc if reg.repeatMode == 1 and reg.length > 0 else 0
    return (8 if ch < 14 else NOISE_STEPS) / inc

def plays_loop(reg, ch, loop_pass_sample):
    """True when the channel's playback from here repeats: a looped wave, a tone, a noise or silence."""
    if reg.format != 3:
        return reg.repeatMode == 1 and reg.length > 0 and loop_pass_sample is not None
    return True

def log_starts(c, reg, ch, pos0, n, now):
    """Appends the loop starts of channel c in a block of n samples from output sample now, none for a noise."""
    if reg.sampleIncrease <= 0 or (reg.format == 3 and ch >= 14):
        return
    steps = loop_steps(reg, ch, pos0)
    if steps is not None:
        c.starts.extend(now + k for k in starts(pos0, reg.sampleIncrease, n, *steps))

def first_start(c, reg, ch, t, upto):
    """First output sample from t before upto where channel c started its loop, or None."""
    if reg.format == 3 and ch >= 14:
        return t if t < upto else None # noise: any step is a start
    return first_logged(c.starts, t, upto)

def nearest_start(c, reg, ch, t, tol, upto):
    """Output sample nearest t within tol and before upto where channel c started its loop, or None."""
    if reg.format == 3 and ch >= 14:
        return t if t < upto else None
    return nearest_logged(c.starts, t, tol, upto)

def first_logged(starts, t, upto):
    i = bisect.bisect_left(starts, t)
    return starts[i] if i < len(starts) and starts[i] < upto else None

def nearest_logged(starts, t, tol, upto):
    i = bisect.bisect_left(starts, t - tol)
    near = [s for s in starts[i:i + 2 + int(2 * tol)] if abs(s - t) <= tol and s < upto]
    return min(near, key=lambda s: (abs(s - t), s)) if near else None

def loop_end(first, lead, P, frame_at, frame, upto):
    """Output sample where the lead track's loop ends after first and before upto, or None."""
    m = max(1, int(lead.period() / (P * frame) + 0.5))
    f0 = bisect.bisect_right(frame_at, first) - 1
    if f0 + m * P >= len(frame_at):
        return None
    end = frame_at[f0 + m * P] + first - frame_at[f0]
    if end + frame / 2 >= upto:
        return None
    s = lead.nearest_start(end, frame / 2, upto)
    return end if s is None else s
