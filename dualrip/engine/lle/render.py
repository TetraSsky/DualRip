"""Renders a sequence entry through the driver of a ROM and its mixer."""
import bisect
import copy
import hashlib
import struct

import numpy as np

from ..period import Passes, Repetition, loop_end
from .cpu import CpuError
from .driver import Driver, SHARED, DATA
from .mixer import Voice
from ..sdat.cprims import SECONDS_PER_CLOCK, cnv_scale
from ..sdat.sequencer import Track, sequence_variables

def _byte(mem, a):
    """Byte at a, 0 where nothing is mapped."""
    try:
        return mem.ld8(a)
    except CpuError:
        return 0

def _word(mem, a):
    """Word at a, 0 where nothing is mapped."""
    try:
        return mem.ld32(a)
    except CpuError:
        return 0

# work area layout: voices, then players, then tracks
PLAYER_SIZE, TRACK_SIZE, VOICE_SIZE = 0x24, 0x40, 0x54
PARK = DATA - 0x10 # endless rest, where a track that finished its loop waits
PARK_CODE = bytes([0x80, 0xFF, 0xFF, 0xFF, 0x7F])
LEAD_FRAMES = 2 # frames of the sample clock before the driver's first frame
# countdowns of a held note, the track wait and the voice note length
TRACK_WAIT, VOICE_LENGTH = 0x20, 0x34
TRACK_BASE, TRACK_POS = 0x24, 0x28 # start of the track sequence data, current read position
LFO_DEPTH, LFO_COUNTERS = 0x2A, 0x2E # voice LFO depth, delay counter and phase
PLAYER_TEMPO_COUNTER = 0x1C
# track fields the driver never reads: call stack beyond its depth, portamento key when portamento is off, channel list
TRACK_STACK, TRACK_LOOP_COUNT, TRACK_DEPTH, TRACK_PORTA_KEY, TRACK_CHANNELS, TRACK_PORTA = 0x2C, 0x38, 0x3B, 0x14, 0x3C, 0x20
# voice fields besides the sound: its number, pending register writes, its link in the track list
VOICE_SYNC, VOICE_NEXT = 3, 0x50

class LayoutError(Exception):
    pass

class LleRenderer:
    """Resumable, seekable render of one sequence entry through the driver of a ROM."""

    def __init__(self, program, blob, start_offset, bank, swars, entry_volume, rate, hold_seconds=2.0, player_prio=0, variables=None):
        self.rate = rate
        self.sps = 1.0 / rate
        self.hold_seconds = hold_seconds
        self.blob = bytes(blob)
        self.voices = [Voice(ch) for ch in range(16)]
        self.waves = {}
        self.emitted = 0
        self.trk = {}
        self.passes = Passes()
        self._reading = None # the track whose commands the driver reads
        self._vars_seen = None # the variables at the last read
        self._var_writer = {} # variable -> the track that wrote it last
        d = self.d = Driver(program, self.voices, self._latch, self._random)
        mem = self.mem = d.mem
        d.init()
        at = d.load(blob, bank, swars)
        mem.write(PARK, PARK_CODE)
        self.seq_at = at['seq']
        self.player = program.entry['players']
        self.tracks_at = self.player + 16 * PLAYER_SIZE
        self.voices_at = self.player - 16 * VOICE_SIZE
        self.loop_detected = False
        self.cut = None # end of the file when the sound fell silent for good, past the emitted samples
        self.loop_start_sample = self.loop_end_sample = None
        self.closed = False # sound loop found, the tracks stop together
        self._exact = False # output repeats exactly, no hidden state can change it
        self._rnd_vars, self._heard_vars, self._low_vars = sequence_variables(self.blob, start_offset)
        self._sync_in_flags = False # pending writes of a voice are seen in its flags byte, else in the byte after it
        self.born = (0,) * 16 # tick at which each voice note started
        self.note_at = {} # track to read position right after its last note
        self.voice_note = {} # voice to (track, read position right after its note)
        self.rep = Repetition(0) # the driver state holds the LFO integer phases
        self.frame_at = [] # output sample of each frame the repetition saw
        self._voiced = None # frames seen by the repetition up to the last one a voice played in
        self._last_tick = None # tick count at the last frame seen by the repetition
        self._states = {} # tick count at a frame end to (sequencer state digest, output sample)
        self._state_tick = None # tick count of the last state
        self._lead_end = None # (tick, output sample) where the last lead pass began, and where it ended
        self._exact_from = None # (output sample, frames) from which the exact repetition holds, placed by the loop points
        self._exact_pass = None # start of the lead first pass within the exact repetition, the loop start
        self.frame_samples = SECONDS_PER_CLOCK * rate
        self._pages = None
        mem.watch_lo, mem.watch_hi = self.voices_at, self.tracks_at + 32 * TRACK_SIZE
        mem.watch = self._track_store
        d.start(at['seq'], start_offset, at['bank'], cnv_scale(entry_volume), player_prio)
        for var, value in (variables or {}).items(): # variables the game writes once the sound has started
            mem.write(SHARED + (0x20 + 2 * var if var < 16 else 0x260 + 2 * (var - 16)), struct.pack('<h', value))
        self._check_layout(at['seq'], start_offset, len(blob))
        self._state_tick = self.ticks()
        self.seconds_into = 0.0
        self.next_clock = SECONDS_PER_CLOCK
        for _ in range(LEAD_FRAMES):
            n = max(1, int((self.next_clock - self.seconds_into) / self.sps) + 1)
            self.seconds_into += n * self.sps
            self.next_clock += SECONDS_PER_CLOCK
        self.first = True
        self.recording = False
        self.ticked = False
        self.audible = False # a non-zero sample was rendered
        self.finished = False
        self.frames = 0
        self.total = 0
        self.ended_at = None

    def _check_layout(self, seq, offset, size):
        mem = self.mem
        for i in range(16):
            if mem.ld8(self.voices_at + i * VOICE_SIZE) != i:
                raise LayoutError('voice array not where expected')
        first = mem.ld8(self.player + 8)
        if first >= 32:
            raise LayoutError('no track for the player')
        t = self.tracks_at + first * TRACK_SIZE
        # start already ran the commands before the first wait
        if mem.ld32(t + 0x24) != seq or not seq + offset <= mem.ld32(t + 0x28) <= seq + size:
            raise LayoutError('track array not where expected')

    def _player_tracks(self):
        return [b for b in self.mem.read(self.player + 8, 16) if b != 0xFF]

    def _track_ended(self, t):
        a = self.tracks_at + t * TRACK_SIZE
        st = self.trk.get(t)
        # track never opened by the sequence has no position, the driver skips it
        return not (self.mem.ld8(a) & 1) or not self.mem.ld32(a + 0x28) or (st is not None and st['parked'])

    def _track_waits(self, t):
        return bool(self.mem.ld8(self.tracks_at + t * TRACK_SIZE) & 0x10) # waiting for its note to end

    def _frozen(self):
        """True when the tempo is 0 and the counter at 0x1C is below 240."""
        mem = self.mem
        return struct.unpack('<H', mem.read(self.player + 0x18, 2))[0] == 0 and struct.unpack('<H', mem.read(self.player + 0x1C, 2))[0] < 240

    def _track_store(self, addr, value, size):
        """Updates track read positions and the track and voice state after a store to the work area."""
        mem = self.mem
        if addr < self.tracks_at:
            ch, off = divmod(addr - self.voices_at, VOICE_SIZE)
            if ch < 16 and off == 0x4C and size == 4: # the note-on hands the voice to its track
                born = list(self.born)
                born[ch] = self.ticks()
                self.born = tuple(born)
                if self.tracks_at <= value < self.tracks_at + 32 * TRACK_SIZE:
                    t = (value - self.tracks_at) // TRACK_SIZE
                    self.note_at[t] = mem.ld32(value + 0x28)
                    self.voice_note[ch] = (t, self.note_at[t])
            return
        t, off = divmod(addr - self.tracks_at, TRACK_SIZE)
        a = self.tracks_at + t * TRACK_SIZE
        now = self.emitted
        if off == 0x24 and size == 4: # the track starts over
            self.trk[t] = {'visited': {}, 'last': None, 'parked': False, 'stamps': {}, 'kinds': {}, 'inert_checked': None}
            self.passes.restart(t)
            return
        st = self.trk.get(t)
        if st is None:
            return
        if size != 4:
            return
        if 0x2C <= off < 0x38: # a loop start or call saves its position
            slot = (off - 0x2C) // 4
            st['stamps'][slot] = (now, self.ticks())
            st['kinds'][slot] = 'call' if mem.ld8(value - 4) == 0x95 else 'loop'
            return
        if off != 0x28:
            return
        old, st['last'] = st['last'], value
        # variables changed since the last read were written by the track read then
        v = mem.read(SHARED + 0x20, 32) + mem.read(SHARED + 0x260, 32)
        if v != self._vars_seen and self._vars_seen is not None and self._reading is not None:
            for i in range(32):
                if v[2 * i:2 * i + 2] != self._vars_seen[2 * i:2 * i + 2]:
                    self._var_writer[i] = self._reading
        self._vars_seen = v
        self._reading = t
        base = mem.ld32(a + 0x24)
        if old is None or value == old + 1:
            if old is not None:
                st['visited'].setdefault(old - base, (now, self.ticks()))
            return
        if st['parked']:
            return
        depth = mem.ld8(a + 0x3B)
        if mem.ld8(old - 4) == 0x94 and value == base + (mem.ld32(old - 3) & 0xFFFFFF):
            dest = value - base
            if dest in st['visited']:
                # goto back into played code, the sequence loop
                if self._loop_pass(t, st['visited'][dest], now, dest):
                    self._park(t, a)
                    return
                st['visited'] = {}
        elif mem.ld8(old - 1) == 0xFC and depth and value == mem.ld32(a + 0x2C + 4 * (depth - 1)) and mem.ld8(a + 0x38 + depth - 1) == 0:
            # the end of an endless loop
            if self._loop_pass(t, st['stamps'].get(depth - 1, (now, self.ticks())), now, value - base):
                mem.write(a + 0x28, struct.pack('<I', old))
                mem.write(a + 0x3B, bytes([depth - 1]))
                st['last'] = old
                return
            st['stamps'][depth - 1] = (now, self.ticks())

    def _loop_pass(self, t, start, now, at):
        """Records the end of a loop pass of track t, returns True once the loop of the sound is found."""
        running = self._running(t)
        alive = [u for u in self._player_tracks() if u in self.trk and not self._track_ended(u)]
        # the longest loop decides unless the exact loop is about to close
        if self.passes.ended(t, start, now, self.ticks(), self._ends(t, running), running, alive, at) and not self.closed and not self._exact:
            self._close(self.passes.loop_from, now)
        elif self.passes.lead == t and start[1] is not None and not self.closed:
            self._lead_end = (start[1], start[0], self.ticks(), now)
        return self.closed

    def _seq_state(self):
        """Digest of the sequencer state that the sound can depend on."""
        mem = self.mem
        state = bytearray(mem.read(self.player, PLAYER_SIZE))
        state[PLAYER_TEMPO_COUNTER:PLAYER_TEMPO_COUNTER + 2] = bytes(2)
        for t in self._player_tracks():
            b = bytearray(mem.read(self.tracks_at + t * TRACK_SIZE, TRACK_SIZE))
            # goto chains are followed, the jump takes no time
            pos, base, seen = struct.unpack_from('<I', b, TRACK_POS)[0], struct.unpack_from('<I', b, TRACK_BASE)[0], set()
            while _byte(mem, pos) == 0x94 and pos not in seen:
                seen.add(pos)
                pos = (base + (_word(mem, pos + 1) & 0xFFFFFF)) & 0xFFFFFFFF
            struct.pack_into('<I', b, TRACK_POS, pos)
            for i in range(b[TRACK_DEPTH], 3):
                b[TRACK_STACK + 4 * i:TRACK_STACK + 4 * i + 4] = bytes(4)
                b[TRACK_LOOP_COUNT + i] = 0
            if not b[0] & TRACK_PORTA:
                b[TRACK_PORTA_KEY] = 0
            b[TRACK_CHANNELS:TRACK_CHANNELS + 4] = bytes(4)
            state += b
        v = mem.read(SHARED + 0x20, 32) + mem.read(SHARED + 0x260, 32)
        for i in range(32):
            state += (v[2 * i:2 * i + 1] + bytes(1) if i in self._low_vars else v[2 * i:2 * i + 2]) if i in self._heard_vars and i not in self._rnd_vars else bytes(2)
        voices = []
        for ch in range(16):
            c = bytearray(mem.read(self.voices_at + ch * VOICE_SIZE, VOICE_SIZE))
            if not c[3] & 1:
                continue
            c[0] = 0
            # pending writes of a voice are left out, in its flags byte or the byte after it in the older driver
            self._sync_in_flags = self._sync_in_flags or bool(c[VOICE_SYNC] & ~7)
            c[VOICE_SYNC] &= 7
            if not self._sync_in_flags:
                c[VOICE_SYNC + 1] = 0
            if not c[LFO_DEPTH]:
                c[LFO_COUNTERS:LFO_COUNTERS + 4] = bytes(4)
            c[VOICE_NEXT:VOICE_NEXT + 4] = bytes(4)
            voices.append(bytes(c))
        return hashlib.blake2b(bytes(state) + b''.join(sorted(voices)), digest_size=16).digest()

    def _loop_by_state(self):
        """Closes the sound loop when the lead pass ends in the state where it began."""
        tick = self.ticks()
        if tick == self._state_tick:
            return
        self._state_tick = tick
        state = self._seq_state()
        self._states[tick] = (state, self.emitted)
        end, self._lead_end = self._lead_end, None
        if end is None or self.closed:
            return
        first, start, last, now = end
        if self._exact:
            # either proof closes the loop, on the same loop points
            self._exact_on_passes(start, now)
            if self.closed:
                return
        then = self._states.get(first + tick - last)
        # a voice playing through the whole pass is placed by the exact loop
        if then == (state, start) and not any(v.active and v.since < start for v in self.voices):
            self._close(start, now)

    def _exact_on_passes(self, start, now):
        """Closes the loop on the sequence loop points when the exact repetition holds over whole periods."""
        if self._exact_from is None:
            return
        frm, P = self._exact_from
        if self._exact_pass is None and start >= frm:
            self._exact_pass = start
        b = self._exact_pass
        if b is None:
            return
        i = bisect.bisect_left(self.frame_at, b)
        if now <= b or i >= len(self.frame_at) or self.frame_at[i] != b or (len(self.frame_at) - i) % P:
            return
        # a voice playing through the seam is placed by its wave
        if any(v.active and (v.since is None or v.since < b) for v in self.voices):
            return
        self._close(b, now)

    def _running(self, t):
        """Tracks still running, track t always included."""
        return [u for u in self._player_tracks() if u in self.trk and (u == t or not (self._track_ended(u) or self._track_waits(u)))]

    def _ends(self, t, running):
        """State of track t at the end of a pass, besides its read position."""
        mem = self.mem
        v = mem.read(SHARED + 0x20, 32) + mem.read(SHARED + 0x260, 32)
        others = {i for i, u in self._var_writer.items() if u != t and u in running}
        variables = tuple(None if i in self._rnd_vars or i in others or i not in self._heard_vars else v[2 * i] | (0 if i in self._low_vars else v[2 * i + 1] << 8) for i in range(32))
        tick = self.ticks()
        notes = []
        for ch in range(16):
            c = mem.read(self.voices_at + ch * VOICE_SIZE, VOICE_SIZE)
            # note command that played the voice, released voices no longer point to their track
            owner, at = self.voice_note.get(ch, (None, None))
            if not c[3] & 1 or (owner != t and owner in running):
                continue
            if c[2] < 3: # held note, remaining length, -1 when it has no end
                length = struct.unpack_from('<i', c, 0x34)[0]
                when = (0, length if length > 0 else -1)
            elif owner == t: # own released notes ring as the draws left them
                continue
            else: # released, ticks since the note started
                when = (1, tick - self.born[ch])
            notes.append((-1 if owner is None else owner, -1 if at is None else at) + when)
        return variables, tuple(sorted(notes))

    def _random(self, value):
        """Value of a sequence draw, taken from the previous pass of the longest loop when available, else value."""
        t = self._reading
        st = self.trk.get(t)
        if st is None:
            return value
        at = st['last'] - self.mem.ld32(self.tracks_at + t * TRACK_SIZE + 0x24)
        return self.passes.draw(t, at, value, self.emitted)

    def _park_if_inert(self, t):
        """Parks a waiting track whose remaining code is inert."""
        st = self.trk.get(t)
        if st is None or st['parked']:
            return
        a = self.tracks_at + t * TRACK_SIZE
        mem = self.mem
        flags = mem.ld8(a)
        wait = struct.unpack('<i', mem.read(a + 0x20, 4))[0]
        if not flags & 1 or flags & 0x10 or wait <= 0:
            return
        base = mem.ld32(a + 0x24)
        pos = mem.ld32(a + 0x28) - base
        depth = mem.ld8(a + 0x3B)
        stack = [(st['kinds'].get(i, 'loop'), mem.ld32(a + 0x2C + 4 * i) - base) for i in range(min(depth, 3))]
        alone = all(self._track_ended(u) for u in self._player_tracks() if u != t)
        voiceless = not any(v[0] and v[3] == t and v[1] != 3 for v in map(self._voice, range(16)))
        key = (pos, tuple(stack), alone, voiceless)
        if st['inert_checked'] == key:
            return
        st['inert_checked'] = key
        if base != self.seq_at:
            return
        rets = [p for k, p in stack if k == 'call']
        loops = [p for k, p in stack if k == 'loop']
        try:
            acts = Track._scan_can_act(self.blob, [pos], set(), rets, loops, alone, voiceless)
        except IndexError:
            acts = True
        if not acts:
            self._park(t, a)

    def _park(self, t, a):
        """Parks a track after its loop passes, its notes keep playing."""
        self.mem.write(a + 0x28, struct.pack('<I', PARK))
        self.trk[t]['parked'] = True
        self.trk[t]['last'] = PARK

    def _latch(self, ch):
        self.voices[ch].start(self.d.regs[ch * 0x10:ch * 0x10 + 0x10], self.mem, self.waves, self.emitted)

    def _voice(self, ch):
        """(active, envelope stage, length, track index or None) of voice ch."""
        a = self.voices_at + ch * VOICE_SIZE
        mem = self.mem
        flags = mem.ld8(a + 3)
        track = None
        if mem.ld32(a + 0x48):
            p = mem.ld32(a + 0x4C)
            if self.tracks_at <= p < self.tracks_at + 32 * TRACK_SIZE:
                track = (p - self.tracks_at) // TRACK_SIZE
        length = struct.unpack('<i', mem.read(a + 0x34, 4))[0]
        return flags & 1, mem.ld8(a + 2), length, track

    def _holds(self, t):
        """True when track t holds its note until the end of its loop pass."""
        if self._track_waits(t):
            return True
        st, at = self.trk.get(t), self.note_at.get(t)
        mem = self.mem
        if st is None or at is None or mem.ld32(self.tracks_at + t * TRACK_SIZE + 0x28) != at or mem.ld8(at) != 0x94:
            return False
        if not any(self.voice_note.get(ch) == (t, at) and mem.ld8(self.voices_at + ch * VOICE_SIZE + 3) & 1 for ch in range(16)):
            return False
        return mem.ld32(at + 1) & 0xFFFFFF in st['visited']

    # loop found in the hardware output

    def _observe(self):
        """Feeds the frame registers and driver state to the repetition, then looks for the loop."""
        mem = self.mem
        # a running track ticks at the tempo phase, which a period brings back
        ticking = not self._frozen() and bool(mem.ld8(self.player) & 1) and any(not (self._track_ended(t) or self._track_waits(t)) for t in self._player_tracks())
        state = bytearray(mem.read(self.player, PLAYER_SIZE))
        if not ticking:
            state[PLAYER_TEMPO_COUNTER:PLAYER_TEMPO_COUNTER + 2] = bytes(2)
        for t in self._player_tracks():
            b = bytearray(mem.read(self.tracks_at + t * TRACK_SIZE, TRACK_SIZE))
            b[TRACK_WAIT:TRACK_WAIT + 4] = bytes(4)
            state += b
        voices = bytearray(mem.read(self.voices_at, 16 * VOICE_SIZE))
        for ch in range(16):
            o = ch * VOICE_SIZE
            voices[o + VOICE_LENGTH:o + VOICE_LENGTH + 4] = bytes(4)
            if not voices[o + LFO_DEPTH]:
                voices[o + LFO_COUNTERS:o + LFO_COUNTERS + 4] = bytes(4)
        state += voices + mem.read(SHARED + 0x20, 32) + mem.read(SHARED + 0x260, 32)
        self.frame_at.append(self.emitted)
        tick = self.ticks()
        # a frozen tempo counts as a tick
        ticked, self._last_tick = self._frozen() or tick != self._last_tick, tick
        if any(v.active for v in self.voices):
            self._voiced = len(self.frame_at)
        self.rep.feed(hashlib.blake2b(bytes(self.d.regs) + bytes(state), digest_size=16).digest(), {}, frozenset(), ticked)
        self._loop_by_period()

    def _settled(self, heading=False):
        """True when the countdowns left out of the repetition cannot change the sound."""
        mem = self.mem
        tracks = self._player_tracks() if mem.ld8(self.player) & 1 else []
        if not tracks:
            return False
        frozen = self._frozen() # frozen tempo, no track moves and no note length counts
        start = None if self.rep.periodic_from is None else self.frame_at[self.rep.periodic_from]
        for t in tracks:
            st = self.trk.get(t)
            # a pass without random draws replays the same way
            replayed = start is not None and st is not None and self.passes.replayed(t, start)
            if not (frozen or self._track_ended(t) or self._holds(t) or replayed):
                return False
        recent = self._recent()
        for ch in range(16):
            a = self.voices_at + ch * VOICE_SIZE
            # note of the last period counts down as in the period before
            if not mem.ld8(a + 3) & 1 or (recent is not None and self.voices[ch].since is not None and self.voices[ch].since >= recent):
                continue
            # note counting down its length ends by itself unless its track holds it
            if not frozen and struct.unpack('<i', mem.read(a + VOICE_LENGTH, 4))[0] > 0:
                t, at = self.voice_note.get(ch, (None, None))
                if t is None or self.note_at.get(t) != at or not self._holds(t):
                    return False
        return all((recent is not None and v.since >= recent) or (v.heads_to_loop() if heading else v.in_loop()) for v in self.voices if v.active)

    def _recent(self, P=None):
        """Output sample where the last period of the repetition began, or None."""
        P = P or self.rep.period
        return None if P is None else self.frame_at[len(self.frame_at) - P]

    def _loop_by_period(self):
        """Closes the sound loop on the repetition period when no hidden state can change it."""
        if self.closed:
            return
        P = self.rep.period
        self._exact = P is not None and self._settled()
        if not self._exact:
            self._exact_from = self._exact_pass = None
            return
        # period without voices is the end of the sound, not a loop
        if self._voiced is None or self._voiced <= len(self.frame_at) - P:
            self.cut = 0 if self._voiced is None else self.frame_at[self._voiced]
            self.closed = True
            self.finished = True
            return
        self._place(self.rep.periodic_from, P)

    def _place(self, i, P):
        """The loop of a sound that repeats every P frames from frame i on."""
        start = self.frame_at[i]
        held = [v for v in self.voices if v.active and v.since < self._recent(P)]
        if not held and self.passes.lead is not None:
            # sequence loop, placed by the lead pass ends
            self._exact_from = (start, P)
            return
        if not held:
            # every channel starts again each period, the sound repeats from the first frame
            self._close(start, self.frame_at[i + P])
            return
        since = [v.loop_since() for v in held]
        if None in since:
            return
        w = max(held, key=lambda v: v.period())
        first = w.first_start(max([start] + since), self.emitted)
        if first is None:
            return
        last = loop_end(first, w, P, self.frame_at, self.frame_samples, self.emitted)
        if last is not None:
            self._close(first, last)

    def _close(self, first, last):
        """Closes the sound loop from first to last, stopping the tracks and channels."""
        voice = 0 if self._voiced is None else self.frame_at[self._voiced] if self._voiced < len(self.frame_at) else self.emitted
        if voice <= first:
            # loop without voices is the end of the sound
            self.cut = voice
        else:
            self.loop_detected = True
            self.loop_start_sample, self.loop_end_sample = first, last
        self.closed = True
        for t in self._player_tracks():
            if t in self.trk and not self._track_ended(t):
                self._park(t, self.tracks_at + t * TRACK_SIZE)
        for v in self.voices:
            v.active = False
            self.d.regs[v.ch * 0x10 + 3] &= 0x7F
        self.finished = True

    def _hold_endless(self):
        """Releases endless notes after hold_seconds, once no track can change them."""
        mem = self.mem
        tracks = self._player_tracks() if mem.ld8(self.player) & 1 else []
        if not (self._frozen() or all(self._track_ended(t) or self._track_waits(t) for t in tracks)):
            self.ended_at = None
            return
        # endless note muted for good is released at once, its release is not heard
        for v in self.voices:
            if self._muted_for_good(v):
                self._release(v.ch)
        if self.ended_at is None:
            self.ended_at = self.total
            return
        if self.total - self.ended_at <= self.hold_seconds * self.rate:
            return
        if not self.closed and self._settled(heading=True):
            return # nothing hidden can change the sound, the loop is still to be found
        for v in self.voices:
            a = self.voices_at + v.ch * VOICE_SIZE
            active, env, length, _ = self._voice(v.ch)
            started = mem.ld8(a + 3) & 2
            if active and not started and env < 3 and length <= 0 and (v.reg.format == 3 or v.reg.repeatMode == 1):
                self._release(v.ch)

    def _release(self, ch):
        a = self.voices_at + ch * VOICE_SIZE
        self.mem.write(a + 0x22, bytes([1]))
        self.mem.write(a + 2, bytes([3]))
        self.mem.write(a + 0x34, struct.pack('<i', -1))

    def _muted_for_good(self, v):
        """True when voice v is endless, not started, and no track can change it."""
        mem = self.mem
        a = self.voices_at + v.ch * VOICE_SIZE
        active, env, length, _ = self._voice(v.ch)
        return (active and not mem.ld8(a + 3) & 2 and 1 <= env < 3 and length <= 0 and (v.reg.format == 3 or v.reg.repeatMode == 1) and self.d.regs[v.ch * 0x10] & 0x7F == 0 and not (mem.ld8(a + 0x28) == 1 and mem.ld8(a + 0x2A)))

    def ticks(self):
        """Tick count of the player, read from the shared work area."""
        return struct.unpack('<I', self.mem.read(SHARED + 0x40, 4))[0]

    @property
    def loop_marks(self):
        if self.loop_start_sample is None:
            return None
        if self.loop_end_sample > self.loop_start_sample:
            return self.loop_start_sample, self.loop_end_sample
        return None

    def step(self, produce=True):
        """Advances one driver frame, returns an int16 (n, 2) block or None."""
        d = self.d
        mem = self.mem
        if not self.first:
            self._hold_endless()
        d.step(first=self.first)
        if self.finished: # longest loop decided during the driver step
            return None
        self._loop_by_state()
        if self.finished:
            return None
        self.first = False
        self.frames += 1
        regs = d.regs
        for v in self.voices:
            if v.active:
                v.apply(regs[v.ch * 0x10:v.ch * 0x10 + 0x10], self.rate)
        if not self.recording and self.ticked:
            self.recording = True # notes of the first tick reach the registers at the next frame
        self.ticked = self.ticks() > 0

        tracks = self._player_tracks() if mem.ld8(self.player) & 1 else []
        for t in tracks:
            self._park_if_inert(t)
        ended = all(self._track_ended(t) for t in tracks)
        if not any(v.active for v in self.voices) and (ended or self._frozen()):
            self.finished = True
            return None

        n = max(1, int((self.next_clock - self.seconds_into) / self.sps) + 1)
        bl = br = None
        if self.recording and not self.closed:
            self._observe()
            if self.finished: # the loop closed on what was already played
                return None
        # mixed until a sound is heard, so the length pass knows a silent render
        mix = self.recording and (produce or not self.audible)
        for v in self.voices:
            if not v.active:
                continue
            res = v.block(n, mix, self)
            if not v.active:
                regs[v.ch * 0x10 + 3] &= 0x7F # the channel stopped by itself
            if res is not None:
                if bl is None:
                    bl, br = res[0].copy(), res[1].copy()
                else:
                    bl += res[0]
                    br += res[1]
        self.total += n
        self.seconds_into += n * self.sps
        self.next_clock += SECONDS_PER_CLOCK
        if not self.recording:
            return None
        self.emitted += n
        if not mix:
            return None
        if bl is None:
            bl = br = np.zeros(n, dtype=np.int64)
        block = np.stack([np.clip(bl, -32768, 32767), np.clip(br, -32768, 32767)], axis=1).astype(np.int16)
        self.audible = self.audible or bool(block.any())
        return block if produce else None

    def fast_forward_to(self, target_sample):
        """Renders silently until emitted reaches target_sample or the render ends."""
        while not self.finished and self.emitted < target_sample:
            self.step(produce=False)
        return self.emitted

    def snapshot(self):
        """Restorable copy of the render state."""
        d = self.d
        self._pages = d.mem.save(self._pages)
        return {
            'program': d.program, 'pages': self._pages, 'waves': self.waves,
            'cpu': (list(d.cpu.r), list(d.cpu.F), list(d.cpu.S)), 'regs': bytes(d.regs),
            'voices': [({k: list(getattr(v, k)) if k == 'starts' else getattr(v, k) for k in _VOICE_FIELDS}, copy.copy(v.reg)) for v in self.voices],
            'fields': {k: copy.deepcopy(getattr(self, k)) if k in _MUTABLE else getattr(self, k) for k in _FIELDS}, 'trk': copy.deepcopy(self.trk),
            'emitted': self.emitted,
        }

    @classmethod
    def from_snapshot(cls, snap):
        """Renderer rebuilt from a snapshot."""
        r = cls.__new__(cls)
        for k, v in snap['fields'].items():
            setattr(r, k, copy.deepcopy(v) if k in _MUTABLE else v)
        r.trk = copy.deepcopy(snap['trk'])
        r.waves = snap['waves']
        r.voices = []
        for ch, (fields, reg) in enumerate(snap['voices']):
            v = Voice(ch)
            for k, val in fields.items():
                setattr(v, k, list(val) if k == 'starts' else val)
            v.reg = copy.copy(reg)
            r.voices.append(v)
        d = r.d = Driver(snap['program'], r.voices, r._latch, r._random)
        r.mem = mem = d.mem
        mem.restore(snap['pages'])
        r._pages = snap['pages']
        d.cpu.r[:], d.cpu.F[:], d.cpu.S[:] = snap['cpu']
        d.regs[:] = snap['regs']
        mem.watch_lo, mem.watch_hi = r.voices_at, r.tracks_at + 32 * TRACK_SIZE
        mem.watch = r._track_store
        return r

_VOICE_FIELDS = ('active', 'loop_pass_sample', 'since', 'starts')
_FIELDS = ('rate', 'sps', 'hold_seconds', 'blob', 'seq_at', 'player', 'tracks_at', 'voices_at',
           'seconds_into', 'next_clock', 'first', 'recording', 'ticked', 'audible', 'finished', 'frames', 'total', 'emitted',
           'ended_at', 'loop_detected', 'loop_start_sample', 'loop_end_sample', 'closed',
           '_reading', '_vars_seen', '_var_writer', '_exact', 'note_at', 'voice_note',
           'rep', 'frame_at', 'frame_samples', '_last_tick', 'passes', '_rnd_vars',
           '_heard_vars', '_low_vars', '_sync_in_flags', 'born', '_voiced', 'cut',
           '_states', '_state_tick', '_lead_end', '_exact_from', '_exact_pass')
_MUTABLE = ('note_at', 'voice_note', 'rep', 'frame_at', 'passes', '_var_writer', '_states') # copied whole, as the render keeps changing them
