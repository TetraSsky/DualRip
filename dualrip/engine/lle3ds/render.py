"""Render of a sequence sound through the sound driver and the emulated DSP."""
import bisect
import struct

import numpy as np

from ..period import Passes, Repetition, loop_end
from ..ctr.sequencer import heard_variables
from .dsp import FRAME, REGION_STRIDE, SOURCES
from .player import Player, REGION, REGION_SIZE

RATE = 32728 # output rate of the DSP
BASE, POS = 0x1C, 0x20 # track offsets: sequence data start, read position
PARK_CODE = bytes([0x80, 0xFF, 0xFF, 0xFF, 0x7F]) # endless rest, where a parked track waits
WAIT, JUMP, LOOP_START, LOOP_END, FIN = 0x80, 0x89, 0xD4, 0xFC, 0xFF
TICK_PROOF = 8 # increments that identify the player's tick counter
TICK_REACH = 0x400 # maximum distance past a track pointer for the counter
TEMPO_PROOF = 16 # steady frames that identify the player's tick fraction
TEMPO_REACH = 0x200 # maximum distance from the tick counter for the fraction
STATUS_WORDS = 6
LFO_PROOF = 6 # steady frames that identify an LFO phase counter
# LFO fields before the phase counter: depth, speed (Hz), delay, range, delay counter
LFO_DEPTH, LFO_SPEED, LFO_DELAY, LFO_RANGE, LFO_DELAY_COUNT = -0x14, -0x10, -0x0C, -0x08, -0x04
VAR_WRITES = range(0xF080, 0xF08C) # interpreter commands that write a variable

class CtrLleRenderer:
    """Resumable render of one sequence sound, one game frame per step."""

    def __init__(self, program, sound_index, archive, groups, files, hold_seconds=2.0, learn=False):
        self.program = program
        self.rate = RATE
        self.hold_seconds = hold_seconds
        self.learn = learn # learning run, ends once the driver is known
        self.emitted = 0
        self.loop_detected = False
        self.loop_start_sample = self.loop_end_sample = None
        self.closed = False # set once the loop is found, the tracks stop together
        self._exact = False # the DSP inputs repeat and no hidden state can change them
        self._lead_end = None # (start, end) output samples of the lead's last pass, until the next frame
        self._exact_from = None # (start sample, period in frames) of the exact repetition, while the sequence has a loop
        self._exact_pass = None # loop start, the lead's first pass in the exact repetition
        self.final = None # end sample once the loop closed on already played output
        self._lfo_seen = {} # channel -> recent words, while the LFO counters are unknown
        self._lfo_last = {} # channel -> its first LFO phase in the last frame
        self.live = set() # channels the driver updated in the last frame
        self.channel_note = {} # channel -> (track, read position after it) of its last note
        self.channel_since = {} # channel -> output sample its last note started at
        self.channel_length = {} # channel -> the length its last note was given
        self.channel_end = {} # channel -> the tick its last note ends at
        self._reading = None # the track whose commands the driver reads
        self._drew = False # a draw since the interpreter last ran
        self.var_at = [] # addresses of the variables the sequence wrote
        self.var_drawn = set() # addresses of the variables a draw wrote
        self.var_writer = {} # variable -> the track that wrote it last
        self.var_index = {} # variable -> its number in the sequence
        self.heard = None # numbers of the variables a command reads, None while unknown
        self.low = frozenset() # heard variables whose low byte alone matters
        self.start = None if learn else program.sequence_start(archive, sound_index)
        self.passes = Passes()
        self.rep = Repetition(2 ** -24) # float rounding error of an LFO phase per frame
        self.base0 = None # output sample of the first frame
        self._last_tick = None # the tick count at the last frame
        self.frame_at = [] # output sample of each frame the repetition saw
        self.finished = False
        self.started = False
        self.pl = pl = Player(program.image, program.addresses, archive, groups, files)
        self.p = p = pl.p
        self.lo, self.hi = pl.data_lo, pl.data_hi
        self.park_at = pl.alloc(0x10)
        p.m.write(self.park_at, PARK_CODE)
        self.trk = {}
        self.vtables = {} # tracks the interpreter ran, with their class
        self.last_note = {}
        self.channels = set()
        self._fresh = []
        self._length_candidates = None
        self._ticks = {} # counter address -> increments seen, while the tick counter is unknown
        self.tick_at = None # player tick counter, found once per sound
        self.tempo_at = None # tick fraction of the player, found once per sound
        self._tempo_seen = {} # word -> (last value, its step, frames it held, tick count before them)
        self._sounding = False # a source plays in the frame just made
        self._unlooped = set() # start samples of the sources not yet in their loop
        self.writing = False
        self.pending, self.pending_hook = [], None
        self.ended_at = None
        self.stalled = False # no track can sound again
        self.play = {} # enabled source: (buffer id, play position, looped)
        self.voice_end = None # end of the last frame a source played in
        self.tracks_end = None # where the last track read its fin or was parked
        p.on_frame = self._frame
        p.m.hook_store(REGION, REGION + REGION_SIZE - 1, self._store)
        A = program.addresses
        p.m.hook_code(A['interpreter'], self._command)
        p.m.hook_code(A['note_on'], self._note_on)
        if not learn:
            p.m.hook_code(A['random'], self._draw)
        self.begin = None
        sound = pl.setup(sound_index)
        if sound:
            self._start(sound)
        if self.begin is None:
            self.finished = True

    # where things are heard

    def now(self):
        """Output sample of the current point, the first of the next DSP frame."""
        return len(self.p.dsp.pcm) // 2 + len(self.p.dsp.pending)

    def _frame(self):
        self._sounding = any(s.enabled for s in self.p.dsp.sources)
        self._unlooped = {s.since for s in self.p.dsp.sources if s.enabled and not s.in_loop()}
        if self._sounding:
            self.voice_end = len(self.p.dsp.pcm) // 2 + FRAME
        if self.program.tick_field is None:
            self._tick_field()
        if self.program.lfo_fields is None:
            self._learn_lfo_fields()
        if self.base0 is None:
            self.base0 = self.now() - FRAME
        # a learning render looks for no loop
        if not self.learn:
            end, self._lead_end = self._lead_end, None
            if end is not None and self._exact and not self.closed:
                self._exact_on_passes(*end)
            phases, speeds = self._live_channels()
            self._learn_tempo()
            # tempo phase, read only while a track plays on, must return exactly after a period
            tempo = self.p.m.read(self.tempo_at, 4) if self.tempo_at is not None and self._ticking() else None
            dsp = self.p.dsp
            tick = self.ticks()
            ticked, self._last_tick = tick is not None and tick != self._last_tick, tick
            self.frame_at.append(self.now() - FRAME)
            variables = tuple(self.p.m.read(a, 2) for a in self.var_at)
            self.rep.feed((tuple(s.inputs() for s in dsp.sources), dsp.inputs(), variables, tempo), phases, speeds, ticked)
            self._loop_by_period()

    def _start(self, sound):
        """Start the prepared sound and wait until the driver reads a command or releases it."""
        f, _flag = self.program.addresses['start_candidates'][0]
        self.p.call(f, (sound,))
        while self.begin is None and self.p.word(self.pl.handle):
            self.pl.update()
        self.program.start_candidate = 0

    # the driver's stores

    def word(self, a):
        return self.p.m.word(a)

    def byte(self, a):
        return self.p.m.read(a, 1)[0]

    def _command(self):
        # the track is in r1 when the interpreter runs
        m = self.p.m
        t = m.r[1]
        if t not in self.vtables:
            self.vtables[t] = self.word(t)
            field = self.program.tick_field
            if self.tick_at is None and field is not None:
                self.tick_at = self.word(t + field[0]) + field[1]
        if self.begin is None:
            self.begin = self.now()
            self._read_heard(t)
        drew, self._drew = self._drew, False
        if m.r[2] in VAR_WRITES and not self.learn:
            self._watch_variable(t, drew)

    def _read_heard(self, t):
        """Set the variables the sequence reads, from the CSEQ data the track reads."""
        base = self.word(t + BASE)
        if self.start is None or self.p.m.read(base - 8, 4) != b'DATA':
            return
        self.heard, self.low = heard_variables(self.p.m.read(base, self.word(base - 4) - 8), self.start) or (None, frozenset())

    def _watch_variable(self, t, drew):
        """Record where the running variable command stores its result."""
        m = self.p.m
        lr = m.r[14] & ~1
        index = m.r[3]
        holder = []

        def stored(addr, size, value):
            if size != 2:
                return
            if addr not in self.var_at:
                self.var_at.append(addr)
            self.var_index[addr] = index
            self.var_writer[addr] = t
            if drew or self._drew:
                self.var_drawn.add(addr)

        def back():
            m.unhook(holder[0])
            m.unhook(holder[1])
        holder.append(m.hook_store(0, 0xFFFFFFFF, stored))
        holder.append(m.hook_code(lr, back))

    def _draw(self):
        """Route the sequence's random draws to _random, except the driver's draw in each frame."""
        m = self.p.m
        lr = m.r[14] & ~1
        lo, hi = self.program.addresses['frame']
        if lo <= lr < hi:
            return
        holder = []

        def back():
            m.unhook(holder[0])
            m.r[0] = self._random(m.r[0])
        holder.append(m.hook_code(lr, back))

    def _random(self, value):
        """Draw value for the sequence, from an earlier pass of the track when one exists, else value."""
        self._drew = True
        t = self._reading
        if t not in self.trk:
            return value
        return self.passes.draw(t, self.word(t + POS) - self.word(t + BASE), value, self.now())

    def _note_on(self):
        # NoteOn(parser, track, key, velocity, length, note wait) returns the channel
        m = self.p.m
        t = m.r[1]
        at = self.word(t + POS)
        length, wait = struct.unpack('<iI', m.read(m.r[13], 8))
        tick = self.ticks()
        lr = m.r[14] & ~1
        holder = []

        def back():
            m.unhook(holder[0])
            ch = m.r[0]
            self.last_note[t] = (length, at)
            # a track that plays a note restarts the hold timer
            self.ended_at = None
            if ch:
                self.channels.add(ch)
                self.channel_note[ch] = (t, at)
                self.channel_since[ch] = self.now()
                self.channel_length[ch] = length
                self.channel_end[ch] = tick + length if tick is not None and length > 0 else None
            # a note the track does not wait for counts its length down in the channel
            if ch and length > 8 and not wait & 0xFF and self.program.release_field is None:
                self._fresh.append((ch, length, []))
        holder.append(m.hook_code(lr, back))

    def _store(self, addr, size, value):
        if self.writing or size != 4:
            return
        if self.program.tick_field is None:
            self._watch_tick(addr, value)
        if not self.lo <= value < self.hi:
            return
        if self.lo <= self.word(addr - 4) < self.hi:
            self._position(addr - POS, value)
        else:
            # a sequence start stored alone, the track restarts
            old = self.trk.get(addr - BASE)
            self.trk[addr - BASE] = {'visited': {}, 'last': None, 'parked': False, 'inert': False, 'starts': old['starts'] + 1 if old else 1}
            self.passes.restart(addr - BASE)

    def _watch_tick(self, addr, value):
        """Count single-step increments of a word in the sound thread."""
        p = self.p
        if p.current is None or p.current.tid == p.host_tid:
            return
        if value == (self.word(addr) + 1) & 0xFFFFFFFF:
            self._ticks[addr] = self._ticks.get(addr, 0) + 1
        else:
            self._ticks.pop(addr, None)

    def _tick_field(self):
        """Return the (track field to the player, counter offset) pair of the tick counter, or None while unknown."""
        if self.program.tick_field is not None or not self.vtables:
            return self.program.tick_field
        # a track back in its pool no longer points to the player
        tracks = [t for t in self.vtables if self.word(t) == self.vtables[t]]
        if not tracks:
            return None
        for a, n in sorted(self._ticks.items(), key=lambda kv: (-kv[1], kv[0])):
            if n < TICK_PROOF:
                break
            # read positions and channel tick counts also step by one
            if any(0 <= a - t < 0x100 for t in self.vtables) or any(0 <= a - c < 0x200 for c in self.channels):
                continue
            # the player, the object every live track points to
            for o in range(0, 0x200, 4):
                q = self.word(tracks[0] + o)
                if 0 <= a - q < TICK_REACH and all(self.word(u + o) == q for u in tracks):
                    self.program.tick_field = (o, a - q)
                    self.tick_at = a
                    return self.program.tick_field
        return None

    def ticks(self):
        """Tick count of the sequence player, or None while its counter is unknown."""
        return None if self.tick_at is None else self.word(self.tick_at)

    def _position(self, t, value):
        st = self.trk.get(t)
        if st is None:
            return
        old, st['last'] = st['last'], value
        self._reading = t
        now = self.now()
        base = self.word(t + BASE)
        if old is None or value == old + 1:
            if old is not None:
                st['visited'].setdefault(old - base, (now, self.ticks()))
                if self.byte(old) == FIN:
                    self._track_end(now)
            return
        if st['parked'] or t not in self.vtables:
            return
        dest = value - base
        if self.byte(old - 4) == JUMP and dest == int.from_bytes(self.p.m.read(old - 3, 3), 'big'):
            if dest in st['visited']:
                # jump back into played code, the sequence loop
                if self._loop_pass(t, st['visited'][dest], now, dest):
                    self._park(t)
                    return
                st['visited'] = {}
        elif self.byte(old - 1) == LOOP_END and self.byte(value - 2) == LOOP_START and self.byte(value - 1) == 0:
            # the end of an endless loop
            if self._loop_pass(t, st['visited'].get(dest, (now, self.ticks())), now, dest):
                # the loop is left, the track continues after it
                self._write(t + POS, old)
                st['last'] = old
                return
            st['visited'][dest] = (now, self.ticks())

    def _loop_pass(self, t, start, now, at):
        """Whether the loop closed on this pass of the sequence loop."""
        running = self._running(t)
        alive = [u for u in self.vtables if u in self.trk and not self.track_ended(u) and self.trk[u]['starts'] == 1]
        # an exact repetition closes on this pass only if the pass spans it
        exact = self._exact and self.rep.periodic_from is not None and self.frame_at[self.rep.periodic_from] <= start[0]
        if self.passes.ended(t, start, now, self.ticks(), self._ends(t, running), running, alive, at) and not self.closed and not exact:
            self._close(self.passes.loop_from, now)
        elif self.passes.lead == t and not self.closed:
            self._lead_end = (start[0], now)
        return self.closed

    def _running(self, t):
        """Tracks still running when the pass of t ends."""
        running = [u for u in self.vtables if u in self.trk and (u == t or not (self.track_ended(u) or self._stays(u)))]
        return [u for u in running if u == t or self.trk[u]['starts'] == 1]

    def _ends(self, t, running):
        """Variable values and channel note states at the end of the pass of t."""
        others = {a for a, u in self.var_writer.items() if u != t and u in running}
        unheard = set() if self.heard is None else {a for a in self.var_at if self.var_index.get(a) not in self.heard}
        variables = tuple(None if a in self.var_drawn or a in others or a in unheard else self.p.m.read(a, 1) + bytes(1) if self.var_index.get(a) in self.low else self.p.m.read(a, 2) for a in self.var_at)
        now, rel = self.now(), self.program.release_field
        notes = []
        for ch in self.live:
            owner, at = self.channel_note.get(ch, (None, None))
            if owner != t and owner in running:
                continue
            left = struct.unpack('<i', self.p.m.read(ch + rel, 4))[0] if rel is not None else 0
            # count at the tick end, the driver may not have counted this channel yet
            end, tick = self.channel_end.get(ch), self.ticks()
            if end is not None and tick is not None and left == end - tick + 1:
                left -= 1
            if owner is not None and owner != t and self._stays(owner): # held by a staying track, its countdown replays a pass
                when = (2, 0)
            elif left > 0: # held, the rest of the note
                when = (0, left)
            elif self.channel_length.get(ch, 1) <= 0: # endless
                when = (0, -1)
            elif owner == t: # own finished notes keep the state of its draws
                continue
            else: # over, time since it started
                when = (1, now - self.channel_since.get(ch, now))
            notes.append((-1 if owner is None else owner, -1 if at is None else at) + when)
        return variables, tuple(sorted(notes))

    @property
    def loop_marks(self):
        if self.loop_start_sample is None or self.loop_end_sample <= self.loop_start_sample:
            return None
        return self.loop_start_sample - self.begin, self.loop_end_sample - self.begin

    def _write(self, a, value):
        """Queue a store of value at a, applied after the driver's current store."""
        self.pending.append((a, value))
        if self.pending_hook is None:
            self.pending_hook = self.p.m.hook_code(None, self._apply)

    def _apply(self):
        # store hooks run before the store, the next instruction sees the write
        self.writing = True
        try:
            for a, value in self.pending:
                self.p.m.write(a, struct.pack('<I', value))
        finally:
            self.writing = False
        self.pending = []
        self.p.m.unhook(self.pending_hook)
        self.pending_hook = None

    def _track_end(self, now):
        self.tracks_end = max(self.tracks_end or 0, now)

    def _park(self, t):
        """Park a track, its notes play out."""
        self._track_end(self.now())
        self._write(t + POS, self.park_at)
        self.trk[t]['parked'] = True
        self.trk[t]['last'] = self.park_at

    def _end_if_inert(self):
        """End the tracks that have no notes left to play."""
        for t in self.vtables:
            if t not in self.trk or self.track_ended(t) or self.track_waits(t):
                continue
            # a note started in the last frame has not moved its phase yet
            seen = self.frame_at[-1] if self.frame_at else 0
            if any(n[0] == t and (ch in self.live or self.channel_since.get(ch, -1) >= seen) for ch, n in self.channel_note.items()):
                continue
            pc = self.word(t + POS)
            if self.byte(pc) != WAIT: # the driver reads a fin itself
                continue
            while self.byte(pc) == WAIT:
                pc += 1
                while self.byte(pc) & 0x80:
                    pc += 1
                pc += 1
            if self.byte(pc) == FIN:
                self._track_end(self.now())
                self.trk[t]['inert'] = True

    def track_ended(self, t):
        st = self.trk.get(t)
        # parked, or the driver has read the track's fin
        if st is not None and (st['parked'] or st['inert'] or (st['last'] is not None and self.byte(st['last'] - 1) == FIN)):
            return True
        # a finished track returns to the pool, its object changes class
        return self.word(t) != self.vtables[t]

    def _learn_tempo(self):
        """Find the tick fraction word of the player, once per sound."""
        if self.tempo_at is not None or self.tick_at is None:
            return
        tick = self.ticks()
        seen = self._tempo_seen
        for a in range((self.tick_at - TEMPO_REACH) & 0xFFFFFFFF, self.tick_at + TEMPO_REACH, 4):
            v = struct.unpack('<f', self.p.m.read(a, 4))[0]
            if not 0.0 <= v < 1.0:
                seen.pop(a, None)
                continue
            old = seen.get(a)
            if old is None:
                seen[a] = (v, -1.0, 0, tick)
                continue
            last, step, n, t0 = old
            s = (v - last) % 1.0
            gap = (s - step) % 1.0
            entry = (v, step, n + 1, t0) if step >= 0.0 and min(gap, 1.0 - gap) < 1e-6 else (v, s, 1, self._last_tick)
            seen[a] = entry
            _, step, n, t0 = entry
            if n < TEMPO_PROOF or step < 1e-3 or step > 1.0 - 1e-3 or tick is None or t0 is None:
                continue
            # ticks run by those frames, one per wrap
            ran = max(tick - t0, 0)
            if abs(ran - n * step) <= 1.5 or abs(ran - n * (1.0 - step)) <= 1.5:
                self.tempo_at = a
                return

    def _ticking(self):
        """True while a track plays on without staying on a note."""
        return any(not (self.track_ended(t) or self._stays(t)) for t in self.vtables)

    def _stays(self, t):
        """True when a track stays on its note for the rest of its loop pass."""
        return self.holds(t) if self._sounding and self._voice_looped(t) else self.track_waits(t)

    def _voice_looped(self, t):
        """True when no source the notes of track t started is still short of its looping buffer."""
        return all(self.channel_since.get(ch) not in self._unlooped for ch in self.live if self.channel_note.get(ch, (None,))[0] == t)

    def track_waits(self, t):
        """True when a track stays on the endless note it played last."""
        n = self.last_note.get(t)
        return n is not None and n[0] <= 0 and self.word(t + POS) == n[1]

    def holds(self, t):
        """True when a track holds the note it played last until its end."""
        if self.track_waits(t):
            return True
        n, st = self.last_note.get(t), self.trk.get(t)
        if n is None or st is None or self.word(t + POS) != n[1] or self.byte(n[1]) != JUMP:
            return False
        if not any(self.channel_note.get(ch) == (t, n[1]) for ch in self.live):
            return False
        return int.from_bytes(self.p.m.read(n[1] + 1, 3), 'big') in st['visited']

    # the loop found in what the DSP takes

    def _live_channels(self):
        """Channels the driver updated in the last frame, with their LFO phases and speeds."""
        fields = self.program.lfo_fields
        if not fields:
            self.live = set(self.channels)
            return {}, frozenset()
        rd = lambda a: struct.unpack('<f', self.p.m.read(a, 4))[0]
        live, phases, speeds = set(), {}, set()
        for ch in self.channels:
            a = ch + fields[0]
            phase = self.p.m.read(a, 4)
            if phase != self._lfo_last.get(ch) or rd(a + LFO_SPEED) == 0:
                live.add(ch)
            self._lfo_last[ch] = phase
        for ch in live:
            for f in fields:
                if rd(ch + f + LFO_DEPTH) != 0:
                    phases[ch, f] = rd(ch + f)
                    speeds.add((ch, f, rd(ch + f + LFO_SPEED)))
        self.live = live
        return phases, frozenset(speeds)

    def _settled(self, heading=False):
        """True when the DSP inputs repeat and no hidden state can change them."""
        fields, rel = self.program.lfo_fields, self.program.release_field
        if fields is None or rel is None or not self.vtables:
            return False
        # a playing track ticks off frame boundaries, its tick fraction decides the period
        if self.tempo_at is None and self._ticking():
            return False
        start = None if self.rep.periodic_from is None else self.base0 + self.rep.periodic_from * FRAME

        def replayed(t):
            st = self.trk.get(t)
            return start is not None and st is not None and self.passes.replayed(t, start)
        if not all(self.track_ended(t) or self.holds(t) or replayed(t) for t in self.vtables):
            return False
        recent = self._recent()
        for ch in self.live:
            note = self.channel_note.get(ch)
            # a note of the last period counts down as the period before did
            if recent is not None and self.channel_since.get(ch, recent - 1) >= recent:
                continue
            # a counting note ends by itself, unless its track holds it
            if struct.unpack('<i', self.p.m.read(ch + rel, 4))[0] > 0 and not (note and self.last_note.get(note[0], (0, None))[1] == note[1] and self.holds(note[0])):
                return False
            for f in fields:
                a = ch + f
                if struct.unpack('<f', self.p.m.read(a + LFO_DEPTH, 4))[0] != 0 and self.word(a + LFO_DELAY_COUNT) < self.word(a + LFO_DELAY):
                    return False
        return all((recent is not None and s.since >= recent) or (s.heads_to_loop() if heading else s.in_loop()) for s in self.p.dsp.sources if s.enabled)

    def _recent(self):
        """Output sample where the last period of the repetition began, or None."""
        P = self.rep.period
        return None if P is None else self.frame_at[len(self.frame_at) - P]

    def _loop_by_period(self):
        """Set the loop from the repetition, once the DSP inputs repeat."""
        if self.closed:
            return
        P = self.rep.period
        self._exact = P is not None and self._settled()
        if not self._exact:
            self._exact_from = self._exact_pass = None
            return
        # a period without any source is the end of the sound, not its loop
        if self.voice_end is None or self.voice_end <= self._recent():
            self.final = self.end
            self.closed = True
            return
        start = self.frame_at[self.rep.periodic_from]
        held = [s for s in self.p.dsp.sources if s.enabled and s.since < self._recent()]
        if not held and self.passes.lead is not None:
            # the sequence loops, its loop points place the loop
            self._exact_from = (start, P)
            return
        if not held:
            # every source starts again each period, the sound repeats from the first frame
            self._close(start, self.frame_at[self.rep.periodic_from + P])
            return
        since = [s.loop_since() for s in held]
        if None in since:
            return
        w = max(held, key=lambda s: s.period())
        upto = self.now()
        first = w.first_start(max([start] + since), upto)
        if first is None:
            return
        last = loop_end(first, w, P, self.frame_at, FRAME, upto)
        if last is not None:
            self._close(first, last)

    def _exact_on_passes(self, start, now):
        """Close the loop on the exact repetition at a pass end."""
        if self._exact_from is None:
            return
        frm, P = self._exact_from
        if self._exact_pass is None and start >= frm:
            self._exact_pass = start
        b = self._exact_pass
        if b is None or now <= b or now != self.now() - FRAME:
            return
        i = bisect.bisect_left(self.frame_at, b)
        if i >= len(self.frame_at) or self.frame_at[i] != b or (len(self.frame_at) - i) % P:
            return
        # sources across the seam are placed by their waves, not by the pass start
        if any(s.enabled and (s.since is None or s.since < b) for s in self.p.dsp.sources):
            return
        self._close(b, now)
        if self.loop_detected:
            self.final = now # the frame after the pass end is already played

    def _close(self, first, last):
        """Close the sound on the loop from first to last sample."""
        if self.voice_end is None or self.voice_end <= first:
            # a loop no source plays in is the end of the sound
            self.final = self.end
        else:
            self.loop_detected = True
            self.loop_start_sample, self.loop_end_sample = first, last
            self.final = self.now()
        self.closed = True
        for t in self.vtables:
            if t in self.trk and not self.track_ended(t):
                self._park(t)

    # LFOs

    def _learn_lfo_fields(self):
        """Learn the LFO phase counter fields shared by the channels."""
        chans = sorted(self.channels)
        if len(chans) < 2:
            return
        stride = min(b - a for a, b in zip(chans, chans[1:])) # fields stay inside their channel
        found = []
        for ch in chans:
            seen = self._lfo_seen.setdefault(ch, [])
            seen.append(struct.unpack(f'<{stride // 4}f', self.p.m.read(ch, stride // 4 * 4)))
            del seen[:-LFO_PROOF]
            if len(seen) < LFO_PROOF:
                continue
            fields = set()
            for i in range(-LFO_SPEED // 4, stride // 4):
                v = [x[i] for x in seen]
                if not all(0 <= a < 1 for a in v):
                    continue
                d = [(b - a) % 1 for a, b in zip(v, v[1:])]
                speed = seen[-1][i + LFO_SPEED // 4]
                # one rounding per frame, the steps agree to the last bits
                if d[0] > 0 and speed > 0 and all(abs(x - d[0]) < 1e-6 for x in d):
                    fields.add((4 * i, d[0] / speed))
            # a channel the driver no longer updates has no fields
            if fields:
                found.append(fields)
        if len(found) < 2:
            return
        # every counter steps by its speed times one shared update time
        common = set.intersection(*[{f for f, _ in s} for s in found])
        per = [k for s in found for f, k in s if f in common]
        if common and all(abs(k - per[0]) <= 1e-4 * per[0] for k in per):
            self.program.lfo_fields = sorted(common)

    # endless notes

    def _learn_release_field(self):
        """Learn the channel field that counts the remaining note length down."""
        keep = []
        for ch, length, seen in self._fresh:
            seen.append(struct.unpack('<128i', self.p.m.read(ch, 512)))
            if len(seen) < 6:
                keep.append((ch, length, seen))
                continue
            down = {4 * i for i in range(128) if all(0 <= s_[i] <= length for s_ in seen) and all(b <= a for a, b in zip([x[i] for x in seen], [x[i] for x in seen][1:])) and seen[-1][i] < seen[0][i]}
            if down:
                self._length_candidates = down if self._length_candidates is None else self._length_candidates & down
        self._fresh = keep
        if self._length_candidates and len(self._length_candidates) == 1:
            self.program.release_field = next(iter(self._length_candidates))

    def _status(self):
        """Enabled DSP sources with their buffer, play position and looped flag."""
        st = self.p.structures
        if not st:
            return {}
        ram = self.p.dsp_ram
        w = lambda a: struct.unpack_from('<H', ram, 0x40000 + 2 * a)[0]
        r = 0 if ((w(st[0]) - w(st[0] + REGION_STRIDE)) & 0xFFFF) < 0x8000 else 1
        base = st[2] + r * REGION_STRIDE
        play = {}
        for i in range(SOURCES):
            a = base + STATUS_WORDS * i
            if w(a) & 0xFF:
                # status words: enabled, sync, play position high word first, buffer id
                buf, pos = w(a + 4), w(a + 2) << 16 | w(a + 3)
                old = self.play.get(i)
                # a loop shorter than a frame restarts within the frame, the position does not go back
                wrapped = self.p.dsp.sources[i].wrapped
                play[i] = (buf, pos, wrapped or (old is not None and (old[2] or buf != old[0] or pos < old[1])))
        self.play = play
        return play

    def _hold_endless(self, loop_pending=False):
        """Release endless notes after the hold time, unless the loop is still to come."""
        field = self.program.release_field
        if field is None:
            self._learn_release_field()
            field = self.program.release_field
        status = self._status()
        if not self.vtables or not all(self.track_ended(t) or self.track_waits(t) for t in self.vtables):
            self.ended_at = None
            self.stalled = False
            return
        now = len(self.p.dsp.pcm) // 2
        if self.ended_at is None:
            self.ended_at = now
            return
        if now - self.ended_at <= self.hold_seconds * RATE:
            return
        # a waiting track with no voice left stalls, an unheard voice does not count
        ended = all(self.track_ended(t) for t in self.vtables)
        self.stalled = not status or (ended and self._unheard(status))
        # only looping waves are held, a one-shot wave ends by itself
        if loop_pending or field is None or not all(looped for _id, _pos, looped in status.values()):
            return
        for ch in self.channels:
            # endless note, tied notes included, set to one tick left for the driver to release
            if struct.unpack('<i', self.p.m.read(ch + field, 4))[0] <= 0:
                self.p.m.write(ch + field, struct.pack('<i', 1))

    # rendering

    @property
    def end(self):
        """Output sample where the sound ends."""
        if self.final is not None:
            return self.final
        return max(self.begin, self.voice_end or 0, self.tracks_end or 0)

    def _unheard(self, status):
        """True when no enabled source could be heard through the whole hold."""
        return all(self.p.dsp.sources[i].quiet * FRAME > self.hold_seconds * RATE for i in status)

    def _done(self):
        if not self.vtables:
            return False
        status = self._status()
        if status:
            return self.stalled and self._unheard(status)
        return self.stalled or all(self.track_ended(t) for t in self.vtables)

    def step(self, produce=True):
        """Advance one game frame and return the final int16 (n, 2) block, or None."""
        if self.finished:
            return None
        if self.final is not None:
            # the frame the loop closed in plays first
            if len(self.p.dsp.pcm) // 2 >= self.final:
                self.finished = True
                return self._emit(self.final, produce)
        self._end_if_inert()
        if self.final is None and (self._done() or (self.learn and self.program.knows_driver())):
            self.finished = True
            return self._emit(self.end, produce)
        # endless notes are held while the loop is still to be found
        self._hold_endless(not self.learn and not self.closed and self._settled(heading=True))
        self.pl.update()
        # trailing silence is held back until a voice or a track follows it
        return self._emit(min(len(self.p.dsp.pcm) // 2, self.end), produce)

    def _emit(self, upto, produce):
        start = self.begin + self.emitted
        if upto <= start:
            return None
        self.emitted = upto - self.begin
        if not produce:
            return None
        return np.frombuffer(self.p.dsp.pcm[2 * start:2 * upto].tobytes(), dtype=np.int16).reshape(-1, 2)

    def fast_forward_to(self, target_sample):
        """Advance without output until emitted reaches target_sample or the render ends."""
        while not self.finished and self.emitted < target_sample:
            self.step(produce=False)
        return self.emitted
