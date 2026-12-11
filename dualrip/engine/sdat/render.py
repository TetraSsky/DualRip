"""DS render entry points."""

import copy
import hashlib
import numpy as np
from .cprims import (
    CS_DECAY,
    CS_NONE,
    CS_RELEASE,
    CS_START,
    SECONDS_PER_CLOCK,
    TS_END,
    cnv_scale,
)
from .channel import Reg
from .sequencer import Player
from ..period import loop_end

STREAM_CHUNK_SAMPLES = 8820
# playhead and noise generator state, not compared by the repetition check
_PLAYHEAD = frozenset(('samplePosition', 'psgX', 'psgLast', 'psgLastCount'))
# channel fields not compared by the repetition check
_CHANNEL_OUT = frozenset(('ply', 'reg', 'noteLength', 'len_from', 'flags', 'kill_after_block', 'loop_pass_sample', 'note_pos', 'since', 'starts', 'born'))
_LFO_COUNTERS = frozenset(('modCounter', 'modDelayCnt')) # not compared while the LFO has no depth
# track fields not compared by the repetition check
_TRACK_OUT = frozenset(('ply', 'wait', 'updateFlags', 'visited', 'note_at'))

def _frozen(v):
    """Hashable form of a field value."""
    return tuple(v) if isinstance(v, list) else v

class LiveRenderer:
    """Renderer for one sequence entry with snapshot and seek support."""

    def __init__(self, blob, start_offset, bank, waveArc, entry_volume, rate, hold_seconds=2.0, player_prio=0, refusals=None, variables=None):
        self.rate = rate
        self.hold_seconds = hold_seconds
        self.cut = None # output sample where the sound fell silent for good
        self.sps = 1.0 / rate
        self.ply = Player(blob, bank, waveArc, rate, cnv_scale(entry_volume), player_prio)
        if refusals is not None:
            self.ply.refusals = refusals
        self.ply.setup(start_offset)
        for var, value in (variables or {}).items(): # variables written once the sound has started
            self.ply.variables[var] = value
        self.ply.timer()
        self.seconds_into = 0.0
        self.next_clock = SECONDS_PER_CLOCK
        self.total = 0
        self.emitted = 0
        self.recording = False
        self.tick0_ran = False
        self.ended_at = None
        self.audible = False # a non-zero sample was rendered
        self.finished = False

    @staticmethod
    def _share_memo(ply):
        return {
            id(ply.blob): ply.blob,
            id(ply.bank): ply.bank,
            id(ply.waveArc): ply.waveArc,
        }

    def snapshot(self):
        """Restorable copy of the render state."""
        ply = copy.deepcopy(self.ply, self._share_memo(self.ply))
        return {
            'ply': ply,
            'rate': self.rate,
            'hold_seconds': self.hold_seconds,
            'seconds_into': self.seconds_into,
            'next_clock': self.next_clock,
            'total': self.total,
            'emitted': self.emitted,
            'recording': self.recording,
            'tick0_ran': self.tick0_ran,
            'ended_at': self.ended_at,
            'audible': self.audible,
            'finished': self.finished,
            'cut': self.cut,
        }

    @classmethod
    def from_snapshot(cls, snap):
        """Renderer rebuilt from a snapshot."""
        r = cls.__new__(cls)
        r.rate = snap['rate']
        r.hold_seconds = snap['hold_seconds']
        r.sps = 1.0 / snap['rate']
        r.ply = copy.deepcopy(snap['ply'], cls._share_memo(snap['ply']))
        r.seconds_into = snap['seconds_into']
        r.next_clock = snap['next_clock']
        r.total = snap['total']
        r.emitted = snap['emitted']
        r.recording = snap['recording']
        r.tick0_ran = snap['tick0_ran']
        r.ended_at = snap['ended_at']
        r.audible = snap['audible']
        r.finished = snap['finished']
        r.cut = snap['cut']
        return r

    @property
    def loop_detected(self):
        return self.ply.loop_detected

    @property
    def loop_marks(self):
        ply = self.ply
        if ply.loop_start_sample is None:
            return None
        if ply.loop_end_sample > ply.loop_start_sample:
            return ply.loop_start_sample, ply.loop_end_sample
        return None

    def step(self, produce=True):
        """Advances one driver clock, returns an int16 (n, 2) block or None."""
        ply = self.ply
        frozen = ply.tempo == 0 and ply.tempoCount < 240 # tempo 0, no tick runs again
        if not ply.any_channel_active() and (ply.all_tracks_ended() or frozen):
            self.finished = True
            return None
        idle = frozen or all(ply.tracks[t].state[TS_END] or ply.tracks[t].waitChn for t in ply.trackIds)
        if idle:
            # a muted endless note is released at once, its release is not heard
            for c in ply.channels:
                if (CS_DECAY <= c.state < CS_RELEASE and c.noteLength <= 0 and (c.reg.format == 3 or c.reg.repeatMode == 1) and c.reg.volumeMul == 0 and not (c.modType == 1 and c.modDepth)):
                    c.release()
            if self.ended_at is None:
                self.ended_at = self.total
            elif self.total - self.ended_at > self.hold_seconds * self.rate and not (not ply.closed and self._settled(heading=True)):
                # releases ringing endless notes, unless the loop is still to be found
                for c in ply.channels:
                    if c.state > CS_START and c.state < CS_RELEASE and c.noteLength <= 0 and (c.reg.format == 3 or c.reg.repeatMode == 1):
                        c.release()
        else:
            self.ended_at = None

        n = int((self.next_clock - self.seconds_into) / self.sps) + 1
        if n < 1:
            n = 1

        ply.now_sample = self.emitted
        bl = None
        br = None
        if self.recording and not ply.closed:
            self._observe()
            if self.finished: # the loop closed on samples already played
                return None
        # mixed until a sound is heard, so the length pass knows a silent render
        mix = produce or (self.recording and not self.audible)
        order = [c for c in ply.channels if c.state != CS_NONE and c.reg.enable]
        for chn in order:
            chn.kill_after_block = False
        for chn in order:
            res = chn.generate_block(n, mix)
            if res is not None:
                l, r = res
                if bl is None:
                    bl = l.copy()
                    br = r.copy()
                else:
                    bl += l
                    br += r
            if chn.kill_after_block:
                chn.kill()
        out = None
        if self.recording:
            if mix:
                if bl is None:
                    bl = np.zeros(n, dtype=np.int64)
                    br = np.zeros(n, dtype=np.int64)
                block = np.stack([np.clip(bl, -32768, 32767), np.clip(br, -32768, 32767)], axis=1).astype(np.int16)
                self.audible = self.audible or bool(block.any())
                out = block if produce else None
            self.emitted += n
        self.total += n
        self.seconds_into += n * self.sps
        ply.now_sample = self.emitted
        ply.timer()
        if ply.closed:
            self.finished = True # the longest loop decided while the tracks ran
            if self.cut is None:
                self.cut = ply.cut
        if self.tick0_ran:
            self.recording = True
        self.tick0_ran = ply.ticked
        self.next_clock += SECONDS_PER_CLOCK
        return out

    def _holds(self, trk):
        """True when the track's endless note is held by a channel, or the track waits for one."""
        if trk.waitChn:
            return True
        blob, at = self.ply.blob, trk.note_at
        if at is None or trk.pos != at or at + 3 >= len(blob) or blob[at] != 0x94:
            return False
        if not any(c.state != CS_NONE and c.note_pos is not None and c.note_pos[1] == at and self.ply.tracks[c.note_pos[0]] is trk for c in self.ply.channels):
            return False
        return blob[at + 1] | blob[at + 2] << 8 | blob[at + 3] << 16 in trk.visited

    # loop detection from the frames the hardware takes

    def _observe(self):
        """Records the state compared by the repetition detector and feeds it one frame."""
        ply = self.ply
        chans = []
        for c in ply.channels:
            r = c.reg
            reg = tuple(getattr(r, k) if k != 'source' else id(r.source) for k in Reg.__slots__ if k not in _PLAYHEAD)
            out = _CHANNEL_OUT if c.modDepth else _CHANNEL_OUT | _LFO_COUNTERS
            chans.append(reg + tuple(id(v) if k == 'tempSOURCE' else _frozen(v) for k, v in sorted(vars(c).items()) if k not in out))
        trks = [tuple(_frozen(getattr(trk, k)) if k != 'stack' else tuple(e[:2] for e in trk.stack if e) for k in type(trk).__slots__ if k not in _TRACK_OUT) for trk in (ply.tracks[t] for t in ply.trackIds)]
        state = (chans, trks, ply.tempo, ply.tempoRate, ply.masterVol, ply.sseqVol, tuple(ply.variables), ply.prio, tuple(ply.trackIds))
        # tempo phase is part of the state while some track plays on
        if not (ply.tempo == 0 and ply.tempoCount < 240) and any(not (ply.tracks[t].state[TS_END] or ply.tracks[t].waitChn) for t in ply.trackIds):
            state += (ply.tempoCount,)
        ply.frame_at.append(self.emitted)
        # a frozen tempo counts every frame as ticked
        ticked = (ply.tempo == 0 and ply.tempoCount < 240) or ply.ticks != (ply.tick_at[-1] if ply.tick_at else None)
        ply.tick_at.append(ply.ticks)
        if any(c.state != CS_NONE and c.reg.enable for c in ply.channels):
            ply.voiced = len(ply.frame_at)
        ply.rep.feed(hashlib.blake2b(repr(state).encode(), digest_size=16).digest(), {}, frozenset(), ticked)
        self._loop_by_period()

    def _settled(self, heading=False):
        """True when the repetition's loop is found and no hidden state can change the sound."""
        ply = self.ply
        if not ply.trackIds:
            return False
        frozen = ply.tempo == 0 and ply.tempoCount < 240 # frozen tempo: no track moves and no note length counts
        start = None if ply.rep.periodic_from is None else ply.frame_at[ply.rep.periodic_from]
        for t in ply.trackIds:
            trk = ply.tracks[t]
            # a pass without draws of its own replays the same state
            replayed = start is not None and ply.passes.replayed(t, start)
            if not (frozen or trk.state[TS_END] or self._holds(trk) or replayed):
                return False
        recent = self._recent()
        for c in ply.channels:
            # a note of the last period counts down as the one a period before did
            if c.state == CS_NONE or (recent is not None and c.since is not None and c.since >= recent):
                continue
            # a counting note ends by itself unless its track holds it
            if not frozen and c.noteLength > 0:
                t, at = c.note_pos if c.note_pos is not None else (None, None)
                if t is None or ply.tracks[t].note_at != at or not self._holds(ply.tracks[t]):
                    return False
        return all((recent is not None and c.since is not None and c.since >= recent) or (c.heads_to_loop() if heading else c.in_loop()) for c in ply.channels if c.state != CS_NONE and c.reg.enable)

    def _recent(self, P=None):
        """Output sample where the last period of the repetition began, or None."""
        P = P or self.ply.rep.period
        return None if P is None else self.ply.frame_at[len(self.ply.frame_at) - P]

    def _loop_by_period(self):
        """Places the loop of the sound once its repetition is settled."""
        ply = self.ply
        if ply.closed:
            return
        P = ply.rep.period
        ply.exact = P is not None and self._settled()
        if not ply.exact:
            ply.exact_from = ply.exact_pass = None
            return
        # a period no voice plays in is the end of the sound
        if ply.voiced is None or ply.voiced <= len(ply.frame_at) - P:
            self.cut = 0 if ply.voiced is None else ply.frame_at[ply.voiced]
            ply.closed = True
            self.finished = True
            return
        self._place(ply.rep.periodic_from, P)

    def _place(self, i, P):
        """Places the loop of a sound repeating every P frames from frame i."""
        ply = self.ply
        start = ply.frame_at[i]
        recent = self._recent(P)
        held = [c for c in ply.channels if c.state != CS_NONE and c.reg.enable and (c.since is None or c.since < recent)]
        if not held and ply.passes.lead is not None:
            # the sequence loop points are set by the lead pass ends
            ply.exact_from = (start, P)
            return
        if not held:
            # no channel is held, the sound repeats from the first frame of the repetition
            self._close(start, ply.frame_at[i + P])
            return
        since = [c.loop_since() for c in held]
        if None in since:
            return
        w = max(held, key=lambda c: c.period())
        first = w.first_start(max([start] + since), self.emitted)
        if first is None:
            return
        last = loop_end(first, w, P, ply.frame_at, SECONDS_PER_CLOCK * self.rate, self.emitted)
        if last is not None:
            self._close(first, last)

    def _close(self, first, last):
        self.ply.close(first, last)
        self.cut = self.ply.cut
        self.finished = True

    def fast_forward_to(self, target_sample):
        """Renders silently until emitted reaches target_sample or the render ends."""
        while not self.finished and self.emitted < target_sample:
            self.step(produce=False)
        return self.emitted

def render_entry_stream(blob, start_offset, bank, waveArc, entry_volume, rate, hold_seconds=2.0, player_prio=0, chunk_samples=STREAM_CHUNK_SAMPLES, refusals=None):
    """Yields ('data', int16 stereo) chunks, then ('end', looped, loop_marks)."""
    r = LiveRenderer(blob, start_offset, bank, waveArc, entry_volume, rate, hold_seconds, player_prio, refusals)
    pend = []
    pend_n = 0
    while not r.finished:
        out = r.step(produce=True)
        if out is not None:
            pend.append(out)
            pend_n += len(out)
            if pend_n >= chunk_samples:
                yield 'data', np.concatenate(pend)
                pend = []
                pend_n = 0
    if pend_n:
        yield 'data', np.concatenate(pend)
    yield 'end', r.ply.loop_detected, r.loop_marks

def render_entry(blob, start_offset, bank, waveArc, entry_volume, rate, hold_seconds=2.0, player_prio=0, refusals=None):
    """Renders one sequence entry to a single int16 stereo buffer."""
    chunks = []
    looped = False
    marks = None
    for item in render_entry_stream(blob, start_offset, bank, waveArc, entry_volume, rate, hold_seconds, player_prio, refusals=refusals):
        if item[0] == 'data':
            chunks.append(item[1])
        else:
            looped, marks = item[1], item[2]
    if not chunks:
        return np.zeros((0, 2), dtype=np.int16), looped, marks
    return np.concatenate(chunks), looped, marks
