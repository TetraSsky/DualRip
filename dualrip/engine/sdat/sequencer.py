"""DS SSEQ bytecode interpreter."""

import bisect
import hashlib

from .cprims import (
    CS_NONE,
    CS_RELEASE,
    CS_START,
    NOISE_CHN_ORDER,
    PCM_CHN_ORDER,
    PSG_CHN_ORDER,
    SCHANNEL_ENABLE,
    SOUND_FORMAT_PSG,
    SOUND_ONE_SHOT,
    SOUND_REPEAT,
    F_UPDTMR,
    F_UPDVOL,
    TF_LEN,
    TF_MOD,
    TF_PAN,
    TF_TIMER,
    TF_VOL,
    TS_ALLOC,
    TS_END,
    TS_NOTEWAIT,
    TS_PORTA,
    TS_TIE,
    cdiv,
    cnv_attack,
    cnv_fall,
    cnv_sust,
    s8,
    s16,
)
from .channel import Channel

def readvl(blob, pc):
    """Variable-length integer at pc, as (value, next pc)."""
    x = 0
    while True:
        d = blob[pc]
        pc += 1
        x = (x << 7) | (d & 0x7F)
        if not (d & 0x80):
            break
    return x, pc

# Opcode values used by the patch scanner
SSEQ_NOTE_LIMIT = 0x80 # note-on opcodes are below this value
SSEQ_CMD_PATCH = 0x81
SSEQ_CMD_OPEN_TRACK = 0x93
SSEQ_CMD_GOTO = 0x94
SSEQ_CMD_CALL = 0x95
SSEQ_CMD_RANDOM = 0xA0
SSEQ_CMD_FROM_VAR = 0xA1
SSEQ_VAR_CMD_FIRST = 0xB0 # 0xB0 to 0xBD: variable ops and compares, 1-byte argument in override mode
SSEQ_VAR_CMD_LAST = 0xBD
SSEQ_CMD_FIN = 0xFF

VARIABLE_BYTE_COUNT = 1 << 7
EXTRA_BYTE = 1 << 6
_CMD_BYTES = {}
for c in (0x80, 0x81):
    _CMD_BYTES[c] = VARIABLE_BYTE_COUNT
for c in (
    0xC0, 0xC1, 0xC2, 0xC6, 0xC7, 0xC8, 0xD5, 0xD4,
    0xC3, 0xC4, 0xC5, 0xD0, 0xD1, 0xD2, 0xD3, 0xC9,
    0xCE, 0xCF, 0xCA, 0xCB, 0xCC, 0xCD, 0xD6, 0xD7,
):
    _CMD_BYTES[c] = 1
for c in (0xFE, 0xE1, 0xE3, 0xE0):
    _CMD_BYTES[c] = 2
for c in (
    0x94, 0x95, 0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5,
    0xB6, 0xB8, 0xB9, 0xBA, 0xBB, 0xBC, 0xBD,
):
    _CMD_BYTES[c] = 3
_CMD_BYTES[0x93] = 4
_CMD_BYTES[0xA1] = 1 | EXTRA_BYTE
_CMD_BYTES[0xA0] = 4 | EXTRA_BYTE

# commands the driver applies only at the next note-on
INERT_CMDS = frozenset((
    0x80, 0x81, 0xC3, 0xC6, 0xC7, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3, 0xD4, 0xD6, 0xE3, 0xFC, 0xFE, 0xB8, 0xB9, 0xBA, 0xBB, 0xBC, 0xBD,
))
VARIABLE_WRITES = frozenset(range(0xB0, 0xB7)) # writes nobody hears once no other track lives
# commands storing their argument in one byte, a variable argument is seen by its low byte
BYTE_ARGUMENT = frozenset((0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3, 0xD5))
# low-byte-only writes: set, add, sub, mul
LOW_WRITES = frozenset((0xB0, 0xB1, 0xB2, 0xB3))

def sseq_command_byte_count(cmd):
    if cmd < 0x80:
        return 1 | VARIABLE_BYTE_COUNT
    return _CMD_BYTES.get(cmd, 0)

from ..period import Passes, Repetition

def sequence_variables(blob, start):
    """Sets of variables drawn, read, and read only by their low byte, over all paths from start."""
    drawn, heard, whole, seen, todo = set(), set(), set(), set(), [start]
    while todo:
        pc, cond = todo.pop(), False
        while 0 <= pc < len(blob) and pc not in seen:
            seen.add(pc)
            c = blob[pc]
            if c in (0xA0, 0xA1) and pc + 2 < len(blob):
                inner = blob[pc + 1]
                extra = 1 if inner < 0x80 or 0xB0 <= inner <= 0xBD else 0
                if (c == 0xA0 and 0xB0 <= inner <= 0xB6) or inner == 0xB6:
                    drawn.add(blob[pc + 2] & 0x1F)
                if 0xB8 <= inner <= 0xBD: # a comparison reads its variable
                    heard.add(blob[pc + 2] & 0x1F)
                    whole.add(blob[pc + 2] & 0x1F)
                if 0xB0 <= inner <= 0xB6 and inner not in LOW_WRITES:
                    whole.add(blob[pc + 2] & 0x1F)
                if c == 0xA1 and pc + 2 + extra < len(blob): # argument read from a variable
                    heard.add(blob[pc + 2 + extra] & 0x1F)
                    if inner not in BYTE_ARGUMENT:
                        whole.add(blob[pc + 2 + extra] & 0x1F)
                pc += (6 if c == 0xA0 else 3) + extra
                cond = False
                continue
            if c == 0xA2: # If, both outcomes are followed
                cond = True
                pc += 1
                continue
            if c == 0xB6 and pc + 1 < len(blob):
                drawn.add(blob[pc + 1] & 0x1F)
            if 0xB8 <= c <= 0xBD and pc + 1 < len(blob):
                heard.add(blob[pc + 1] & 0x1F)
            if 0xB0 <= c <= 0xBD and c not in LOW_WRITES and pc + 1 < len(blob):
                whole.add(blob[pc + 1] & 0x1F)
            if c in (0x93, 0x94, 0x95) and pc + 4 < len(blob):
                o = 2 if c == 0x93 else 1
                todo.append(blob[pc + o] | blob[pc + o + 1] << 8 | blob[pc + o + 2] << 16)
                if c == 0x94 and not cond:
                    break
                pc += 5 if c == 0x93 else 4
            elif c in (0xFD, 0xFF):
                if not cond:
                    break
                pc += 1
            else:
                nb = sseq_command_byte_count(c)
                pc += 1 + (nb & ~(VARIABLE_BYTE_COUNT | EXTRA_BYTE))
                if nb & VARIABLE_BYTE_COUNT:
                    _, pc = readvl(blob, pc)
            cond = False
    return frozenset(drawn), frozenset(heard), frozenset(heard - whole)

class Rng:
    """Driver random number generator."""
    def __init__(self):
        self.u = 0x12345678

    def calc(self):
        self.u = (self.u * 1664525 + 1013904223) & 0xFFFFFFFF
        return (self.u >> 16) & 0xFFFF

class Track:
    """SSEQ track state."""
    __slots__ = (
        'trackId',
        'state',
        'num',
        'prio',
        'ply',
        'startPos',
        'pos',
        'stack',
        'stackPos',
        'loopCount',
        'over_active',
        'over_cmd',
        'over_value',
        'over_extra',
        'lastComparisonResult',
        'wait',
        'patch',
        'portaKey',
        'portaTime',
        'sweepPitch',
        'vol',
        'expr',
        'pan',
        'pitchBendRange',
        'pitchBend',
        'transpose',
        'a',
        'd',
        's',
        'r',
        'modType',
        'modSpeed',
        'modDepth',
        'modRange',
        'modDelay',
        'updateFlags',
        'waitChn',
        'visited',
        'note_at',
    )

    def __init__(self):
        self.zero()

    def zero(self):
        self.trackId = -1
        self.state = [False] * 5
        self.num = self.prio = 0
        self.ply = None
        self.startPos = self.pos = 0
        self.stack = [None, None, None]
        self.stackPos = 0
        self.loopCount = [0, 0, 0]
        self.over_active = False
        self.over_cmd = 0
        self.over_value = 0
        self.over_extra = 0
        self.lastComparisonResult = True
        self.wait = 0
        self.patch = 0
        self.portaKey = self.portaTime = 0
        self.sweepPitch = 0
        self.vol = self.expr = 0
        self.pan = 0
        self.pitchBendRange = 0
        self.pitchBend = self.transpose = 0
        self.a = self.d = self.s = self.r = 0
        self.modType = self.modSpeed = self.modDepth = self.modRange = 0
        self.modDelay = 0
        self.updateFlags = [False] * 5
        self.waitChn = False
        self.visited = {}
        self.note_at = None # read position after the last note

    def init(self, handle, player, pos, n):
        self.trackId = handle
        self.num = n
        self.ply = player
        self.startPos = pos
        self.clear_state()
        player.passes.restart(handle)

    def clear_state(self):
        self.state = [False] * 5
        self.state[TS_ALLOC] = True
        self.state[TS_NOTEWAIT] = True
        self.prio = self.ply.prio + 64
        self.pos = self.startPos
        self.stackPos = 0
        self.wait = 0
        self.patch = 0
        self.portaKey = 60
        self.portaTime = 0
        self.sweepPitch = 0
        self.vol = self.expr = 127
        self.pan = 0
        self.pitchBendRange = 2
        self.pitchBend = self.transpose = 0
        self.a = self.d = self.s = self.r = 0xFF
        self.modType = 0
        self.modRange = 1
        self.modSpeed = 16
        self.modDelay = 0
        self.modDepth = 0
        self.waitChn = False
        self.visited = {}
        self.note_at = None # read position after the last note

    def oval_read8(self, extra=False):
        blob = self.ply.blob
        if self.over_active:
            return self.over_extra if extra else self.over_value
        v = blob[self.pos]
        self.pos += 1
        return v

    def oval_read16(self):
        if self.over_active:
            return self.over_value
        blob = self.ply.blob
        v = blob[self.pos] | (blob[self.pos + 1] << 8)
        self.pos += 2
        return v

    def oval_readvl(self):
        if self.over_active:
            return self.over_value
        v, self.pos = readvl(self.ply.blob, self.pos)
        return v

    def read8(self):
        v = self.ply.blob[self.pos]
        self.pos += 1
        return v

    def read16(self):
        blob = self.ply.blob
        v = blob[self.pos] | (blob[self.pos + 1] << 8)
        self.pos += 2
        return v

    def read24(self):
        blob = self.ply.blob
        v = blob[self.pos] | (blob[self.pos + 1] << 8) | (blob[self.pos + 2] << 16)
        self.pos += 3
        return v

    def note_on(self, key, vel, length, gate=None):
        ply = self.ply
        bank = ply.bank
        if not 0 <= self.patch < len(bank): # no instrument for this patch
            return ply.refuse('patch out of table')
        entry = bank[self.patch]
        noteDef = None
        fRecord = entry.record
        if fRecord == 16:
            if not (entry.instruments and entry.instruments[0].lowNote <= key <= entry.instruments[-1].highNote):
                return ply.refuse('key out of range')
            noteDef = entry.instruments[key - entry.instruments[0].lowNote]
            fRecord = noteDef.record
        elif fRecord == 17:
            noteDef = None
            for inst in entry.instruments:
                if key <= inst.highNote:
                    noteDef = inst
                    break
            if noteDef is None:
                return ply.refuse('key out of range')
            fRecord = noteDef.record

        chn = None
        nCh = -1
        bIsPCM = True
        if not fRecord:
            return ply.refuse('patch empty in bank')
        elif fRecord == 1:
            if noteDef is None:
                noteDef = entry.instruments[0]
        elif fRecord < 4:
            bIsPCM = False
            if noteDef is None:
                noteDef = entry.instruments[0]
            if fRecord == 3:
                nCh = ply.channel_alloc(2, self.prio)
                if nCh < 0:
                    return ply.refuse('no free channel')
                chn = ply.channels[nCh]
                chn.tempCR = SOUND_FORMAT_PSG | SCHANNEL_ENABLE
                chn.square = False
            else:
                nCh = ply.channel_alloc(1, self.prio)
                if nCh < 0:
                    return ply.refuse('no free channel')
                chn = ply.channels[nCh]
                chn.tempCR = SOUND_FORMAT_PSG | SCHANNEL_ENABLE | ((noteDef.swav & 0x7) << 24)
                chn.square = True
            chn.tempTIMER = 8006 # the driver's base timer for tones and noise
            chn.start_pos = -1.0
        else:
            return ply.refuse('unsupported record')

        if bIsPCM:
            swar = ply.waveArc[noteDef.swar] if noteDef.swar < len(ply.waveArc) else None
            if swar is None:
                ply.alloc_failed(0, self.prio)
                return ply.refuse('wave archive slot empty')
            if noteDef.swav >= len(swar):
                ply.alloc_failed(0, self.prio)
                return ply.refuse('wave index out of range')
            swav = swar[noteDef.swav]
            nCh = ply.channel_alloc(0, self.prio)
            if nCh < 0:
                return ply.refuse('no free channel')
            chn = ply.channels[nCh]
            chn.tempCR = ((swav.waveType & 3) << 29) | (SOUND_REPEAT if swav.loop else SOUND_ONE_SHOT) | SCHANNEL_ENABLE
            chn.tempSOURCE = swav
            chn.tempTIMER = swav.time
            chn.tempREPEAT = swav.loopStart
            chn.tempLENGTH = swav.length
            chn.start_pos = -3.0
            chn.square = False

        chn.state = CS_START
        chn.loop_pass_sample = None
        chn.born = self.ply.ticks
        chn.trackId = self.trackId
        chn.linked = True
        chn.len_pending = 0
        chn.len_from = self.updateFlags[TF_LEN] # ticks of the current frame already past at note start
        chn.start_released = False
        chn.hw_done = 0
        chn.dropped = False
        chn.flags = [False, False, False]
        chn.prio = self.prio
        chn.key = key
        chn.orgKey = noteDef.noteNumber
        chn.velocity = cnv_sust(vel)
        chn.pan = noteDef.pan - 64
        chn.modDelayCnt = 0
        chn.modCounter = 0
        chn.noteLength = length

        chn.attackLvl = cnv_attack(noteDef.attackRate if self.a == 0xFF else self.a)
        chn.decayRate = cnv_fall(noteDef.decayRate if self.d == 0xFF else self.d)
        chn.sustainLvl = noteDef.sustainLevel if self.s == 0xFF else self.s
        chn.releaseRate = cnv_fall(noteDef.releaseRate if self.r == 0xFF else self.r)

        chn.update_vol(self)
        chn.update_pan(self)
        chn.update_tune(self)
        chn.update_mod(self)
        chn.update_porta(self, length if gate is None else gate)
        self.portaKey = key
        return nCh

    def note_on_tie(self, key, vel, gate):
        chn = None
        found = -1
        for i in range(16):
            c = self.ply.channels[i]
            if c.linked and c.trackId == self.trackId and c.state > CS_NONE and c.state != CS_RELEASE:
                chn = c
                found = i
                break
        if found == -1:
            return self.note_on(key, vel, -1, gate=gate)
        # the reused voice keeps its priority and modulation progress
        chn.flags = [False, False, False]
        chn.key = key
        chn.velocity = cnv_sust(vel)
        if self.a != 0xFF:
            chn.attackLvl = cnv_attack(self.a)
        if self.d != 0xFF:
            chn.decayRate = cnv_fall(self.d)
        if self.s != 0xFF:
            chn.sustainLvl = self.s
        if self.r != 0xFF:
            chn.releaseRate = cnv_fall(self.r)
        chn.update_vol(self)
        chn.update_tune(self)
        chn.update_mod(self)
        chn.update_porta(self, gate)
        chn.len_from = self.updateFlags[TF_LEN] # ticks of this frame counted before the sweep restarted
        self.portaKey = key
        chn.flags[F_UPDTMR] = True
        chn.flags[F_UPDVOL] = True # the new velocity reaches the volume
        return found

    def release_all_notes(self):
        """Releases the track's voices and unlinks them."""
        for c in self.ply.channels:
            if c.linked and c.trackId == self.trackId:
                if c.state > CS_NONE and c.state != CS_RELEASE:
                    c.apply_track(self, self.updateFlags)
                if c.state > CS_NONE and c.state != CS_RELEASE:
                    c.release()
                c.linked = False
                c.len_pending = max(0, self.updateFlags[TF_LEN] - c.len_from)

    def can_act(self):
        """True when a non-inert command is reachable from pos."""
        blob = self.ply.blob
        frames = [e for e in self.stack[:self.stackPos] if e]
        rets = [e[1] for e in frames if e[0] == 'call']
        loops = [e[1] for e in frames if e[0] == 'loop']
        seen = set()
        todo = [self.pos]
        alone = all(self.ply.tracks[u].state[TS_END] for u in self.ply.trackIds if self.ply.tracks[u] is not self)
        voiceless = not any(c.trackId == self.trackId and c.state > CS_NONE and c.state != CS_RELEASE for c in self.ply.channels)
        try:
            return self._scan_can_act(blob, todo, seen, rets, loops, alone, voiceless)
        except IndexError: # a command cut by the end of the data
            return True

    @staticmethod
    def _scan_can_act(blob, todo, seen, rets, loops, alone=False, voiceless=False):
        """True when a non-inert command is reachable from the queued positions."""
        # variable writes are inert when every other track ended
        inert = INERT_CMDS | VARIABLE_WRITES if alone else INERT_CMDS
        while todo:
            pc = todo.pop()
            cond = False
            while pc not in seen:
                if pc < 0 or pc >= len(blob):
                    return True
                seen.add(pc)
                c = blob[pc]
                if c == 0xA1: # FromVariable
                    inner = blob[pc + 1]
                    if inner not in inert:
                        return True
                    pc += 3 + (1 if 0xB0 <= inner <= 0xBD else 0)
                elif c == 0xA2: # If, both outcomes are followed
                    cond = True
                    pc += 1
                    continue
                elif c == 0x94: # Goto
                    if cond:
                        todo.append(pc + 4)
                    pc = blob[pc + 1] | (blob[pc + 2] << 8) | (blob[pc + 3] << 16)
                elif c == 0x95: # Call
                    todo.append(blob[pc + 1] | (blob[pc + 2] << 8) | (blob[pc + 3] << 16))
                    pc += 4
                elif c == 0xFF and voiceless: # Fin, ends a path quietly when the track holds no voice
                    if not cond:
                        break
                    pc += 1
                elif c == 0xFD: # Return, without a caller the path goes on to the next command
                    if rets:
                        todo.extend(rets)
                    else:
                        todo.append(pc + 1)
                    if not cond:
                        break
                    pc += 1
                elif c in inert:
                    if c == 0xFC:
                        todo.extend(loops)
                    nb = sseq_command_byte_count(c)
                    pc += 1 + (nb & ~(VARIABLE_BYTE_COUNT | EXTRA_BYTE))
                    if nb & VARIABLE_BYTE_COUNT:
                        _, pc = readvl(blob, pc)
                else:
                    return True
                cond = False
        return False

    def draw(self):
        """Random draw at the current position, replayed from the lead pass when recorded."""
        return self.ply.passes.draw(self.trackId, self.pos, self.ply.rng.calc(), self.ply.now_sample)

    def run(self):
        self.updateFlags[TF_LEN] += 1
        if self.state[TS_END]:
            return
        if self.waitChn:
            # note-wait holds the track while its note channel lives
            for c in self.ply.channels:
                if c.linked and c.trackId == self.trackId and c.state != CS_NONE:
                    return
            self.waitChn = False
        if self.wait:
            self.wait -= 1
            if self.wait:
                return
        blob = self.ply.blob
        guard = 0
        while not self.wait:
            guard += 1
            if guard > 100000 or self.pos < 0 or self.pos >= len(blob):
                self.state[TS_END] = True
                return
            if self.over_active:
                cmd = self.over_cmd
            else:
                if self.pos not in self.visited:
                    self.visited[self.pos] = (self.ply.now_sample, self.ply.ticks)
                cmd = self.read8()
            if cmd < 0x80:
                key = (cmd + self.transpose) & 0xFF
                vel = self.oval_read8(extra=True)
                length = self.oval_readvl()
                if self.state[TS_NOTEWAIT]:
                    self.wait = length
                # a tie note on a playing voice takes no new voice
                tied = self.state[TS_TIE] and any(c.linked and c.trackId == self.trackId and c.state > CS_NONE and c.state != CS_RELEASE for c in self.ply.channels)
                if self.state[TS_TIE]:
                    ch = self.note_on_tie(key, vel, length)
                else:
                    ch = self.note_on(key, vel, length)
                if ch is not None and ch >= 0 and not tied:
                    self.note_at = self.pos
                    self.ply.channels[ch].note_pos = (self.trackId, self.pos)
                if self.state[TS_NOTEWAIT] and length == 0 and ch >= 0:
                    self.waitChn = True
                    if cmd not in (0xA0, 0xA1):
                        self.over_active = False
                    return
            elif cmd == 0x93: # OpenTrack
                tNum = self.read8()
                trackPos = self.read24()
                newTrack = self.ply.track_alloc()
                if newTrack != -1:
                    self.ply.tracks[newTrack].init(newTrack, self.ply, trackPos, tNum)
                    self.ply.trackIds.append(newTrack)
            elif cmd == 0x80: # Rest
                self.wait = self.oval_readvl()
            elif cmd == 0x81: # Patch
                self.patch = self.oval_readvl()
            elif cmd == 0x94: # Goto
                dest = self.read24()
                if dest in self.visited:
                    # jump into code already run, the sequence loop
                    if self.ply.loop_pass(self, self.visited[dest], dest):
                        self.state[TS_END] = True
                        return
                    # jump followed in the same tick
                    self.visited = {}
                    self.pos = dest
                else:
                    self.pos = dest
            elif cmd == 0x95: # Call
                dest = self.read24()
                if self.stackPos < 3:
                    self.stack[self.stackPos] = ('call', self.pos)
                    self.stackPos += 1
                    self.pos = dest
            elif cmd == 0xFD: # Return
                if self.stackPos and self.stack[self.stackPos - 1][0] == 'call':
                    self.stackPos -= 1
                    self.pos = self.stack[self.stackPos][1]
            elif cmd == 0xC0: # Pan
                self.pan = self.oval_read8() - 64
                self.updateFlags[TF_PAN] = True
            elif cmd == 0xC1: # Volume
                self.vol = self.oval_read8()
                self.updateFlags[TF_VOL] = True
            elif cmd == 0xC2: # MasterVolume
                self.ply.masterVol = cnv_sust(self.oval_read8())
                for tid in self.ply.trackIds:
                    self.ply.tracks[tid].updateFlags[TF_VOL] = True
            elif cmd == 0xC6: # Priority
                self.prio = (self.ply.prio + self.read8()) & 0xFF
            elif cmd == 0xC7: # NoteWait
                self.state[TS_NOTEWAIT] = bool(self.read8())
            elif cmd == 0xC8: # Tie
                self.state[TS_TIE] = bool(self.read8())
                self.release_all_notes()
            elif cmd == 0xD5: # Expression
                self.expr = self.oval_read8()
                self.updateFlags[TF_VOL] = True
            elif cmd == 0xE1: # Tempo
                self.ply.tempo = self.read16()
            elif cmd == 0xFF: # End
                self.state[TS_END] = True
                self.release_all_notes()
                return
            elif cmd == 0xD4: # LoopStart
                value = self.oval_read8()
                if self.stackPos < 3:
                    self.loopCount[self.stackPos] = value
                    self.stack[self.stackPos] = ('loop', self.pos, (self.ply.now_sample, self.ply.ticks))
                    self.stackPos += 1
            elif cmd == 0xFC: # LoopEnd
                if self.stackPos and self.stack[self.stackPos - 1][0] == 'loop':
                    rPos = self.stack[self.stackPos - 1][1]
                    prevR = self.loopCount[self.stackPos - 1]
                    if not prevR:
                        # endless loop falls through once the loop is found
                        if self.ply.loop_pass(self, self.stack[self.stackPos - 1][2], rPos):
                            self.stackPos -= 1
                        else:
                            # restamp entry
                            self.stack[self.stackPos - 1] = ('loop', rPos, (self.ply.now_sample, self.ply.ticks))
                            self.pos = rPos
                    else:
                        if prevR:
                            self.loopCount[self.stackPos - 1] = prevR - 1
                        if not prevR or prevR - 1:
                            self.pos = rPos
                        else:
                            self.stackPos -= 1
            elif cmd == 0xC3: # Transpose
                self.transpose = s8(self.oval_read8())
            elif cmd == 0xC4: # PitchBend
                self.pitchBend = s8(self.oval_read8())
                self.updateFlags[TF_TIMER] = True
            elif cmd == 0xC5: # PitchBendRange
                self.pitchBendRange = self.read8()
                self.updateFlags[TF_TIMER] = True
            elif cmd == 0xD0: # Attack
                self.a = self.oval_read8()
            elif cmd == 0xD1: # Decay
                self.d = self.oval_read8()
            elif cmd == 0xD2: # Sustain
                self.s = self.oval_read8()
            elif cmd == 0xD3: # Release
                self.r = self.oval_read8()
            elif cmd == 0xC9: # PortamentoKey
                self.portaKey = (self.read8() + self.transpose) & 0xFF
                self.state[TS_PORTA] = True
            elif cmd == 0xCE: # PortamentoFlag
                self.state[TS_PORTA] = bool(self.read8())
            elif cmd == 0xCF: # PortamentoTime
                self.portaTime = self.oval_read8()
            elif cmd == 0xE3: # SweepPitch, the sweep depth only
                self.sweepPitch = s16(self.oval_read16())
            elif cmd == 0xCA: # ModulationDepth
                self.modDepth = self.oval_read8()
                self.updateFlags[TF_MOD] = True
            elif cmd == 0xCB: # ModulationSpeed
                self.modSpeed = self.oval_read8()
                self.updateFlags[TF_MOD] = True
            elif cmd == 0xCC: # ModulationType
                self.modType = self.read8()
                self.updateFlags[TF_MOD] = True
            elif cmd == 0xCD: # ModulationRange
                self.modRange = self.read8()
                self.updateFlags[TF_MOD] = True
            elif cmd == 0xE0: # ModulationDelay
                self.modDelay = self.oval_read16()
                self.updateFlags[TF_MOD] = True
            elif cmd == 0xA0: # Random
                self.over_active = True
                self.over_cmd = self.read8()
                if (0xB0 <= self.over_cmd <= 0xBD) or self.over_cmd < 0x80:
                    self.over_extra = self.read8()
                minVal = s16(self.read16())
                maxVal = s16(self.read16())
                # the draw scales the range in 32-bit arithmetic, which wraps for the widest ranges
                scaled = self.draw() * (maxVal - minVal + 1)
                scaled = ((scaled + 0x80000000) & 0xFFFFFFFF) - 0x80000000
                self.over_value = (scaled >> 16) + minVal
                continue # keep override active
            elif cmd == 0xA1: # FromVariable
                self.over_active = True
                self.over_cmd = self.read8()
                if (0xB0 <= self.over_cmd <= 0xBD) or self.over_cmd < 0x80:
                    self.over_extra = self.read8()
                self.over_value = self.ply.variables[self.read8() & 0x1F]
                continue # keep override active
            elif 0xB0 <= cmd <= 0xB6 and cmd != 0xB7: # variable ops
                varNo = s8(self.oval_read8(extra=True)) & 0x1F
                value = s16(self.oval_read16())
                var = self.ply.variables[varNo]
                if cmd == 0xB0:
                    var = value
                elif cmd == 0xB1:
                    var = s16(var + value)
                elif cmd == 0xB2:
                    var = s16(var - value)
                elif cmd == 0xB3:
                    var = s16(var * value)
                elif cmd == 0xB4:
                    if value:
                        var = s16(cdiv(var, value))
                elif cmd == 0xB5:
                    var = s16(var >> -value) if value < 0 else s16(var << value)
                elif cmd == 0xB6:
                    r = self.draw()
                    span = s16(-value) if value < 0 else value
                    drawn = (r * (span + 1)) >> 16
                    var = s16(-drawn if value < 0 else drawn)
                self.ply.variables[varNo] = var
                self.ply.var_writer[varNo] = self.trackId
            elif 0xB8 <= cmd <= 0xBD: # comparisons
                varNo = s8(self.oval_read8(extra=True)) & 0x1F
                value = s16(self.oval_read16())
                var = self.ply.variables[varNo]
                if cmd == 0xB8:
                    self.lastComparisonResult = var == value
                elif cmd == 0xB9:
                    self.lastComparisonResult = var >= value
                elif cmd == 0xBA:
                    self.lastComparisonResult = var > value
                elif cmd == 0xBB:
                    self.lastComparisonResult = var <= value
                elif cmd == 0xBC:
                    self.lastComparisonResult = var < value
                else:
                    self.lastComparisonResult = var != value
            elif cmd == 0xA2:
                if not self.lastComparisonResult:
                    nextCmd = self.read8()
                    cmdBytes = sseq_command_byte_count(nextCmd)
                    variableBytes = bool(cmdBytes & VARIABLE_BYTE_COUNT)
                    extraByte = bool(cmdBytes & EXTRA_BYTE)
                    cmdBytes &= ~(VARIABLE_BYTE_COUNT | EXTRA_BYTE)
                    if extraByte:
                        extraCmd = self.read8()
                        if (0xB0 <= extraCmd <= 0xBD) or extraCmd < 0x80:
                            cmdBytes += 1
                    self.pos += cmdBytes
                    if variableBytes:
                        _, self.pos = readvl(blob, self.pos)
            else:
                nb = sseq_command_byte_count(cmd)
                if nb == 0 and cmd not in (0xD6, 0xD7):
                    # unknown opcode stops the track
                    self.state[TS_END] = True
                    return
                self.pos += nb & ~(VARIABLE_BYTE_COUNT | EXTRA_BYTE)
                if nb & VARIABLE_BYTE_COUNT:
                    _, self.pos = readvl(blob, self.pos)

            if cmd not in (0xA0, 0xA1):
                self.over_active = False

        # a waiting track left with only inert code can never be heard again
        if not self.state[TS_END] and not self.waitChn and self.wait > 0 and not self.can_act():
            self.state[TS_END] = True

# bookkeeping for tracks and channels
_TRACK_BOOKKEEPING = frozenset(('ply', 'updateFlags', 'visited', 'note_at'))
_CHANNEL_BOOKKEEPING = frozenset(('ply', 'chnId', 'reg', 'len_from', 'flags', 'kill_after_block', 'loop_pass_sample', 'note_pos', 'since', 'starts', 'born'))
_LFO_COUNTERS = frozenset(('modCounter', 'modDelayCnt')) # not compared while the LFO has no depth

class Player:
    """SSEQ player with 16 channels and 32 tracks."""
    def __init__(self, blob, bank, waveArc, sample_rate, sseq_vol, player_prio=0):
        self.blob = blob
        self.bank = bank
        self.waveArc = waveArc
        self.sampleRate = sample_rate
        self.loop_detected = False
        self.loop_start_sample = None
        self.loop_end_sample = None
        self.closed = False # loop found, tracks stop together
        self.exact = False # hardware frames repeat and no hidden state changes them
        self.rep = Repetition(0) # repetition detector, exact LFO phase
        self.frame_at = [] # output sample of each frame seen by the repetition
        self.voiced = None # frames seen up to the last frame with a playing voice
        self.cut = None # output sample where the sound fell silent for good
        self.tick_at = [] # tick count at each frame seen by the repetition
        self.ticks = 0
        self.ticked = False
        self.now_sample = 0
        self.prio = player_prio
        self.tempo = 120
        self.tempoCount = 0
        self.tempoRate = 0x100
        self.masterVol = 0
        self.sseqVol = sseq_vol
        self.variables = [-1] * 32
        self.rnd_vars = frozenset() # variables a draw writes
        self.heard_vars = frozenset() # variables read by a command, other variables cannot change the sound
        self.low_vars = frozenset() # heard variables where only the low byte matters
        self.var_writer = {} # variable -> the track that wrote it last
        self.passes = Passes()
        self.states = {} # tick count at frame end -> (state digest, output sample of that frame)
        self.state_tick = 0 # the tick count the last state was taken at
        self.lead_end = None # start and end tick and sample of the lead's pass, until the frame ends
        self.exact_from = None # (output sample, frames) of an exact repetition, placed by the sequence loop points
        self.exact_pass = None # start of the lead's first pass within the exact repetition
        self.rng = Rng()
        self.tracks = [Track() for _ in range(32)]
        self.trackIds = []
        self.channels = [Channel(i, self) for i in range(16)]
        self.refusals = {} # refused note-ons counted by reason

    def refuse(self, reason):
        """Counts a refused note-on and returns the failure code."""
        self.refusals[reason] = self.refusals.get(reason, 0) + 1
        return -1

    def setup(self, start_offset):
        self.rnd_vars, self.heard_vars, self.low_vars = sequence_variables(self.blob, start_offset)
        t = self.track_alloc()
        self.tracks[t].init(t, self, start_offset, 0)
        self.trackIds = [t]

    def track_alloc(self):
        for i, trk in enumerate(self.tracks):
            if not trk.state[TS_ALLOC]:
                trk.zero()
                trk.state[TS_ALLOC] = True
                trk.updateFlags = [False] * 5
                return i
        return -1

    def channel_alloc(self, type_, priority):
        order = (PCM_CHN_ORDER, PSG_CHN_ORDER, NOISE_CHN_ORDER)[type_]
        cur = -1
        for n in order:
            if cur != -1:
                this_c = self.channels[n]
                cur_c = self.channels[cur]
                if this_c.prio >= cur_c.prio:
                    if this_c.prio != cur_c.prio:
                        continue
                    if cur_c.vol <= this_c.vol:
                        continue
            cur = n
        if cur == -1 or priority < self.channels[cur].prio:
            return -1
        self.channels[cur].noteLength = -1
        self.channels[cur].vol = 127 << 4 # the driver sets a taken voice to full volume
        return cur

    def alloc_failed(self, type_, priority):
        """Takes a voice for a note with a missing wave, idle at full volume."""
        n = self.channel_alloc(type_, priority)
        if n < 0:
            return
        c = self.channels[n]
        if c.state != CS_NONE:
            c.linked = False
            c.dropped = True # the voice stops at the next update
        c.prio = 0
        c.vol = 127 << 4

    def loop_pass(self, trk, start, at):
        """Records the end of a lead pass, returns whether the sound is closed."""
        running = self.running(trk)
        alive = [t for t in self.trackIds if not self.tracks[t].state[TS_END]]
        if self.passes.ended(trk.trackId, start, self.now_sample, self.ticks, self.ends(trk.trackId, running), running, alive, at) and not self.closed and not self.exact:
            self.close(self.passes.loop_from, self.now_sample)
        elif self.passes.lead == trk.trackId and start[1] is not None and not self.closed:
            self.lead_end = (start[1], start[0], self.ticks, self.now_sample)
        return self.closed

    def seq_state(self):
        """Digest of the current sequencer state."""
        trks = []
        for t in self.trackIds:
            trk = self.tracks[t]
            fields = []
            for k in type(trk).__slots__:
                if k in _TRACK_BOOKKEEPING:
                    continue
                v = getattr(trk, k)
                if k == 'stack':
                    v = tuple(e[:2] for e in v[:trk.stackPos])
                elif k == 'loopCount':
                    v = tuple(v[:trk.stackPos])
                elif k == 'portaKey' and not trk.state[TS_PORTA]:
                    v = None
                fields.append(tuple(v) if isinstance(v, list) else v)
            trks.append(tuple(fields))
        variables = tuple((v & 0xFF if i in self.low_vars else v) if i in self.heard_vars and i not in self.rnd_vars else None for i, v in enumerate(self.variables))
        chans = []
        for c in self.channels:
            if c.state == CS_NONE:
                continue
            out = _CHANNEL_BOOKKEEPING if c.modDepth else _CHANNEL_BOOKKEEPING | _LFO_COUNTERS
            if c.state == CS_START:
                out = out | {'ampl'} # a note about to start gets its envelope later
            chans.append(repr(tuple((k, id(v) if k == 'tempSOURCE' else tuple(v) if isinstance(v, list) else v) for k, v in sorted(vars(c).items()) if k not in out)))
        state = (trks, self.tempo, self.tempoRate, self.masterVol, self.sseqVol, variables, self.prio, tuple(self.trackIds), sorted(chans))
        return hashlib.blake2b(repr(state).encode(), digest_size=16).digest()

    def loop_by_state(self):
        """Closes the sound when the lead's pass ends in the state it started in."""
        if self.ticks == self.state_tick:
            return
        self.state_tick = self.ticks
        state = self.seq_state()
        self.states[self.ticks] = (state, self.now_sample)
        end, self.lead_end = self.lead_end, None
        if end is None or self.closed:
            return
        first, start, last, now = end
        if self.exact:
            # either proof closes the loop on the same loop points
            self.exact_on_passes(start, now)
            if self.closed:
                return
        # a channel playing through the pass need not sit at its wave start
        held = any(c.state != CS_NONE and c.reg.enable and (c.since is None or c.since < start) for c in self.channels)
        if self.states.get(first + self.ticks - last) == (state, start) and not held:
            self.close(start, now)

    def exact_on_passes(self, start, now):
        """Closes the sound when an exact repetition is confirmed on the lead's passes."""
        if self.exact_from is None:
            return
        frm, P = self.exact_from
        if self.exact_pass is None and start >= frm:
            self.exact_pass = start
        b = self.exact_pass
        if b is None:
            return
        i = bisect.bisect_left(self.frame_at, b)
        if now <= b or i >= len(self.frame_at) or self.frame_at[i] != b or (len(self.frame_at) - i) % P:
            return
        # a channel playing through the seam need not sit at its wave start
        if any(c.state != CS_NONE and c.reg.enable and (c.since is None or c.since < b) for c in self.channels):
            return
        self.close(b, now)

    def running(self, trk):
        """Tracks that run on, neither ended nor waiting for a note, and trk."""
        return [t for t in self.trackIds if self.tracks[t] is trk or not (self.tracks[t].state[TS_END] or self.tracks[t].waitChn)]

    def ends(self, t, running):
        """Variables and notes seen from track t at this tick count, for the tracks that run on."""
        others = {i for i, u in self.var_writer.items() if u != t and u in running}
        variables = tuple(None if i in self.rnd_vars or i in others or i not in self.heard_vars else v & 0xFF if i in self.low_vars else v for i, v in enumerate(self.variables))
        notes = []
        for c in self.channels:
            # note command that played the voice, a released voice no longer follows its track
            owner, at = c.note_pos if c.note_pos is not None else (-1, -1)
            if c.state == CS_NONE or (owner != t and owner in running):
                continue
            if c.state >= CS_RELEASE and owner == t:
                continue # own released notes do not count
            when = (0, c.noteLength if c.noteLength > 0 else -1) if c.state < CS_RELEASE else (1, self.ticks - c.born)
            notes.append((owner, at) + when)
        return variables, tuple(sorted(notes))

    def close(self, first, last):
        """Closes the sound with its loop from first to last, stopping all tracks and channels."""
        voice = 0 if self.voiced is None else self.frame_at[self.voiced] if self.voiced < len(self.frame_at) else self.now_sample
        if voice <= first:
            # a loop no voice plays in is the end of the sound
            self.cut = voice
        else:
            self.loop_detected = True
            self.loop_start_sample, self.loop_end_sample = first, last
        self.closed = True
        for t in self.trackIds:
            self.tracks[t].state[TS_END] = True
        for c in self.channels:
            c.kill()

    def run(self):
        while self.tempoCount >= 240:
            self.tempoCount -= 240
            self.ticked = True
            self.ticks += 1
            i = 0
            while i < len(self.trackIds):
                self.tracks[self.trackIds[i]].run()
                i += 1
        self.tempoCount += (self.tempo * self.tempoRate) >> 8

    def update_tracks(self):
        for chn in self.channels:
            chn.update_track()
        for trk in self.tracks:
            trk.updateFlags = [False] * 5

    def timer(self):
        self.update_tracks()
        for chn in self.channels:
            chn.update()
        self.run()
        if self.ticked:
            # the driver draws one random value every frame
            self.rng.calc()
        self.loop_by_state()

    def all_tracks_ended(self):
        return all(self.tracks[t].state[TS_END] for t in self.trackIds)

    def any_channel_active(self):
        return any(c.state != CS_NONE and not c.hw_done for c in self.channels)
