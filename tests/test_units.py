"""Unit tests for the fidelity-critical sound engine primitives."""

from dualrip.engine.sdat.cprims import (
    cdiv,
    cnv_attack,
    cnv_fall,
    cnv_scale,
    cnv_sust,
    s8,
    s16,
    timer_adjust,
)
from dualrip.formats.sdat.swar import decode_adpcm
from dualrip.engine.sdat.tables import GETPITCHTBL, GETVOLTBL

def test_cdiv_truncates_toward_zero():
    # truncates toward zero, unlike Python floor division
    assert cdiv(-7, 2) == -3
    assert cdiv(7, -2) == -3
    assert cdiv(7, 2) == 3
    assert cdiv(-92544 * 255, 256) == -92182 # first attack envelope step

def test_sign_casts():
    assert s8(0xF4) == -12 # SSEQ transpose byte, 244 wraps to -12
    assert s16(0xFB40) == -1216 # tie sweep glide

def test_envelope_conversions():
    assert cnv_attack(127) == 0 # instant attack
    assert cnv_attack(0) == 0xFF # slowest
    assert cnv_fall(0x7F) == 0xFFFF
    assert cnv_fall(0x7E) == 0x3C00
    assert cnv_sust(127) == 0
    assert cnv_sust(0) == -32768
    assert cnv_scale(127) == 0

def test_tables_shape():
    assert len(GETPITCHTBL) == 768 # 12 semitones, 64 steps each
    assert len(GETVOLTBL) == 724 # AMPL_K + 1

def test_timer_adjust_identity_and_octave():
    # pitch 0 is unchanged, 768 is one octave up and halves the timer
    assert timer_adjust(0x4000, 0) == 0x4000
    assert timer_adjust(0x4000, 768) == 0x2000
    assert timer_adjust(0x4000, -768) == 0x8000

def test_adpcm_header_and_clamp():
    # the initial predictor is emitted unchanged for a zero nibble stream
    raw = bytes([0x00, 0x10, 0x00, 0x00]) + bytes([0x00] * 4)
    out = decode_adpcm(raw)
    assert len(out) == 8
    assert out.max() <= 0x7FFF and out.min() >= -0x8000

def test_swdl_sample_without_payload_is_empty():
    from dualrip.formats.dse.swdl import Sample

    for fmt in (0x200, 0x100):
        s = Sample()
        s.fmt = fmt
        s.raw = None
        s.pcm16 = None
        assert len(s.pcm()) == 0

def test_ctr_program_change_keeps_the_full_byte():
    # the older driver reads all 8 bits of the program change
    from dualrip.engine.ctr.sequencer import CseqPlayer

    def run(code):
        seen = []

        def lookup(bank_no, program, key, vel):
            seen.append((bank_no, program, key, vel))
            return None

        ply = CseqPlayer(bytes(code) + bytes([0xFF]), lookup, 32768)
        ply.setup(0)
        for _ in range(4000):
            ply.timer()
            if ply.all_tracks_ended():
                break
        return seen

    assert run([0x81, 0x81, 0x64, 0x48, 0x7F, 0x08]) == [(0, 228, 72, 127)]
    assert run([0x81, 0x7A, 0x48, 0x7F, 0x08]) == [(0, 122, 72, 127)]

def test_track_left_with_only_inert_code():
    from dualrip.engine.sdat.sequencer import Player

    def can_act(code):
        blob = bytes(code) + bytes([0x80, 0x81, 0xFF, 0x7F, 0x94, len(code), 0x00, 0x00])
        ply = Player(blob, [], [None] * 4, 44100, 0)
        ply.setup(0)
        return ply.tracks[0].can_act()

    assert not can_act([])
    assert not can_act([0x81, 0x05, 0xC3, 0x02, 0xD3, 0x7F])
    assert can_act([0xC1, 0x1E])
    assert can_act([0xC9, 0x30])
    assert can_act([0x3C, 0x7F, 0x01])
    assert not can_act([0xA2, 0xFF]) # a fin with no voice to release is inaudible
    assert can_act([0xFD, 0xC1, 0x1E])

def test_voice_out_of_its_track_keeps_its_parameters():
    from dualrip.engine.sdat.cprims import CS_RELEASE, CS_SUSTAIN, TF_LEN, TF_TIMER, TF_VOL
    from dualrip.engine.sdat.sequencer import Player

    ply = Player(bytes([0xFF]), [], [None] * 4, 44100, 0)
    ply.setup(0)
    trk, chn = ply.tracks[0], ply.channels[0]
    trk.pitchBend, trk.pitchBendRange = 64, 2

    def follows(state, linked):
        chn.state, chn.trackId, chn.linked, chn.len_pending = state, 0, linked, False
        chn.extAmpl = chn.extTune = 0
        trk.updateFlags = [False] * 5
        trk.updateFlags[TF_VOL] = trk.updateFlags[TF_TIMER] = True
        chn.update_track()
        return (chn.extAmpl, chn.extTune) != (0, 0)

    assert follows(CS_SUSTAIN, True)
    assert not follows(CS_RELEASE, True)
    assert not follows(CS_SUSTAIN, False)

    chn.state, chn.linked, chn.len_pending = CS_RELEASE, False, True
    chn.manualSweep, chn.sweepPitch, chn.sweepCnt, chn.sweepLen = True, 64, 0, 8 # the driver counts a sweep with a pitch
    trk.updateFlags = [False] * 5
    trk.updateFlags[TF_LEN] = True
    chn.update_track()
    chn.update_track()
    assert chn.sweepCnt == 1

def test_engine_behaviours():
    from dualrip.engine.sdat.cprims import CS_SUSTAIN
    from dualrip.engine.sdat.sequencer import Player, Rng

    ply = Player(bytes([0xC9, 60, 0x80, 0x10]), [], [None] * 4, 44100, 0)
    ply.setup(0)
    chn = ply.channels[0]
    chn.state, chn.trackId, chn.linked, chn.noteLength = CS_SUSTAIN, 0, True, -1
    chn.reg.enable = True
    ply.tracks[0].run()
    assert chn.state == CS_SUSTAIN and chn.linked

    r = Rng().calc()
    ply = Player(bytes([0xB6, 0x00, 0xFB, 0xFF, 0xFF]), [], [None] * 4, 44100, 0)
    ply.setup(0)
    ply.tracks[0].run()
    assert ply.variables[0] == -((r * 6) >> 16)

def test_random_value_scales_the_draw():
    # A0 scales the draw by the range in 32-bit arithmetic, without a remainder
    from dualrip.engine.sdat.sequencer import Player, Rng

    r = Rng().calc()
    for lo, hi in ((0, 9), (-32768, 32767), (5, 4)):
        scaled = r * (hi - lo + 1)
        scaled = ((scaled + 0x80000000) & 0xFFFFFFFF) - 0x80000000
        blob = bytes([0xA0, 0xB0, 0x00, lo & 0xFF, (lo >> 8) & 0xFF, hi & 0xFF, (hi >> 8) & 0xFF, 0xFF])
        ply = Player(blob, [], [None] * 4, 44100, 0)
        ply.setup(0)
        ply.tracks[0].run()
        assert ply.variables[0] == (scaled >> 16) + lo

def test_program_from_an_unset_variable_plays_nothing():
    from dualrip.engine.sdat.sequencer import Player

    ply = Player(bytes([0xA1, 0x81, 0x00, 0x3C, 0x7F, 0x01, 0xFF]), [None], [None] * 4, 44100, 0)
    ply.setup(0)
    ply.tracks[0].run()
    assert ply.tracks[0].patch == -1 and ply.refusals == {'patch out of table': 1}

def test_interpreter_runs_arm_and_thumb():
    import struct
    from dualrip.engine.lle.cpu import Cpu, Memory

    mem = Memory()
    mem.map(0x02000000, 0x10000)
    mem.write(0x02000000, struct.pack('<6I', 0xE3A00005, 0xE3A01000, 0xE0811000, 0xE2500001, 0x1AFFFFFC, 0xE12FFF1E))
    mem.write(0x02000100, struct.pack('<3H', 0x2007, 0x0080, 0x4770))
    codes = {}
    cpu = Cpu(mem, codes)
    cpu.r[14] = 0x0F000000
    cpu.run(0x02000000, 0x0F000000)
    assert (cpu.r[0], cpu.r[1]) == (0, 15)
    cpu.r[14] = 0x0F000000
    cpu.run(0x02000101, 0x0F000000)
    assert cpu.r[0] == 28 and cpu.S[0] == 0
    again = Cpu(mem, codes)
    again.r[14] = 0x0F000000
    again.run(0x02000000, 0x0F000000)
    assert again.r[1] == 15 and len(codes) == 4

def test_program_set_by_the_game():
    from dualrip.bankmap import game_program_variable

    tail = [0x3C, 0x7F, 0x01, 0xFF]
    assert game_program_variable(bytes([0xA1, 0x81, 0x00] + tail), 0) == 0
    assert game_program_variable(bytes([0xB0, 0x00, 0x05, 0x00, 0xA1, 0x81, 0x00] + tail), 0) is None
    assert game_program_variable(bytes([0xA1, 0x81, 0x00, 0xA1, 0x81, 0x01] + tail), 0) is None
    assert game_program_variable(bytes([0x81, 0x05] + tail), 0) is None

def test_per_frame_rules_of_the_driver():
    from dualrip.engine.sdat.cprims import AMPL_THRESHOLD, CS_ATTACK, CS_START, TS_PORTA, cdiv
    from dualrip.engine.sdat.sequencer import Player

    ply = Player(bytes([0xE3, 0x40, 0xFF, 0xFF]), [], [None] * 4, 44100, 0)
    ply.setup(0)
    ply.tracks[0].run()
    assert ply.tracks[0].sweepPitch == -192 and not ply.tracks[0].state[TS_PORTA]

    chn = ply.channels[0]
    chn.state, chn.trackId, chn.linked, chn.attackLvl = CS_START, 0, True, 200
    chn.modDepth, chn.modSpeed, chn.modDelay, chn.modCounter = 0, 16, 0, 0
    chn.update()
    assert chn.state == CS_ATTACK and chn.ampl == cdiv(AMPL_THRESHOLD * 200, 256)
    assert chn.modCounter == 16 << 6
