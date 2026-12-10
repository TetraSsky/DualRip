"""Golden fidelity tests for rendered audio.

DUALRIP_TEST_SDAT: NDS SDAT file or ROM containing one.
DUALRIP_TEST_CTR: 3DS ROM or BCSAR file.
DUALRIP_TEST_BOOT9: optional boot9 file for encrypted 3DS ROMs.
DUALRIP_TEST_STRM: SDAT file or ROM with streamed sounds.
DUALRIP_TEST_STRM_PCM8: SDAT file or ROM with PCM8 streams.
DUALRIP_TEST_DSE: ROM with DSE sounds.
"""

import hashlib
import os
import pytest

# NDS sequences (SDAT)

SDAT = os.environ.get('DUALRIP_TEST_SDAT')

# (archive, entry) -> sha256 of the int16 stereo PCM
GOLDEN = {
    # portamento, tie and sweep, note wait, voice chaining, layered notes, loop export, auto bank
    (2, 0): '893de9b1b6ee0a39c47a16e617cecbb95b1beaac9dd3cfc9eb0dc1d5daeb848a',
    (2, 9): '622feb60a62ef87b305d4b9958e7db9c109c9c55134939da578ef589f3b52634',
    (2, 14): 'aeb29bd279707fd3526507228cf2a4f6262feaa10913f91d7ae9953165c9257b',
    (2, 17): '2417fe9d4c96da70fb90f754d5feb1ebd7fae6f56cabfb2614bf0b91661e46e2',
    (2, 47): '7148b17fe8c6ac556f6a90b17062a757111a84b62bbafa2aa4c0a92200b2270d',
    (2, 111): '6a7327e3f01f5a1a4e1c374bbe5df39d4a35c67d3c3caf92ae513485eba2c84a',
    (2, 284): '2ad13c8ed50b91ff73652288c6d2814868a5da8fb97503b87ff97d94a36c7042',
    (3, 58): 'c9f2e8e0a4a2d823e57aa213b437c03fee8826bdca28b2d2023621f140ef40dc',
}

@pytest.fixture(scope='module')
def sdat():
    if not SDAT or not os.path.exists(SDAT):
        pytest.skip('DUALRIP_TEST_SDAT not set')
    from dualrip import SdatFile

    if SDAT.lower().endswith('.sdat'):
        return SdatFile(SDAT)
    from dualrip.formats.sdat.rom import find_sdats_in_rom

    found = find_sdats_in_rom(SDAT)
    assert found, 'no SDAT inside DUALRIP_TEST_SDAT'
    return SdatFile.from_bytes(found[0]['data'], label=os.path.basename(SDAT))

@pytest.mark.parametrize('arc_id,index', sorted(GOLDEN))
def test_golden_render(sdat, arc_id, index):
    from dualrip import BankResolver, render_one

    seqarc = sdat.seqarc(arc_id)
    res = render_one(sdat, seqarc, seqarc.entries[index], 44100, BankResolver(sdat, seqarc))
    assert res.status in ('ok', 'loop'), res.error
    digest = hashlib.sha256(res.audio.tobytes()).hexdigest()
    expected = GOLDEN[(arc_id, index)]
    if expected is None:
        # no expected hash yet, print the digest
        print(f'\nGOLDEN[({arc_id}, {index})] = {digest!r}')
    else:
        assert digest == expected

def test_render_is_deterministic(sdat):
    from dualrip import BankResolver, render_one

    seqarc = sdat.seqarc(2)
    r = BankResolver(sdat, seqarc)
    a = render_one(sdat, seqarc, seqarc.entries[0], 44100, r)
    b = render_one(sdat, seqarc, seqarc.entries[0], 44100, r)
    assert (a.audio == b.audio).all()

# (archive, entry) -> reason reported for a silent entry
EMPTY_GOLDEN = {
    (0, 0): 'unused slot',
    (0, 11): 'unused slot',
    (1, 247): 'unused slot',
    (2, 130): 'no notes',
    (1, 34): 'wave archive slot empty',
    (2, 163): 'patch empty in bank',
}

@pytest.mark.parametrize('arc_id,index', sorted(EMPTY_GOLDEN))
def test_empty_entry_reason(sdat, arc_id, index):
    from dualrip import BankResolver, render_one

    seqarc = sdat.seqarc(arc_id)
    res = render_one(sdat, seqarc, seqarc.entries[index], 44100, BankResolver(sdat, seqarc))
    assert res.status == 'empty'
    assert res.reason == EMPTY_GOLDEN[(arc_id, index)]

def test_live_matches_batch_sdat(sdat):
    """Check that the live renderer output equals the one-shot render and the racer matches its length."""
    import numpy as np
    from dualrip import BankResolver, render_one
    from dualrip.engine.sdat.render import LiveRenderer

    # a short sound keeps the test fast
    seqarc = entry = resolver = None
    for arc_id, _name, _count in sdat.seqarc_list:
        candidate = sdat.seqarc(arc_id)
        cand_resolver = BankResolver(sdat, candidate)
        for e in candidate.entries[:40]:
            if e.offset is None:
                continue
            probe = render_one(sdat, candidate, e, 44100, cand_resolver)
            if probe.status in ('ok', 'loop') and 0 < probe.duration < 3.0:
                seqarc, entry, resolver = candidate, e, cand_resolver
                break
        if entry is not None:
            break
    if entry is None:
        pytest.skip('no short effect in this archive')
    bank, wave_arc = sdat.bank(resolver.resolve(entry))

    def renderer():
        return LiveRenderer(seqarc.blob, entry.offset, bank, wave_arc, entry.volume, 44100, player_prio=entry.cpr or 0)

    r = renderer()
    parts = []
    while not r.finished:
        out = r.step(produce=True)
        if out is not None:
            parts.append(out)
    live = np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int16)
    batch = render_one(sdat, seqarc, entry, 44100, resolver).audio
    batch = batch if batch is not None else np.zeros((0, 2), dtype=np.int16)
    assert live.shape == batch.shape
    assert np.array_equal(live, batch)

    racer = renderer()
    racer.fast_forward_to(10 ** 9)
    assert racer.emitted == len(batch)

# the same sounds rendered by the sound driver stored in the ROM
DRIVER_GOLDEN = {
    (2, 0): 'fea546196434b4c9c86f1aa1c2b31c9e149069a81a7835c94525777af61a78c8',
    (2, 9): '6b5a6037ae86958880cd7dea2cf2b5b3ba70682507ddb1cde1fbd35c1eacab56',
    (2, 14): '58d482c61c2eb70b24a6292758d84b365d0467fe525b7f2cc7d87b58166e5a2a',
    (2, 17): 'ede63e15c5015b6f20fd66b77fa89c093a9d3471eaad8eb72202ce72748d1c0b',
    (2, 47): '21b5fd27cf20571386fdb4e397f99c60251c458c87ec39883b0ef587968ca06a',
    (2, 111): '3d64952def621ca00095209d39131ca52c7bbeca8b53f17f8917b561778010eb',
    (2, 284): '2e7beec716a641b711591bcf763562d647f11aa803627a6f4b98b5bc848f3e0f',
    (3, 58): '6e9ae00e1018d5735bbc9ea70c72edc92219f33626d403c1b7b8c3243b6fad63',
}

@pytest.fixture(scope='module')
def sdat_driver():
    if not SDAT or not os.path.exists(SDAT) or not SDAT.lower().endswith('.nds'):
        pytest.skip('DUALRIP_TEST_SDAT is not a ROM')
    from dualrip import SdatFile
    from dualrip.formats.sdat.rom import find_sdats_in_rom

    found = find_sdats_in_rom(SDAT)[0]
    if found['program'] is None:
        pytest.skip('sound driver not found in the ROM')
    return SdatFile.from_bytes(found['data'], label=os.path.basename(SDAT), program=found['program'])

@pytest.mark.parametrize('arc_id,index', sorted(DRIVER_GOLDEN))
def test_golden_render_driver(sdat_driver, arc_id, index):
    from dualrip import BankResolver, render_one

    seqarc = sdat_driver.seqarc(arc_id)
    res = render_one(sdat_driver, seqarc, seqarc.entries[index], 44100, BankResolver(sdat_driver, seqarc))
    assert res.status in ('ok', 'loop'), res.error
    assert hashlib.sha256(res.audio.tobytes()).hexdigest() == DRIVER_GOLDEN[(arc_id, index)]

@pytest.mark.parametrize('arc_id,index', sorted(EMPTY_GOLDEN))
def test_empty_entry_reason_driver(sdat_driver, arc_id, index):
    from dualrip import BankResolver, render_one

    seqarc = sdat_driver.seqarc(arc_id)
    res = render_one(sdat_driver, seqarc, seqarc.entries[index], 44100, BankResolver(sdat_driver, seqarc))
    assert res.status == 'empty'
    assert res.reason == EMPTY_GOLDEN[(arc_id, index)]

def test_driver_resumes_from_a_snapshot(sdat_driver):
    """Check that a snapshot resume and a silent fast-forward match the full render."""
    import numpy as np
    from dualrip import BankResolver
    from dualrip.engine.lle import LleRenderer
    from dualrip.export import render_all, sequence_renderer

    seqarc = sdat_driver.seqarc(2)
    entry = seqarc.entries[284]
    bank_id = BankResolver(sdat_driver, seqarc).resolve(entry)

    def renderer():
        return sequence_renderer(sdat_driver, seqarc.blob, entry, bank_id, 44100)

    full, _looped, marks = render_all(renderer())
    r = renderer()
    assert isinstance(r, LleRenderer)
    r.fast_forward_to(len(full) // 2)
    at = r.emitted
    snap = r.snapshot()
    tail, _l, _m = render_all(type(r).from_snapshot(snap))
    assert np.array_equal(tail, full[at:])
    tail, _l, ended_marks = render_all(r)
    assert np.array_equal(tail, full[at:]) and ended_marks == marks

# 3DS sounds (CSAR)

CTR_FILE = os.environ.get('DUALRIP_TEST_CTR')

# sound index -> sha256 of the int16 stereo PCM
GOLDEN_CTR = {
    # sound driver render, multiple banks, loops, auto bank
    127: '0e8612ae583e1ee54e94ad6dffffb1482de584945a6a35c35ab09c0fb1976c42',
    93: 'bb7af3dc2a34005ba1af889448d0d35a3fa0c7f0d4f378b59a80095cf7a09983',
    138: '86d93d996ebc615e320b7d67755720d46a1209a788d0508a29703a165bb0bf9a',
    88: '9ebedd07c3cb9be624d8b93f94215d56dc0f87618025e36c95a8550268dbfa92',
    0: '8a5754c2acfc7c22596e3bce05f8c7881661ce6406af329a434216ed57b6177e',
    1904: 'a11937f356a9b0ba592c82f5290bac8016cb33a3f9bc68d3490147c158ebb10d',
}

@pytest.fixture(scope='module')
def archive():
    if not CTR_FILE or not os.path.exists(CTR_FILE):
        pytest.skip('DUALRIP_TEST_CTR not set')
    from dualrip.formats.ctr import find_csars_in_rom, open_bcsar

    if CTR_FILE.lower().endswith('.bcsar'):
        return open_bcsar(CTR_FILE)
    return find_csars_in_rom(CTR_FILE, boot9=os.environ.get('DUALRIP_TEST_BOOT9'))[0]

@pytest.mark.parametrize('index', sorted(GOLDEN_CTR))
def test_golden_render_ctr(archive, index):
    from dualrip.export import render_ctr_one

    sound = archive.sound(index)
    res, _chans, _rate, _loop = render_ctr_one(archive, sound, 44100)
    assert res.status != 'error', res.error
    digest = hashlib.sha256(res.audio.tobytes()).hexdigest()
    expected = GOLDEN_CTR[index]
    if expected is None:
        # no expected hash yet, print the digest
        print(f'\nGOLDEN_CTR[{index}] = {digest!r}')
    else:
        assert digest == expected

def test_render_is_deterministic_ctr(archive):
    from dualrip.export import render_ctr_one

    sound = archive.sound(next(iter(GOLDEN_CTR)))
    a, *_ = render_ctr_one(archive, sound, 44100)
    b, *_ = render_ctr_one(archive, sound, 44100)
    assert (a.audio == b.audio).all()

# sound name -> reason reported when it renders silent
EMPTY_GOLDEN_CTR = {
    'SE_KT_SLIP_NONE': 'unused slot',
    'SE_KT_HORN_KOOPA': 'notes rejected by bank',
    'SE_EN_KILLER_CANNON_MOVE': 'entry volume zero',
}

@pytest.mark.parametrize('name', sorted(EMPTY_GOLDEN_CTR))
def test_empty_reason_ctr(archive, name):
    from dualrip.export import render_ctr_one

    sound = next((s for s in archive.sounds if s.name == name), None)
    if sound is None:
        pytest.skip(f'{name} not in this archive')
    res, _chans, _rate, _loop = render_ctr_one(archive, sound, 16000, keep_audio=False)
    assert res.status == 'empty'
    assert res.reason == EMPTY_GOLDEN_CTR[name]

def test_live_matches_batch_ctr(archive):
    """Check that the live renderer matches the one-shot render and resumes mid-stream exactly."""
    import numpy as np
    from dualrip.engine.ctr import LiveRenderer, render_entry

    seqs = [s for s in archive.sounds if archive.kind_label(s) == 'seq']
    if not seqs:
        pytest.skip('no sequence in this archive')
    # effect sequences are short
    sound = next((s for s in seqs if s.name.startswith('SE_')), seqs[0])
    rate = 8000 # low rate for a short test
    blob = archive.sequence_blob(sound)
    lookup = archive.sequence_lookup(sound)
    prio, vol = sound.channel_prio or 64, sound.volume

    def renderer():
        return LiveRenderer(blob, sound.start_offset, lookup, rate, prio, base_vol=vol)

    def run(target=None):
        r = renderer()
        if target is not None:
            r.fast_forward_to(target)
        start = r.emitted
        parts = []
        while not r.finished:
            out = r.step(produce=True)
            if out is not None:
                parts.append(out)
        audio = np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int16)
        return audio, r.loop_marks, start

    chans, loop, _unapplied = render_entry(blob, sound.start_offset, lookup, rate, prio, base_vol=vol)
    batch = np.column_stack((np.asarray(chans[0], dtype=np.int16), np.asarray(chans[1], dtype=np.int16)))
    live, marks, _start = run()
    assert live.shape == batch.shape
    assert np.array_equal(live, batch)
    assert marks == loop

    racer = renderer()
    racer.fast_forward_to(10 ** 9)
    assert racer.emitted == len(batch)
    assert racer.loop_marks == loop

    if len(batch) > 4000:
        mid = len(batch) // 2
        after, _marks, start = run(target=mid)
        assert start >= mid
        assert np.array_equal(after, batch[start:])

def test_stream_layers_ctr(archive):
    """Multi-channel stream exposes one stereo layer per channel pair in order."""
    import numpy as np
    from dualrip.export import render_ctr_one

    streams = [s for s in archive.sounds if archive.kind_label(s) == 'strm']
    multi = [s for s in streams if archive.stream_layers(s) > 1]
    if not multi:
        pytest.skip('no multi-channel stream in this archive')
    sound = multi[0]
    layers = archive.stream_layers(sound)
    _rate, chans, loop = archive.render(sound, 32728)
    assert layers == len(chans) // 2
    for k in range(layers):
        _res, pair, _rate2, pair_loop = render_ctr_one(archive, sound, 32728, keep_audio=False, layer=k)
        assert len(pair) == 2
        assert np.array_equal(np.asarray(pair[0], dtype=np.int16), np.asarray(chans[2 * k], dtype=np.int16))
        assert np.array_equal(np.asarray(pair[1], dtype=np.int16), np.asarray(chans[2 * k + 1], dtype=np.int16))
        assert pair_loop == loop
    stereo = [s for s in streams if archive.stream_layers(s) == 1]
    if stereo:
        _res, pair, _rate2, _loop2 = render_ctr_one(archive, stereo[0], 32728, keep_audio=False)
        assert len(pair) == 2

# NDS streams (SDAT)

STRM_FILE = os.environ.get('DUALRIP_TEST_STRM')
STRM_PCM8_FILE = os.environ.get('DUALRIP_TEST_STRM_PCM8')

# stream index -> sha256 of the int16 stereo PCM
GOLDEN_STRM = {
    # long stereo IMA-ADPCM, looped, short looped
    0: '780ade597f3a1341e0107267071859d2a8a0803a27f601457a5f4df1a9983c7d',
    1: 'f74e3bacd469360b10b7cdae85b6fbb52185f2ff495088aa4d84ac31afc2af94',
    2: 'bc92385c0c6bde543d9b8a8934fbf0481eec43fa16eaeb42b95966e9ae9d66c4',
}

# stream index -> sha256, PCM8 archive
GOLDEN_STRM_PCM8 = {
    0: '2c89d187453647096ec80216a336db3c8aecc1eb46be1cc3fd96edc91290832c',
    9: '2570cd7cd06f3dc7233232a35237c25ff221286625a5795088c7778a20ca2781',
}

def _strm_archive(path):
    """Return the SdatFile of a .sdat file, or of the first SDAT with streams."""
    from dualrip import SdatFile

    if path.lower().endswith('.sdat'):
        return SdatFile(path)
    from dualrip.formats.sdat.rom import find_sdats_in_rom

    for found in find_sdats_in_rom(path):
        sdat = SdatFile.from_bytes(found['data'], label=os.path.basename(path))
        if sdat.stream_list:
            return sdat
    return None

@pytest.fixture(scope='module')
def strm_sdat():
    if not STRM_FILE or not os.path.exists(STRM_FILE):
        pytest.skip('DUALRIP_TEST_STRM not set')
    sdat = _strm_archive(STRM_FILE)
    assert sdat is not None, 'no SDAT with streams in DUALRIP_TEST_STRM'
    return sdat

@pytest.fixture(scope='module')
def strm_pcm8_sdat():
    if not STRM_PCM8_FILE or not os.path.exists(STRM_PCM8_FILE):
        pytest.skip('DUALRIP_TEST_STRM_PCM8 not set')
    sdat = _strm_archive(STRM_PCM8_FILE)
    assert sdat is not None, 'no SDAT with streams in DUALRIP_TEST_STRM_PCM8'
    return sdat

@pytest.mark.parametrize('index', sorted(GOLDEN_STRM))
def test_golden_stream(strm_sdat, index):
    from dualrip.export import render_strm_one

    name = dict((i, n) for i, n, _v in strm_sdat.stream_list)[index]
    res, _audio, _rate, _loop = render_strm_one(strm_sdat, index, name)
    assert res.status in ('ok', 'loop'), res.error
    digest = hashlib.sha256(res.audio.tobytes()).hexdigest()
    expected = GOLDEN_STRM[index]
    if expected is None:
        # no expected hash yet, print the digest
        print(f'\nGOLDEN_STRM[{index}] = {digest!r}')
    else:
        assert digest == expected

@pytest.mark.parametrize('index', sorted(GOLDEN_STRM_PCM8))
def test_golden_stream_pcm8(strm_pcm8_sdat, index):
    from dualrip.export import render_strm_one

    name = dict((i, n) for i, n, _v in strm_pcm8_sdat.stream_list)[index]
    res, _audio, _rate, _loop = render_strm_one(strm_pcm8_sdat, index, name)
    assert res.status in ('ok', 'loop'), res.error
    digest = hashlib.sha256(res.audio.tobytes()).hexdigest()
    expected = GOLDEN_STRM_PCM8[index]
    if expected is None:
        # no expected hash yet, print the digest
        print(f'\nGOLDEN_STRM_PCM8[{index}] = {digest!r}')
    else:
        assert digest == expected

@pytest.mark.parametrize('fixture_name', ('strm_sdat', 'strm_pcm8_sdat'))
def test_stream_header_matches_decode(request, fixture_name):
    """Check the declared sample count and block sizes against the decoded audio."""
    sdat = request.getfixturevalue(fixture_name)
    for sid, name, _vol in sdat.stream_list:
        st = sdat.stream(sid)
        audio = st.decode()
        assert audio.shape == (st.num_samples, st.channels), name
        assert st.num_samples == ((st.num_blocks - 1) * st.block_samples + st.last_block_samples), name
        if st.wave_type == 2:
            assert (st.block_size - 4) * 2 == st.block_samples, name
        elif st.wave_type == 0:
            assert st.block_size == st.block_samples, name
        else:
            assert st.block_size == st.block_samples * 2, name

# DSE sounds

DSE_FILE = os.environ.get('DUALRIP_TEST_DSE')

# sound name -> reason reported when it renders silent
EMPTY_GOLDEN_DSE = {
    'GE_002_04': 'track expression zero',
    'SI_100_06': 'sample missing',
}

@pytest.fixture(scope='module')
def dse_archive():
    if not DSE_FILE or not os.path.exists(DSE_FILE):
        pytest.skip('DUALRIP_TEST_DSE not set')
    from dualrip.formats.dse import open_dse_rom

    return open_dse_rom(DSE_FILE)

@pytest.mark.parametrize('name', sorted(EMPTY_GOLDEN_DSE))
def test_empty_reason_dse(dse_archive, name):
    """Check the reason reported for silent DSE sounds."""
    from dualrip.export import render_dse_one

    entry = next((s for s in dse_archive.sounds if s.name == name), None)
    if entry is None:
        pytest.skip(f'{name} not in this archive')
    res, _audio, _rate, _loop = render_dse_one(dse_archive, entry, 32728, keep_audio=False)
    assert res.status == 'empty'
    assert res.reason == EMPTY_GOLDEN_DSE[name]

def test_live_matches_batch_dse(dse_archive):
    """Check that the DSE live renderer matches the one-shot render and resumes mid-stream."""
    import numpy as np
    from dualrip.engine.dse.synth import LiveRenderer
    from dualrip.export import render_dse_one

    rate = 32728
    # effects are short
    entry = None
    for cand in [s for s in dse_archive.sounds if s.kind == 'sfx' and s.events][:6]:
        probe, _a, _r, _l = render_dse_one(dse_archive, cand, rate, keep_audio=False)
        if probe.status == 'ok' and 0 < probe.duration < 6.0:
            entry = cand
            break
    if entry is None:
        pytest.skip('no short DSE effect in this archive')

    def renderer():
        return LiveRenderer(entry.events, entry.tpqn, entry.ntrk, entry.preset, entry.bank, rate, drain_held=entry.kind == 'sfx')

    def run(target=None):
        r = renderer()
        if target is not None:
            r.fast_forward_to(target)
        start = r.emitted
        parts = []
        while not r.finished:
            out = r.step(produce=True)
            if out is not None:
                parts.append(out)
        audio = np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int16)
        return audio, start

    _res, batch, _rate, _loop = render_dse_one(dse_archive, entry, rate)
    batch = batch if batch is not None else np.zeros((0, 2), dtype=np.int16)

    def trim(audio):
        """Return the audio up to its last non-zero sample."""
        if not len(audio):
            return audio
        loud = np.nonzero(np.abs(audio.astype(np.int32)).max(axis=1))[0]
        return audio[:int(loud[-1]) + 1] if len(loud) else audio[:0]

    live, _start = run()
    assert np.array_equal(trim(live), trim(batch))
    assert len(live) - len(trim(live)) <= 4096 # the live renderer may carry one block of trailing silence

    racer = renderer()
    racer.fast_forward_to(10 ** 9)
    assert abs(racer.emitted - len(batch)) <= 4096

    if len(batch) > 4000:
        mid = len(batch) // 2
        after, start = run(target=mid)
        assert start >= mid
        assert np.array_equal(trim(after), trim(batch[start:]))
