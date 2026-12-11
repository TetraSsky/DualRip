"""Golden fidelity tests for rendered audio, each gated by a DUALRIP_TEST_* variable."""

import hashlib
import os
import pytest

def _render_all(r):
    """Plays a live renderer to its end and returns its audio and loop marks."""
    import numpy as np

    parts = []
    while not r.finished:
        out = r.step(produce=True)
        if out is not None:
            parts.append(out)
    audio = np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int16)
    if getattr(r, 'cut', None) is not None:
        audio = audio[: r.cut]
    return audio, getattr(r, 'loop_marks', None)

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
    """Returns the SDAT under test from DUALRIP_TEST_SDAT, skipping when it is unset."""
    if not SDAT or not os.path.exists(SDAT):
        pytest.skip('DUALRIP_TEST_SDAT not set')
    from dualrip import SdatFile, find_sdats_in_rom

    if SDAT.lower().endswith('.sdat'):
        return SdatFile(SDAT)
    found = find_sdats_in_rom(SDAT)
    assert found, 'no SDAT inside DUALRIP_TEST_SDAT'
    return found[0].open(driver=False)

@pytest.mark.parametrize('arc_id,index', sorted(GOLDEN))
def test_golden_render(sdat, arc_id, index):
    """Checks that a sound renders to its pinned hash."""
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
    """Checks that rendering the same sound twice gives identical audio."""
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
    """Checks that a silent entry reports its pinned reason."""
    from dualrip import BankResolver, render_one

    seqarc = sdat.seqarc(arc_id)
    res = render_one(sdat, seqarc, seqarc.entries[index], 44100, BankResolver(sdat, seqarc))
    assert res.status == 'empty'
    assert res.reason == EMPTY_GOLDEN[(arc_id, index)]

def test_live_matches_batch_sdat(sdat):
    """Check that the live renderer output equals the one-shot render and the racer matches its length."""
    import numpy as np
    from dualrip import BankResolver, render_one, sequence_renderer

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
    bank_id = resolver.resolve(entry)

    def renderer():
        return sequence_renderer(sdat, seqarc.blob, entry, bank_id, 44100)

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
    racer.fast_forward_to(10**9)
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
    """Returns the SDAT of the ROM with its own sound driver, skipping when there is none."""
    if not SDAT or not os.path.exists(SDAT) or not SDAT.lower().endswith('.nds'):
        pytest.skip('DUALRIP_TEST_SDAT is not a ROM')
    from dualrip import find_sdats_in_rom

    sdat = find_sdats_in_rom(SDAT)[0].open()
    if not sdat.has_driver:
        pytest.skip('sound driver not found in the ROM')
    return sdat

@pytest.mark.parametrize('arc_id,index', sorted(DRIVER_GOLDEN))
def test_golden_render_driver(sdat_driver, arc_id, index):
    """Checks that a sound rendered by the ROM's own driver matches its pinned hash."""
    from dualrip import BankResolver, render_one

    seqarc = sdat_driver.seqarc(arc_id)
    res = render_one(sdat_driver, seqarc, seqarc.entries[index], 44100, BankResolver(sdat_driver, seqarc))
    assert res.status in ('ok', 'loop'), res.error
    assert hashlib.sha256(res.audio.tobytes()).hexdigest() == DRIVER_GOLDEN[(arc_id, index)]

@pytest.mark.parametrize('arc_id,index', sorted(EMPTY_GOLDEN))
def test_empty_entry_reason_driver(sdat_driver, arc_id, index):
    """Checks that a silent entry rendered by the ROM's own driver reports its pinned reason."""
    from dualrip import BankResolver, render_one

    seqarc = sdat_driver.seqarc(arc_id)
    res = render_one(sdat_driver, seqarc, seqarc.entries[index], 44100, BankResolver(sdat_driver, seqarc))
    assert res.status == 'empty'
    assert res.reason == EMPTY_GOLDEN[(arc_id, index)]

def test_driver_resumes_from_a_snapshot(sdat_driver):
    """Check that a snapshot resume and a silent fast-forward match the full render."""
    import numpy as np
    from dualrip import BankResolver, sequence_renderer

    seqarc = sdat_driver.seqarc(2)
    entry = seqarc.entries[284]
    bank_id = BankResolver(sdat_driver, seqarc).resolve(entry)

    def renderer():
        return sequence_renderer(sdat_driver, seqarc.blob, entry, bank_id, 44100)

    full, marks = _render_all(renderer())
    r = renderer()
    assert r.uses_driver
    r.fast_forward_to(len(full) // 2)
    at = r.emitted
    snap = r.snapshot()
    tail, _m = _render_all(snap.snapshot())
    assert np.array_equal(tail, full[at:])
    tail, ended_marks = _render_all(r)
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
    """Returns the 3DS archive under test from DUALRIP_TEST_CTR, skipping when it is unset."""
    if not CTR_FILE or not os.path.exists(CTR_FILE):
        pytest.skip('DUALRIP_TEST_CTR not set')
    from dualrip import open_bcsar, open_ctr_rom

    if CTR_FILE.lower().endswith('.bcsar'):
        return open_bcsar(CTR_FILE)
    return open_ctr_rom(CTR_FILE, boot9=os.environ.get('DUALRIP_TEST_BOOT9'))[0]

@pytest.mark.parametrize('index', sorted(GOLDEN_CTR))
def test_golden_render_ctr(archive, index):
    """Checks that a 3DS sound renders to its pinned hash."""
    from dualrip import render_ctr_one

    sound = archive.sound(index)
    res = render_ctr_one(archive, sound, 44100)
    assert res.status != 'error', res.error
    digest = hashlib.sha256(res.audio.tobytes()).hexdigest()
    expected = GOLDEN_CTR[index]
    if expected is None:
        # no expected hash yet, print the digest
        print(f'\nGOLDEN_CTR[{index}] = {digest!r}')
    else:
        assert digest == expected

def test_render_is_deterministic_ctr(archive):
    """Checks that rendering a 3DS sound twice gives identical audio."""
    from dualrip import render_ctr_one

    sound = archive.sound(next(iter(GOLDEN_CTR)))
    a = render_ctr_one(archive, sound, 44100)
    b = render_ctr_one(archive, sound, 44100)
    assert (a.audio == b.audio).all()

# sound name -> reason reported when it renders silent
EMPTY_GOLDEN_CTR = {'SE_KT_SLIP_NONE': 'unused slot', 'SE_KT_HORN_KOOPA': 'notes rejected by bank', 'SE_EN_KILLER_CANNON_MOVE': 'entry volume zero'}

@pytest.mark.parametrize('name', sorted(EMPTY_GOLDEN_CTR))
def test_empty_reason_ctr(archive, name):
    """Checks that a silent 3DS sound reports its pinned reason, skipping when it is absent."""
    from dualrip import render_ctr_one

    sound = next((s for s in archive.sounds if s.name == name), None)
    if sound is None:
        pytest.skip(f'{name} not in this archive')
    res = render_ctr_one(archive, sound, 16000, keep_audio=False)
    assert res.status == 'empty'
    assert res.reason == EMPTY_GOLDEN_CTR[name]

def test_live_matches_batch_ctr(archive):
    """Check that the live renderer matches the one-shot engine render and resumes mid-stream exactly."""
    import numpy as np
    from dualrip import CtrRenderer, render_ctr_one

    if archive.may_use_driver():
        pytest.skip('sequences of this archive are rendered by the game driver')
    seqs = [s for s in archive.sounds if archive.kind_label(s) == 'seq']
    if not seqs:
        pytest.skip('no sequence in this archive')
    # effect sequences are short
    sound = next((s for s in seqs if s.name.startswith('SE_')), seqs[0])
    rate = 8000 # low rate for a short test

    def run(target=None):
        """Renders a 3DS sequence from the target frame and returns its audio, loop marks and start frame."""
        r = CtrRenderer(archive, sound, rate)
        if target is not None:
            r.fast_forward_to(target)
        start = r.emitted
        audio, marks = _render_all(r)
        return audio, marks, start

    res = render_ctr_one(archive, sound, rate)
    batch = res.audio
    live, marks, _start = run()
    assert live.shape == batch.shape
    assert np.array_equal(live, batch)
    loop = None if res.loop_start is None else (round(res.loop_start * rate), round(res.loop_end * rate))
    assert marks == loop

    racer = CtrRenderer(archive, sound, rate)
    racer.fast_forward_to(10**9)
    assert racer.emitted == len(batch)
    assert racer.loop_marks == loop

    if len(batch) > 4000:
        mid = len(batch) // 2
        after, _marks, start = run(target=mid)
        assert start >= mid
        assert np.array_equal(after, batch[start:])

def test_stream_layers_ctr(archive):
    """Multi-channel stream exposes one stereo layer per channel pair, each as long as the whole stream."""
    from dualrip import render_ctr_one

    def layers(s):
        """Returns the stereo layer count of a stream, 0 when its file is missing."""
        try:
            return archive.stream_layers(s)
        except (OSError, ValueError):
            return 0 # stream file missing beside a loose archive

    streams = [s for s in archive.sounds if archive.kind_label(s) == 'strm']
    multi = [s for s in streams if layers(s) > 1]
    if not multi:
        pytest.skip('no multi-channel stream in this archive')
    sound = multi[0]
    whole = render_ctr_one(archive, sound, 32728, keep_audio=False)
    for k in range(archive.stream_layers(sound)):
        layer = render_ctr_one(archive, sound, 32728, layer=k)
        assert layer.audio.shape[1] == 2
        assert (layer.duration, layer.loop_start, layer.loop_end) == (whole.duration, whole.loop_start, whole.loop_end)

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
    from dualrip import SdatFile, find_sdats_in_rom

    if path.lower().endswith('.sdat'):
        return SdatFile(path)
    for found in find_sdats_in_rom(path):
        sdat = found.open(driver=False)
        if sdat.stream_list:
            return sdat
    return None

@pytest.fixture(scope='module')
def strm_sdat():
    """Returns the SDAT with streams from DUALRIP_TEST_STRM, skipping when it is unset."""
    if not STRM_FILE or not os.path.exists(STRM_FILE):
        pytest.skip('DUALRIP_TEST_STRM not set')
    sdat = _strm_archive(STRM_FILE)
    assert sdat is not None, 'no SDAT with streams in DUALRIP_TEST_STRM'
    return sdat

@pytest.fixture(scope='module')
def strm_pcm8_sdat():
    """Returns the SDAT with PCM8 streams from DUALRIP_TEST_STRM_PCM8, skipping when it is unset."""
    if not STRM_PCM8_FILE or not os.path.exists(STRM_PCM8_FILE):
        pytest.skip('DUALRIP_TEST_STRM_PCM8 not set')
    sdat = _strm_archive(STRM_PCM8_FILE)
    assert sdat is not None, 'no SDAT with streams in DUALRIP_TEST_STRM_PCM8'
    return sdat

@pytest.mark.parametrize('index', sorted(GOLDEN_STRM))
def test_golden_stream(strm_sdat, index):
    """Checks that a stream renders to its pinned hash."""
    from dualrip import render_strm_one

    name = dict((i, n) for i, n, _v in strm_sdat.stream_list)[index]
    res = render_strm_one(strm_sdat, index, name)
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
    """Checks that a PCM8 stream renders to its pinned hash."""
    from dualrip import render_strm_one

    name = dict((i, n) for i, n, _v in strm_pcm8_sdat.stream_list)[index]
    res = render_strm_one(strm_pcm8_sdat, index, name)
    assert res.status in ('ok', 'loop'), res.error
    digest = hashlib.sha256(res.audio.tobytes()).hexdigest()
    expected = GOLDEN_STRM_PCM8[index]
    if expected is None:
        # no expected hash yet, print the digest
        print(f'\nGOLDEN_STRM_PCM8[{index}] = {digest!r}')
    else:
        assert digest == expected

# DSE sounds

DSE_FILE = os.environ.get('DUALRIP_TEST_DSE')

# sound name -> reason reported when it renders silent
EMPTY_GOLDEN_DSE = {'GE_002_04': 'track expression zero', 'SI_100_06': 'sample missing'}

@pytest.fixture(scope='module')
def dse_archive():
    """Returns the DSE archive under test from DUALRIP_TEST_DSE, skipping when it is unset."""
    if not DSE_FILE or not os.path.exists(DSE_FILE):
        pytest.skip('DUALRIP_TEST_DSE not set')
    from dualrip import open_dse_rom

    return open_dse_rom(DSE_FILE)

@pytest.mark.parametrize('name', sorted(EMPTY_GOLDEN_DSE))
def test_empty_reason_dse(dse_archive, name):
    """Check the reason reported for silent DSE sounds."""
    from dualrip import render_dse_one

    entry = next((s for s in dse_archive.sounds if s.name == name), None)
    if entry is None:
        pytest.skip(f'{name} not in this archive')
    res = render_dse_one(dse_archive, entry, 32728, keep_audio=False)
    assert res.status == 'empty'
    assert res.reason == EMPTY_GOLDEN_DSE[name]

def test_live_matches_batch_dse(dse_archive):
    """Check that the DSE live renderer matches the one-shot render and resumes mid-stream from a snapshot."""
    import numpy as np
    from dualrip import DseRenderer, render_dse_one

    rate = 32728
    # effects are short
    entry = None
    for cand in [s for s in dse_archive.sounds if s.kind == 'sfx' and not s.unused][:6]:
        probe = render_dse_one(dse_archive, cand, rate, keep_audio=False)
        if probe.status == 'ok' and 0 < probe.duration < 6.0:
            entry = cand
            break
    if entry is None:
        pytest.skip('no short DSE effect in this archive')

    def run(target=None):
        """Renders a DSE sequence from the target frame and returns its audio and start frame."""
        r = DseRenderer(entry, rate)
        if target is not None:
            r.fast_forward_to(target // 2)
            r = r.snapshot()
            r.fast_forward_to(target)
        start = r.emitted
        audio, _marks = _render_all(r)
        return audio, start

    batch = render_dse_one(dse_archive, entry, rate).audio
    batch = batch if batch is not None else np.zeros((0, 2), dtype=np.int16)

    live, _start = run()
    assert np.array_equal(live, batch)

    racer = DseRenderer(entry, rate)
    racer.fast_forward_to(10**9)
    assert racer.emitted == len(batch)

    if len(batch) > 4000:
        mid = len(batch) // 2
        after, start = run(target=mid)
        assert start >= mid
        assert np.array_equal(after, batch[start:])
