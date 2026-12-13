"""Background worker threads that emit Qt signals to the GUI."""

import threading
import time
import numpy as np
from PySide6.QtCore import QObject, Signal
from .._core import (
    CTR_KIND_LABEL as KIND_LABEL,
    DSE_KIND_LABEL,
    CtrRenderer,
    DseRenderer,
    RenderResult,
    render_ctr_one,
    render_dse_one,
    render_one,
    render_strm_one,
    rip_archive,
    rip_ctr_folder,
    rip_dse_folder,
    rip_sbin_file,
    rip_sdfd_folder,
    rip_sequences,
    rip_streams,
    preview_variables,
    sequence_renderer,
)
from . import audio

DSE_RATE = 32728 # native mixing rate

class _ThreadWorker(QObject):
    """Base for a worker thread that reports through Qt signals."""

    def __init__(self, parent=None):
        """Creates the worker and its thread, which is not started yet."""
        super().__init__(parent)
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def wait(self):
        """Join the worker thread."""
        if self._thread.is_alive():
            self._thread.join()

    def _emit(self, sig, *args):
        """Emits a signal, ignoring the error raised when its receiver is gone."""
        try:
            sig.emit(*args)
        except RuntimeError:
            pass

    def _run(self):
        raise NotImplementedError

def layer_label(archive, sound, layer):
    """Returns the label of one layer of a sound: d and its draw for a request, v and its variant for an event or a sequence, its channel pair for a stream."""
    if archive.kind_label(sound) == 'req':
        return f'd{layer + 1}'
    if archive.kind_label(sound) in ('evt', 'seq'):
        return f'v{layer + 1}'
    return f'c{2 * layer}-{2 * layer + 1}'


def stream_layers(archive, sound):
    """Returns the stereo layers of a stream, one when its file cannot be read."""
    try:
        return archive.stream_layers(sound)
    except (LookupError, ValueError, OSError):
        return 1

CHECKPOINT_SECONDS = 4.0
RACE_STEP_FRAMES = 8820
PRODUCE_CHUNK_FRAMES = 1024 # small chunks hand the GIL over often
PRODUCE_YIELD = 0.001

class _Checkpoints:
    """Thread-safe store of renderer snapshots, sorted by emitted frame."""

    def __init__(self):
        """Creates an empty checkpoint store with its lock."""
        self._lock = threading.Lock()
        self._items = [] # (emitted, snapshot) pairs, sorted by emitted

    def add(self, snap):
        """Stores a snapshot under its emitted frame."""
        with self._lock:
            self._items.append((snap.emitted, snap))

    def nearest(self, target):
        """Returns the latest snapshot at or before the target frame, or None."""
        with self._lock:
            best = None
            for em, snap in self._items:
                if em <= target:
                    best = snap
                else:
                    break
            return best

class LiveWorker(_ThreadWorker):
    """Live playback of one sequence rendered on demand."""

    meta = Signal(object, object) # request key, RenderResult without audio
    failed = Signal(object, str) # request key, error message

    def __init__(self, key, sdat, seqarc, entry, rate, resolver, variant=None, parent=None):
        """Stores the request and the sound data, with a cancel flag and a checkpoint store; a variant forces the sequence's random choices."""
        super().__init__(parent)
        self._key = key
        self._variant = variant
        self._sdat = sdat
        self._seqarc = seqarc
        self._entry = entry
        self._rate = rate
        self._resolver = resolver
        self._cancel = threading.Event()
        self._ckpts = _Checkpoints()
        self._rbid = None
        self._variables = None
        self._label = ''
        self._total = None # file length once the length pass is done

    def cancel(self):
        self._cancel.set()

    def _new_renderer(self):
        return sequence_renderer(self._sdat, self._seqarc.blob, self._entry, self._rbid, self._rate, variables=self._variables, variant=self._variant)

    def _reseed(self, target):
        """Return a renderer positioned at the target frame."""
        snap = self._ckpts.nearest(target)
        r = snap.snapshot() if snap is not None else self._new_renderer()
        r.fast_forward_to(target)
        return r

    def _render_chunk(self, renderer, loop_end):
        """Return the next audio block and its start frame, or (None, None) at the end."""
        parts = []
        got = 0
        content_start = None
        while got < PRODUCE_CHUNK_FRAMES and not renderer.finished:
            before = renderer.emitted
            out = renderer.step(produce=True)
            if out is not None:
                if content_start is None:
                    content_start = before
                parts.append(out)
                got += len(out)
            if loop_end is not None and renderer.emitted >= loop_end:
                break
        if content_start is None:
            return None, None
        block = parts[0] if len(parts) == 1 else np.concatenate(parts)
        if self._total is not None:
            # the file ends where the sound fell silent for good
            block = block[: max(0, self._total - content_start)]
            if not len(block):
                return None, None
        return block, content_start

    def _racer(self, token):
        """Run the renderer without audio output to record checkpoints, length and loop marks."""
        try:
            r = self._new_renderer()
            self._ckpts.add(r.snapshot())
            target = RACE_STEP_FRAMES
            interval = int(CHECKPOINT_SECONDS * self._rate)
            next_ck = interval
            while not r.finished and not self._cancel.is_set():
                r.fast_forward_to(target)
                target += RACE_STEP_FRAMES
                if r.emitted >= next_ck and not r.finished:
                    self._ckpts.add(r.snapshot())
                    next_ck += interval
            if self._cancel.is_set():
                return
            total = r.emitted if r.cut is None else min(r.emitted, r.cut)
            self._total = total
            marks = r.loop_marks
            looped = r.loop_detected
            if token is not None:
                audio.live_set_total(token, total, exact=True, loop_marks=marks)
            if total == 0 or not r.audible:
                # nothing audible, report the reason from a one-shot render
                self._emit(self.meta, self._key, render_one(self._sdat, self._seqarc, self._entry, self._rate, self._resolver))
                return
            ls = marks[0] / self._rate if marks else None
            le = marks[1] / self._rate if marks else None
            res = RenderResult(self._entry.index, self._entry.name, 'loop' if looped else 'ok', self._label, total / self._rate, ls, le, None)
            self._emit(self.meta, self._key, res)
        except Exception:
            pass

    def _wait_for_seek(self, token):
        """Wait after the natural end, return True on a seek request and False on cancel."""
        while not self._cancel.is_set():
            if audio.live_seek_pending(token):
                return True
            time.sleep(0.03)
        return False

    def _run(self):
        """Renders the sequence in blocks, pushing them to the live audio buffer until cancelled."""
        key, entry = self._key, self._entry
        if entry.offset is None:
            self._emit(self.meta, key, RenderResult(entry.index, entry.name, 'null'))
            return
        try:
            rbid = self._resolver.resolve(entry)
            self._label = str(entry.bank_id) if rbid == entry.bank_id else f'{entry.bank_id}->{rbid}'
            self._rbid = rbid
            # program chosen by the game, the preview picks the first usable instrument
            self._variables = preview_variables(self._sdat, self._seqarc.blob, entry, rbid)
            renderer = self._new_renderer()
        except Exception as exc:
            self._emit(self.meta, key, RenderResult(entry.index, entry.name, 'error', str(entry.bank_id), error=str(exc)))
            return

        token = audio.live_begin(self._rate)

        # length and loop marks are known before the first sample plays
        self._racer(token)

        if token is None or self._cancel.is_set():
            return

        try:
            while not self._cancel.is_set():
                target = audio.consume_seek(token)
                if target is not None:
                    renderer = self._reseed(target)

                marks = audio.loop_region()
                looping = marks is not None and audio.loop_enabled()
                if looping and renderer.emitted >= marks[1]:
                    renderer = self._reseed(marks[0])

                loop_end = marks[1] if looping else None
                block, content_start = self._render_chunk(renderer, loop_end)
                if block is None:
                    # natural end of the raw render
                    if audio.loop_enabled():
                        region = audio.loop_region()
                        renderer = self._reseed(region[0] if region else 0)
                        continue
                    audio.live_end(token)
                    if not self._wait_for_seek(token):
                        break
                    continue

                off = 0
                m = len(block)
                while off < m and not self._cancel.is_set():
                    w = audio.live_push(token, content_start + off, block[off:])
                    if w == 0:
                        if audio.live_seek_pending(token):
                            break # drop this block, a seek is pending
                        audio.live_wait_space(token, 0.05)
                    else:
                        off += w
                time.sleep(PRODUCE_YIELD) # yield the GIL to the audio callback
        except Exception as exc:
            self._emit(self.failed, key, str(exc))

class CtrPreviewWorker(_ThreadWorker):
    """Renders one 3DS CSAR sound fully in memory for preview."""

    done = Signal(object, object)
    failed = Signal(object, str)

    def __init__(self, key, archive, sound, rate, layer=None, parent=None):
        """Stores the request for one 3DS sound render."""
        super().__init__(parent)
        self._key = key
        self._archive = archive
        self._sound = sound
        self._rate = rate
        self._layer = layer
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _run(self):
        """Renders the sound and emits done, or failed on error, unless cancelled."""
        try:
            res = render_ctr_one(self._archive, self._sound, self._rate, layer=self._layer)
        except Exception as exc:
            self._emit(self.failed, self._key, str(exc))
            return
        if self._cancel.is_set():
            return
        self._emit(self.done, self._key, res)

class CtrLiveWorker(_ThreadWorker):
    """Live playback of one 3DS sequence rendered on demand."""

    meta = Signal(object, object) # request key, RenderResult without audio
    failed = Signal(object, str) # request key, error message

    def __init__(self, key, archive, sound, rate, parent=None):
        """Stores the request for one live 3DS sequence."""
        super().__init__(parent)
        self._key = key
        self._archive = archive
        self._sound = sound
        self._rate = rate
        self._cancel = threading.Event()
        self._ckpts = _Checkpoints()

    def cancel(self):
        self._cancel.set()

    def _new_renderer(self):
        return CtrRenderer(self._archive, self._sound, self._rate)

    def _reseed(self, target):
        """Return a renderer positioned at the target frame."""
        snap = self._ckpts.nearest(target)
        r = snap.snapshot() if snap is not None else self._new_renderer()
        r.fast_forward_to(target)
        return r

    def _render_chunk(self, renderer, loop_end):
        """Return the next audio block and its start frame, or (None, None) at the end."""
        parts = []
        got = 0
        content_start = None
        while got < PRODUCE_CHUNK_FRAMES and not renderer.finished:
            before = renderer.emitted
            out = renderer.step(produce=True)
            if out is not None:
                if content_start is None:
                    content_start = before
                parts.append(out)
                got += len(out)
            if loop_end is not None and renderer.emitted >= loop_end:
                break
        if content_start is None:
            return None, None
        block = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return block, content_start

    def _racer(self, token):
        """Run the renderer without audio output to record checkpoints, length and loop marks."""
        try:
            r = self._new_renderer()
            self._ckpts.add(r.snapshot())
            target = RACE_STEP_FRAMES
            interval = int(CHECKPOINT_SECONDS * self._rate)
            next_ck = interval
            while not r.finished and not self._cancel.is_set():
                r.fast_forward_to(target)
                target += RACE_STEP_FRAMES
                if r.emitted >= next_ck and not r.finished:
                    self._ckpts.add(r.snapshot())
                    next_ck += interval
            if self._cancel.is_set():
                return
            total = r.emitted
            marks = r.loop_marks
            if token is not None:
                audio.live_set_total(token, total, exact=True, loop_marks=marks)
            if total == 0 or not r.audible:
                # nothing audible, report the reason from a one-shot render
                res = render_ctr_one(self._archive, self._sound, self._rate, keep_audio=False)
                self._emit(self.meta, self._key, res)
                return
            ls = marks[0] / self._rate if marks else None
            le = marks[1] / self._rate if marks else None
            res = RenderResult(
                self._sound.index, self._sound.name, 'loop' if marks else 'ok', KIND_LABEL[self._sound.kind], total / self._rate, ls, le, None
            )
            self._emit(self.meta, self._key, res)
        except Exception:
            pass

    def _wait_for_seek(self, token):
        """Wait after the natural end, return True on a seek request and False on cancel."""
        while not self._cancel.is_set():
            if audio.live_seek_pending(token):
                return True
            time.sleep(0.03)
        return False

    def _run(self):
        """Renders the sequence in blocks, pushing them to the live audio buffer until cancelled."""
        key = self._key
        try:
            renderer = self._new_renderer()
        except Exception as exc:
            self._emit(self.failed, key, str(exc))
            return

        token = audio.live_begin(self._rate)

        self._racer(token)

        if token is None or self._cancel.is_set():
            return

        try:
            while not self._cancel.is_set():
                target = audio.consume_seek(token)
                if target is not None:
                    renderer = self._reseed(target)

                marks = audio.loop_region()
                looping = marks is not None and audio.loop_enabled()
                if looping and renderer.emitted >= marks[1]:
                    renderer = self._reseed(marks[0])

                loop_end = marks[1] if looping else None
                block, content_start = self._render_chunk(renderer, loop_end)
                if block is None:
                    # natural end of the raw render
                    if audio.loop_enabled():
                        region = audio.loop_region()
                        renderer = self._reseed(region[0] if region else 0)
                        continue
                    audio.live_end(token)
                    if not self._wait_for_seek(token):
                        break
                    continue

                off = 0
                m = len(block)
                while off < m and not self._cancel.is_set():
                    w = audio.live_push(token, content_start + off, block[off:])
                    if w == 0:
                        if audio.live_seek_pending(token):
                            break # drop this block, a seek is pending
                        audio.live_wait_space(token, 0.05)
                    else:
                        off += w
                time.sleep(PRODUCE_YIELD) # yield the GIL to the audio callback
        except Exception as exc:
            self._emit(self.failed, key, str(exc))

class DseLiveWorker(_ThreadWorker):
    """Live playback of one DSE sequence rendered on demand."""

    meta = Signal(object, object) # request key, RenderResult without audio
    failed = Signal(object, str) # request key, error message

    def __init__(self, key, archive, entry, parent=None):
        """Stores the request for one live DSE sequence at the DSE rate."""
        super().__init__(parent)
        self._key = key
        self._archive = archive
        self._entry = entry
        self._rate = DSE_RATE
        self._cancel = threading.Event()
        self._ckpts = _Checkpoints()

    def cancel(self):
        self._cancel.set()

    def _new_renderer(self):
        return DseRenderer(self._entry, self._rate)

    def _reseed(self, target):
        """Return a renderer positioned at the target frame."""
        snap = self._ckpts.nearest(target)
        r = snap.snapshot() if snap is not None else self._new_renderer()
        r.fast_forward_to(target)
        return r

    def _render_chunk(self, renderer):
        """Return the next audio block and its start frame, or (None, None) at the end."""
        parts = []
        got = 0
        content_start = None
        while got < PRODUCE_CHUNK_FRAMES and not renderer.finished:
            before = renderer.emitted
            out = renderer.step(produce=True)
            if out is not None:
                if content_start is None:
                    content_start = before
                parts.append(out)
                got += len(out)
        if content_start is None:
            return None, None
        block = parts[0] if len(parts) == 1 else np.concatenate(parts)
        return block, content_start

    def _racer(self, token):
        """Run the renderer without audio output to record checkpoints and length."""
        try:
            r = self._new_renderer()
            self._ckpts.add(r.snapshot())
            target = RACE_STEP_FRAMES
            interval = int(CHECKPOINT_SECONDS * self._rate)
            next_ck = interval
            while not r.finished and not self._cancel.is_set():
                r.fast_forward_to(target)
                target += RACE_STEP_FRAMES
                if r.emitted >= next_ck and not r.finished:
                    self._ckpts.add(r.snapshot())
                    next_ck += interval
            if self._cancel.is_set():
                return
            total = r.emitted
            if token is not None:
                audio.live_set_total(token, total, exact=True)
            if total == 0:
                # nothing audible, report the reason from a one-shot render
                res = render_dse_one(self._archive, self._entry, self._rate, keep_audio=False)
                self._emit(self.meta, self._key, res)
                return
            res = RenderResult(
                self._entry.index, self._entry.name, 'ok', DSE_KIND_LABEL[self._entry.kind], total / self._rate, None, None, None, rate=self._rate
            )
            self._emit(self.meta, self._key, res)
        except Exception:
            pass

    def _wait_for_seek(self, token):
        """Wait after the natural end, return True on a seek request and False on cancel."""
        while not self._cancel.is_set():
            if audio.live_seek_pending(token):
                return True
            time.sleep(0.03)
        return False

    def _run(self):
        """Renders the sequence in blocks, pushing them to the live audio buffer until cancelled."""
        key = self._key
        token = audio.live_begin(self._rate)

        self._racer(token)

        if token is None or self._cancel.is_set():
            return

        renderer = self._new_renderer()
        try:
            while not self._cancel.is_set():
                target = audio.consume_seek(token)
                if target is not None:
                    renderer = self._reseed(target)

                block, content_start = self._render_chunk(renderer)
                if block is None:
                    # natural end of the raw render
                    audio.live_end(token)
                    if not self._wait_for_seek(token):
                        break
                    continue

                off = 0
                m = len(block)
                while off < m and not self._cancel.is_set():
                    w = audio.live_push(token, content_start + off, block[off:])
                    if w == 0:
                        if audio.live_seek_pending(token):
                            break # drop this block, a seek is pending
                        audio.live_wait_space(token, 0.05)
                    else:
                        off += w
                time.sleep(PRODUCE_YIELD) # yield the GIL to the audio callback
        except Exception as exc:
            self._emit(self.failed, key, str(exc))

class DsePreviewWorker(_ThreadWorker):
    """Renders one DSE sequence fully in memory for preview."""

    done = Signal(object, object)
    failed = Signal(object, str)

    def __init__(self, key, archive, entry, parent=None):
        """Stores the request for one DSE sound render."""
        super().__init__(parent)
        self._key = key
        self._archive = archive
        self._entry = entry
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _run(self):
        """Renders the sound and emits done, or failed on error, unless cancelled."""
        try:
            res = render_dse_one(self._archive, self._entry, DSE_RATE)
        except Exception as exc:
            self._emit(self.failed, self._key, str(exc))
            return
        if self._cancel.is_set():
            return
        self._emit(self.done, self._key, res)

class SdfdPreviewWorker(_ThreadWorker):
    """Renders one SDFD sound variant, or decodes one of its samples, fully in memory for preview."""

    done = Signal(object, object)
    failed = Signal(object, str)

    def __init__(self, key, archive, render, parent=None):
        """Stores the request: render is called with the archive and returns the result."""
        super().__init__(parent)
        self._key = key
        self._archive = archive
        self._render = render
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _run(self):
        """Renders and emits done, or failed on error, unless cancelled."""
        try:
            res = self._render(self._archive)
        except Exception as exc:
            self._emit(self.failed, self._key, str(exc))
            return
        if self._cancel.is_set():
            return
        self._emit(self.done, self._key, res)

class StrmPreviewWorker(_ThreadWorker):
    """Decodes one SDAT stream fully in memory for preview."""

    done = Signal(object, object)
    failed = Signal(object, str)

    def __init__(self, key, sdat, stream_id, name, parent=None):
        """Stores the request for one SDAT stream decode."""
        super().__init__(parent)
        self._key = key
        self._sdat = sdat
        self._stream_id = stream_id
        self._name = name
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _run(self):
        """Decodes the stream and emits done, or failed on error, unless cancelled."""
        try:
            res = render_strm_one(self._sdat, self._stream_id, self._name)
        except Exception as exc:
            self._emit(self.failed, self._key, str(exc))
            return
        if self._cancel.is_set():
            return
        self._emit(self.done, self._key, res)

class BatchWorker(_ThreadWorker):
    """Writes a list of jobs to disk, reporting progress and supporting cancellation."""

    batch_progress = Signal(int, int, object) # done, total, RenderResult
    archive_done = Signal(object) # per-job summary dict
    batch_done = Signal(object) # list of summaries
    failed = Signal(str)

    def __init__(self, sdats, jobs, out_root, rate, override_map=None, stream_mode='multiple', group_all=False, audio_format='wav', parent=None):
        """Stores the export jobs and options, with a cancel flag."""
        super().__init__(parent)
        self._sdats = sdats
        self._jobs = jobs
        self._out_root = out_root
        self._rate = rate
        self._override = override_map
        self._stream_mode = stream_mode
        self._group_all = group_all
        self._format = audio_format
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def _sdat(self, sk):
        return self._sdats[sk][1]

    def _seq_ids(self, sk, sel):
        """Returns the sequence ids of a job, all of them when no selection is given."""
        if sel is not None:
            return sorted(sel)
        sdat = self._sdat(sk)
        return [sid for sid, _n, _b in sdat.sequence_list]

    def _strm_ids(self, sk, sel):
        """Returns the stream ids of a job, all of them when no selection is given."""
        if sel is not None:
            return sorted(sel)
        return [sid for sid, _n, _v in self._sdat(sk).stream_list]

    def _job_size(self, sk, kind, ident, sel, layers=None):
        """Returns the number of files a job writes, counting each stream layer as the stream mode says."""
        if kind == 'seq':
            return len(self._seq_ids(sk, sel))
        if kind == 'strm':
            return len(self._strm_ids(sk, sel))
        if kind == 'carc':
            # counts output files, a stream may produce several
            sdat = self._sdat(sk)
            members = sdat.folders[ident]
            if sel is not None:
                members = [s for s in members if s.index in sel]
            total = 0
            for s in members:
                if sdat.kind_label(s) != 'strm':
                    total += 1
                    continue
                only = (layers or {}).get(s.index)
                n = len(only) if only else stream_layers(sdat, s)
                if n <= 1:
                    total += 1
                elif self._stream_mode == 'multiple':
                    total += n
                elif self._stream_mode == 'single':
                    total += 1
                else:
                    total += n + 1
            return total
        if sel is not None:
            return len(sel)
        if kind in ('dse', 'sdfd', 'sbin'):
            return len(self._sdat(sk).folders[ident])
        return len(self._sdat(sk).seqarc(ident).entries)

    def _run(self):
        """Runs every export job in order, pausing playback during the batch and resuming it afterwards."""
        resume_after = audio.state() == audio.PLAYING
        if resume_after:
            audio.pause()
        try:
            summaries = []
            grand_total = sum(self._job_size(j[0], j[1], j[2], j[3], j[4] if len(j) > 4 else None) for j in self._jobs)
            base = 0
            for sk, kind, ident, sel, layers in self._jobs:
                if self._cancel.is_set():
                    break
                sdat = self._sdat(sk)

                def progress(done, _total, res, _base=base):
                    self._emit(self.batch_progress, _base + done, grand_total, res)

                if kind == 'carc':
                    summary = rip_ctr_folder(
                        sdat,
                        ident,
                        self._out_root,
                        format=self._format,
                        rate=self._rate,
                        only=sel,
                        layers=layers,
                        stream_mode=self._stream_mode,
                        all_groups=self._group_all,
                        progress=progress,
                        should_cancel=self._cancel.is_set,
                    )
                elif kind == 'sbin':
                    summary = rip_sbin_file(
                        sdat,
                        sdat.file_index(ident),
                        self._out_root,
                        format=self._format,
                        only=sel,
                        progress=progress,
                        should_cancel=self._cancel.is_set,
                    )
                elif kind == 'sdfd':
                    summary = rip_sdfd_folder(
                        sdat,
                        ident,
                        self._out_root,
                        format=self._format,
                        rate=self._rate,
                        only=sel,
                        variants=layers,
                        progress=progress,
                        should_cancel=self._cancel.is_set,
                    )
                elif kind == 'dse':
                    summary = rip_dse_folder(
                        sdat,
                        ident,
                        self._out_root,
                        format=self._format,
                        rate=DSE_RATE,
                        only=sel,
                        progress=progress,
                        should_cancel=self._cancel.is_set,
                    )
                elif kind == 'seq':
                    summary = rip_sequences(
                        sdat,
                        self._seq_ids(sk, sel),
                        self._out_root,
                        format=self._format,
                        rate=self._rate,
                        override_map=self._override,
                        progress=progress,
                        should_cancel=self._cancel.is_set,
                    )
                elif kind == 'strm':
                    summary = rip_streams(
                        sdat,
                        self._strm_ids(sk,
                        sel),
                        self._out_root,
                        format=self._format,
                        progress=progress,
                        should_cancel=self._cancel.is_set,
                    )
                else:
                    summary = rip_archive(
                        sdat,
                        ident,
                        self._out_root,
                        format=self._format,
                        rate=self._rate,
                        override_map=self._override,
                        only=sel,
                        progress=progress,
                        should_cancel=self._cancel.is_set,
                    )
                summaries.append(summary)
                self._emit(self.archive_done, summary)
                base += self._job_size(sk, kind, ident, sel, layers)
            if not self._cancel.is_set():
                self._emit(self.batch_progress, grand_total, grand_total, None)
            self._emit(self.batch_done, summaries)
        except Exception as exc:
            self._emit(self.failed, str(exc))
        finally:
            if resume_after and audio.state() == audio.PAUSED:
                audio.play()
