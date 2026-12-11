"""Audio playback backend for previews."""

import threading
import numpy as np

try:
    import sounddevice as _sd
except Exception: # no sounddevice package or no audio backend
    _sd = None

STOPPED = 'stopped'
PLAYING = 'playing'
PAUSED = 'paused'

BLOCKSIZE = 1024
RING_SECONDS = 2.0

class _Player:
    """Output stream and buffer state of the preview player."""

    def __init__(self):
        """Initializes the idle player with no buffer and no output stream."""
        self._lock = threading.Lock()
        self._stream = None
        self._stream_rate = None
        self._stream_device = None
        self._stream_lock = threading.Lock() # guards _stream, _stream_rate and _stream_device
        self._last_qt_id = None # last QAudioDevice id handled
        self._data = None # int16 stereo array, capacity rather than length
        self._rate = 0
        self._pos = 0 # playhead in frames
        self._filled = 0 # valid frames in _data, equal to the capacity when complete
        self._cap = 0
        self._final = True # False while the stream is still being fed
        self._epoch = 0 # incremented on every load, invalidates stale producers
        self._state = STOPPED
        self._loop = False
        self._loop_start = 0 # loop region in frames, end exclusive
        self._loop_end = 0 # equals (0, filled) when the sound has no loop marks
        self._underruns = 0
        self._live = False
        self._ring = None # circular int16 buffer, shape (R, 2)
        self._cpos = None # content sample index per ring frame, shape (R,)
        self._R = 0 # ring capacity in frames
        self._w = 0 # write index, monotonic
        self._rd = 0 # read index, monotonic, valid range is [_rd, _w)
        self._cur_content = 0 # content position of the playhead, read by the UI
        self._content_total = 0 # exact total once known, else 0
        self._armed_live = False # start playing once the first block is buffered
        self._ended = False # producer reached the natural end
        self._seek_epoch = 0 # incremented on every seek request
        self._seek_target = None # pending seek, content frame, for the producer
        self._cond = threading.Condition(self._lock) # wakes the producer on free space or seek
        self._volume = 1.0 # output gain, 0.0 to 1.0

    def recheck_device(self, qt_id=None):
        """Rebind the stream when the default output device changes."""
        if _sd is None:
            return
        with self._stream_lock:
            if qt_id is not None and qt_id == self._last_qt_id:
                return
            self._last_qt_id = qt_id
            rate = self._stream_rate
        if rate is None:
            return

        def run():
            """Closes and reopens the output stream at the given rate."""
            with self._stream_lock:
                try:
                    _sd._terminate()
                    _sd._initialize()
                except Exception:
                    pass
                self._stream = None
            self._ensure_stream(rate)

        threading.Thread(target=run, daemon=True).start()

    def _callback(self, outdata, frames, _time, status):
        """Fills one output block from the buffered or live audio."""
        try:
            with self._lock:
                if self._live:
                    if status and status.output_underflow:
                        self._underruns += 1
                    self._callback_live(outdata, frames)
                    return
                data = self._data
                if data is None or self._state != PLAYING:
                    outdata[:] = 0
                    return
                if status and status.output_underflow:
                    self._underruns += 1
                filled = self._filled
                loop = self._loop and self._final
                out = 0
                while out < frames:
                    end = self._loop_end if loop else filled
                    if self._pos >= end:
                        if loop:
                            self._pos = self._loop_start
                            continue
                        if self._final:
                            self._state = STOPPED
                            self._pos = 0
                            break
                        break
                    take = min(self._pos + frames - out, end)
                    chunk = data[self._pos : take]
                    m = len(chunk)
                    outdata[out : out + m] = chunk
                    out += m
                    self._pos += m
                outdata[out:] = 0
                if self._volume != 1.0:
                    outdata[:] = (outdata * self._volume).astype(np.int16)
        except Exception:
            outdata[:] = 0

    # called with _lock held, from _callback
    def _callback_live(self, outdata, frames):
        """Fills one output block from the live ring buffer."""
        if self._state != PLAYING or self._ring is None:
            outdata[:] = 0
            return
        R = self._R
        avail = self._w - self._rd
        if avail <= 0:
            outdata[:] = 0
            if self._ended:
                self._state = STOPPED
            return
        take = min(frames, avail)
        start = self._rd % R
        end = start + take
        if end <= R:
            outdata[:take] = self._ring[start:end]
            last = (end - 1) % R
        else:
            first = R - start
            outdata[:first] = self._ring[start:R]
            outdata[first:take] = self._ring[0 : end - R]
            last = (end - R - 1) % R
        if take < frames:
            outdata[take:] = 0
        self._rd += take
        self._cur_content = int(self._cpos[last]) + 1
        if self._volume != 1.0:
            outdata[:] = (outdata * self._volume).astype(np.int16)
        self._cond.notify()

    def live_begin(self, rate, loop_marks=None):
        """Prepare live ring playback, return the epoch token or None."""
        if _sd is None:
            return None
        with self._lock:
            self._data = None
            self._state = STOPPED
            self._live = False
        if not self._ensure_stream(rate):
            return None
        R = max(int(rate * RING_SECONDS), BLOCKSIZE * 4)
        ring = np.zeros((R, 2), dtype=np.int16)
        cpos = np.zeros(R, dtype=np.int64)
        with self._lock:
            self._live = True
            self._ring = ring
            self._cpos = cpos
            self._R = R
            self._rate = rate
            self._w = 0
            self._rd = 0
            self._cur_content = 0
            self._content_total = 0
            self._final = False
            self._ended = False
            self._armed_live = True
            self._state = STOPPED
            self._epoch += 1
            self._seek_epoch = 0
            self._seek_target = None
            if loop_marks:
                self._loop_start, self._loop_end = int(loop_marks[0]), int(loop_marks[1])
            else:
                self._loop_start = self._loop_end = 0
            self._underruns = 0
            return self._epoch

    def live_push(self, token, content_start, block):
        """Append a block into the free ring space, return the number of frames written."""
        block = np.ascontiguousarray(block, dtype=np.int16)
        m = len(block)
        if m == 0:
            return 0
        with self._lock:
            if token != self._epoch or not self._live:
                return 0
            free = self._R - (self._w - self._rd)
            if free <= 0:
                return 0
            take = min(m, free)
            R = self._R
            start = self._w % R
            end = start + take
            crange = np.arange(content_start, content_start + take, dtype=np.int64)
            if end <= R:
                self._ring[start:end] = block[:take]
                self._cpos[start:end] = crange
            else:
                first = R - start
                self._ring[start:R] = block[:first]
                self._cpos[start:R] = crange[:first]
                self._ring[0 : end - R] = block[first:take]
                self._cpos[0 : end - R] = crange[first:]
            self._w += take
            prime = min(self._R, max(BLOCKSIZE * 2, int(self._rate * 0.08)))
            if self._armed_live and (self._w - self._rd) >= prime:
                self._state = PLAYING
                self._armed_live = False
            return take

    def live_wait_space(self, token, timeout):
        """Wait for ring space or a seek, return False if the token is stale."""
        with self._lock:
            if token != self._epoch:
                return False
            if self._seek_target is not None:
                return True
            if self._R - (self._w - self._rd) > 0:
                return True
            self._cond.wait(timeout)
            return token == self._epoch

    def request_seek(self, frame):
        """Move the playhead to a frame and drop the buffered audio."""
        with self._lock:
            if not self._live:
                return
            t = max(0, int(frame))
            if self._content_total:
                t = min(t, self._content_total)
            self._seek_target = t
            self._seek_epoch += 1
            self._cur_content = t
            self._rd = self._w
            self._ended = False
            self._cond.notify()

    def consume_seek(self, token):
        """Return and clear the pending seek target, or None."""
        with self._lock:
            if token != self._epoch:
                return None
            t = self._seek_target
            self._seek_target = None
            return t

    def live_seek_pending(self, token):
        """Returns whether a seek is pending for the token."""
        with self._lock:
            return token == self._epoch and self._seek_target is not None

    def live_end(self, token):
        """Mark the stream as ended at its natural end."""
        with self._lock:
            if token != self._epoch:
                return
            self._ended = True
            self._final = True
            if not self._content_total:
                self._content_total = self._cur_content
            self._cond.notify()

    def live_set_total(self, token, frames, exact=False, loop_marks=None):
        """Set the known track length and loop marks."""
        with self._lock:
            if token != self._epoch or not self._live:
                return
            if exact:
                self._content_total = int(frames)
                self._final = True
                if loop_marks:
                    self._loop_start = int(loop_marks[0])
                    self._loop_end = int(loop_marks[1])

    def loop_enabled(self):
        """Returns whether looping is enabled."""
        with self._lock:
            return self._loop

    def loop_region(self):
        """Returns the loop region as (start, end) frames, or None when there is none."""
        with self._lock:
            if self._loop_end > self._loop_start:
                return (self._loop_start, self._loop_end)
            return None

    def is_live(self):
        """Returns whether the player is in live ring mode."""
        with self._lock:
            return self._live

    def _ensure_stream(self, rate):
        """Open the output stream for the rate and device, return whether it succeeded."""
        try:
            device = _sd.query_devices(kind='output')['index']
        except Exception:
            device = None
        with self._stream_lock:
            if self._stream is not None and self._stream_rate == rate and self._stream_device == device:
                return True
            old, self._stream = self._stream, None
            if old is not None:
                try:
                    old.stop()
                    old.close()
                except Exception:
                    pass
            try:
                stream = _sd.OutputStream(device=device, samplerate=rate, channels=2, dtype='int16', blocksize=BLOCKSIZE, callback=self._callback)
                stream.start()
            except Exception:
                return False
            self._stream = stream
            self._stream_rate = rate
            self._stream_device = device
            return True

    def warmup(self, rate):
        """Open the persistent stream ahead of the first playback."""
        # the cold-start dropout falls on silence
        if _sd is None:
            return
        self._ensure_stream(int(rate))

    def load(self, audio, rate, loop_start=None, loop_end=None):
        """Load a complete int16 stereo sound without starting playback."""
        if _sd is None:
            return False
        audio = np.ascontiguousarray(audio, dtype=np.int16)
        if audio.ndim != 2 or audio.shape[1] != 2 or len(audio) == 0:
            return False
        with self._lock:
            self._data = None # silence while the buffer is replaced
            self._state = STOPPED
            self._pos = 0
        if not self._ensure_stream(rate):
            return False
        n = len(audio)
        ls = 0 if loop_start is None else int(loop_start)
        le = n if loop_end is None else int(loop_end)
        if not 0 <= ls < le <= n:
            ls, le = 0, n
        with self._lock:
            self._live = False # a complete buffer leaves live mode
            self._data = audio
            self._rate = rate
            self._filled = n
            self._cap = n
            self._final = True
            self._epoch += 1
            self._loop_start = ls
            self._loop_end = le
            self._pos = 0
            self._underruns = 0
        return True

    def play(self):
        """Start, or resume from the current playhead."""
        with self._lock:
            if self._live:
                self._state = PLAYING
                self._armed_live = False
                return
            if self._data is not None:
                self._state = PLAYING

    def pause(self):
        """Pauses playback at the current playhead."""
        with self._lock:
            if self._state == PLAYING:
                self._state = PAUSED

    def stop(self):
        """Halt and rewind, keeping the buffer loaded."""
        with self._lock:
            if self._live:
                self._state = STOPPED
                self._cur_content = 0
                self._seek_target = 0
                self._seek_epoch += 1
                self._rd = self._w
                self._ended = False
                self._cond.notify()
                return
            self._state = STOPPED
            self._pos = 0

    def _total_locked(self):
        """Returns the buffered length in frames, 0 without data."""
        if self._data is None:
            return 0
        return self._filled

    def seek(self, frame):
        """Moves the playhead to a frame, clamped to the loaded data."""
        with self._lock:
            if self._data is not None:
                self._pos = max(0, min(int(frame), self._total_locked()))

    def set_loop(self, enabled):
        """Enables or disables looping over the loop region."""
        with self._lock:
            self._loop = bool(enabled)

    def unload(self):
        """Releases the loaded buffer and invalidates pending producers."""
        with self._lock:
            self._live = False
            self._ring = None
            self._cpos = None
            self._data = None
            self._state = STOPPED
            self._armed_live = False
            self._final = True
            self._content_total = 0
            self._epoch += 1
            self._pos = 0
            self._filled = 0
            self._w = 0
            self._rd = 0
            self._cur_content = 0
            self._ended = False
            self._seek_target = None
            self._cond.notify() # wake the producer so it sees the new epoch

    def state(self):
        """Returns the playback state, one of STOPPED, PLAYING or PAUSED."""
        with self._lock:
            return self._state

    def position(self):
        """Returns the playhead in frames, or in content frames in live mode."""
        with self._lock:
            if self._live:
                return self._cur_content
            return self._pos

    def duration(self):
        """Total length in frames, exact once final."""
        with self._lock:
            if self._live:
                return self._content_total
            return self._total_locked()

    def buffered(self):
        """Frames rendered and playable so far."""
        with self._lock:
            if self._live:
                return self._content_total
            return 0 if self._data is None else self._filled

    def is_final(self):
        """Returns whether the buffered audio is complete."""
        with self._lock:
            return self._final

    def underruns(self):
        """Returns the number of output underflows seen so far."""
        with self._lock:
            return self._underruns

    def set_volume(self, value):
        """Sets the output gain, clamped to 0.0 to 1.0."""
        with self._lock:
            self._volume = max(0.0, min(1.0, float(value)))

    def volume(self):
        """Returns the output gain."""
        with self._lock:
            return self._volume

    def rate(self):
        """Returns the sample rate of the loaded audio."""
        with self._lock:
            return self._rate

    def shutdown(self):
        """Releases the buffer and closes the output stream."""
        self.unload()
        with self._stream_lock:
            old, self._stream = self._stream, None
        if old is not None:
            try:
                old.stop()
                old.close()
            except Exception:
                pass

_player = _Player()

def available():
    return _sd is not None

def recheck_device(qt_id=None):
    """Rebind the stream when the default output device changes."""
    _player.recheck_device(qt_id)

def warmup(rate):
    """Open the output stream ahead of the first playback."""
    _player.warmup(rate)

def load(audio, rate, loop_start=None, loop_end=None):
    """Load a complete int16 stereo array, return whether it succeeded."""
    return _player.load(audio, rate, loop_start, loop_end)

def live_begin(rate, loop_marks=None):
    """Prepare live ring playback, return the epoch token or None."""
    return _player.live_begin(rate, loop_marks)

def live_push(token, content_start, block):
    return _player.live_push(token, content_start, block)

def live_wait_space(token, timeout):
    return _player.live_wait_space(token, timeout)

def request_seek(frame):
    _player.request_seek(frame)

def consume_seek(token):
    return _player.consume_seek(token)

def live_seek_pending(token):
    return _player.live_seek_pending(token)

def live_end(token):
    _player.live_end(token)

def live_set_total(token, frames, exact=False, loop_marks=None):
    _player.live_set_total(token, frames, exact, loop_marks)

def loop_enabled():
    return _player.loop_enabled()

def loop_region():
    return _player.loop_region()

def is_live():
    return _player.is_live()

def play():
    _player.play()

def pause():
    _player.pause()

def stop():
    _player.stop()

def seek(frame):
    _player.seek(frame)

def set_loop(enabled):
    _player.set_loop(enabled)

def state():
    return _player.state()

def position():
    return _player.position()

def duration():
    return _player.duration()

def buffered():
    return _player.buffered()

def is_final():
    return _player.is_final()

def underruns():
    return _player.underruns()

def set_volume(value):
    _player.set_volume(value)

def volume():
    return _player.volume()

def unload():
    _player.unload()

def shutdown():
    """Release the buffer and close the output stream."""
    _player.shutdown()
