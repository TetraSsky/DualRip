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
# played audio the live ring keeps behind what the device plays, so the scopes can show what is heard
HISTORY_SECONDS = 0.5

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
        self._taps = None # int16 per channel samples, shape (channels, R) in live mode, (channels, frames) for a complete buffer
        self._owners = [] # (write index, owners) of the pushed blocks, owners a list of (track, program) per channel
        self._taps_step = 1 # frames per kept tap sample of a complete buffer
        self._hold = 0 # ring frames kept behind the read index
        self._lag = BLOCKSIZE # frames between the read index and what the device plays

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
        # the device lag is known once the stream is open
        hold = int(rate * HISTORY_SECONDS) + self._lag
        R = max(int(rate * RING_SECONDS), BLOCKSIZE * 4) + hold
        ring = np.zeros((R, 2), dtype=np.int16)
        cpos = np.zeros(R, dtype=np.int64)
        with self._lock:
            self._live = True
            self._ring = ring
            self._cpos = cpos
            self._taps = None
            self._owners = []
            self._R = R
            self._hold = hold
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

    def live_push(self, token, content_start, block, taps=None, owners=None):
        """Append a block into the free ring space with the taps of its channels, return the number of frames written."""
        block = np.ascontiguousarray(block, dtype=np.int16)
        m = len(block)
        if m == 0:
            return 0
        with self._lock:
            if token != self._epoch or not self._live:
                return 0
            free = self._free()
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
            if taps is not None and len(taps):
                self._push_taps(taps[:, :take], start, end)
                self._owners.append((self._w, owners or []))
                # owners older than the playhead are no longer shown
                while len(self._owners) > 1 and self._owners[1][0] <= self._rd:
                    self._owners.pop(0)
            self._w += take
            prime = min(self._R - self._hold, max(BLOCKSIZE * 2, int(self._rate * 0.08)))
            if self._armed_live and (self._w - self._rd) >= prime:
                self._state = PLAYING
                self._armed_live = False
            return take

    # called with _lock held
    def _free(self):
        """Returns the ring frames the producer may write, the played history behind the read index kept."""
        return self._R - self._hold - (self._w - self._rd)

    # called with _lock held, from live_push
    def _push_taps(self, taps, start, end):
        """Writes the taps of a block at the ring positions of its frames, growing the channel count as needed."""
        R = self._R
        rows = len(taps)
        if self._taps is None or len(self._taps) < rows:
            grown = np.zeros((rows, R), dtype=np.int16)
            if self._taps is not None:
                grown[: len(self._taps)] = self._taps
            self._taps = grown
        held = self._taps
        if end <= R:
            held[:rows, start:end] = taps
            held[rows:, start:end] = 0
        else:
            first = R - start
            held[:rows, start:R] = taps[:, :first]
            held[:rows, 0 : end - R] = taps[:, first:]
            held[rows:, start:R] = 0
            held[rows:, 0 : end - R] = 0

    def scope(self, n):
        """Returns the last n samples of each channel up to the playhead and what plays on each, or None without taps."""
        with self._lock:
            taps = self._taps
            if taps is None:
                return None
            if self._live:
                # the device plays the frames handed to it some time later
                end = self._rd - self._lag
                # a device opened since the ring was made may lag more than it keeps
                n = min(n, self._hold - self._lag)
                if end <= 0 or n <= 0:
                    return None
                idx = np.arange(end - n, end) % self._R
                window = taps[:, idx]
                owners = self._owners[0][1] if self._owners else []
                for at, held in self._owners:
                    if at < end:
                        owners = held
                return window, owners
            # a complete buffer keeps one tap sample in every step frames
            step = self._taps_step
            n = max(1, n // step)
            end = min(max(0, self._pos - self._lag) // step, taps.shape[1])
            start = max(0, end - n)
            window = np.zeros((len(taps), n), dtype=np.int16)
            window[:, n - (end - start) :] = taps[:, start:end]
            return window, self._owners[0][1] if self._owners else []

    def live_wait_space(self, token, timeout):
        """Wait for ring space or a seek, return False if the token is stale."""
        with self._lock:
            if token != self._epoch:
                return False
            if self._seek_target is not None:
                return True
            if self._free() > 0:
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

    def live_splice_point(self, token, lead):
        """Returns the content frame buffered lead frames past the playhead, or None when the ring holds no audio that far."""
        with self._lock:
            if token != self._epoch or not self._live or self._seek_target is not None:
                return None
            at = self._rd + lead
            if at >= self._w:
                return None
            return int(self._cpos[at % self._R])

    def live_splice(self, token, content, guard):
        """Drops the buffered audio from the frame holding a content position on, so new audio follows the old without a gap.

        The frame must still be at least guard frames past the playhead, returns whether the ring was cut there.
        """
        with self._lock:
            if token != self._epoch or not self._live or self._seek_target is not None:
                return False
            start = self._rd + guard
            if start >= self._w:
                return False
            idx = np.arange(start, self._w) % self._R
            found = np.nonzero(self._cpos[idx] == content)[0]
            if not len(found):
                return False
            cut = start + int(found[0])
            self._w = cut
            self._owners = [o for o in self._owners if o[0] < cut] or self._owners[:1]
            self._ended = False
            self._cond.notify()
            return True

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
            self._lag = BLOCKSIZE + int(float(getattr(stream, 'latency', 0.0)) * rate)
            return True

    def warmup(self, rate):
        """Open the persistent stream ahead of the first playback."""
        # the cold-start dropout falls on silence
        if _sd is None:
            return
        self._ensure_stream(int(rate))

    def load(self, audio, rate, loop_start=None, loop_end=None, taps=None, owners=None, taps_step=1):
        """Load a complete int16 stereo sound without starting playback, with the taps of its channels when given."""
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
            self._taps = None if taps is None else np.ascontiguousarray(taps, dtype=np.int16)
            self._owners = [(0, owners or [])]
            self._taps_step = max(1, int(taps_step))
        return True

    def replace(self, audio, taps=None, owners=None, taps_step=1):
        """Swaps the complete buffer for another mix of the same sound, keeping the playhead, the state and the loop, return whether it took."""
        audio = np.ascontiguousarray(audio, dtype=np.int16)
        with self._lock:
            if self._live or self._data is None or audio.ndim != 2 or len(audio) != self._filled:
                return False
            self._data = audio
            self._taps = None if taps is None else np.ascontiguousarray(taps, dtype=np.int16)
            self._owners = [(0, owners or [])]
            self._taps_step = max(1, int(taps_step))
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

    def drop_taps(self):
        """Forgets the channel taps held so far, those of the sound being replaced."""
        with self._lock:
            self._taps = None
            self._owners = []

    def unload(self):
        """Releases the loaded buffer and invalidates pending producers."""
        with self._lock:
            self._live = False
            self._ring = None
            self._cpos = None
            self._taps = None
            self._owners = []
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

def load(audio, rate, loop_start=None, loop_end=None, taps=None, owners=None, taps_step=1):
    """Load a complete int16 stereo array, with the taps of its channels kept one in every taps_step frames when given, return whether it succeeded."""
    return _player.load(audio, rate, loop_start, loop_end, taps, owners, taps_step)

def live_begin(rate, loop_marks=None):
    """Prepare live ring playback, return the epoch token or None."""
    return _player.live_begin(rate, loop_marks)

def live_push(token, content_start, block, taps=None, owners=None):
    return _player.live_push(token, content_start, block, taps, owners)

def scope(n):
    """Returns the last n samples of each channel up to the playhead and what plays on each, or None without taps."""
    return _player.scope(n)

def live_wait_space(token, timeout):
    return _player.live_wait_space(token, timeout)

def request_seek(frame):
    _player.request_seek(frame)

def consume_seek(token):
    return _player.consume_seek(token)

def live_seek_pending(token):
    return _player.live_seek_pending(token)

def live_splice_point(token, lead):
    return _player.live_splice_point(token, lead)

def live_splice(token, content, guard):
    return _player.live_splice(token, content, guard)

def replace(audio, taps=None, owners=None, taps_step=1):
    """Swaps the complete buffer for another mix of the same sound, keeping the playhead, return whether it took."""
    return _player.replace(audio, taps, owners, taps_step)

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

def drop_taps():
    """Forgets the channel taps held so far, those of the sound being replaced."""
    _player.drop_taps()

def shutdown():
    """Release the buffer and close the output stream."""
    _player.shutdown()
