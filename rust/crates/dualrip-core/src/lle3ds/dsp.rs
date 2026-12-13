//! The DSP audio frames, computed from the shared memory protocol.

use super::tables::{LIMITER, TAPS};
use crate::channels::{Channels, Owner};
use crate::lle::cpu::CpuResult;
use crate::lle::driver::Mem;
use crate::period::{first_logged, nearest_logged};

/// Number of DSP sources.
pub const SOURCES: usize = 24;
/// Samples in one audio frame.
pub const FRAME: usize = 160;
/// Distance in words between the two shared regions.
pub const REGION_STRIDE: u32 = 0x1_0000;
/// Base of DSP memory, with the data half at +0x40000 after the program half.
pub const DSP_RAM: u32 = 0x1FF0_0000;
/// Base of the linear memory window.
pub const LINEAR: u32 = 0x1400_0000;
/// Size of the linear memory window.
pub const LINEAR_SIZE: u32 = 0x0400_0000;
/// Physical address of the start of the application's linear memory.
pub const FCRAM_PA: u32 = 0x2000_0000;
/// Size in bytes of one source configuration block.
const CONFIG_BYTES: u32 = 192;
/// Size in bytes of one source status block.
const STATUS_BYTES: u32 = 12;
/// Fixed-point scale of the resampling position fraction.
const SCALE: i64 = 1 << 24;
/// Signed values of the 4-bit ADPCM nibbles.
const NIBBLES: [i64; 16] = [0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1];
/// DSP data word addresses of the structures announced to the application, in protocol order.
pub const STRUCTURES: [u16; 15] =
    [0xBFFF, 0x9E8E, 0x8680, 0xA78E, 0x9430, 0x8400, 0x8540, 0x948E, 0x8710, 0x8410, 0xA90E, 0xAA0E, 0xAACE, 0xAC4E, 0xAC58];
/// Smallest resampling rate, one input sample per frame.
const MIN_RATE: f64 = 1.0 / 160.0;
/// Number of resampling phase steps the firmware tells apart.
const PHQ: i64 = 128;

/// Left and right sample pair.
type Pair = (i64, i64);

/// Returns v clamped to the 16-bit range.
fn clamp16(v: i64) -> i64 {
    v.clamp(-32768, 32767)
}

/// Returns the low halfword of v read as signed.
fn s16(v: i64) -> i64 {
    i64::from(v as u16 as i16)
}

/// Returns a divided by b, rounded toward zero.
fn tdiv(a: i64, b: i64) -> i64 {
    a / b
}

/// Returns the output stage of v: a table lookup inside the 16-bit range, and a soft limiter outside it.
pub(crate) fn limit(v: i64) -> i64 {
    if (-32768..=32767).contains(&v) {
        let k = (v + 32768) as usize * 2;
        return i64::from(i16::from_le_bytes([LIMITER[k], LIMITER[k + 1]]));
    }
    let u = (v as f64 / 32768.0).clamp(-1.45, 1.45);
    clamp16(((u - 0.1476 * u * u * u) * 32768.0) as i64)
}

/// Returns the little-endian single precision value at offset o of b.
fn f32_at(b: &[u8], o: usize) -> f64 {
    f64::from(f32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]))
}

/// Returns the little-endian halfword at offset o of b.
fn u16_at(b: &[u8], o: usize) -> u32 {
    u32::from(u16::from_le_bytes([b[o], b[o + 1]]))
}

/// Returns the little-endian signed halfword at offset o of b.
fn i16_at(b: &[u8], o: usize) -> i64 {
    i64::from(i16::from_le_bytes([b[o], b[o + 1]]))
}

/// Returns the little-endian word at offset o of b.
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// A 32-bit value the DSP stores as two words, high first.
fn u32_dsp(b: &[u8], o: usize) -> u32 {
    (u16_at(b, o) << 16) | u16_at(b, o + 2)
}

/// Buffer queued on a source, as the application described it.
#[derive(Clone, Debug)]
struct Buffer {
    address: u32,
    length: u32,
    adpcm_yn: (i64, i64),
    adpcm_dirty: bool,
    looping: bool,
    buffer_id: u32,
    stereo: bool,
    fmt: u32,
    from_queue: bool,
    play_position: u32,
    played: bool,
}

/// State of one DSP source, with its queue and resampler.
#[derive(Clone, Debug)]
pub struct Source {
    /// Whether the source is enabled.
    pub enabled: bool,
    sync_count: u32,
    rate: f64,
    interpolation: u8,
    poly: usize,
    gain: [[f64; 4]; 3],
    prev_gain: Option<[[f64; 4]; 3]>,
    coeffs: [i64; 16],
    yn1: i64,
    yn2: i64,
    stereo: bool,
    fmt: u32,
    queue: Vec<Buffer>,
    current: Vec<Pair>,
    at: usize, // first sample of current still to play
    current_id: u32,
    buffer_update: bool,
    /// Whether the playing buffer has started over.
    pub wrapped: bool,
    /// Whether the source is heard in a mix at the last frame's gains.
    pub heard: bool,
    /// Loudest sample of the playing buffer.
    wave_peak: i64,
    /// Frames in a row without anything put into a mix.
    pub quiet: u64,
    /// Samples of the looping buffer.
    pub loop_len: u32,
    /// Output sample the playback started at, on newly handed buffers.
    pub since: Option<u64>,
    /// Output samples where the looping buffer started.
    pub starts: Vec<i64>,
    /// Whether a buffer was handed in the frame being made.
    fresh: bool,
    /// Output sample of the frame being made.
    base: u64,
    out_pos: usize,
    sample_number: u32,
    next_sample: u32,
    xn1: Pair,
    xn2: Pair,
    hist: [Pair; 3],
    fposition: i64,
    simple: bool,
    biquad: bool,
    simple_b0: i64,
    simple_a1: i64,
    bq: [i64; 5],
    simple_y: [i64; 2],
    bq_x1: [i64; 2],
    bq_x2: [i64; 2],
    bq_y1: [i64; 2],
    bq_y2: [i64; 2],
    frame: Option<Vec<Pair>>,
}

impl Source {
    /// Returns a source in its reset state.
    fn new() -> Source {
        Source {
            enabled: false,
            sync_count: 0,
            rate: 1.0,
            interpolation: 0,
            poly: 0,
            gain: [[0.0; 4]; 3],
            prev_gain: None,
            coeffs: [0; 16],
            yn1: 0,
            yn2: 0,
            stereo: false,
            fmt: 0,
            queue: Vec::new(),
            current: Vec::new(),
            at: 0,
            current_id: 0,
            wrapped: false,
            heard: false,
            wave_peak: 0,
            quiet: 0,
            loop_len: 0,
            since: None,
            starts: Vec::new(),
            fresh: false,
            base: 0,
            out_pos: 0,
            buffer_update: false,
            sample_number: 0,
            next_sample: 0,
            xn1: (0, 0),
            xn2: (0, 0),
            hist: [(0, 0); 3],
            fposition: 0,
            simple: false,
            biquad: false,
            simple_b0: 1 << 15,
            simple_a1: 0,
            bq: [1 << 14, 0, 0, 0, 0],
            simple_y: [0, 0],
            bq_x1: [0, 0],
            bq_x2: [0, 0],
            bq_y1: [0, 0],
            bq_y2: [0, 0],
            frame: None,
        }
    }

    /// Returns the number of input samples left in the current buffer.
    fn left(&self) -> usize {
        self.current.len() - self.at
    }

    /// Output samples of its looping buffer, 0 when it has none.
    pub fn period(&self) -> f64 {
        if self.loop_len > 0 && self.rate > 0.0 {
            f64::from(self.loop_len) / self.rate
        } else {
            0.0
        }
    }

    /// Appends what the application set for the source to key.
    pub fn inputs(&self, key: &mut Vec<u64>) {
        if !self.enabled {
            key.push(0);
            return;
        }
        // -0.0 and 0.0 set the same
        let f = |x: f64| (x + 0.0).to_bits();
        key.extend([1, f(self.rate), u64::from(self.interpolation), self.poly as u64]);
        key.extend(self.gain.iter().flatten().map(|&g| f(g)));
        key.extend([u64::from(self.simple), u64::from(self.biquad), self.simple_b0 as u64, self.simple_a1 as u64]);
        key.extend(self.bq.iter().map(|&x| x as u64));
        key.extend([u64::from(self.fmt), u64::from(self.stereo)]);
        key.extend(self.coeffs.iter().map(|&x| x as u64));
        key.push(self.queue.len() as u64);
        for b in &self.queue {
            key.extend([u64::from(b.address), u64::from(b.length), u64::from(b.looping), u64::from(b.buffer_id)]);
        }
    }

    /// True when it plays its looping buffer with nothing else queued.
    pub fn in_loop(&self) -> bool {
        !self.queue.is_empty() && self.queue.iter().all(|b| b.looping && b.played) && self.current_id == self.queue[0].buffer_id
    }

    /// True when it plays its looping buffer, or reaches one on its own.
    pub fn heads_to_loop(&self) -> bool {
        self.in_loop() || self.queue.last().is_some_and(|b| b.looping)
    }

    /// Output sample from which it plays its looping buffer.
    pub fn loop_since(&self) -> Option<i64> {
        self.starts.first().copied()
    }

    /// First output sample from t before upto where the looping buffer started, or None.
    pub fn first_start(&self, t: i64, upto: i64) -> Option<i64> {
        first_logged(&self.starts, t, upto)
    }

    /// Output sample nearest t within tol before upto where the looping buffer started, or None.
    pub fn nearest_start(&self, t: i64, tol: f64, upto: i64) -> Option<i64> {
        nearest_logged(&self.starts, t, tol, upto)
    }

    /// Applies the changed parts of the configuration block c, then clears its dirty word.
    fn parse(&mut self, c: &mut [u8], coeffs: &[u8]) {
        let dirty = u32_at(c, 0);
        if dirty == 0 {
            return;
        }
        if dirty & (1 << 29) != 0 {
            *self = Source::new();
            self.fresh = true;
        }
        if dirty & (1 << 4) != 0 {
            self.queue.clear(); // partial reset: the queue is dropped
            self.fresh = true;
        }
        if dirty & (1 << 16) != 0 {
            self.enabled = c[160] != 0;
        }
        if dirty & (1 << 28) != 0 {
            self.sync_count = u16_at(c, 162);
        }
        if dirty & (1 << 18) != 0 {
            self.rate = f32_at(c, 52);
        }
        if dirty & (1 << 2) != 0 {
            for (k, v) in self.coeffs.iter_mut().enumerate() {
                *v = i16_at(coeffs, 2 * k);
            }
        }
        for k in 0..3 {
            if dirty & (1 << (25 + k)) != 0 {
                for i in 0..4 {
                    self.gain[k][i] = f32_at(c, 4 + 16 * k + 4 * i);
                }
            }
        }
        if dirty & (1 << 22) != 0 {
            let fe = u16_at(c, 58);
            self.simple = fe & 1 != 0;
            self.biquad = fe & 2 != 0;
            if !self.simple {
                self.simple_b0 = 1 << 15;
                self.simple_a1 = 0;
                self.simple_y = [0, 0];
            }
            if !self.biquad {
                self.bq = [1 << 14, 0, 0, 0, 0];
                self.bq_x1 = [0, 0];
                self.bq_x2 = [0, 0];
                self.bq_y1 = [0, 0];
                self.bq_y2 = [0, 0];
            }
        }
        if dirty & (1 << 23) != 0 {
            self.simple_b0 = i16_at(c, 60);
            self.simple_a1 = i16_at(c, 62);
        }
        if dirty & (1 << 24) != 0 {
            let (a2, a1, b2, b1, b0) = (i16_at(c, 64), i16_at(c, 66), i16_at(c, 68), i16_at(c, 70), i16_at(c, 72));
            self.bq = [b0, b1, b2, a1, a2];
        }
        if dirty & (1 << 17) != 0 {
            self.interpolation = c[56];
            self.poly = usize::from(c[57].min(2)); // the polyphase filter the application picked
        }
        let flags1 = u16_at(c, 180);
        if dirty & ((1 << 0) | (1 << 30)) != 0 {
            self.fmt = (flags1 >> 2) & 3;
        }
        if dirty & ((1 << 1) | (1 << 30)) != 0 {
            self.stereo = flags1 & 3 == 2;
        }
        let play_position = if dirty & (1 << 21) != 0 { u32_dsp(c, 164) } else { 0 };
        if dirty & ((1 << 30) | (1 << 19)) != 0 {
            self.fresh = true;
        }
        if dirty & (1 << 30) != 0 {
            // embedded buffer
            let flags2 = u16_at(c, 188);
            self.queue.push(Buffer {
                address: u32_dsp(c, 172),
                length: u32_dsp(c, 176),
                adpcm_yn: (i16_at(c, 184), i16_at(c, 186)),
                adpcm_dirty: flags2 & 1 != 0,
                looping: flags2 & 2 != 0,
                buffer_id: u16_at(c, 190),
                stereo: self.stereo,
                fmt: self.fmt,
                from_queue: false,
                play_position,
                played: false,
            });
        }
        if dirty & (1 << 19) != 0 {
            // buffer queue
            let mask = u16_at(c, 74);
            for i in 0..4 {
                if mask & (1 << i) != 0 {
                    let o = 76 + 20 * i;
                    self.queue.push(Buffer {
                        address: u32_dsp(c, o),
                        length: u32_dsp(c, o + 4),
                        adpcm_yn: (i16_at(c, o + 10), i16_at(c, o + 12)),
                        adpcm_dirty: c[o + 14] != 0,
                        looping: c[o + 15] != 0,
                        buffer_id: u16_at(c, o + 16),
                        stereo: self.stereo,
                        fmt: self.fmt,
                        from_queue: true,
                        play_position: 0,
                        played: false,
                    });
                }
            }
            c[74..76].copy_from_slice(&[0, 0]);
        }
        self.queue.sort_by_key(|b| b.buffer_id);
        c[0..4].copy_from_slice(&[0; 4]);
    }

    /// Returns the stereo samples of buffer b, decoded from its format.
    fn decode(&mut self, mem: &mut Mem, b: &Buffer) -> CpuResult<Vec<Pair>> {
        let n = b.length as usize;
        let size = if b.fmt == 2 { n.div_ceil(14) * 8 } else { n * if b.fmt == 1 { 2 } else { 1 } * if b.stereo { 2 } else { 1 } };
        let data = physical(mem, b.address, size)?;
        let mut out = Vec::with_capacity(n);
        if b.fmt == 1 {
            for i in 0..n {
                if b.stereo {
                    out.push((i16_at(&data, 4 * i), i16_at(&data, 4 * i + 2)));
                } else {
                    let x = i16_at(&data, 2 * i);
                    out.push((x, x));
                }
            }
            return Ok(out);
        }
        if b.fmt == 0 {
            for i in 0..n {
                if b.stereo {
                    out.push((i64::from(data[2 * i] as i8) << 8, i64::from(data[2 * i + 1] as i8) << 8));
                } else {
                    let x = i64::from(data[i] as i8) << 8;
                    out.push((x, x));
                }
            }
            return Ok(out);
        }
        // 8-byte frames: a header and 14 nibbles
        let (mut yn1, mut yn2) = (self.yn1, self.yn2);
        for f in 0..n.div_ceil(14) {
            let head = data[8 * f];
            let scale = 1i64 << (head & 0xF);
            let idx = usize::from((head >> 4) & 7);
            let (c1, c2) = (self.coeffs[2 * idx], self.coeffs[2 * idx + 1]);
            for k in 0..14 {
                if out.len() >= n {
                    break;
                }
                let byte = data[8 * f + 1 + k / 2];
                let nib = NIBBLES[usize::from(if k % 2 == 0 { byte >> 4 } else { byte & 0xF })];
                let val = ((nib * scale) << 11) + 0x400 + c1 * yn1 + c2 * yn2;
                let val = clamp16(val >> 11);
                yn2 = yn1;
                yn1 = val;
                out.push((val, val));
            }
        }
        self.yn1 = yn1;
        self.yn2 = yn2;
        Ok(out)
    }

    /// Makes the next queued buffer the current one, and returns false when the queue is empty.
    fn dequeue(&mut self, mem: &mut Mem) -> CpuResult<bool> {
        if self.queue.is_empty() {
            return Ok(false);
        }
        let mut b = self.queue.remove(0);
        if b.adpcm_dirty {
            self.yn1 = b.adpcm_yn.0;
            self.yn2 = b.adpcm_yn.1;
        }
        self.current = self.decode(mem, &b)?;
        self.wave_peak = self.current.iter().fold(0, |m, &(l, r)| m.max(l.abs()).max(r.abs()));
        self.wrapped = b.played;
        if b.looping {
            self.loop_len = b.length;
            self.starts.push((self.base + self.out_pos as u64) as i64);
        }
        self.at = 0;
        self.sample_number = if b.played { 0 } else { b.play_position };
        self.next_sample = self.sample_number;
        self.current_id = b.buffer_id;
        self.buffer_update = b.from_queue && !b.played;
        if b.looping {
            b.played = true;
            self.queue.push(b);
            self.queue.sort_by_key(|x| x.buffer_id);
        }
        self.at = (self.sample_number as usize).min(self.current.len());
        Ok(true)
    }

    /// Takes the next buffer at output position pos, or returns false when none is queued.
    fn next(&mut self, mem: &mut Mem, pos: usize) -> CpuResult<bool> {
        self.out_pos = pos;
        self.dequeue(mem)
    }

    /// Generates the next frame of samples, or disables the source when nothing is queued.
    fn generate(&mut self, mem: &mut Mem) -> CpuResult<()> {
        let mut out = vec![(0i64, 0i64); FRAME];
        if self.left() == 0 && !self.next(mem, 0)? {
            self.enabled = false;
            self.buffer_update = true;
            self.current_id = 0;
            self.frame = None;
            return Ok(());
        }
        let mut pos = 0;
        self.sample_number = self.next_sample;
        while pos < FRAME {
            if self.left() == 0 && !self.next(mem, pos)? {
                break;
            }
            pos = if self.interpolation == 0 { self.polyphase(&mut out, pos) } else { self.linear(&mut out, pos) };
        }
        self.next_sample = self.next_sample.wrapping_add(pos as u32);
        self.filter(&mut out);
        self.frame = Some(out);
        Ok(())
    }

    /// Resamples with the four-tap polyphase filter, and returns the output position.
    fn polyphase(&mut self, out: &mut [Pair], mut outi: usize) -> usize {
        let len = 3 + self.left();
        let inp = |k: usize| if k < 3 { self.hist[k] } else { self.current[self.at + k - 3] };
        let step = (self.rate.max(MIN_RATE) * SCALE as f64) as i64;
        let mut fpos = self.fposition;
        let mut i = 0usize;
        let taps = &TAPS[self.poly];
        while outi < FRAME {
            i = (fpos >> 24) as usize;
            if i + 3 >= len {
                i = len - 3;
                break;
            }
            let [w0, w1, w2, w3] = taps[(((fpos & (SCALE - 1)) * PHQ) >> 24) as usize];
            let (a, b, c, d) = (inp(i), inp(i + 1), inp(i + 2), inp(i + 3));
            let l = w0 * a.0 as f64 + w1 * b.0 as f64 + w2 * c.0 as f64 + w3 * d.0 as f64;
            let r = w0 * a.1 as f64 + w1 * b.1 as f64 + w2 * c.1 as f64 + w3 * d.1 as f64;
            out[outi] = (clamp16(l.round_ties_even() as i64), clamp16(r.round_ties_even() as i64));
            outi += 1;
            fpos += step;
        }
        let hist = [inp(i), inp(i + 1), inp(i + 2)];
        self.hist = hist;
        self.fposition = fpos - i as i64 * SCALE;
        // the rest of the input after the new history: current from i on
        self.at += i;
        outi
    }

    /// Resamples the current buffer into out from outi, linearly or as the plain sample, and returns the output position.
    fn linear(&mut self, out: &mut [Pair], mut outi: usize) -> usize {
        let len = 2 + self.left();
        let inp = |k: usize| match k {
            0 => self.xn2,
            1 => self.xn1,
            _ => self.current[self.at + k - 2],
        };
        let step = (self.rate * SCALE as f64) as i64;
        let mut fpos = self.fposition;
        let mut inputi = 0usize;
        let linear = self.interpolation != 2;
        while outi < FRAME {
            inputi = (fpos >> 24) as usize;
            if inputi + 2 >= len {
                inputi = len - 2;
                break;
            }
            let (x0, x1) = (inp(inputi), inp(inputi + 1));
            out[outi] = if linear {
                let frac = fpos & (SCALE - 1);
                let d0 = clamp16(x1.0 - x0.0);
                let d1 = clamp16(x1.1 - x0.1);
                (s16(x0.0 + tdiv(frac * d0, SCALE)), s16(x0.1 + tdiv(frac * d1, SCALE)))
            } else {
                x0
            };
            outi += 1;
            fpos += step;
        }
        let (a, b) = (inp(inputi), inp(inputi + 1));
        self.xn2 = a;
        self.xn1 = b;
        self.fposition = fpos - inputi as i64 * SCALE;
        self.at += inputi;
        outi
    }

    /// Applies the simple and biquad filters to out, when either is set.
    fn filter(&mut self, out: &mut [Pair]) {
        if !self.simple && !self.biquad {
            return;
        }
        for o in out.iter_mut() {
            let mut x = [o.0, o.1];
            if self.simple {
                let y = [0, 1].map(|k| clamp16((self.simple_b0 * x[k] + self.simple_a1 * self.simple_y[k]) >> 15));
                self.simple_y = y;
                x = y;
            }
            if self.biquad {
                let [b0, b1, b2, a1, a2] = self.bq;
                let y =
                    [0, 1].map(|k| clamp16((b0 * x[k] + b1 * self.bq_x1[k] + b2 * self.bq_x2[k] + a1 * self.bq_y1[k] + a2 * self.bq_y2[k]) >> 14));
                self.bq_x2 = self.bq_x1;
                self.bq_x1 = x;
                self.bq_y2 = self.bq_y1;
                self.bq_y1 = y;
                x = y;
            }
            *o = (x[0], x[1]);
        }
    }

    /// Returns the status block of the source, and clears its buffer update flag.
    fn status(&mut self) -> [u8; 12] {
        let mut st = [0u8; 12];
        st[0] = u8::from(self.enabled);
        st[1] = u8::from(self.buffer_update);
        st[2..4].copy_from_slice(&(self.sync_count as u16).to_le_bytes());
        st[4..6].copy_from_slice(&((self.sample_number >> 16) as u16).to_le_bytes());
        st[6..8].copy_from_slice(&(self.sample_number as u16).to_le_bytes());
        st[8..10].copy_from_slice(&(self.current_id as u16).to_le_bytes());
        self.buffer_update = false;
        st
    }
}

/// Returns size bytes of linear memory at a physical address, or zeros outside the window.
fn physical(mem: &mut Mem, address: u32, size: usize) -> CpuResult<Vec<u8>> {
    let off = address.wrapping_sub(FCRAM_PA);
    if address >= FCRAM_PA && u64::from(off) + size as u64 <= u64::from(LINEAR_SIZE) {
        return mem.read(LINEAR + off, size);
    }
    Ok(vec![0; size])
}

/// The DSP mixer with its sources, auxiliary mixes and final mix.
#[derive(Clone, Debug)]
pub struct HleDsp {
    /// Sources of the mixer.
    pub sources: Vec<Source>,
    /// Output samples played so far, interleaved stereo.
    pub pcm: Vec<i16>,
    /// Computed frame samples, not yet played out.
    pub pending: Vec<(i16, i16)>,
    pending_at: usize,
    /// Whether the mixer is on.
    pub on: bool,
    mixer_volume: [f64; 3],
    mixer_enabled: [bool; 2],
    output_format: u32,
    clipping: u32,
    /// Channel view of the mix by source: taps of each source and the ones muted, None for the plain mix.
    pub channels: Option<Channels>,
}

impl Default for HleDsp {
    fn default() -> Self {
        HleDsp {
            sources: (0..SOURCES).map(|_| Source::new()).collect(),
            pcm: Vec::new(),
            pending: Vec::new(),
            pending_at: 0,
            on: false,
            mixer_volume: [1.0; 3],
            mixer_enabled: [false; 2],
            output_format: 1,
            clipping: 1,
            channels: None,
        }
    }
}

/// Address of a DSP data word in one of the two shared regions.
pub fn word_addr(waddr: u16, region: u32) -> u32 {
    DSP_RAM + 0x4_0000 + 2 * (u32::from(waddr) + region * REGION_STRIDE)
}

impl HleDsp {
    /// Appends what the application set for the mixer to key.
    pub fn inputs(&self, key: &mut Vec<u64>) {
        key.extend(self.mixer_volume.iter().map(|&v| (v + 0.0).to_bits()));
        key.extend([u64::from(self.mixer_enabled[0]), u64::from(self.mixer_enabled[1]), u64::from(self.output_format), u64::from(self.clipping)]);
    }

    /// Returns the number of frame samples not yet played out.
    pub fn pending_len(&self) -> usize {
        self.pending.len() - self.pending_at
    }

    /// Returns the shared region written last, the one with the higher frame counter.
    fn region(&self, mem: &mut Mem) -> CpuResult<u32> {
        let c0 = mem.r16(word_addr(STRUCTURES[0], 0))?;
        let c1 = mem.r16(word_addr(STRUCTURES[0], 1))?;
        if c0 == 0xFFFF && c1 != 0xFFFE {
            return Ok(1);
        }
        if c1 == 0xFFFF && c0 != 0xFFFE {
            return Ok(0);
        }
        Ok(if c0 > c1 { 0 } else { 1 })
    }

    /// Computes one frame and queues its samples for output.
    pub fn frame(&mut self, mem: &mut Mem) -> CpuResult<()> {
        let r = self.region(mem)?;
        let w = 1 - r; // statuses and results go to the other region, which the application takes next
        let cfg = word_addr(STRUCTURES[1], r);
        let coeffs = word_addr(STRUCTURES[3], r);
        let stat = word_addr(STRUCTURES[2], w);
        let mut mixes = vec![vec![[0i64; 4]; FRAME]; 3];
        let base = (self.pcm.len() / 2 + self.pending_len()) as u64;
        for i in 0..SOURCES {
            let at = cfg + CONFIG_BYTES * i as u32;
            let mut c = mem.read(at, CONFIG_BYTES as usize)?;
            let co = mem.read(coeffs + 32 * i as u32, 32)?;
            let s = &mut self.sources[i];
            let was = s.enabled;
            s.fresh = false;
            s.parse(&mut c, &co);
            mem.write(at, &c)?;
            if s.enabled && (!was || s.fresh || s.since.is_none()) {
                s.since = Some(base);
                s.starts.clear();
            }
            s.frame = None;
            s.heard = false;
            s.base = base;
            if s.enabled {
                s.generate(mem)?;
            }
            let st = s.status();
            mem.write(stat + STATUS_BYTES * i as u32, &st)?;
        }
        if let Some(view) = self.channels.as_mut() {
            view.begin(FRAME);
        }
        for (index, s) in self.sources.iter_mut().enumerate() {
            // with a channel view, each source is mixed apart first to be tapped
            let mut alone = self.channels.as_ref().map(|_| vec![vec![[0i64; 4]; FRAME]; 3]);
            if s.enabled {
                if let Some(frame) = &s.frame {
                    let prev = s.prev_gain.unwrap_or(s.gain);
                    // products are cut to integers, a product below one is not heard
                    let gmax = s.gain.iter().chain(prev.iter()).flatten().fold(0.0f64, |m, &x| m.max(x.abs()));
                    let peak = if s.queue.iter().any(|b| !b.played) { 32768 } else { s.wave_peak };
                    s.heard = gmax * peak as f64 >= 1.0;
                    for k in 0..3 {
                        let [n0, n1, n2, n3] = s.gain[k];
                        let [p0, p1, p2, p3] = prev[k];
                        if n0 == 0.0 && n1 == 0.0 && n2 == 0.0 && n3 == 0.0 && p0 == 0.0 && p1 == 0.0 && p2 == 0.0 && p3 == 0.0 {
                            continue;
                        }
                        // the gain moves linearly from last frame's value to the new one across the frame
                        for (j, &(l, rr)) in frame.iter().enumerate() {
                            let t = (j + 1) as f64 / FRAME as f64;
                            let q = match alone.as_mut() {
                                Some(alone) => &mut alone[k][j],
                                None => &mut mixes[k][j],
                            };
                            q[0] += ((p0 + (n0 - p0) * t) * l as f64) as i64;
                            q[1] += ((p1 + (n1 - p1) * t) * rr as f64) as i64;
                            q[2] += ((p2 + (n2 - p2) * t) * l as f64) as i64;
                            q[3] += ((p3 + (n3 - p3) * t) * rr as f64) as i64;
                        }
                    }
                }
            }
            if let (Some(alone), Some(view)) = (alone, self.channels.as_mut()) {
                // the source's share of the main bus is what its scope shows
                let left: Vec<i64> = alone[0].iter().map(|q| q[0] + q[2]).collect();
                let right: Vec<i64> = alone[0].iter().map(|q| q[1] + q[3]).collect();
                if view.take(index, Owner::default(), &left, &right) {
                    for (mix, part) in mixes.iter_mut().zip(&alone) {
                        for (q, p) in mix.iter_mut().zip(part) {
                            for c in 0..4 {
                                q[c] += p[c];
                            }
                        }
                    }
                }
            }
            s.quiet = if s.enabled && !s.heard { s.quiet + 1 } else { 0 };
            s.prev_gain = if s.enabled { Some(s.gain) } else { None };
        }
        self.mixer_config(mem, r)?;
        let out = self.final_mix(mem, mixes, r, w)?;
        let mut bytes = Vec::with_capacity(4 * FRAME);
        for &(l, rr) in &out {
            bytes.extend_from_slice(&(l as i16).to_le_bytes());
            bytes.extend_from_slice(&(rr as i16).to_le_bytes());
        }
        mem.write(word_addr(STRUCTURES[6], w), &bytes)?;
        if self.pending_at > 0 {
            self.pending.drain(..self.pending_at);
            self.pending_at = 0;
        }
        self.pending.extend(out.iter().map(|&(l, rr)| (l as i16, rr as i16)));
        Ok(())
    }

    /// Applies the mixer settings that changed in region r.
    fn mixer_config(&mut self, mem: &mut Mem, r: u32) -> CpuResult<()> {
        let a = word_addr(STRUCTURES[4], r);
        let b = mem.read(a, 44)?;
        let dirty = u32_at(&b, 0);
        if dirty == 0 {
            return Ok(());
        }
        if dirty & (1 << 8) != 0 {
            self.mixer_enabled[0] = u16_at(&b, 40) != 0;
        }
        if dirty & (1 << 9) != 0 {
            self.mixer_enabled[1] = u16_at(&b, 42) != 0;
        }
        // master volume, then the return volumes of the two auxiliary buses
        for (k, bit) in [16, 24, 25].into_iter().enumerate() {
            if dirty & (1 << bit) != 0 {
                self.mixer_volume[k] = f32_at(&b, 4 + 4 * k);
            }
        }
        if dirty & (1 << 26) != 0 {
            self.output_format = u16_at(&b, 22);
        }
        if dirty & (1 << 27) != 0 {
            self.clipping = u16_at(&b, 24);
        }
        mem.w32(a, 0)
    }

    /// Mixes the source and auxiliary buses into output samples, exchanging the auxiliary mixes with the application.
    fn final_mix(&mut self, mem: &mut Mem, mut mixes: Vec<Vec<[i64; 4]>>, r: u32, w: u32) -> CpuResult<Vec<(i64, i64)>> {
        let (back_at, send_at) = (word_addr(STRUCTURES[7], r), word_addr(STRUCTURES[7], w));
        // auxiliary mixes go out to the application and come back processed a frame later
        for (k, mix) in mixes.iter_mut().enumerate().skip(1) {
            if !self.mixer_enabled[k - 1] {
                // a disabled auxiliary bus is not heard
                *mix = vec![[0; 4]; FRAME];
                continue;
            }
            let off = (k as u32 - 1) * 4 * FRAME as u32 * 4;
            let back_bytes = mem.read(back_at + off, 16 * FRAME)?;
            let mut back = vec![[0i64; 4]; FRAME];
            let mut send = vec![0u8; 16 * FRAME];
            for j in 0..FRAME {
                for ch in 0..4 {
                    let o = 4 * (ch * FRAME + j);
                    back[j][ch] = i64::from(u32_at(&back_bytes, o) as i32);
                    send[o..o + 4].copy_from_slice(&(mix[j][ch] as i32).to_le_bytes());
                }
            }
            mem.write(send_at + off, &send)?;
            *mix = back;
        }
        let mut out = vec![[0i64; 2]; FRAME];
        for (mix, &gvol) in mixes.iter().zip(&self.mixer_volume) {
            for j in 0..FRAME {
                let q = mix[j];
                let o = &mut out[j];
                if self.output_format == 0 {
                    let mono = ((gvol * q[0] as f64 + gvol * q[1] as f64 + gvol * q[2] as f64 + gvol * q[3] as f64) / 2.0) as i64;
                    o[0] += mono;
                    o[1] += mono;
                } else {
                    o[0] += (gvol * q[0] as f64 + gvol * q[2] as f64) as i64;
                    o[1] += (gvol * q[1] as f64 + gvol * q[3] as f64) as i64;
                }
            }
        }
        Ok(out.iter().map(|&[l, r]| if self.clipping == 0 { (clamp16(l), clamp16(r)) } else { (limit(l), limit(r)) }).collect())
    }

    /// Moves one computed frame sample to the output.
    pub fn play_one(&mut self) {
        if let Some(&(l, r)) = self.pending.get(self.pending_at) {
            self.pcm.push(l);
            self.pcm.push(r);
            self.pending_at += 1;
        }
    }
}
