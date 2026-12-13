//! The sound hardware: 16 channels played from the registers the driver writes.

use std::collections::HashMap;

use super::driver::Mem;
use crate::period::{loop_steps, plays_loop, wave_period, Starts};
use crate::sdat::cprims::ARM7_CLOCK;
use crate::sdat::swar::decode_adpcm;
use crate::sdat::tables::WAVEDUTYTBL;

/// Samples of one wave as the hardware reads it from memory.
pub struct Wave {
    /// Samples on a 16-bit scale.
    pub samples: Vec<i32>,
    /// Loop start in samples.
    pub loop_start: i64,
    /// Length in samples.
    pub length: i64,
}

impl Wave {
    /// Returns the wave decoded from raw memory, for format 0 8-bit, 1 16-bit, and ADPCM otherwise.
    fn new(raw: &[u8], fmt: u32, pnt: u32, len: u32) -> Wave {
        let (pnt, len) = (i64::from(pnt), i64::from(len));
        match fmt {
            0 => Wave { samples: raw.iter().map(|&b| i32::from(b as i8) << 8).collect(), loop_start: pnt * 4, length: len * 4 },
            1 => Wave {
                samples: raw.chunks_exact(2).map(|p| i32::from(i16::from_le_bytes([p[0], p[1]]))).collect(),
                loop_start: pnt * 2,
                length: len * 2,
            },
            _ => Wave { samples: decode_adpcm(raw), loop_start: if pnt > 0 { (pnt - 1) * 8 } else { 0 }, length: len * 8 },
        }
    }
}

/// Waves already decoded, by (address, format, loop start, length).
#[derive(Default)]
pub struct Waves {
    /// Decoded waves, indexed by the source of a voice.
    pub list: Vec<Wave>,
    /// Index of each wave by its key.
    by_key: HashMap<(u32, u32, u32, u32), usize>,
}

/// One hardware channel.
#[derive(Clone, Debug, Default)]
pub struct Voice {
    /// Hardware channel number.
    pub ch: usize,
    /// Volume multiplier from the control register.
    pub volume_mul: i64,
    /// Volume shift from the control register.
    pub volume_div: u32,
    /// Pan position, 0 for full left and 127 for full right.
    pub panning: i64,
    /// Duty cycle index of a square wave.
    pub wave_duty: usize,
    /// Repeat mode, 1 for a looping wave.
    pub repeat_mode: u32,
    /// Wave format, 3 for PSG and noise.
    pub format: u32,
    /// Index of the latched wave in Waves, when there is one.
    pub source: Option<usize>,
    /// Playhead in wave samples.
    pub sample_position: f64,
    /// Wave samples advanced per output sample.
    pub sample_increase: f64,
    /// Loop start of the wave.
    pub loop_start: i64,
    /// Loop length of the wave.
    pub length: i64,
    /// Loop start plus loop length.
    pub total_length: i64,
    /// Noise generator shift register state.
    pub psg_x: i32,
    /// Current PSG output level.
    pub psg_last: i32,
    /// Output sample count of the last PSG step.
    pub psg_last_count: i64,
    /// Output sample at which the loop began, when it has begun.
    pub loop_pass_sample: Option<i64>,
    /// Loop restarts since the note began.
    pub starts: Starts,
}

/// Output of one block of a channel.
pub struct Played {
    /// Left channel samples.
    pub left: Vec<i64>,
    /// Right channel samples.
    pub right: Vec<i64>,
    /// True when a one-shot wave ended within the block.
    pub stopped: bool,
}

/// Returns the little-endian word at offset at of r.
fn word(r: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([r[at], r[at + 1], r[at + 2], r[at + 3]])
}

impl Voice {
    /// Returns a silent voice on hardware channel ch.
    pub fn new(ch: usize) -> Voice {
        Voice { ch, ..Voice::default() }
    }

    /// Latches the channel's source and restarts it at output sample now.
    pub fn start(&mut self, regs: &[u8; 16], mem: &mut Mem, waves: &mut Waves, now: i64) {
        let cnt = word(regs, 0);
        let fmt = (cnt >> 29) & 3;
        self.sample_position = -3.0;
        self.loop_pass_sample = None;
        self.starts.restart(now);
        if fmt == 3 {
            self.sample_position = -1.0;
            self.psg_x = 0x7FFF;
            self.psg_last = 0;
            self.psg_last_count = 0;
            self.source = None;
            return;
        }
        let sad = word(regs, 4) & 0x07FF_FFFC;
        let pnt = u32::from(u16::from_le_bytes([regs[10], regs[11]]));
        let len = word(regs, 12) & 0x3F_FFFF;
        let key = (sad, fmt, pnt, len);
        let index = match waves.by_key.get(&key) {
            Some(&i) => i,
            None => {
                let raw = mem.read(sad, ((pnt + len) * 4) as usize).unwrap_or_default();
                waves.list.push(Wave::new(&raw, fmt, pnt, len));
                waves.by_key.insert(key, waves.list.len() - 1);
                waves.list.len() - 1
            }
        };
        let w = &waves.list[index];
        self.source = Some(index);
        self.loop_start = w.loop_start;
        self.length = w.length;
        self.total_length = w.loop_start + w.length;
    }

    /// Output samples of its loop, 0 when it has none.
    pub fn period(&self) -> f64 {
        wave_period(self.format, self.repeat_mode, self.length, self.sample_increase, self.ch)
    }

    /// True when what it plays from here starts over and over.
    pub fn in_loop(&self) -> bool {
        plays_loop(self.format, self.repeat_mode, self.length, self.ch, self.loop_pass_sample.is_some())
    }

    /// True when it plays its loop, or has one its playhead reaches by itself.
    pub fn heads_to_loop(&self) -> bool {
        self.in_loop() || self.period() > 0.0
    }

    /// Output sample from which it plays its loop.
    pub fn loop_since(&self) -> Option<i64> {
        if self.format == 3 {
            self.starts.since
        } else {
            self.loop_pass_sample
        }
    }

    /// Returns true when the channel is a noise generator.
    fn noise(&self) -> bool {
        self.format == 3 && self.ch >= 14
    }

    /// Returns the first start from t up to upto, or None when there is none.
    pub fn first_start(&self, t: i64, upto: i64) -> Option<i64> {
        self.starts.first(t, upto, self.noise())
    }

    /// Returns the start nearest to t within tol, searching up to upto, or None when there is none.
    pub fn nearest_start(&self, t: i64, tol: f64, upto: i64) -> Option<i64> {
        self.starts.nearest(t, tol, upto, self.noise())
    }

    /// Sets this frame's control and timer registers.
    pub fn apply(&mut self, regs: &[u8], rate: f64) {
        let cnt = word(regs, 0);
        self.volume_mul = i64::from(cnt & 0x7F);
        self.volume_div = (cnt >> 8) & 3;
        self.panning = i64::from((cnt >> 16) & 0x7F);
        self.wave_duty = ((cnt >> 24) & 7) as usize;
        self.repeat_mode = (cnt >> 27) & 3;
        self.format = (cnt >> 29) & 3;
        let tmr = u32::from(u16::from_le_bytes([regs[8], regs[9]]));
        self.sample_increase = (ARM7_CLOCK / (rate * 2.0)) / f64::from(0x1_0000 - tmr);
    }

    /// Advances n output samples and returns them, or None when the channel has no sample rate.
    pub fn block(&mut self, n: usize, produce: bool, waves: &Waves, now_sample: i64) -> Option<Played> {
        let inc = self.sample_increase;
        let pos0 = self.sample_position;
        if inc <= 0.0 {
            return None;
        }
        let positions: Vec<f64> = (0..n).map(|k| pos0 + inc * k as f64).collect();
        let mut samples = vec![0i64; n];
        let mut stopped = false;
        let steps = loop_steps(self.format, self.repeat_mode, self.total_length, self.length, self.ch, pos0);
        self.starts.log(steps, pos0, inc, n, now_sample, self.noise());
        if self.format != 3 {
            let total_len = self.total_length;
            let loop_start = self.loop_start;
            let loop_len = self.length;
            if produce {
                let data: &[i32] = self.source.map(|i| waves.list[i].samples.as_slice()).unwrap_or(&[]);
                let hi = data.len() as i64 - 1;
                for (k, &position) in positions.iter().enumerate() {
                    let fpos = position.floor();
                    let mut idx0 = fpos as i64;
                    let mut valid = idx0 >= 0;
                    let idx1;
                    if self.repeat_mode == 1 && loop_len > 0 {
                        if idx0 >= total_len {
                            idx0 = loop_start + (idx0 - loop_start).rem_euclid(loop_len);
                        }
                        let mut one = idx0 + 1;
                        if one >= total_len {
                            one = loop_start + (one - loop_start).rem_euclid(loop_len);
                        }
                        idx1 = one;
                    } else {
                        valid &= idx0 < total_len;
                        idx1 = (idx0 + 1).min(total_len - 1);
                    }
                    let d0 = i64::from(*data.get(idx0.clamp(0, hi.max(0)) as usize).unwrap_or(&0));
                    let d1 = i64::from(*data.get(idx1.clamp(0, hi.max(0)) as usize).unwrap_or(&0));
                    let frac = position - fpos;
                    let value = (d0 as f64 + frac * (d1 - d0) as f64) as i64;
                    samples[k] = if valid { value } else { 0 };
                }
            }
            if self.repeat_mode == 1 && self.loop_pass_sample.is_none() && pos0 + inc * n as f64 > loop_start as f64 {
                let k0 = if pos0 >= loop_start as f64 { 0 } else { ((loop_start as f64 - pos0) / inc).ceil() as i64 };
                if k0 < n as i64 {
                    self.loop_pass_sample = Some(now_sample + k0);
                }
            }
            let mut new_pos = pos0 + inc * n as f64;
            if self.repeat_mode == 1 && loop_len > 0 {
                while new_pos >= total_len as f64 {
                    new_pos -= loop_len as f64;
                }
            }
            self.sample_position = new_pos;
            if self.repeat_mode != 1 && new_pos >= total_len as f64 {
                stopped = true;
            }
        } else if self.ch < 8 {
            self.sample_position = pos0 + inc * n as f64;
        } else if self.ch < 14 {
            if produce {
                for (k, &position) in positions.iter().enumerate() {
                    let idx = position.floor() as i64;
                    samples[k] = if idx < 0 { 0 } else { i64::from(WAVEDUTYTBL[self.wave_duty * 8 + (idx & 7) as usize]) };
                }
            }
            self.sample_position = pos0 + inc * n as f64;
        } else {
            for (k, &position) in positions.iter().enumerate() {
                let cur = position.floor() as i64;
                if cur < 0 {
                    continue;
                }
                if self.psg_last_count != cur {
                    for _ in 0..(cur - self.psg_last_count) {
                        if self.psg_x & 1 != 0 {
                            self.psg_x = (self.psg_x >> 1) ^ 0x6000;
                            self.psg_last = -0x7FFF;
                        } else {
                            self.psg_x >>= 1;
                            self.psg_last = 0x7FFF;
                        }
                    }
                    self.psg_last_count = cur;
                }
                samples[k] = i64::from(self.psg_last);
            }
            self.sample_position = pos0 + inc * n as f64;
        }
        if !produce {
            return Some(Played { left: Vec::new(), right: Vec::new(), stopped });
        }
        let shift = if self.volume_div == 3 { 4 } else { self.volume_div };
        if self.volume_mul != 127 {
            for s in samples.iter_mut() {
                *s = (*s * self.volume_mul) >> 7;
            }
        }
        for s in samples.iter_mut() {
            *s >>= shift;
        }
        let pan = self.panning;
        let left: Vec<i64> = match pan {
            0 => samples.clone(),
            127 => vec![0; n],
            _ => samples.iter().map(|s| (s * (127 - pan)) >> 7).collect(),
        };
        let right: Vec<i64> = match pan {
            0 => vec![0; n],
            127 => samples,
            _ => samples.iter().map(|s| (s * pan) >> 7).collect(),
        };
        Some(Played { left, right, stopped })
    }
}
