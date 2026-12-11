//! Envelope phase table and the sounding voice of one note.

use std::sync::Arc;

use super::env::env_ms;
use super::swdl::{Sample, Split};

/// Envelope knots of one note: their times in samples, their levels and the release length.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    pub times: Vec<f64>,
    pub levels: Vec<f32>,
    pub release_samples: i64,
}

/// Returns the duration of one envelope parameter in samples at the output rate.
fn duration(param: u8, mult: u8, out_rate: u32) -> i64 {
    let samples = env_ms(param, mult) as f64 * out_rate as f64 / 1000.0;
    (samples as i64).max(1)
}

/// Returns the level of a 0..127 envelope byte, clamped to the unit range.
fn level(value: i8) -> f32 {
    (((value & 0x7F) as f64) / 127.0).clamp(0.0, 1.0) as f32
}

impl Envelope {
    /// Builds the phase table of one note from its split's envelope fields.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        env_on: bool,
        env_mult: u8,
        atk_vol: i8,
        attack: i8,
        decay: i8,
        sustain: i8,
        hold: i8,
        decay2: i8,
        release: i8,
        out_rate: u32,
    ) -> Envelope {
        if !env_on {
            let fade = (0.004 * out_rate as f64) as i64;
            return Envelope {
                times: vec![0.0, fade.max(1) as f64],
                levels: vec![0.0, 1.0],
                release_samples: ((0.08 * out_rate as f64) as i64).max(1),
            };
        }
        let a = duration(attack as u8, env_mult, out_rate);
        let h = duration(hold as u8, env_mult, out_rate);
        let d = duration(decay as u8, env_mult, out_rate);
        let attack_level = level(atk_vol);
        let sustain_level = level(sustain);
        let mut times = vec![0.0, a as f64, (a + h) as f64, (a + h + d) as f64];
        let mut levels = vec![attack_level, 1.0, 1.0, sustain_level];
        if (decay2 & 0x7F) < 0x7F {
            times.push((a + h + d + duration(decay2 as u8, env_mult, out_rate)) as f64);
            levels.push(0.0);
        } else {
            times.push(times[times.len() - 1] + 1.0);
            levels.push(sustain_level);
        }
        Envelope { times, levels, release_samples: duration(release as u8, env_mult, out_rate) }
    }

    /// Returns the level at one sample position, resolving duplicate knots to the last one.
    pub fn level_at(&self, position: f64) -> f32 {
        interp(position, &self.times, &self.levels)
    }
}

/// Linear interpolation over a rising knot table, clamped outside the range.
pub fn interp(x: f64, times: &[f64], levels: &[f32]) -> f32 {
    if times.is_empty() {
        return 0.0;
    }
    if x < times[0] {
        return levels[0];
    }
    let mut j = 0usize;
    while j + 1 < times.len() && times[j + 1] <= x {
        j += 1;
    }
    if j + 1 >= times.len() {
        return levels[levels.len() - 1];
    }
    let span = times[j + 1] - times[j];
    if span <= 0.0 {
        return levels[j];
    }
    let slope = (levels[j + 1] as f64 - levels[j] as f64) / span;
    (levels[j] as f64 + slope * (x - times[j])) as f32
}

/// One sounding note: a sample read at a stepped position, shaped by its envelope.
#[derive(Debug, Clone)]
pub struct Voice {
    pcm: Arc<[f32]>,
    looping: bool,
    loop_beg: f64,
    loop_end: f64,
    rate_ratio: f64,
    semitones: f64,
    step: f64,
    pub bend_range: u8,
    pos: f64,
    amp2: f64,
    pan_l: f64,
    pan_r: f64,
    env: Envelope,
    epos: i64,
    rel_at: Option<i64>,
    rel_level: f32,
    pub tid: i8,
    pub id: u32,
    pub dead: bool,
}

impl Voice {
    /// Builds a voice for a decoded sample at the given split and amplitude.
    pub fn new(pcm: &[i16], sample: &Sample, split: &Split, semitones: f64, amp: f64, pan: i8, out_rate: u32, id: u32) -> Voice {
        let pcm: Arc<[f32]> = pcm.iter().map(|&value| value as f32).collect();
        Voice::with_pcm(pcm, sample, split, semitones, amp, pan, out_rate, id)
    }

    /// Builds a voice over samples already converted to float, shared between notes.
    #[allow(clippy::too_many_arguments)]
    pub fn with_pcm(pcm: Arc<[f32]>, sample: &Sample, split: &Split, semitones: f64, amp: f64, pan: i8, out_rate: u32, id: u32) -> Voice {
        let looping = sample.loop_enabled && sample.loop_len > 0;
        let rate_ratio = sample.sample_rate as f64 / out_rate as f64;
        let step = rate_ratio * (2.0f64).powf(semitones / 12.0);
        Voice {
            pcm,
            looping,
            loop_beg: sample.loop_beg as f64,
            loop_end: (sample.loop_beg + sample.loop_len) as f64,
            rate_ratio,
            semitones,
            step,
            bend_range: 0,
            pos: 0.0,
            amp2: amp * amp,
            pan_l: (127 - pan as i32) as f64 / 128.0,
            pan_r: pan as f64 / 128.0,
            env: Envelope::build(
                split.env_on,
                split.env_mult,
                split.atk_vol,
                split.attack,
                split.decay,
                split.sustain,
                split.hold,
                split.decay2,
                split.release,
                out_rate,
            ),
            epos: 0,
            rel_at: None,
            rel_level: 0.0,
            tid: -1,
            id,
            dead: false,
        }
    }

    /// Offsets the pitch by a signed amount of semitones.
    pub fn set_bend(&mut self, semitones: f64) {
        self.step = self.rate_ratio * (2.0f64).powf((self.semitones + semitones) / 12.0);
    }

    /// Starts the release stage from the level reached so far.
    pub fn release(&mut self) {
        if self.rel_at.is_none() {
            self.rel_at = Some(self.epos);
            self.rel_level = self.env.level_at(self.epos as f64);
        }
    }

    /// Mixes this voice into a stereo block, advancing its position and envelope.
    pub fn render(&mut self, n: usize, buf: &mut [[f32; 2]]) {
        if self.dead || n == 0 {
            return;
        }
        let last_index = self.pcm.len().saturating_sub(2);
        let mut positions = Vec::with_capacity(n);
        for i in 0..n {
            positions.push(self.pos + self.step * i as f64);
        }
        let last = positions[n - 1] + self.step;
        let mut alive = n;
        if self.looping {
            let span = self.loop_end - self.loop_beg;
            for position in positions.iter_mut() {
                if *position >= self.loop_end {
                    *position = self.loop_beg + (*position - self.loop_beg).rem_euclid(span);
                }
            }
        } else {
            let end_limit = (self.pcm.len() as f64) - 1.0;
            alive = positions.iter().filter(|&&p| p < end_limit).count();
            positions.truncate(alive);
        }
        if positions.is_empty() {
            self.dead = true;
            return;
        }
        let release_at = self.rel_at;
        for (i, position) in positions.iter().enumerate() {
            let index = (*position as i64).clamp(0, last_index as i64) as usize;
            let frac = *position - index as f64;
            let sample = self.pcm[index] as f64 * (1.0 - frac) + self.pcm[index + 1] as f64 * frac;
            let gain: f64 = match release_at {
                None => {
                    let env = self.env.level_at((self.epos + i as i64) as f64);
                    ((self.amp2 as f32) * (env * env)) as f64
                }
                Some(at) => {
                    let fade = (1.0 - ((self.epos + i as i64 - at) as f64) / (self.env.release_samples as f64)).clamp(0.0, 1.0);
                    let env = self.rel_level as f64 * fade;
                    self.amp2 * (env * env)
                }
            };
            let mixed = sample * gain;
            buf[i][0] = (buf[i][0] as f64 + mixed * self.pan_l) as f32;
            buf[i][1] = (buf[i][1] as f64 + mixed * self.pan_r) as f32;
        }
        self.epos += n as i64;
        self.pos = last;
        if let Some(at) = self.rel_at {
            if self.epos - at >= self.env.release_samples {
                self.dead = true;
            }
        }
        if !self.looping && alive < n {
            self.dead = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 32728;

    #[test]
    fn full_envelope_matches_the_reference_table() {
        let env = Envelope::build(true, 1, 127, 40, 20, 90, 10, 127, 30, RATE);
        assert_eq!(env.times, vec![0.0, 2618.0, 2945.0, 3599.0, 3600.0]);
        assert_eq!(env.levels[0], 1.0);
        assert!((env.levels[3] - 0.708661).abs() < 1e-6);
        assert_eq!(env.release_samples, 981);
    }

    #[test]
    fn a_split_without_envelope_fades_in_four_milliseconds() {
        let env = Envelope::build(false, 0, 0, 0, 0, 0, 0, 0, 0, RATE);
        assert_eq!(env.times, vec![0.0, 130.0]);
        assert_eq!(env.levels, vec![0.0, 1.0]);
        assert_eq!(env.release_samples, 2618);
    }

    #[test]
    fn a_finite_decay2_falls_to_zero() {
        let env = Envelope::build(true, 1, 100, 10, 10, 60, 5, 40, 20, RATE);
        assert_eq!(env.times, vec![0.0, 327.0, 490.0, 817.0, 3435.0]);
        assert_eq!(env.levels[4], 0.0);
        assert!((env.levels[0] - 0.787402).abs() < 1e-6);
        assert_eq!(env.release_samples, 654);
    }

    #[test]
    fn an_infinite_decay2_holds_the_sustain_level() {
        let env = Envelope::build(true, 1, 64, 0, 30, 50, 0, 127, 100, RATE);
        assert_eq!(env.times, vec![0.0, 1.0, 2.0, 983.0, 984.0]);
        assert!((env.levels[4] - 0.393701).abs() < 1e-6);
        assert_eq!(env.release_samples, 120766);
    }

    #[test]
    fn interpolation_clamps_outside_the_knots() {
        let times = vec![0.0, 48.0, 100.0];
        let levels = vec![0.5f32, 1.0, 0.2];
        assert_eq!(interp(-5.0, &times, &levels), 0.5);
        assert_eq!(interp(500.0, &times, &levels), 0.2);
        assert_eq!(interp(48.0, &times, &levels), 1.0);
    }

    #[test]
    fn duplicate_knots_take_the_last_value() {
        let times = vec![0.0, 0.0, 48.0, 100.0];
        let levels = vec![0.5f32, 1.0, 1.0, 0.2];
        assert_eq!(interp(0.0, &times, &levels), 1.0);
        assert_eq!(interp(1.0, &times, &levels), 1.0);
        let mid = interp(99.999, &times, &levels);
        assert!((mid - 0.200015).abs() < 1e-6, "{mid}");
    }

    #[rustfmt::skip]
    const REFERENCE_NO_ENV: [u32; 12] =
        [0x00000000, 0x3be945de, 0xbd5ea8b5, 0x3e32e9bd, 0xbec96e61, 0x3f3a5851,
         0xbf980bec, 0x3fe3392c, 0xc01ef9ba, 0x40533dcd, 0xc08684eb, 0x40a53fc2];

    #[rustfmt::skip]
    const PCM: [i16; 20] = [
        0, 1000, -2000, 3000, -4000, 5000, -6000, 7000, -8000, 9000,
        -10000, 11000, -12000, 13000, -14000, 15000, -16000, 17000, -18000, 19000,
    ];

    fn sample() -> Sample {
        Sample {
            id: 1,
            format: 0x100,
            root_key: 60,
            fine_tune: 0,
            coarse_tune: 0,
            volume: 127,
            pan: 64,
            loop_enabled: false,
            sample_rate: 32000,
            loop_beg: 0,
            loop_len: 0,
            raw_pos: 0,
            raw_len: 0,
        }
    }

    fn split(env_on: bool) -> Split {
        Split {
            sample_id: 1,
            bend_range: 0,
            low_key: 0,
            high_key: 127,
            low_vel: 0,
            high_vel: 127,
            fine_tune: 0,
            coarse_tune: 0,
            root_key: 60,
            volume: 127,
            pan: 64,
            env_on,
            env_mult: 0,
            atk_vol: 0,
            attack: 0,
            decay: 0,
            sustain: 0,
            hold: 0,
            decay2: 0,
            release: 0,
        }
    }

    #[test]
    fn one_voice_matches_the_reference_frames() {
        let mut voice = Voice::new(&PCM, &sample(), &split(false), 0.0, 0.5, 64, RATE, 1);
        let mut buf = vec![[0f32; 2]; 12];
        voice.render(12, &mut buf);
        for (i, expected) in REFERENCE_NO_ENV.iter().enumerate() {
            assert_eq!(buf[i][0].to_bits(), *expected, "frame {i} left");
        }
    }

    #[rustfmt::skip]
    const REFERENCE_ENV: [u32; 12] =
        [0x00000000, 0x42f09ea2, 0xc365abe5, 0x43a40ade, 0xc3cfc66b, 0x43f6089a,
         0xc40b68b5, 0x4419106e, 0xc423fb78, 0x442c29d2, 0xc4319b7d, 0x44345079];

    #[rustfmt::skip]
    const REFERENCE_PITCH: [u32; 12] =
        [0x00000000, 0x3af61e3a, 0xbbb3219a, 0xbc62149d, 0x3ddf8a0e, 0xbeb99778,
         0x3f626592, 0xbf819ec7, 0x3f4410bc, 0xbd91ba49, 0xbfa1438e, 0x405c6e5a];

    #[test]
    fn envelope_voice_matches_the_reference_frames() {
        let mut voice_split = split(true);
        voice_split.env_mult = 1;
        voice_split.atk_vol = 127;
        voice_split.attack = 10;
        voice_split.decay = 10;
        voice_split.sustain = 64;
        voice_split.hold = 5;
        voice_split.decay2 = 127;
        voice_split.release = 20;
        let mut voice = Voice::new(&PCM, &sample(), &voice_split, 0.0, 0.5, 64, RATE, 1);
        let mut buf = vec![[0f32; 2]; 12];
        voice.render(12, &mut buf);
        for (i, expected) in REFERENCE_ENV.iter().enumerate() {
            assert_eq!(buf[i][0].to_bits(), *expected, "frame {i} left");
        }
    }

    #[rustfmt::skip]
    const REFERENCE_SUM_RIGHT: [u32; 12] =
        [0x00000000, 0x41fded5d, 0xc1b936f2, 0xc1cdde9e, 0x42e5c7b6, 0xc3744cad,
         0x43cef9e4, 0xc3adbaeb, 0x4347b783, 0xc137e3c5, 0xc359306d, 0x43f32670];

    #[test]
    fn two_voices_accumulate() {
        let mut buf = vec![[0f32; 2]; 12];
        let mut first = Voice::new(&PCM, &sample(), &split(false), 0.0, 0.5, 64, RATE, 1);
        first.render(12, &mut buf);
        let mut second_split = split(true);
        second_split.env_mult = 1;
        second_split.atk_vol = 127;
        second_split.attack = 10;
        second_split.decay = 10;
        second_split.sustain = 64;
        second_split.hold = 5;
        second_split.decay2 = 127;
        second_split.release = 20;
        let mut second = Voice::new(&PCM, &sample(), &second_split, 3.0, 0.25, 127, RATE, 2);
        second.render(12, &mut buf);
        for (i, expected) in REFERENCE_SUM_RIGHT.iter().enumerate() {
            assert_eq!(buf[i][1].to_bits(), *expected, "frame {i} right");
        }
    }

    #[rustfmt::skip]
    const REFERENCE_LOOP: [u32; 64] = [
        0x00000000, 0x3ca60831, 0x3e246862, 0x3f086cc5, 0x3f9df859, 0x4015ab86, 0x40791f48,
        0x40bd16c7, 0x4105d94d, 0x413338e1, 0x41651139, 0x418c9c08, 0x41a67c1f, 0x41be97c8,
        0x41d32c9d, 0x41e25fce, 0x41ea4b9a, 0x41e91444, 0x41dd0136, 0x41c48d75, 0x419e80c9,
        0x4153f491, 0x409a4a39, 0xc0ae745c, 0xc18bf978, 0xc1f947e8, 0xc238dcbf, 0xc279763c,
        0xc29e78a6, 0xc2c0c81f, 0xc2e2af33, 0xc3018cc8, 0xc3107101, 0xc31d6cd9, 0xc327e7bf,
        0xc32f4e83, 0xc333141c, 0xc332bce2, 0xc32ddb9b, 0xc32418fa, 0xc3153c90, 0x435fc70e,
        0x43770406, 0x438552ac, 0x438ced4e, 0x4391ebb4, 0x4393e6dd, 0x43929cd1, 0x438dd2d1,
        0x43855b8c, 0x43723fa2, 0x435240f6, 0x432ae749, 0x42f92c15, 0x428fab60, 0x41575660,
        0xc2466d40, 0xc2e87a69, 0xc33920b5, 0xc37edc62, 0xc3a1f22e, 0xc3c34ad0, 0xc3e2a460,
        0xc3ff2934,
    ];

    fn looping_pcm() -> Vec<i16> {
        (0..64).map(|i| (20000.0 * (i as f64 / 7.0).sin()).round() as i16).collect()
    }

    #[test]
    fn looping_voice_matches_the_reference_frames() {
        let pcm = looping_pcm();
        let mut looped = sample();
        looped.loop_enabled = true;
        looped.loop_beg = 8;
        looped.loop_len = 32;
        let mut voice = Voice::new(&pcm, &looped, &split(false), 0.0, 0.5, 64, RATE, 1);
        let mut buf = vec![[0f32; 2]; 64];
        voice.render(64, &mut buf);
        for (i, expected) in REFERENCE_LOOP.iter().enumerate() {
            assert_eq!(buf[i][0].to_bits(), *expected, "frame {i} left");
        }
    }

    #[rustfmt::skip]
    const REFERENCE_RELEASE: [u32; 16] = [
        0x43835d0b, 0x43217c26, 0x4258c243, 0xc25c35b0, 0xc32215b1, 0xc3836a52, 0xc3b0bea7,
        0xc3d74dda, 0xc3f5a1e7, 0xc4054aed, 0xc40aad20, 0xc40ac7e3, 0xc40598d7, 0xc3f66f18,
        0xc3d85824, 0xc3b2159c,
    ];

    #[test]
    fn released_voice_matches_the_reference_frames() {
        let pcm: Vec<i16> = (0..64).map(|i| (18000.0 * (i as f64 / 5.0).sin()).round() as i16).collect();
        let mut looped = sample();
        looped.loop_enabled = true;
        looped.loop_beg = 4;
        looped.loop_len = 40;
        let mut voice_split = split(true);
        voice_split.env_mult = 1;
        voice_split.atk_vol = 127;
        voice_split.attack = 10;
        voice_split.decay = 10;
        voice_split.sustain = 64;
        voice_split.hold = 5;
        voice_split.decay2 = 127;
        voice_split.release = 40;
        let mut voice = Voice::new(&pcm, &looped, &voice_split, 0.0, 0.5, 64, RATE, 1);
        let mut head = vec![[0f32; 2]; 3000];
        voice.render(3000, &mut head);
        voice.release();
        let mut tail = vec![[0f32; 2]; 16];
        voice.render(16, &mut tail);
        for (i, expected) in REFERENCE_RELEASE.iter().enumerate() {
            assert_eq!(tail[i][0].to_bits(), *expected, "frame {i} left");
        }
    }

    #[test]
    fn transposed_voice_matches_the_reference_frames() {
        let mut voice = Voice::new(&PCM, &sample(), &split(false), 3.0, 0.25, 127, RATE, 1);
        let mut buf = vec![[0f32; 2]; 12];
        voice.render(12, &mut buf);
        for (i, expected) in REFERENCE_PITCH.iter().enumerate() {
            assert_eq!(buf[i][1].to_bits(), *expected, "frame {i} right");
        }
    }
}
