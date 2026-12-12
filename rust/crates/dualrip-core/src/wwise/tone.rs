//! The tone generator source plugin: oscillators, noises, frequency sweeps and envelopes, at the engine's output rate.

/// Rate the generator runs at.
pub const RATE: f64 = 32728.0;
/// Peak of the waveform tables, -0.1 dB.
const PEAK: f64 = 0.988_553_1;
/// Entries of a waveform table.
const TABLE: usize = 512;
/// Highest frequency the generator plays, below half its rate.
const MAX_FREQUENCY: f64 = 20000.0;
/// Fade in and out of a fixed tone played once, in seconds.
const FIXED_FADE: f64 = 0.005;
/// Level of the pink noise sum.
const PINK_LEVEL: f64 = 0.129_032_3;
/// Rows of the pink noise generator.
const PINK_ROWS: usize = 30;
/// Initial state of the engine's noise generator.
const NOISE_SEED: u32 = 0x56CE;
/// Weight of a random range at its middle, the value a render uses for every random parameter.
const RANDOM_MIDDLE: f64 = 0.5;

/// Settings of a tone, read from its 69-byte parameter block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneSettings {
    /// Gain in dB.
    pub gain: f64,
    /// Start frequency in Hz.
    pub start: f64,
    /// Stop frequency in Hz.
    pub stop: f64,
    /// Random range of the start frequency.
    pub start_range: (f64, f64),
    /// Whether the frequency sweeps from start to stop.
    pub sweep: bool,
    /// Sweep law: 0 linear, 1 squared upward and square root downward.
    pub sweep_law: u32,
    /// Random range of the stop frequency.
    pub stop_range: (f64, f64),
    /// Waveform: 0 sine, 1 triangle, 2 square, 3 sawtooth, 4 white noise, 5 pink noise.
    pub waveform: u32,
    /// Envelope mode: 0 fixed duration, 1 attack, decay, sustain and release.
    pub mode: u32,
    /// Duration of a fixed tone in seconds.
    pub fixed: f64,
    /// Attack in seconds.
    pub attack: f64,
    /// Decay in seconds.
    pub decay: f64,
    /// Sustain duration in seconds.
    pub sustain: f64,
    /// Sustain level in dB.
    pub sustain_level: f64,
    /// Release in seconds.
    pub release: f64,
}

impl Default for ToneSettings {
    /// Returns the settings of a tone without a parameter block.
    fn default() -> ToneSettings {
        ToneSettings {
            gain: 0.0,
            start: 440.0,
            stop: 0.0,
            start_range: (0.0, 0.0),
            sweep: false,
            sweep_law: 0,
            stop_range: (0.0, 0.0),
            waveform: 0,
            mode: 0,
            fixed: 1.0,
            attack: 0.0,
            decay: 0.0,
            sustain: 0.0,
            sustain_level: 0.0,
            release: 0.0,
        }
    }
}

impl ToneSettings {
    /// Reads a parameter block, the defaults when it is too short.
    pub fn parse(params: &[u8]) -> ToneSettings {
        if params.len() < 0x45 {
            return ToneSettings::default();
        }
        let float = |at: usize| f64::from(f32::from_le_bytes([params[at], params[at + 1], params[at + 2], params[at + 3]]));
        let word = |at: usize| u32::from_le_bytes([params[at], params[at + 1], params[at + 2], params[at + 3]]);
        ToneSettings {
            gain: float(0x00),
            start: float(0x04),
            stop: float(0x08),
            start_range: (float(0x0C), float(0x10)),
            sweep: params[0x14] != 0,
            sweep_law: word(0x15) & 0xFF,
            stop_range: (float(0x19), float(0x1D)),
            waveform: word(0x21) & 0xFF,
            mode: word(0x25) & 0xFF,
            fixed: float(0x29),
            attack: float(0x2D),
            decay: float(0x31),
            sustain: float(0x35),
            sustain_level: float(0x39),
            release: float(0x3D),
        }
    }
}

/// Returns a value of a random range at the middle.
fn middle((low, high): (f64, f64)) -> f64 {
    low + RANDOM_MIDDLE * (high - low)
}

/// Returns one waveform table, its partial sums scaled to the shared peak.
fn table(waveform: u32) -> Vec<f64> {
    let theta = |index: usize| 2.0 * std::f64::consts::PI * index as f64 / TABLE as f64;
    (0..TABLE)
        .map(|index| {
            let t = theta(index);
            match waveform {
                1 => 0.822_087_7 * (1..=15).step_by(2).map(|k| (k as f64 * t).cos() / (k * k) as f64).sum::<f64>(),
                2 => 1.066_408_4 * (1..=15).step_by(2).map(|k| (k as f64 * t).sin() / k as f64).sum::<f64>(),
                3 => 0.564_004_6 * (1..=15).map(|k| (k as f64 * t).sin() / k as f64).sum::<f64>(),
                _ => PEAK * t.sin(),
            }
        })
        .collect()
}

/// A second-order low-pass section of the oversampled oscillators.
#[derive(Debug, Clone, Copy, Default)]
struct Biquad {
    /// Feed-forward and feedback coefficients.
    b0: f64,
    /// First feed-forward coefficient after b0.
    b1: f64,
    /// Second feed-forward coefficient after b0.
    b2: f64,
    /// First feedback coefficient.
    a1: f64,
    /// Second feedback coefficient.
    a2: f64,
    /// Previous inputs.
    x: (f64, f64),
    /// Previous outputs.
    y: (f64, f64),
}

impl Biquad {
    /// Returns a Butterworth low-pass section cutting at three eighths of the base rate, run at four times it.
    fn butterworth() -> Biquad {
        let cutoff = RATE * 18000.0 / 48000.0;
        let w = (std::f64::consts::PI * cutoff / (4.0 * RATE)).tan();
        let k = 1.0 / w;
        let root = std::f64::consts::SQRT_2;
        let b0 = 1.0 / (1.0 + root * k + k * k);
        Biquad { b0, b1: 2.0 * b0, b2: b0, a1: b0 * 2.0 * (1.0 - k * k), a2: b0 * (1.0 - root * k + k * k), ..Biquad::default() }
    }

    /// Filters one sample.
    fn run(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x.0 + self.b2 * self.x.1 - self.a1 * self.y.0 - self.a2 * self.y.1;
        self.x = (x, self.x.0);
        self.y = (y, self.y.0);
        y
    }
}

/// The engine's noise generator.
struct Noise {
    /// Generator state.
    state: u32,
}

impl Noise {
    /// Returns the next noise value from -1 to 1.
    fn next(&mut self) -> f64 {
        self.state = self.state.wrapping_mul(0x0BB3_8435).wrapping_add(0x3619_636B);
        f64::from(self.state as i32) / 2_147_483_648.0
    }
}

/// Envelope stages in samples with the gain change per sample of each.
struct Envelope {
    /// Length of each stage in samples: attack, decay, sustain and release.
    lengths: [usize; 4],
    /// Gain change per sample of each stage.
    slopes: [f64; 4],
    /// Gain the envelope starts at.
    start: f64,
}

impl Envelope {
    /// Returns the envelope of one pass of a tone, played once or looping.
    fn new(settings: &ToneSettings, looping: bool) -> Envelope {
        let samples = |seconds: f64| (seconds * RATE).max(0.0) as usize;
        if settings.mode == 1 {
            let level = 10f64.powf(settings.sustain_level * 0.05);
            let lengths =
                [samples(settings.attack).max(1), samples(settings.decay).max(1), samples(settings.sustain), samples(settings.release).max(1)];
            let slopes = [1.0 / lengths[0] as f64, -(1.0 - level) / lengths[1] as f64, 0.0, -level / lengths[3] as f64];
            Envelope { lengths, slopes, start: 0.0 }
        } else if looping {
            Envelope { lengths: [0, 0, samples(settings.fixed), 0], slopes: [0.0; 4], start: 1.0 }
        } else {
            let fade = samples(FIXED_FADE).max(1);
            Envelope { lengths: [fade, 0, samples(settings.fixed), fade], slopes: [1.0 / fade as f64, 0.0, 0.0, -1.0 / fade as f64], start: 0.0 }
        }
    }

    /// Returns the samples of one pass.
    fn total(&self) -> usize {
        self.lengths.iter().sum()
    }
}

/// Generates a tone played a number of times, one pass for an endless tone.
pub fn generate(settings: &ToneSettings, plays: u32) -> Vec<i16> {
    let looping = plays != 1;
    let envelope = Envelope::new(settings, looping);
    let pass = envelope.total();
    let passes = plays.max(1) as usize;
    let gain = 10f64.powf(settings.gain * 0.05);
    let nyquist = (0.5 * RATE).min(MAX_FREQUENCY);
    let first = (settings.start + middle(settings.start_range)).clamp(0.001, nyquist - 1.0);
    let last = if settings.sweep { (settings.stop + middle(settings.stop_range)).clamp(0.001, nyquist - 1.0) } else { first };
    let waves = table(settings.waveform);
    let oversampled = matches!(settings.waveform, 1..=3);
    let mut filters = [Biquad::butterworth(); 3];
    let mut noise = Noise { state: NOISE_SEED };
    let mut rows = [0.0f64; PINK_ROWS];
    let mut pink_sum = 0.0;
    let mut counter: u32 = 0;
    let mut phase = 0.0f64;
    let mut out = Vec::with_capacity(pass * passes);
    let lookup = |phase: f64| -> f64 {
        let index = phase as usize % TABLE;
        let fraction = phase - phase.floor();
        let next = waves[(index + 1) % TABLE];
        waves[index] + (next - waves[index]) * fraction
    };
    for _ in 0..passes {
        let mut level = envelope.start;
        let mut stage = 0usize;
        let mut in_stage = 0usize;
        for n in 0..pass {
            while stage < 4 && in_stage >= envelope.lengths[stage] {
                stage += 1;
                in_stage = 0;
            }
            let fraction = n as f64 / pass.max(1) as f64;
            let frequency = if !settings.sweep {
                first
            } else if settings.sweep_law == 1 && first < last {
                first + (last - first) * fraction * fraction
            } else if settings.sweep_law == 1 {
                first + (last - first) * fraction.sqrt()
            } else {
                first + (last - first) * fraction
            };
            let wave = match settings.waveform {
                4 => noise.next(),
                5 => {
                    counter = (counter + 1) & 0x3FFF_FFFF;
                    let row = (counter.trailing_zeros() as usize).min(PINK_ROWS - 1);
                    let fresh = noise.next();
                    pink_sum += fresh - rows[row];
                    rows[row] = fresh;
                    (PINK_LEVEL * (pink_sum + noise.next())).clamp(-1.0, 1.0)
                }
                _ if oversampled => {
                    let step = frequency * TABLE as f64 / (4.0 * RATE);
                    let mut value = 0.0;
                    for _ in 0..4 {
                        value = filters.iter_mut().fold(lookup(phase), |sample, filter| filter.run(sample));
                        phase = (phase + step) % TABLE as f64;
                    }
                    value
                }
                _ => {
                    let value = lookup(phase);
                    phase = (phase + frequency * TABLE as f64 / RATE) % TABLE as f64;
                    value
                }
            };
            out.push((gain * level * wave * 32767.0).clamp(-32768.0, 32767.0) as i16);
            if stage < 4 {
                level += envelope.slopes[stage];
                in_stage += 1;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fixed_tone_played_once_lasts_its_time_and_two_fades() {
        let settings = ToneSettings { fixed: 0.1, ..ToneSettings::default() };
        let samples = generate(&settings, 1);
        let fade = (FIXED_FADE * RATE) as usize;
        assert_eq!(samples.len(), (0.1 * RATE) as usize + 2 * fade);
        assert_eq!(samples[0], 0);
        let peak = samples.iter().map(|value| i32::from(*value).abs()).max().unwrap();
        assert!((32300..=32400).contains(&peak), "{peak}");
    }

    #[test]
    fn the_tables_peak_at_minus_a_tenth_of_a_decibel() {
        for waveform in 0..4 {
            let peak = table(waveform).iter().fold(0.0f64, |best, value| best.max(value.abs()));
            assert!((peak - PEAK).abs() < 1e-4, "waveform {waveform}: {peak}");
        }
    }

    #[test]
    fn the_parameter_block_reads_at_its_unaligned_offsets() {
        let mut block = vec![0u8; 0x45];
        block[0x04..0x08].copy_from_slice(&1000f32.to_le_bytes());
        block[0x21] = 2;
        block[0x29..0x2D].copy_from_slice(&0.5f32.to_le_bytes());
        let settings = ToneSettings::parse(&block);
        assert_eq!((settings.start, settings.waveform, settings.fixed), (1000.0, 2, 0.5));
        assert_eq!(ToneSettings::parse(&[]), ToneSettings::default());
    }
}
