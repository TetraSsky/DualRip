//! Mixes the voices of a Wwise plan to stereo samples.

use crate::channels::{is_muted, recording_step, Owner, Recorded};
use crate::dse::Error;
use crate::wwise::engine::{Envelope, MediaRef, Plan, Voice};
use std::collections::HashMap;

/// A decoded media file: its channels and native rate.
#[derive(Debug, Clone)]
pub struct Decoded {
    /// Samples of each channel.
    pub channels: Vec<Vec<i16>>,
    /// Native sample rate.
    pub rate: u32,
}

/// The stereo output of a plan and its loop in samples.
#[derive(Debug, Clone, Default)]
pub struct Mixed {
    /// Left channel.
    pub left: Vec<i16>,
    /// Right channel.
    pub right: Vec<i16>,
    /// Start and end of the loop in samples.
    pub loop_points: Option<(u32, u32)>,
    /// Taps of each voice over the whole mix, when muted flags were given.
    pub taps: Option<Recorded>,
}

/// Output rate of the engine's voices, the rate every render is made at.
pub const OUTPUT_RATE: u32 = 32728;
/// The output rate as a float.
const VOICE_RATE: f64 = OUTPUT_RATE as f64;
/// Filter coefficient of each twentieth of the low-pass amount, from the engine's table.
const LPF_TABLE: [f64; 22] = [
    0.0, 0.0, 14.0, 799.0, 2787.0, 5977.0, 10367.0, 16783.0, 21778.0, 25991.0, 28416.0, 30355.0, 31726.0, 32244.0, 32570.0, 32668.0, 32734.0,
    32754.0, 32760.0, 32764.0, 32765.0, 32765.0,
];

/// Returns the linear gain of a level in dB the way the engine approximates 10^(dB/20).
pub fn db_gain(db: f64) -> f64 {
    let exponent = db * 0.05;
    if exponent < -37.0 {
        return 0.0;
    }
    let bits = (1_065_353_216.0 + exponent * 27_866_352.0) as i32 as u32;
    let mantissa = f64::from(f32::from_bits((bits & 0x007F_FFFF) | 0x3F80_0000));
    let scale = f64::from(f32::from_bits(bits & 0xFF80_0000));
    scale * (0.653_043_449 + mantissa * (0.020_805_772_4 + mantissa * 0.325_189_769))
}

/// Returns a curve's value between a and b at a fraction t, by the engine's interpolation formulas.
pub fn curve(kind: u32, a: f64, b: f64, t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    let half_pi = std::f64::consts::FRAC_PI_2;
    match kind {
        0 => b + (1.0 - t).powi(3) * (a - b),
        1 => a + (t * half_pi).sin() * (b - a),
        2 => a + (t - 3.0) * t * 0.5 * (a - b),
        3 if t <= 0.5 => a + 0.5 * (std::f64::consts::PI * t).sin() * (b - a),
        3 => a + (1.0 - 0.5 * (std::f64::consts::PI - std::f64::consts::PI * t).sin()) * (b - a),
        4 => a + t * (b - a),
        5 => a + (1.0 - (std::f64::consts::PI * t).cos()) * 0.5 * (b - a),
        6 => a + (t + 1.0) * t * 0.5 * (b - a),
        7 => b + (t * half_pi).cos() * (a - b),
        8 => a + t.powi(3) * (b - a),
        _ => a,
    }
}

/// Returns the gain of an envelope at a time in milliseconds, held flat before its first point and after its last.
fn envelope_gain(envelope: &Envelope, time: f64) -> f64 {
    let time = if envelope.held { (time / crate::wwise::engine::FRAME_MS).floor() * crate::wwise::engine::FRAME_MS } else { time };
    let points = &envelope.points;
    let Some(first) = points.first() else { return 1.0 };
    if time <= first.0 {
        return first.1;
    }
    for pair in points.windows(2) {
        let (start, a, kind) = pair[0];
        let (end, b, _) = pair[1];
        if time < end {
            return if end > start { curve(kind, a, b, (time - start) / (end - start)) } else { b };
        }
    }
    points[points.len() - 1].1
}

/// Returns the front-left, front-right, rear-left and rear-right gains of the engine's constant-power quadraphonic panner.
pub fn quad_gains(pan: f64, pan_front: f64) -> [f64; 4] {
    let x = ((pan + 100.0) * 0.005).clamp(0.0, 1.0);
    let y = ((pan_front + 100.0) * 0.005).clamp(0.0, 1.0);
    [((1.0 - x) * y).sqrt(), (x * y).sqrt(), ((1.0 - x) * (1.0 - y)).sqrt(), (x * (1.0 - y)).sqrt()]
}

/// Returns the left and right gains of a voice, the four speakers folded to two.
fn pan_gains(voice: &Voice, stereo: bool) -> (f64, f64) {
    if stereo && !voice.panner {
        // each channel of a stereo file goes to its own front speaker
        return (1.0, 1.0);
    }
    let [front_left, front_right, rear_left, rear_right] = quad_gains(voice.pan, voice.pan_front);
    (front_left + rear_left, front_right + rear_right)
}

/// Returns the one-pole filter coefficient of a low-pass amount, 0 when the filter is off.
fn lpf_coefficient(amount: f64) -> f64 {
    if amount <= 0.0 {
        return 0.0;
    }
    let t = (amount.min(100.0) * 0.01 * 20.0).clamp(0.0, 20.0);
    let index = (t as usize).min(20);
    LPF_TABLE[index] + (LPF_TABLE[index + 1] - LPF_TABLE[index]) * (t - index as f64)
}

/// Highest pitch offset the engine plays, in cents either way.
const MAX_CENTS: f64 = 2400.0;

/// Returns the polyphase filter the voice uses for a resampling ratio, the sharpest for upsampling.
fn polyphase_set(ratio: f64) -> usize {
    if ratio <= 1.0 {
        2
    } else if ratio <= 4.0 / 3.0 {
        1
    } else {
        0
    }
}

/// Returns a value rounded half to even and clamped to 16 bits, as the voice stores it.
fn clamp16(value: f64) -> i64 {
    (value.round_ties_even() as i64).clamp(-32768, 32767)
}

/// Mixes the voices of a plan at the engine's output rate, asking decode for each media file once.
pub fn mix(plan: &Plan, decode: &mut dyn FnMut(&MediaRef) -> Result<Decoded, Error>, muted: Option<&[bool]>) -> Result<Mixed, Error> {
    let rate_f = VOICE_RATE;
    let total = (plan.length * rate_f / 1000.0).round().max(0.0) as usize;
    let mut left = vec![0.0f64; total];
    let mut right = vec![0.0f64; total];
    // with muted flags, each voice is mixed apart first to be tapped
    let mut recorded = muted.map(|_| Recorded::new(recording_step(OUTPUT_RATE)));
    let mut alone = (vec![0.0f64; if recorded.is_some() { total } else { 0 }], vec![0.0f64; if recorded.is_some() { total } else { 0 }]);
    let mut cache: HashMap<MediaRef, Decoded> = HashMap::new();
    for (number, voice) in plan.voices.iter().enumerate() {
        let (voice_left, voice_right) = if recorded.is_some() {
            alone.0.iter_mut().for_each(|v| *v = 0.0);
            alone.1.iter_mut().for_each(|v| *v = 0.0);
            (&mut alone.0, &mut alone.1)
        } else {
            (&mut left, &mut right)
        };
        if let std::collections::hash_map::Entry::Vacant(slot) = cache.entry(voice.media) {
            slot.insert(decode(&voice.media)?);
        }
        let media = &cache[&voice.media];
        let length = media.channels.first().map_or(0, Vec::len);
        if length == 0 || media.rate == 0 {
            continue;
        }
        let ratio = 2f64.powf(voice.cents.clamp(-MAX_CENTS, MAX_CENTS) / 1200.0);
        let step = f64::from(media.rate) * ratio / rate_f;
        let taps = &crate::lle3ds::tables::TAPS[polyphase_set(step)];
        let first = ((voice.from * rate_f / 1000.0).ceil().max(0.0) as usize).min(total);
        let last = if voice.to.is_finite() { ((voice.to * rate_f / 1000.0).ceil().max(0.0) as usize).min(total) } else { total };
        if first >= last {
            continue;
        }
        let gain = db_gain(voice.volume);
        let stereo = media.channels.len() >= 2;
        let (pan_left, pan_right) = pan_gains(voice, stereo);
        let origin = voice.origin * rate_f / 1000.0;
        // the voice starts reading where its window opens, with an empty history
        let start = ((first as f64 - origin) * step).floor() as i64;
        let coefficient = lpf_coefficient(voice.lpf) as i64;
        let mut held = [0i64; 2];
        let channels: Vec<&[i16]> = if stereo { vec![&media.channels[0], &media.channels[1]] } else { vec![&media.channels[0]] };
        for at in first..last {
            // the file repeats whole around its origin, so a window wider than the file hears it again
            let position = (at as f64 - origin) * step;
            let whole = position.floor() as i64;
            let phase = (((position - whole as f64) * 128.0) as usize).min(127);
            let weights = taps[phase];
            let mut out = [0i64; 2];
            for (slot, channel) in channels.iter().enumerate() {
                let mut sum = 0.0;
                for (tap, weight) in weights.iter().enumerate() {
                    let index = whole + tap as i64 - 3;
                    if index >= start {
                        sum += weight * f64::from(channel[index.rem_euclid(length as i64) as usize]);
                    }
                }
                out[slot] = clamp16(sum);
            }
            if !stereo {
                out[1] = out[0];
            }
            if coefficient > 0 {
                // the voice's one-pole low-pass filter in its own fixed point
                for slot in 0..2 {
                    held[slot] = ((32768 - coefficient) * out[slot] + coefficient * held[slot]) >> 15;
                    held[slot] = held[slot].clamp(-32768, 32767);
                    out[slot] = held[slot];
                }
            }
            let time = at as f64 * 1000.0 / rate_f;
            let amp = gain * voice.envelopes.iter().map(|envelope| envelope_gain(envelope, time)).product::<f64>();
            voice_left[at] += out[0] as f64 * amp * pan_left;
            voice_right[at] += out[1] as f64 * amp * pan_right;
        }
        if let (Some(recorded), Some(muted)) = (recorded.as_mut(), muted) {
            recorded.add(number, Owner::default(), &alone.0, &alone.1);
            if !is_muted(muted, number) {
                for at in 0..total {
                    left[at] += alone.0[at];
                    right[at] += alone.1[at];
                }
            }
        }
    }
    if let Some(recorded) = recorded.as_mut() {
        recorded.even();
    }
    // the mix goes through the output stage of the voice processor, its limiter softening what passes full scale
    let clip = |values: &[f64]| -> Vec<i16> { values.iter().map(|&value| crate::lle3ds::dsp::limit(value.round() as i64) as i16).collect() };
    let loop_points =
        plan.loop_region.map(|(start, end)| ((start * rate_f / 1000.0).round() as u32, ((end * rate_f / 1000.0).round() as u32).min(total as u32)));
    Ok(Mixed { left: clip(&left), right: clip(&right), loop_points, taps: recorded })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_engine_gain_follows_ten_to_the_db_over_twenty() {
        for db in [-40.0, -12.0, -6.0, 0.0, 6.0] {
            let exact = 10f64.powf(db / 20.0);
            assert!((db_gain(db) - exact).abs() / exact < 0.003, "{db} dB");
        }
        assert_eq!(db_gain(-800.0), 0.0);
    }

    #[test]
    fn a_centred_mono_voice_plays_at_full_gain_on_both_sides() {
        assert_eq!(quad_gains(0.0, 0.0), [0.5, 0.5, 0.5, 0.5]);
        let [front_left, front_right, rear_left, rear_right] = quad_gains(-100.0, 0.0);
        assert_eq!((front_right, rear_right), (0.0, 0.0));
        assert!((front_left + rear_left - 2f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn every_curve_runs_from_its_start_to_its_target() {
        for kind in 0..9 {
            assert!((curve(kind, 0.25, 1.0, 0.0) - 0.25).abs() < 1e-12, "curve {kind} start");
            assert!((curve(kind, 0.25, 1.0, 1.0) - 1.0).abs() < 1e-12, "curve {kind} end");
        }
        assert!((curve(4, 0.0, 1.0, 0.5) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn the_low_pass_amount_reads_the_engine_table() {
        assert_eq!(lpf_coefficient(0.0), 0.0);
        assert_eq!(lpf_coefficient(50.0), LPF_TABLE[10]);
        assert_eq!(lpf_coefficient(52.5), (LPF_TABLE[10] + LPF_TABLE[11]) / 2.0);
        assert_eq!(lpf_coefficient(100.0), LPF_TABLE[20]);
    }
}
