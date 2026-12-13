//! Renders a SREQ request the way the game's sound system plays it: chain, region choice, gains, pan, pitch and envelopes.

use crate::channels::{is_muted, recording_step, Owner, Recorded};
use crate::ctr::sndtable::{BankRegion, CurveSet, DirectionSet, Request, RequestTable, WaveBank, REQUEST_SOUND};
use crate::dse::Error;
use crate::lle3ds::dsp::FRAME;
use crate::lle3ds::render::RATE as DSP_RATE;

/// Volume in dB at or under which a request is silent.
const SILENT_DB: f32 = -96.0;
/// Request pan that leaves the angle to the emitter, played ahead in 2D.
const PAN_EMITTER: i16 = -1;
/// Request pan straight ahead.
const PAN_AHEAD: i16 = 0x40;
/// Angle units of one request pan step.
const PAN_STEP: i32 = 16;
/// Angle units of a quarter turn.
const QUARTER: i32 = 0x400;
/// Angle a curve starts using its back side at.
const BEHIND: i32 = 0x800;
/// Weight of a random range at its middle, the value a render uses for every random parameter.
const RANDOM_MIDDLE: f64 = 0.5;

/// One decoded wave: its channels, native rate and whether it loops.
pub struct Wave {
    /// Samples of each channel.
    pub channels: Vec<Vec<i16>>,
    /// Native sample rate.
    pub rate: u32,
    /// Whether the wave loops.
    pub looping: bool,
}

/// The global sets the requests read their distance and direction gains from.
#[derive(Clone, Copy, Default)]
pub struct GainSets<'a> {
    /// The SCST distance curves.
    pub curves: Option<&'a CurveSet>,
    /// The SDST direction curves.
    pub directions: Option<&'a DirectionSet>,
}

/// Returns the little-endian u16 at offset of a record.
fn u16_at(raw: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([raw[offset], raw[offset + 1]])
}

/// Returns the little-endian s16 at offset of a record.
fn s16_at(raw: &[u8], offset: usize) -> i16 {
    u16_at(raw, offset) as i16
}

/// Returns the little-endian u32 at offset of a record.
fn u32_at(raw: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([raw[offset], raw[offset + 1], raw[offset + 2], raw[offset + 3]])
}

/// Returns the little-endian f32 at offset of a record.
fn f32_at(raw: &[u8], offset: usize) -> f32 {
    f32::from_bits(u32_at(raw, offset))
}

/// Returns the value a random range takes in a render.
fn middle(low: f64, high: f64) -> f64 {
    low + RANDOM_MIDDLE * (high - low)
}

/// Returns the requests one request starts at once: itself, then each request its chain names, each once.
pub fn chain(table: &RequestTable, position: usize) -> Vec<&Request> {
    let mut out: Vec<&Request> = Vec::new();
    let mut current = table.requests.get(position);
    while let Some(request) = current {
        if out.iter().any(|seen| seen.id == request.id) {
            break;
        }
        out.push(request);
        // a chain ends on -1 or on the request itself
        if request.next == 0xFFFF || request.next == request.id {
            break;
        }
        current = table.requests.iter().find(|candidate| candidate.id == request.next);
    }
    out
}

/// Returns the velocity a request plays at.
fn velocity(request: &Request) -> u8 {
    request.velocity.min(127)
}

/// Returns the draw values that pick each weighted region of a request in turn, one None when the request does not draw.
pub fn draws(bank: &WaveBank, request: &Request) -> Vec<Option<u32>> {
    let mut weighted: Vec<u32> = bank
        .regions_for(request.program, request.key, velocity(request))
        .into_iter()
        .map(|index| &bank.regions[index])
        .filter(|region| region.weight != 0)
        .map(|region| u32::from(region.draw_low))
        .collect();
    weighted.sort_unstable();
    weighted.dedup();
    if weighted.is_empty() {
        vec![None]
    } else {
        weighted.into_iter().map(Some).collect()
    }
}

/// Returns the regions a request plays for one draw value: those that always play and the weighted ones the value falls in.
pub fn select(bank: &WaveBank, request: &Request, draw: Option<u32>) -> Vec<usize> {
    bank.regions_for(request.program, request.key, velocity(request))
        .into_iter()
        .filter(|&index| {
            let region = &bank.regions[index];
            region.weight == 0 || draw.is_some_and(|value| (u32::from(region.draw_low)..=u32::from(region.draw_high)).contains(&value))
        })
        .collect()
}

/// Returns 2 to the power of the key distance over an octave, scaled by a key-scaling byte over 32.
fn key_scale(key: u8, root: u8, scaling: i8) -> f64 {
    2f64.powf((f64::from(key) - f64::from(root)) / 12.0 * f64::from(scaling) / 32.0)
}

/// Volume envelope of a region, in milliseconds from the end of the voice's delay.
#[derive(Debug, Clone, Copy)]
struct VolumeEnvelope {
    /// Milliseconds of the rise to full level.
    attack: f64,
    /// Milliseconds of the fall from full level to the sustain level.
    decay: f64,
    /// Level the decay ends on.
    sustain: f64,
    /// Level lost per millisecond of sustain.
    slope: f64,
}

impl VolumeEnvelope {
    /// Returns the level at t milliseconds.
    fn level(&self, t: f64) -> f64 {
        if t < self.attack {
            return (t / self.attack).max(0.001);
        }
        if t < self.attack + self.decay {
            return 1.0 + (t - self.attack) / self.decay * (self.sustain - 1.0);
        }
        self.sustain - self.slope * (t - self.attack - self.decay)
    }
}

/// Pitch envelope of a region in cents, in milliseconds from the end of the voice's delay.
#[derive(Debug, Clone, Copy)]
struct PitchEnvelope {
    /// Offsets in cents at the start, between the two segments and at the end of the second.
    levels: [f64; 3],
    /// Milliseconds of the first segment.
    first: f64,
    /// Milliseconds of the second segment.
    second: f64,
    /// Cents gained per millisecond after the second segment.
    slope: f64,
}

impl PitchEnvelope {
    /// Returns the offset in cents at t milliseconds.
    fn cents(&self, t: f64) -> f64 {
        let [start, middle, end] = self.levels;
        if t < self.first {
            return start + t / self.first * (middle - start);
        }
        if t < self.first + self.second {
            return middle + (t - self.first) / self.second * (end - middle);
        }
        end + self.slope * (t - self.first - self.second)
    }
}

/// One voice a request starts: its wave, the gains of the left and right outputs, pitch, envelopes and timing.
struct Voice {
    /// Name of the wave the voice plays.
    wave: String,
    /// Gain of the left and right outputs for a mono wave, each channel straight to its side for a stereo wave.
    pan_gains: (f64, f64),
    /// Gain of the request, its distance and direction curves and the region's volume.
    gain: f64,
    /// Pitch offset in cents before the pitch envelope.
    cents: f64,
    /// Milliseconds before the voice starts.
    delay_ms: f64,
    /// Shortest life of the voice in milliseconds after its delay.
    life_ms: f64,
    /// Volume envelope, when the region has one.
    volume: Option<VolumeEnvelope>,
    /// Pitch envelope, when the region has one.
    pitch: Option<PitchEnvelope>,
}

/// Returns the front-left, front-right, rear-left and rear-right gains of the four-way panner at an angle, 0x400 straight ahead.
fn four_way(angle: i32) -> [f64; 4] {
    let step = 1.0 / f64::from(QUARTER);
    let angle = angle & 0xFFF;
    if (0x201..=0x600).contains(&angle) {
        let x = f64::from(angle - 0x200) * step;
        return [1.0 - x, x, 0.0, 0.0];
    }
    if (0x601..=0xA00).contains(&angle) {
        let x = f64::from(angle - 0x600) * step;
        return [0.0, 1.0 - x, 0.0, x];
    }
    if (0xA01..=0xE00).contains(&angle) {
        let x = f64::from(angle - 0xA00) * step;
        return [0.0, 0.0, x, 1.0 - x];
    }
    let x = f64::from(((angle - QUARTER) & 0xFFF) - 0xA00) * step;
    [x, 0.0, 1.0 - x, 0.0]
}

/// Returns the voice a request starts for one region of its bank.
fn voice(request: &Request, bank: &WaveBank, region: &BankRegion, sets: GainSets<'_>) -> Voice {
    let raw = &region.raw;
    let req = &request.raw;
    let flags = raw[0x05];
    let fixed = flags & 0x01 != 0;
    let key = request.key;
    let vel = velocity(request);
    let mut cents = if fixed { 0.0 } else { (f64::from(key) - f64::from(region.key_root)) * 100.0 };
    let mut volume = f64::from(raw[0x09]) / 127.0;
    let (vel_low, vel_high) = (raw[0x1C], raw[0x1D]);
    if vel_low < vel_high {
        let t = (f64::from(vel) - f64::from(vel_low)) / (f64::from(vel_high) - f64::from(vel_low));
        let (c1, c2) = (f64::from(f32_at(raw, 0x20)), f64::from(f32_at(raw, 0x24)));
        let curve = 3.0 * c1 * t + (3.0 * c2 - 6.0 * c1) * t * t + (1.0 + 3.0 * c1 - 3.0 * c2) * t * t * t;
        volume *= (f64::from(raw[0x1E]) + curve * (f64::from(raw[0x1F]) - f64::from(raw[0x1E]))) / 127.0;
    } else {
        volume *= f64::from(raw[0x1F]) / 127.0;
    }
    if flags & 0x02 != 0 {
        volume *= middle(f64::from(raw[0x0A]), f64::from(raw[0x0B])) / 127.0;
    }
    let pan_step = if flags & 0x08 != 0 { middle(f64::from(raw[0x0D] as i8), f64::from(raw[0x0E] as i8)) } else { f64::from(raw[0x0C] as i8) };
    let pan = pan_step / 63.0 * 0.5;
    cents += f64::from(s16_at(raw, 0x14));
    if flags & 0x04 != 0 {
        cents += middle(f64::from(s16_at(raw, 0x16)), f64::from(s16_at(raw, 0x18)));
    }
    if let Some((gain, tail_cents)) = bank.program(request.program).and_then(|program| bank.tails.get(program.tail())) {
        volume *= f64::from(*gain);
        cents += f64::from(*tail_cents);
    }
    let envelope_scale = if !fixed && raw[0x39] != 0 { key_scale(key, region.key_root, raw[0x39] as i8) } else { 1.0 };
    let volume_envelope = (flags & 0x10 != 0).then(|| VolumeEnvelope {
        attack: f64::from(u16_at(raw, 0x28)) / envelope_scale,
        decay: f64::from(u16_at(raw, 0x2A)) / envelope_scale,
        sustain: f64::from(raw[0x38]) / 127.0,
        slope: f64::from(s16_at(raw, 0x2C)) / 4096.0 * 0.001 * envelope_scale,
    });
    let pitch_scale = if !fixed && raw[0x3F] != 0 { key_scale(key, region.key_root, raw[0x3F] as i8) } else { 1.0 };
    let depth = f64::from(raw[0x41] as i8) * 100.0;
    let pitch_envelope = (flags & 0x20 != 0).then(|| PitchEnvelope {
        levels: [0x3B, 0x3C, 0x3D].map(|at| f64::from(raw[at] as i8) * depth / 127.0),
        first: f64::from(u16_at(raw, 0x30)) / pitch_scale,
        second: f64::from(u16_at(raw, 0x32)) / pitch_scale,
        slope: f64::from(s16_at(raw, 0x34)) * depth / 4096.0 * 0.001 * pitch_scale,
    });
    // the request's own gain, then its distance and direction gains at distance 0 in 2D
    let db = f32_at(req, 0x24);
    let request_gain = if db <= SILENT_DB { 0.0 } else { 10f64.powf(f64::from(db) / 20.0) };
    let pan_byte = s16_at(req, 0x20);
    let angle = i32::from(if pan_byte == PAN_EMITTER { PAN_AHEAD } else { pan_byte }) * PAN_STEP & 0xFFF;
    let curve = sets.curves.map_or(1.0, |curves| curves.near_gains(u32_at(req, 0x38) as i32, angle >= BEHIND).0);
    let direction = sets.directions.map_or(1.0, |directions| directions.gain(u32_at(req, 0x40), angle as u32));
    let turned = angle + i32::from((pan * 2048.0) as i32 as i16);
    let [front_left, front_right, rear_left, rear_right] = four_way(turned);
    Voice {
        wave: region.wave.clone(),
        pan_gains: (front_left + rear_left, front_right + rear_right),
        gain: request_gain * f64::from(curve) * f64::from(direction) * volume,
        cents: f64::from(u32_at(req, 0x2C) as i32) + cents,
        delay_ms: f64::from(u16_at(raw, 0x1A)) + f64::from(u32_at(req, 0x30)),
        life_ms: f64::from(u32_at(req, 0x34)),
        volume: volume_envelope,
        pitch: pitch_envelope,
    }
}

/// Adds one voice into the left and right mixes at rate, its parameters held for each DSP frame.
fn play(voice: &Voice, wave: &Wave, rate: f64, left: &mut Vec<f64>, right: &mut Vec<f64>) {
    let frame_ms = FRAME as f64 * 1000.0 / f64::from(DSP_RATE);
    let frame_samples = rate * frame_ms / 1000.0;
    // the voice starts on the first frame its delay has run out by
    let first_frame = (voice.delay_ms / frame_ms).ceil().max(0.0);
    let start = (first_frame * frame_samples).round() as usize;
    let life_end = ((voice.delay_ms + voice.life_ms) / 1000.0 * rate).ceil() as usize;
    let stereo = wave.channels.len() >= 2;
    let length = wave.channels.first().map_or(0, Vec::len);
    let mut pointer = 0.0f64;
    let mut frame = first_frame;
    let mut at = start;
    let mut end = start;
    'frames: while (pointer as usize) < length {
        let t = frame * frame_ms - voice.delay_ms;
        let level = voice.volume.map_or(1.0, |envelope| envelope.level(t));
        if level <= 0.0 {
            break;
        }
        let cents = voice.cents + voice.pitch.map_or(0.0, |envelope| envelope.cents(t));
        let step = f64::from(wave.rate) * 2f64.powf(cents / 1200.0) / rate;
        let amp = voice.gain * level;
        let frame_end = ((frame + 1.0) * frame_samples).round() as usize;
        while at < frame_end {
            let index = pointer as usize;
            if index >= length {
                break 'frames;
            }
            let fraction = pointer - index as f64;
            let sample = |channel: &[i16]| -> f64 {
                let s0 = f64::from(channel[index]);
                let s1 = if index + 1 < length { f64::from(channel[index + 1]) } else { 0.0 };
                s0 + (s1 - s0) * fraction
            };
            if left.len() <= at {
                left.resize(at + 1, 0.0);
                right.resize(at + 1, 0.0);
            }
            if stereo {
                left[at] += sample(&wave.channels[0]) * amp;
                right[at] += sample(&wave.channels[1]) * amp;
            } else {
                let value = sample(&wave.channels[0]) * amp;
                left[at] += value * voice.pan_gains.0;
                right[at] += value * voice.pan_gains.1;
            }
            pointer += step;
            at += 1;
            end = at;
        }
        frame += 1.0;
    }
    // a voice stays allotted until its shortest life has passed
    let end = end.max(life_end);
    if left.len() < end {
        left.resize(end, 0.0);
        right.resize(end, 0.0);
    }
}

/// Returns the left and right channels of one request and its chain at rate, the variant choosing the draw of each drawing request.
#[allow(clippy::too_many_arguments)]
pub fn render(
    table: &RequestTable,
    position: usize,
    banks: &[Option<&WaveBank>],
    sets: GainSets<'_>,
    variant: usize,
    rate: f64,
    wave_of: &mut dyn FnMut(&str) -> Result<Wave, Error>,
    muted: Option<&[bool]>,
) -> Result<Heard, Error> {
    let mut left: Vec<f64> = Vec::new();
    let mut right: Vec<f64> = Vec::new();
    // with muted flags, each region played is a channel, mixed apart first to be tapped
    let mut voices: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    for (link, request) in chain(table, position).into_iter().enumerate() {
        if request.kind != REQUEST_SOUND {
            continue;
        }
        let bank = banks.get(request.bank as usize).copied().flatten();
        let Some(bank) = bank else {
            if link == 0 {
                return Err(Error::Text("request bank not in the image".into()));
            }
            continue;
        };
        let values = draws(bank, request);
        let draw = values.get(variant).or(values.first()).copied().flatten();
        let regions = select(bank, request, draw);
        if regions.is_empty() && link == 0 {
            return Err(Error::Text("no region of the bank answers the request".into()));
        }
        for index in regions {
            let voice = voice(request, bank, &bank.regions[index], sets);
            let wave = wave_of(&voice.wave)?;
            if wave.looping {
                return Err(Error::Text(format!("wave {} loops until the game stops it", voice.wave)));
            }
            if muted.is_some() {
                let (mut alone_left, mut alone_right) = (Vec::new(), Vec::new());
                play(&voice, &wave, rate, &mut alone_left, &mut alone_right);
                voices.push((alone_left, alone_right));
            } else {
                play(&voice, &wave, rate, &mut left, &mut right);
            }
        }
    }
    let taps = muted.map(|muted| {
        let length = voices.iter().map(|(l, _)| l.len()).max().unwrap_or(0);
        left.resize(length, 0.0);
        right.resize(length, 0.0);
        let mut taps = Recorded::new(recording_step(rate as u32));
        for (number, (mut alone_left, mut alone_right)) in voices.into_iter().enumerate() {
            alone_left.resize(length, 0.0);
            alone_right.resize(length, 0.0);
            taps.add(number, Owner::default(), &alone_left, &alone_right);
            if !is_muted(muted, number) {
                for at in 0..length {
                    left[at] += alone_left[at];
                    right[at] += alone_right[at];
                }
            }
        }
        taps.even();
        taps
    });
    let clip = |values: &[f64]| -> Vec<i16> { values.iter().map(|&value| value.round().clamp(-32768.0, 32767.0) as i16).collect() };
    Ok((clip(&left), clip(&right), taps))
}

/// A rendered request: its left and right samples, and the taps of each region played when muted flags were given.
pub type Heard = (Vec<i16>, Vec<i16>, Option<Recorded>);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctr::sndtable::BankProgram;

    /// Returns a request record playing key 1 of program 0 from bank 0, ahead, at 0 dB.
    fn request(id: u16, next: u16) -> Request {
        let mut raw = vec![0u8; 0x5C];
        raw[0x20..0x22].copy_from_slice(&(-1i16).to_le_bytes());
        raw[0x38..0x3C].copy_from_slice(&(-1i32).to_le_bytes());
        Request { id, key: 1, velocity: 127, kind: REQUEST_SOUND, program: 0, bank: 0, next, raw }
    }

    /// Returns a region of the wave at full volume, fixed pitch, with a weight and a draw range.
    fn region(wave: &str, weight: u8, draw: (u16, u16)) -> BankRegion {
        let mut raw = vec![0u8; 80];
        raw[0x05] = 0x01;
        raw[0x09] = 127;
        raw[0x1D] = 127;
        raw[0x1F] = 127;
        raw[0x11] = 1;
        raw[0x12] = 1;
        BankRegion { wave: wave.into(), key_root: 1, key_low: 1, key_high: 1, weight, draw_low: draw.0, draw_high: draw.1, raw }
    }

    /// Returns a bank whose program 0 always plays one wave and draws one of two others.
    fn bank() -> WaveBank {
        let regions = vec![region("always", 0, (0, 0xFFFF)), region("first", 1, (0, 0)), region("second", 1, (1, 1))];
        WaveBank { programs: vec![BankProgram { number: 0, word: 3 << 17, first: 0, end: 3, draw_total: 2 }], regions, tails: Vec::new() }
    }

    #[test]
    fn a_chain_follows_each_next_request_once() {
        let table = RequestTable { requests: vec![request(1, 2), request(2, 1), request(3, 0xFFFF)], banks: Vec::new() };
        let ids: Vec<u16> = chain(&table, 0).iter().map(|request| request.id).collect();
        assert_eq!(ids, vec![1, 2]);
    }

    #[test]
    fn each_draw_plays_the_regions_that_always_play_and_one_weighted_region() {
        let bank = bank();
        let request = request(1, 0xFFFF);
        assert_eq!(draws(&bank, &request), vec![Some(0), Some(1)]);
        assert_eq!(select(&bank, &request, Some(0)), vec![0, 1]);
        assert_eq!(select(&bank, &request, Some(1)), vec![0, 2]);
    }

    #[test]
    fn the_four_way_panner_splits_straight_ahead_evenly() {
        assert_eq!(four_way(0x400), [0.5, 0.5, 0.0, 0.0]);
        assert_eq!(four_way(0x200), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(four_way(0x600), [0.0, 1.0, 0.0, 0.0]);
        assert_eq!(four_way(0xE00), [0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn a_mono_wave_ahead_plays_at_half_gain_on_each_side() {
        let bank = bank();
        let table = RequestTable { requests: vec![request(1, 0xFFFF)], banks: Vec::new() };
        let mut wave_of = |_: &str| -> Result<Wave, Error> { Ok(Wave { channels: vec![vec![1000; 320]], rate: DSP_RATE, looping: false }) };
        let (left, right, _) = render(&table, 0, &[Some(&bank)], GainSets::default(), 0, f64::from(DSP_RATE), &mut wave_of, None).unwrap();
        // two regions play together, each at half gain per side
        assert_eq!((left[10], right[10]), (1000, 1000));
        assert_eq!(left.len(), 320);
    }

    #[test]
    fn a_volume_envelope_rises_falls_and_slides() {
        let envelope = VolumeEnvelope { attack: 10.0, decay: 10.0, sustain: 0.5, slope: 0.01 };
        assert_eq!(envelope.level(0.0), 0.001);
        assert!((envelope.level(5.0) - 0.5).abs() < 1e-9);
        assert!((envelope.level(15.0) - 0.75).abs() < 1e-9);
        assert!((envelope.level(30.0) - 0.4).abs() < 1e-9);
    }
}
