//! Sequencer that drives the sampler and mixes its output.

use std::collections::HashMap;
use std::sync::Arc;

use super::smdl::Event;
use super::swdl::{Program, Split, Swdl};
use super::voice::Voice;
use crate::channels::{Channels, Owner, Recorded};

/// Counts one skipped or silent note under its reason, in order of first occurrence.
fn count_reason(stats: &mut Vec<(&'static str, usize)>, reason: &'static str) {
    match stats.iter_mut().find(|(name, _)| *name == reason) {
        Some((_, count)) => *count += 1,
        None => stats.push((reason, 1)),
    }
}

/// Returns the linear amplitude of a note from its velocity and the levels in effect.
fn amplitude(velocity: u8, split: &Split, program: &Program, track_volume: i32, track_expr: i32) -> f64 {
    let split_volume = if split.volume >= 0 { split.volume as f64 / 127.0 } else { 1.0 };
    let mut amp = (velocity as f64 / 127.0) * split_volume;
    amp *= (program.volume as f64 / 127.0) * (track_volume as f64 / 127.0) * (track_expr as f64 / 127.0);
    amp
}

/// Returns the label of the level that silences a note.
fn mute_reason(velocity: u8, split: &Split, program: &Program, track_volume: i32, track_expr: i32) -> &'static str {
    if velocity == 0 {
        "zero velocity"
    } else if split.volume == 0 {
        "split volume zero"
    } else if program.volume == 0 {
        "preset volume zero"
    } else if track_volume == 0 {
        "track volume zero"
    } else if track_expr == 0 {
        "track expression zero"
    } else {
        "silent amplitude"
    }
}

/// Returns the program and split covering a note, falling back to the program's first split.
fn pick_split<'a>(preset: &'a Swdl, program: u16, midi: i32, velocity: u8) -> Option<(&'a Program, &'a Split)> {
    let found = preset.programs.iter().find(|p| p.id == program)?;
    let split = found
        .splits
        .iter()
        .find(|s| {
            (s.low_key as i32) <= midi && midi <= s.high_key as i32 && (s.low_vel as i32) <= velocity as i32 && velocity as i32 <= s.high_vel as i32
        })
        .or_else(|| found.splits.first())?;
    Some((found, split))
}

/// Returns the bend offset in 1/256 semitone units for a bend value over a bend range.
pub fn bend_offset_q8(range: u8, bend: i32) -> i32 {
    ((range as i32) * bend) >> 5
}

/// Length of one drain block after the last event, in seconds.
const DRAIN_CHUNK: f64 = 0.01;
/// Longest drain after the last event, in seconds.
const DRAIN_CAP: f64 = 18.0;

/// Resumable renderer of one sequence, producing the same output as render when run to the end.
#[derive(Clone)]
pub struct LiveRenderer {
    events: Arc<[Event]>,
    tpqn: u16,
    preset: Arc<Swdl>,
    bank: Arc<Swdl>,
    out_rate: u32,
    master: f32,
    program: Vec<i32>,
    volume: Vec<i32>,
    expression: Vec<i32>,
    pan: Vec<i8>,
    bend: Vec<i32>,
    bend_range: Vec<u8>,
    bpm: i32,
    voices: Vec<Voice>,
    active: HashMap<(i8, i32), u32>,
    next_id: u32,
    pcm: HashMap<usize, Arc<[f32]>>,
    cur_tick: i64,
    ev_index: usize,
    drained: i64,
    /// Silent frames held back until a louder frame follows, dropped at the end.
    held: usize,
    /// Notes created with a positive amplitude.
    pub sounding: usize,
    /// Skipped or silent notes counted by reason, in the order each reason first occurred.
    pub stats: Vec<(&'static str, usize)>,
    pub emitted: i64,
    pub finished: bool,
    /// Channel view of the mix, by track only since voices take no hardware channel, None for the plain mix.
    pub channels: Option<Channels>,
}

/// One mixed block: the whole mix, the mix without the muted channels, and each channel's mono samples by number.
type Mixed = (Vec<[i16; 2]>, Vec<[i16; 2]>, Vec<Vec<i16>>);

impl LiveRenderer {
    /// Starts a renderer at the first event of a sequence.
    #[allow(clippy::too_many_arguments)]
    pub fn new(events: Arc<[Event]>, tpqn: u16, ntrk: usize, preset: Arc<Swdl>, bank: Arc<Swdl>, out_rate: u32, master: f64) -> LiveRenderer {
        LiveRenderer {
            events,
            tpqn,
            preset,
            bank,
            out_rate,
            master: master as f32,
            program: vec![0; ntrk],
            volume: vec![127; ntrk],
            expression: vec![127; ntrk],
            pan: vec![64; ntrk],
            bend: vec![0; ntrk],
            bend_range: vec![0; ntrk],
            bpm: 120,
            voices: Vec::new(),
            active: HashMap::new(),
            next_id: 0,
            pcm: HashMap::new(),
            cur_tick: 0,
            ev_index: 0,
            drained: 0,
            held: 0,
            sounding: 0,
            stats: Vec::new(),
            emitted: 0,
            finished: false,
            channels: None,
        }
    }

    /// Advances one block, returning its interleaved stereo frames when produce is set and the block has any.
    pub fn step(&mut self, produce: bool) -> Option<Vec<i16>> {
        loop {
            if self.finished {
                return None;
            }
            if let Some(event) = self.events.get(self.ev_index) {
                let dtick = event.tick() - self.cur_tick;
                if dtick > 0 {
                    let samples = (self.out_rate as f64 * dtick as f64 * 60.0 / (self.bpm as f64 * self.tpqn as f64)) as i64;
                    self.cur_tick = event.tick();
                    let mixed = self.mix(samples);
                    self.voices.retain(|voice| !voice.dead);
                    if let Some(mixed) = mixed {
                        return self.emit(mixed, produce);
                    }
                    continue;
                }
                let event = event.clone();
                self.ev_index += 1;
                self.apply(&event);
                if self.ev_index == self.events.len() {
                    self.voices.retain(|voice| !voice.dead);
                }
                continue;
            }
            let cap = (self.out_rate as f64 * DRAIN_CAP) as i64;
            if self.voices.is_empty() || self.drained >= cap {
                self.finished = true;
                return None;
            }
            let chunk = (self.out_rate as f64 * DRAIN_CHUNK) as i64;
            let mixed = self.mix(chunk);
            self.drained += chunk;
            self.voices.retain(|voice| !voice.dead);
            if let Some(mixed) = mixed {
                return self.emit(mixed, produce);
            }
        }
    }

    /// Renders silently until emitted reaches target or the render ends, returning emitted.
    pub fn fast_forward_to(&mut self, target: i64) -> i64 {
        while !self.finished && self.emitted < target {
            self.step(false);
        }
        self.emitted
    }

    /// Mixes every live voice over a number of samples, scaled and clipped to i16, the muted tracks left out of the second mix.
    fn mix(&mut self, samples: i64) -> Option<Mixed> {
        if samples <= 0 {
            return None;
        }
        let n = samples as usize;
        let master = self.master;
        let clip = |block: &[[f32; 2]]| -> Vec<[i16; 2]> {
            block.iter().map(|f| [(f[0] * master).clamp(-32768.0, 32767.0) as i16, (f[1] * master).clamp(-32768.0, 32767.0) as i16]).collect()
        };
        let mut block = vec![[0f32; 2]; n];
        let Some(view) = self.channels.as_mut() else {
            for voice in self.voices.iter_mut() {
                voice.render(n, &mut block);
            }
            let out = clip(&block);
            return Some((out.clone(), out, Vec::new()));
        };
        // each voice is mixed apart to be tapped under its track
        view.begin(n);
        let mut heard = vec![[0f32; 2]; n];
        let mut alone = vec![[0f32; 2]; n];
        for voice in self.voices.iter_mut() {
            alone.iter_mut().for_each(|f| *f = [0.0; 2]);
            voice.render(n, &mut alone);
            let left: Vec<i64> = alone.iter().map(|f| (f[0] * master).round() as i64).collect();
            let right: Vec<i64> = alone.iter().map(|f| (f[1] * master).round() as i64).collect();
            let track = i32::from(voice.tid);
            let program = usize::try_from(track).ok().and_then(|t| self.program.get(t)).copied().unwrap_or(-1);
            let number = view.number(0, track);
            view.tap(number, Owner { track, program }, &left, &right);
            let keep = view.heard(number);
            for k in 0..n {
                block[k][0] += alone[k][0];
                block[k][1] += alone[k][1];
                if keep {
                    heard[k][0] += alone[k][0];
                    heard[k][1] += alone[k][1];
                }
            }
        }
        Some((clip(&block), clip(&heard), view.taps.clone()))
    }

    /// Hands out a mixed block up to the last loud frame of the whole mix, the held silence going first, the taps laid out the same.
    fn emit(&mut self, (whole, block, taps): Mixed, produce: bool) -> Option<Vec<i16>> {
        let loud = whole.iter().rposition(|frame| frame[0] != 0 || frame[1] != 0);
        let Some(last) = loud else {
            self.held += block.len();
            if let Some(view) = self.channels.as_mut() {
                // the silence is handed out with the next loud frame
                view.discard();
            }
            return None;
        };
        let count = self.held + last + 1;
        self.emitted += count as i64;
        let held = std::mem::replace(&mut self.held, block.len() - last - 1);
        if !produce {
            if let Some(view) = self.channels.as_mut() {
                view.discard();
            }
            return None;
        }
        let mut out = vec![0i16; 2 * held];
        out.reserve(2 * (last + 1));
        for frame in &block[..=last] {
            out.push(frame[0]);
            out.push(frame[1]);
        }
        if let Some(view) = self.channels.as_mut() {
            // the held silence, then the block's frames up to the last loud one
            view.set_block(taps.into_iter().map(|tap| std::iter::repeat_n(0, held).chain(tap.into_iter().take(last + 1)).collect()).collect());
        }
        Some(out)
    }

    /// Applies one event to the sequencer state.
    fn apply(&mut self, event: &Event) {
        match event {
            Event::Tempo { bpm: value, .. } => {
                if *value != 0 {
                    self.bpm = *value as i32;
                }
            }
            Event::Program { track, program: value, .. } => self.program[*track as usize] = *value as i32,
            Event::Volume { track, value, .. } => self.volume[*track as usize] = *value as i32,
            Event::Expression { track, value, .. } => self.expression[*track as usize] = *value as i32,
            Event::Pan { track, value, .. } => self.pan[*track as usize] = *value as i8,
            Event::Bend { track, value, .. } => {
                self.bend[*track as usize] = *value as i32;
                for voice in self.voices.iter_mut() {
                    if voice.tid == *track as i8 && !voice.dead {
                        let offset = bend_offset_q8(voice.bend_range, *value as i32) as f64 / 256.0;
                        voice.set_bend(offset);
                    }
                }
            }
            // live voices keep their previous range
            Event::BendRange { track, value, .. } => self.bend_range[*track as usize] = *value,
            Event::On { track, midi, velocity, .. } => self.note_on(*track as usize, *midi, *velocity),
            Event::Off { track, midi, .. } => {
                if let Some(id) = self.active.remove(&(*track as i8, *midi)) {
                    if let Some(voice) = self.voices.iter_mut().find(|v| v.id == id) {
                        voice.release();
                    }
                }
            }
        }
    }

    /// Starts one note, releasing the note it replaces on the same key.
    fn note_on(&mut self, tid: usize, midi: i32, velocity: u8) {
        let preset = Arc::clone(&self.preset);
        let Some((found, split)) = pick_split(&preset, self.program[tid] as u16, midi, velocity) else {
            count_reason(&mut self.stats, "program not in preset");
            return;
        };
        let Some(at) = self.bank.samples.iter().position(|s| s.id == split.sample_id) else {
            count_reason(&mut self.stats, "sample missing");
            return;
        };
        let sample = &self.bank.samples[at];
        if sample.raw_len == 0 {
            // a bank without a pcmd chunk has no sample bytes at all
            if self.bank.pcmd.is_empty() {
                count_reason(&mut self.stats, "sample missing");
            }
            return;
        }
        let bank = &self.bank;
        let pcm = Arc::clone(self.pcm.entry(at).or_insert_with(|| bank.sample_pcm(sample).iter().map(|&value| value as f32).collect()));
        let semitones = (midi - split.root_key as i32) as f64;
        let amp = amplitude(velocity, split, found, self.volume[tid], self.expression[tid]);
        if amp <= 0.0 {
            let reason = mute_reason(velocity, split, found, self.volume[tid], self.expression[tid]);
            count_reason(&mut self.stats, reason);
        } else {
            self.sounding += 1;
        }
        self.next_id += 1;
        let mut voice = Voice::with_pcm(pcm, sample, split, semitones, amp, self.pan[tid], self.out_rate, self.next_id);
        voice.tid = tid as i8;
        // bend range of the split, unless the track overrides it
        voice.bend_range = if self.bend_range[tid] != 0 { self.bend_range[tid] } else { split.bend_range };
        if self.bend[tid] != 0 {
            voice.set_bend(bend_offset_q8(voice.bend_range, self.bend[tid]) as f64 / 256.0);
        }
        if let Some(previous) = self.active.insert((voice.tid, midi), voice.id) {
            if let Some(v) = self.voices.iter_mut().find(|v| v.id == previous) {
                v.release();
            }
        }
        self.voices.push(voice);
    }
}

/// Renders one sequence to interleaved stereo samples at the output rate.
pub fn render(events: Arc<[Event]>, tpqn: u16, ntrk: usize, preset: Arc<Swdl>, bank: Arc<Swdl>, out_rate: u32, master: f64) -> Vec<i16> {
    render_counted(events, tpqn, ntrk, preset, bank, out_rate, master, None).0
}

/// Renders one sequence as `render` does, with the skipped note counts by reason.
#[allow(clippy::too_many_arguments)]
pub fn render_counted(
    events: Arc<[Event]>,
    tpqn: u16,
    ntrk: usize,
    preset: Arc<Swdl>,
    bank: Arc<Swdl>,
    out_rate: u32,
    master: f64,
    view: Option<Channels>,
) -> Counted {
    let mut live = LiveRenderer::new(events, tpqn, ntrk, preset, bank, out_rate, master);
    live.channels = view;
    let mut out = Vec::new();
    while !live.finished {
        if let Some(block) = live.step(true) {
            out.extend_from_slice(&block);
        }
    }
    let taps = live.channels.as_mut().and_then(Channels::recorded);
    (out, live.stats, taps)
}

/// A whole render: interleaved stereo samples, the skipped or silent notes by reason, and the taps of each track when a recording view was set.
pub type Counted = (Vec<i16>, Vec<(&'static str, usize)>, Option<Recorded>);

#[cfg(test)]
mod tests {
    use super::*;

    fn drain(renderer: &mut LiveRenderer) -> Vec<i16> {
        let mut out = Vec::new();
        while !renderer.finished {
            if let Some(block) = renderer.step(true) {
                out.extend(block);
            }
        }
        out
    }

    #[test]
    fn an_empty_sequence_renders_nothing() {
        let bank = Arc::new(Swdl::default());
        let mut renderer = LiveRenderer::new(Arc::from([]), 48, 1, Arc::clone(&bank), bank, 32728, 0.7);
        assert!(drain(&mut renderer).is_empty());
        assert_eq!(renderer.emitted, 0);
    }

    #[test]
    #[ignore]
    fn live_matches_render_on_every_sequence() {
        let Some(rom) = std::env::var_os("DUALRIP_DSE_LIVE_ROM") else { return };
        let archive = crate::open::open_dse_rom(std::path::Path::new(&rom)).expect("archive");
        let dump = std::env::var_os("DUALRIP_DSE_LIVE_DUMP");
        let mut lines = Vec::new();
        let (mut sequences, mut mismatches) = (0usize, Vec::new());
        for entry in archive.entries.iter().filter(|entry| entry.stream.is_none()) {
            let make = || {
                LiveRenderer::new(
                    Arc::clone(&entry.events),
                    entry.tpqn,
                    entry.ntrk,
                    Arc::clone(&archive.banks[entry.preset]),
                    Arc::clone(&archive.banks[entry.bank]),
                    32728,
                    0.7,
                )
            };
            let whole = render(
                Arc::clone(&entry.events),
                entry.tpqn,
                entry.ntrk,
                Arc::clone(&archive.banks[entry.preset]),
                Arc::clone(&archive.banks[entry.bank]),
                32728,
                0.7,
            );
            sequences += 1;
            let mut live = make();
            let samples = drain(&mut live);
            if samples != whole || live.emitted as usize * 2 != whole.len() {
                mismatches.push(format!("{}: live", entry.name));
            }
            let mid = (whole.len() / 4) as i64;
            let mut partial = make();
            let mut head = Vec::new();
            while partial.emitted < mid && !partial.finished {
                head.extend(partial.step(true).unwrap_or_default());
            }
            let tail = drain(&mut partial.clone());
            if [head, tail].concat() != whole {
                mismatches.push(format!("{}: resume", entry.name));
            }
            let mut skipped = make();
            let at = skipped.fast_forward_to(mid) as usize;
            let rest = drain(&mut skipped);
            if at * 2 > whole.len() || rest[..] != whole[at * 2..] {
                mismatches.push(format!("{}: fast forward", entry.name));
            }
            let stats: Vec<String> = live.stats.iter().map(|(reason, count)| format!("{reason}={count}")).collect();
            lines.push(format!("{} {} {} {}", entry.name, live.emitted, live.sounding, stats.join(",")));
        }
        if let Some(path) = dump {
            std::fs::write(path, lines.join("\n") + "\n").expect("dump");
        }
        println!("dse live check: sequences={sequences} mismatches={}", mismatches.len());
        for line in &mismatches {
            println!("mismatch {line}");
        }
        assert!(mismatches.is_empty());
    }
}
