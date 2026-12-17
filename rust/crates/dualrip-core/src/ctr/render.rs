//! 3DS render entry points: a resumable CSEQ renderer and the whole-entry render.

use std::collections::HashMap;
use std::sync::Arc;

use crate::cancel::Cancel;
use crate::channels::{Channels, Recorded};
use crate::choices::Forced;
use crate::ctr::cprims::{CS_NONE, CS_RELEASE, DRIVER_HZ};
use crate::ctr::sequencer::{BankSource, Player};

/// What one render produced.
pub struct Rendered {
    pub left: Vec<i16>,
    pub right: Vec<i16>,
    pub loop_marks: Option<(i64, i64)>,
    pub looped: bool,
    pub unapplied: HashMap<&'static str, usize>,
    /// Taps of each channel over the render, when a recording channel view was given.
    pub taps: Option<Recorded>,
}

/// Resumable renderer of one CSEQ entry, cloneable as a snapshot.
#[derive(Clone)]
pub struct LiveRenderer {
    pub ply: Player,
    samples_per_clock: f64,
    hold_seconds: f64,
    frac: f64,
    pub total: i64,
    pub emitted: i64,
    recording: bool,
    tick0_ran: bool,
    idle_clocks: i64,
    /// A non-zero sample was rendered.
    pub audible: bool,
    pub finished: bool,
}

impl LiveRenderer {
    /// Starts a renderer at one offset of a sequence blob.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        blob: Vec<u8>,
        bank: Arc<dyn BankSource>,
        start_offset: usize,
        rate: f64,
        channel_prio: i32,
        hold_seconds: f64,
        loop_passes: i32,
        base_vol: i32,
    ) -> LiveRenderer {
        Self::with_forced(blob, bank, start_offset, rate, channel_prio, hold_seconds, loop_passes, base_vol, Vec::new())
    }

    /// Starts a renderer whose draws return the forced values at their drawing commands.
    #[allow(clippy::too_many_arguments)]
    pub fn with_forced(
        blob: Vec<u8>,
        bank: Arc<dyn BankSource>,
        start_offset: usize,
        rate: f64,
        channel_prio: i32,
        hold_seconds: f64,
        loop_passes: i32,
        base_vol: i32,
        forced: Vec<Forced>,
    ) -> LiveRenderer {
        let mut ply = Player::new(blob, bank, rate, channel_prio, loop_passes, base_vol);
        ply.forced = forced;
        ply.setup(start_offset);
        ply.timer();
        LiveRenderer {
            ply,
            samples_per_clock: rate / DRIVER_HZ,
            hold_seconds,
            frac: 0.0,
            total: 0,
            emitted: 0,
            recording: false,
            tick0_ran: false,
            idle_clocks: 0,
            audible: false,
            finished: false,
        }
    }

    /// Returns the loop start and end in frames, None when the sequence does not loop.
    pub fn loop_marks(&self) -> Option<(i64, i64)> {
        if !self.ply.loop_detected {
            return None;
        }
        let start = self.ply.loop_start_sample?;
        let end = match self.ply.loop_end_sample {
            Some(end) if end != 0 => end,
            _ => self.emitted,
        };
        Some((start, end))
    }

    /// Returns whether the sequence looped.
    pub fn loop_detected(&self) -> bool {
        self.ply.loop_detected
    }

    /// Returns the first bank lookup failure, None when every lookup succeeded.
    pub fn bank_failure(&self) -> Option<String> {
        self.ply.bank_failure()
    }

    /// Advances one driver clock, returning the interleaved stereo block when produce is set.
    pub fn step(&mut self, produce: bool) -> Option<Vec<i16>> {
        let frozen = self.ply.tempo == 0 && self.ply.tempo_count < self.ply.tick_threshold();
        let seq_done = self.ply.all_tracks_ended() || frozen;
        if seq_done && !self.ply.any_voice_active() {
            self.finished = true;
            return None;
        }
        if seq_done {
            self.idle_clocks += 1;
            let hold_clocks = (self.hold_seconds * DRIVER_HZ) as i64;
            if self.idle_clocks > hold_clocks {
                // endless notes are released after the hold time
                for voice in self.ply.voices.iter_mut() {
                    if voice.state > CS_NONE && voice.state != CS_RELEASE {
                        voice.release();
                    }
                }
                if self.idle_clocks > hold_clocks + (5.0 * DRIVER_HZ) as i64 {
                    self.finished = true;
                    return None;
                }
            }
        } else {
            self.idle_clocks = 0;
        }
        self.frac += self.samples_per_clock;
        let n = self.frac as usize;
        self.frac -= n as f64;
        let mut out = None;
        if self.recording {
            self.ply.now_sample = self.emitted;
            if produce || !self.audible {
                // mixed until a sound is heard, so the length pass knows a silent render
                let (left, right) = self.ply.generate(n, true);
                let block = interleave(&left, &right);
                self.audible = self.audible || self.ply.muted_sound || block.iter().any(|&value| value != 0);
                out = Some(block).filter(|_| produce);
            } else {
                self.ply.generate(n, false);
            }
            self.emitted += n as i64;
        } else {
            // nothing of it is heard, so no channel takes it
            self.ply.generate(n, false);
            if self.tick0_ran {
                self.recording = true;
                self.ply.now_sample = 0;
            }
        }
        self.total += n as i64;
        if self.ply.ticked {
            self.tick0_ran = true;
        }
        self.ply.timer();
        out
    }

    /// Renders silently until emitted reaches target or the render ends, returning emitted.
    pub fn fast_forward_to(&mut self, target: i64) -> i64 {
        while !self.finished && self.emitted < target {
            self.step(false);
        }
        self.emitted
    }
}

/// Clips float channels to int16 and interleaves them.
fn interleave(left: &[f64], right: &[f64]) -> Vec<i16> {
    let mut out = Vec::with_capacity(2 * left.len());
    for (&l, &r) in left.iter().zip(right) {
        out.push(clip(l));
        out.push(clip(r));
    }
    out
}

/// Clips one float sample to the i16 range.
fn clip(value: f64) -> i16 {
    value.max(-32768.0).min(32767.0) as i16
}

/// Renders one sequence entry to stereo i16 at the given rate, with loop marks, or None when cancelled.
#[allow(clippy::too_many_arguments)]
pub fn render_entry(
    blob: Vec<u8>,
    bank: Arc<dyn BankSource>,
    start_offset: usize,
    rate: f64,
    channel_prio: i32,
    hold_seconds: f64,
    loop_passes: i32,
    base_vol: i32,
    forced: Vec<Forced>,
    view: Option<Channels>,
    cancel: Option<&Cancel>,
) -> Option<Rendered> {
    let mut live = LiveRenderer::with_forced(blob, bank, start_offset, rate, channel_prio, hold_seconds, loop_passes, base_vol, forced);
    live.ply.channels = view;
    let mut interleaved: Vec<i16> = Vec::new();
    while !live.finished {
        if cancel.is_some_and(Cancel::is_set) {
            return None;
        }
        if let Some(block) = live.step(true) {
            interleaved.extend_from_slice(&block);
        }
    }
    let left: Vec<i16> = interleaved.iter().step_by(2).copied().collect();
    let right: Vec<i16> = interleaved.iter().skip(1).step_by(2).copied().collect();
    let taps = live.ply.channels.as_mut().and_then(Channels::recorded);
    Some(Rendered {
        left,
        right,
        loop_marks: live.loop_marks(),
        looped: live.loop_detected(),
        unapplied: std::mem::take(&mut live.ply.unapplied),
        taps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctr::cbnk::Region;
    use crate::ctr::sequencer::SampleRef;

    struct FakeBank;

    impl BankSource for FakeBank {
        fn lookup(&self, _bank_no: usize, _program: usize, _key: i32, _vel: i32) -> Option<(Region, SampleRef)> {
            let samples: Vec<i16> = (0..64).map(|index| (((index * 512) % 20000) - 10000) as i16).collect();
            let region = Region {
                war_slot: 0,
                wav_index: 0,
                org_key: 60,
                volume: 127,
                pan: 64,
                pitch: 1.0,
                interp: 0,
                attack: 127,
                decay: 127,
                sustain: 127,
                hold: 127,
                release: 127,
            };
            Some((region, SampleRef { samples: Arc::new(samples), rate: 32728.0, looping: false, loop_start: 0.0 }))
        }
    }

    #[rustfmt::skip]
    fn note_blob() -> Vec<u8> {
        vec![
            0x81, 0x00,
            0xC0, 0x40,
            0xC1, 0x7F,
            0xD0, 0x30,
            0xD1, 0x7F,
            0xD2, 0x7F,
            0xD3, 0x7F,
            0x3C, 0x7F, 0x30,
            0xFF,
        ]
    }

    #[test]
    fn a_single_note_renders_the_reference_pcm() {
        let rendered = render_entry(note_blob(), Arc::new(FakeBank), 0, 32728.0, 64, 2.0, 2, 127, Vec::new(), None, None).expect("render");
        assert_eq!(rendered.left.len(), 16021);
        assert!(rendered.loop_marks.is_none());
        let mut bytes = Vec::with_capacity(rendered.left.len() * 4);
        for index in 0..rendered.left.len() {
            bytes.extend_from_slice(&rendered.left[index].to_le_bytes());
            bytes.extend_from_slice(&rendered.right[index].to_le_bytes());
        }
        assert_eq!(crate::sha256::hex(&crate::sha256::digest(&bytes)), "c6cec85709a8b1936c4111aa7df463671fc247b59a27900e950b0c40746fd475");
    }

    #[rustfmt::skip]
    fn loop_blob() -> Vec<u8> {
        vec![
            0x81, 0x00,
            0xC0, 0x40,
            0xC1, 0x7F,
            0xD0, 0x30,
            0xD1, 0x7F,
            0xD2, 0x7F,
            0xD3, 0x7F,
            0x3C, 0x7F, 0x30,
            0x80, 0x30,
            0x89, 0x00, 0x00, 0x0E,
        ]
    }

    fn live(blob: Vec<u8>) -> LiveRenderer {
        LiveRenderer::new(blob, Arc::new(FakeBank), 0, 32728.0, 64, 2.0, 2, 127)
    }

    fn drain(renderer: &mut LiveRenderer) -> Vec<i16> {
        let mut out = Vec::new();
        while !renderer.finished {
            if let Some(block) = renderer.step(true) {
                out.extend(block);
            }
        }
        out
    }

    fn left_of(interleaved: &[i16]) -> Vec<i16> {
        interleaved.iter().step_by(2).copied().collect()
    }

    #[test]
    fn live_blocks_concatenate_to_render_entry() {
        for blob in [note_blob(), loop_blob()] {
            let rendered = render_entry(blob.clone(), Arc::new(FakeBank), 0, 32728.0, 64, 2.0, 2, 127, Vec::new(), None, None).expect("render");
            let mut renderer = live(blob);
            let samples = drain(&mut renderer);
            assert_eq!(left_of(&samples), rendered.left);
            assert_eq!(renderer.emitted as usize, rendered.left.len());
            assert_eq!(renderer.loop_detected(), rendered.looped);
        }
    }

    #[test]
    fn live_marks_match_render_entry() {
        let rendered = render_entry(loop_blob(), Arc::new(FakeBank), 0, 32728.0, 64, 2.0, 2, 127, Vec::new(), None, None).expect("render");
        let mut renderer = live(loop_blob());
        drain(&mut renderer);
        assert_eq!(renderer.loop_marks(), rendered.loop_marks);
    }

    #[test]
    fn a_cancelled_render_stops_without_a_result() {
        let cancel = Cancel::new();
        cancel.set();
        let rendered = render_entry(note_blob(), Arc::new(FakeBank), 0, 32728.0, 64, 2.0, 2, 127, Vec::new(), None, Some(&cancel));
        assert!(rendered.is_none());
    }

    #[test]
    fn a_looping_sequence_reports_marks_inside_its_length() {
        let mut renderer = live(loop_blob());
        drain(&mut renderer);
        let (start, end) = renderer.loop_marks().expect("loop marks");
        assert!(0 <= start && start < end && end <= renderer.emitted);
    }

    #[test]
    fn a_clone_at_the_midpoint_continues_to_the_same_tail() {
        for blob in [note_blob(), loop_blob()] {
            let full = drain(&mut live(blob.clone()));
            let mid = (full.len() / 4) as i64;
            let mut renderer = live(blob);
            let mut head = Vec::new();
            while renderer.emitted < mid && !renderer.finished {
                if let Some(block) = renderer.step(true) {
                    head.extend(block);
                }
            }
            let mut snapshot = renderer.clone();
            let tail = drain(&mut snapshot);
            assert_eq!([head.clone(), tail].concat(), full);
            let rest = drain(&mut renderer);
            assert_eq!([head, rest].concat(), full);
        }
    }

    #[test]
    fn fast_forward_then_continue_matches_the_tail() {
        for blob in [note_blob(), loop_blob()] {
            let full = drain(&mut live(blob.clone()));
            let mid = (full.len() / 3) as i64;
            let mut renderer = live(blob);
            let emitted = renderer.fast_forward_to(mid);
            assert!(emitted >= mid);
            let tail = drain(&mut renderer);
            assert_eq!(tail, full[2 * emitted as usize..].to_vec());
        }
    }

    #[test]
    fn silent_steps_then_produced_steps_give_the_same_tail() {
        for blob in [note_blob(), loop_blob()] {
            let full = drain(&mut live(blob.clone()));
            let mid = (full.len() / 3) as i64;
            let mut renderer = live(blob);
            while renderer.emitted < mid && !renderer.finished {
                assert!(renderer.step(false).is_none());
            }
            let emitted = renderer.emitted as usize;
            let tail = drain(&mut renderer);
            assert_eq!(tail, full[2 * emitted..].to_vec());
        }
    }

    fn sequence_bytes(archive: &crate::ctr::archive::CtrArchive, sound: &crate::ctr::archive::Sound) -> Vec<u8> {
        archive.sequence_blob(sound).expect("blob")
    }

    /// Checks every sequence of the 3DS image named by DUALRIP_CTR_LIVE_ROM through the engine path.
    #[test]
    #[ignore]
    fn live_matches_render_entry_on_every_sequence() {
        let Some(rom) = std::env::var_os("DUALRIP_CTR_LIVE_ROM") else { return };
        let rate = 32728.0;
        let (mut sequences, mut looped, mut resumed, mut mismatches) = (0usize, 0usize, 0usize, Vec::new());
        for archive in crate::open::open_ctr_rom(std::path::Path::new(&rom), None).expect("archives") {
            for sound in archive.sounds.iter().filter(|sound| sound.kind_label() == "seq") {
                let blob = sequence_bytes(&archive, sound);
                let prio = if sound.channel_prio == 0 { 64 } else { i32::from(sound.channel_prio) };
                let volume = i32::from(sound.volume.unwrap_or(127));
                let start = sound.start_offset as usize;
                let bank = |archive: &crate::ctr::archive::CtrArchive| Arc::new(archive.sequence_lookup(sound).expect("bank"));
                let whole = render_entry(blob.clone(), bank(&archive), start, rate, prio, 2.0, 2, volume, Vec::new(), None, None).expect("render");
                let mut interleaved = Vec::with_capacity(2 * whole.left.len());
                for (l, r) in whole.left.iter().zip(&whole.right) {
                    interleaved.push(*l);
                    interleaved.push(*r);
                }
                sequences += 1;
                looped += usize::from(whole.loop_marks.is_some());
                let name = sound.name.clone();
                let mut live = LiveRenderer::new(blob, bank(&archive), start, rate, prio, 2.0, 2, volume);
                let samples = drain(&mut live);
                if samples != interleaved {
                    mismatches.push(format!("{name}: live"));
                }
                if live.loop_marks() != whole.loop_marks {
                    mismatches.push(format!("{name}: marks"));
                }
                let mid = (whole.left.len() / 2) as i64;
                let mut partial = LiveRenderer::new(sequence_bytes(&archive, sound), bank(&archive), start, rate, prio, 2.0, 2, volume);
                let mut head = Vec::new();
                while partial.emitted < mid && !partial.finished {
                    head.extend(partial.step(true).unwrap_or_default());
                }
                let mut snapshot = partial.clone();
                let tail = drain(&mut snapshot);
                resumed += 1;
                if [head, tail].concat() != interleaved {
                    mismatches.push(format!("{name}: resume"));
                }
                let mut racer = LiveRenderer::new(sequence_bytes(&archive, sound), bank(&archive), start, rate, prio, 2.0, 2, volume);
                let at = racer.fast_forward_to(mid) as usize;
                let rest = drain(&mut racer.clone());
                if 2 * at > interleaved.len() || rest[..] != interleaved[2 * at..] {
                    mismatches.push(format!("{name}: fast forward"));
                }
                racer.fast_forward_to(i64::MAX);
                if racer.emitted as usize != whole.left.len() {
                    mismatches.push(format!("{name}: length pass"));
                }
                if racer.audible != interleaved.iter().any(|&value| value != 0) {
                    mismatches.push(format!("{name}: audible"));
                }
            }
        }
        println!("ctr live check: sequences={sequences} looped={looped} resumed={resumed} mismatches={}", mismatches.len());
        for line in &mismatches {
            println!("mismatch {line}");
        }
        assert!(mismatches.is_empty());
    }

    /// Writes one line per sequence of the 3DS image named by DUALRIP_CTR_DUMP, for a cross-check against a reference dump.
    #[test]
    #[ignore]
    fn dump_live_steps_for_every_sequence() {
        let (Some(rom), Some(out)) = (std::env::var_os("DUALRIP_CTR_DUMP"), std::env::var_os("DUALRIP_CTR_DUMP_OUT")) else { return };
        let mut lines = String::new();
        for (archive_no, archive) in crate::open::open_ctr_rom(std::path::Path::new(&rom), None).expect("archives").iter().enumerate() {
            for sound in archive.sounds.iter().filter(|sound| sound.kind_label() == "seq") {
                let blob = sequence_bytes(archive, sound);
                let prio = if sound.channel_prio == 0 { 64 } else { i32::from(sound.channel_prio) };
                let volume = i32::from(sound.volume.unwrap_or(127));
                let bank = Arc::new(archive.sequence_lookup(sound).expect("bank"));
                let mut live = LiveRenderer::new(blob, bank, sound.start_offset as usize, 32728.0, prio, 2.0, 2, volume);
                let mut sizes = Vec::new();
                let mut bytes = Vec::new();
                loop {
                    let block = live.step(true);
                    sizes.push(block.as_ref().map_or(0, |samples| samples.len() / 2).to_string());
                    for value in block.unwrap_or_default() {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    if live.finished {
                        break;
                    }
                }
                let marks = match live.loop_marks() {
                    Some((start, end)) => format!("{start}:{end}"),
                    None => "-".to_string(),
                };
                let sizes_text = sizes.join(",");
                lines.push_str(&format!(
                    "{archive_no} {} {} steps={} sizes={} samples={} marks={marks} emitted={}\n",
                    sound.index,
                    sound.name,
                    sizes.len(),
                    crate::sha256::hex(&crate::sha256::digest(sizes_text.as_bytes())),
                    crate::sha256::hex(&crate::sha256::digest(&bytes)),
                    live.emitted,
                ));
            }
        }
        std::fs::write(out, lines).unwrap();
    }
}
