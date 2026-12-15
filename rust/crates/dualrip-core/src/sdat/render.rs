//! Driver clock loop: one block per mixer tick, mixed and clipped to int16.

use super::channel::put;
use super::cprims::{CS_DECAY, CS_NONE, CS_RELEASE, CS_START, SECONDS_PER_CLOCK, TS_END};
use super::sbnk::BankEntry;
use super::sequencer::Player;
use super::swar::DecodedWave;
use crate::channels::{Channels, Owner, Recorded};
use crate::choices::Forced;
use crate::period::{digest, loop_end, outlasts, rests_to_jump};

/// Output of a finished render.
pub struct Rendered {
    /// Interleaved stereo samples.
    pub audio: Vec<i16>,
    /// Loop detected flag.
    pub looped: bool,
    /// Loop start and end in samples.
    pub loop_marks: Option<(i64, i64)>,
    /// Refused notes by reason and count.
    pub refusals: Vec<(&'static str, i32)>,
    /// Taps of each channel over the render, when a recording channel view was set.
    pub taps: Option<Recorded>,
}

/// Renderer that produces int16 stereo blocks and can be resumed.
#[derive(Clone)]
pub struct LiveRenderer {
    /// Player state of the sequence.
    pub ply: Player,
    rate: f64,
    sps: f64,
    hold_seconds: f64,
    seconds_into: f64,
    next_clock: f64,
    /// Samples advanced so far, recorded or not.
    pub total: i64,
    /// Samples recorded so far.
    pub emitted: i64,
    recording: bool,
    tick0_ran: bool,
    ended_at: Option<i64>,
    /// A non-zero sample was rendered.
    pub audible: bool,
    /// Render has ended.
    pub finished: bool,
    /// Frame where the sound fell silent for good, or None while it has not.
    pub cut: Option<i64>,
    /// Channel view of the mix: taps of each voice or track and the ones muted, None for the plain mix.
    pub channels: Option<Channels>,
}

impl LiveRenderer {
    /// Returns a renderer over one sequence, its bank and its wave archives.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        blob: Vec<u8>,
        start_offset: usize,
        bank: Vec<BankEntry>,
        wave_arc: Vec<Option<Vec<DecodedWave>>>,
        entry_volume: i32,
        rate: f64,
        hold_seconds: f64,
        player_prio: i32,
    ) -> LiveRenderer {
        Self::with_variables(blob, start_offset, bank, wave_arc, entry_volume, rate, hold_seconds, player_prio, &[], &[])
    }

    /// Returns a renderer like new, with the variables the game writes once the sound has started.
    #[allow(clippy::too_many_arguments)]
    pub fn with_variables(
        blob: Vec<u8>,
        start_offset: usize,
        bank: Vec<BankEntry>,
        wave_arc: Vec<Option<Vec<DecodedWave>>>,
        entry_volume: i32,
        rate: f64,
        hold_seconds: f64,
        player_prio: i32,
        variables: &[(u8, i16)],
        forced: &[Forced],
    ) -> LiveRenderer {
        let volume = super::cprims::cnv_scale(entry_volume as u8) as i32;
        let mut ply = Player::new(blob, bank, wave_arc, rate, volume, player_prio);
        ply.setup(start_offset);
        for &(var, value) in variables {
            ply.variables[usize::from(var)] = i32::from(value);
        }
        ply.passes.forced = forced.to_vec();
        ply.timer();
        LiveRenderer {
            ply,
            rate,
            sps: 1.0 / rate,
            hold_seconds,
            seconds_into: 0.0,
            next_clock: SECONDS_PER_CLOCK,
            total: 0,
            emitted: 0,
            recording: false,
            tick0_ran: false,
            ended_at: None,
            audible: false,
            finished: false,
            cut: None,
            channels: None,
        }
    }

    /// Returns the loop marks of the sequence, or None when it has none.
    pub fn loop_marks(&self) -> Option<(i64, i64)> {
        let ply = &self.ply;
        let start = ply.loop_start_sample?;
        let end = ply.loop_end_sample.unwrap_or(0);
        if end > start {
            Some((start, end))
        } else {
            None
        }
    }

    /// Returns true when the track holds its note until the end of its loop pass.
    fn holds(&self, t: usize) -> bool {
        let trk = &self.ply.tracks[t];
        if trk.wait_chn {
            return true;
        }
        let blob = &self.ply.blob;
        let Some(at) = trk.note_at else { return false };
        // 0x80 is the rest command, 0x94 the goto
        let Some(span) = rests_to_jump(|p| blob.get(p).copied(), at, 0x80, 0x94, false) else { return false };
        if !span.positions.contains(&trk.pos) || !outlasts(trk.note_len, &span) {
            return false;
        }
        // the channel of the track's last note still plays it
        let Some(c) = trk.note_chn.and_then(|k| self.ply.channels.get(k)) else { return false };
        c.state != CS_NONE && c.note_pos == Some((t, at)) && trk.visited.contains_key(&span.target)
    }

    /// Feeds the state to the repetition, then looks for the loop.
    fn observe(&mut self) {
        let ply = &self.ply;
        let mut state = Vec::new();
        for c in &ply.channels {
            c.state(&mut state);
        }
        for &t in &ply.track_ids {
            ply.tracks[t].state(&mut state);
        }
        put(&mut state, &[i64::from(ply.tempo), i64::from(ply.tempo_rate), i64::from(ply.master_vol), i64::from(ply.sseq_vol), i64::from(ply.prio)]);
        // the tempo phase of a running track must come back each period
        let frozen = ply.tempo == 0 && ply.tempo_count < 240;
        if !frozen && ply.track_ids.iter().any(|&t| !(ply.tracks[t].state[TS_END] || ply.tracks[t].wait_chn)) {
            put(&mut state, &[i64::from(ply.tempo_count)]);
        }
        put(&mut state, &ply.variables.map(i64::from));
        put(&mut state, &ply.track_ids.iter().map(|&t| t as i64).collect::<Vec<i64>>());
        self.ply.frame_at.push(self.emitted);
        // a tick ran since the last frame, tempo 0 means no tick runs again
        let ply = &mut self.ply;
        let ticked = (ply.tempo == 0 && ply.tempo_count < 240) || ply.tick_at.last() != Some(&ply.ticks);
        ply.tick_at.push(ply.ticks);
        if self.ply.channels.iter().any(|c| c.state != CS_NONE && c.reg.enable) {
            self.ply.voiced = Some(self.ply.frame_at.len());
        }
        self.ply.rep.feed(digest(&state), Vec::new(), Vec::new(), ticked);
        self.loop_by_period();
    }

    /// Returns true when the state the repetition leaves out cannot change the sound.
    fn settled(&self, heading: bool) -> bool {
        let ply = &self.ply;
        if ply.track_ids.is_empty() {
            return false;
        }
        // no tick runs again: no track moves, no note length counts
        let frozen = ply.tempo == 0 && ply.tempo_count < 240;
        let start = ply.rep.periodic_from.map(|f| ply.frame_at[f]);
        for &t in &ply.track_ids {
            let trk = &ply.tracks[t];
            // a pass without draws of its own replays identically
            let replayed = start.is_some_and(|s| ply.passes.replayed(t as u32, s));
            if !(frozen || trk.state[TS_END] || self.holds(t) || replayed) {
                return false;
            }
        }
        let recent = self.recent();
        for (k, c) in ply.channels.iter().enumerate() {
            // a note of the last period counts down as the one a period before did
            if c.state == CS_NONE || recent.is_some_and(|r| c.starts.since.is_some_and(|s| s >= r)) {
                continue;
            }
            // a counting note ends by itself unless its track holds it
            if !frozen && c.note_length > 0 {
                let Some((t, at)) = c.note_pos else { return false };
                if ply.tracks[t].note_at != Some(at) || ply.tracks[t].note_chn != Some(k) || !self.holds(t) {
                    return false;
                }
            }
        }
        ply.channels
            .iter()
            .filter(|c| c.state != CS_NONE && c.reg.enable)
            .all(|c| recent.is_some_and(|r| c.starts.since.is_some_and(|s| s >= r)) || if heading { c.heads_to_loop() } else { c.in_loop() })
    }

    /// Returns the output sample where the repetition's last period began, or None.
    fn recent(&self) -> Option<i64> {
        let ply = &self.ply;
        ply.rep.period.map(|p| ply.frame_at[ply.frame_at.len() - p])
    }

    /// Sets the loop from the repeating period and the channels sounding longer than it.
    fn loop_by_period(&mut self) {
        if self.ply.closed {
            return;
        }
        self.ply.exact = self.ply.rep.period.is_some() && self.settled(false);
        let (true, Some(p), Some(i)) = (self.ply.exact, self.ply.rep.period, self.ply.rep.periodic_from) else {
            self.ply.exact_from = None;
            self.ply.exact_pass = None;
            return;
        };
        // a period without voices ends the sound instead of looping
        if self.ply.voiced.is_none_or(|v| v + p <= self.ply.frame_at.len()) {
            self.cut = Some(self.ply.voiced.map_or(0, |v| self.ply.frame_at[v]));
            self.ply.closed = true;
            self.finished = true;
            return;
        }
        self.place(i, p);
    }

    /// Sets the loop of a sound that repeats with a fixed period from a frame on.
    fn place(&mut self, i: usize, p: usize) {
        let start = self.ply.frame_at[i];
        let recent = self.ply.frame_at[self.ply.frame_at.len() - p];
        let held: Vec<usize> = (0..self.ply.channels.len())
            .filter(|&k| {
                let c = &self.ply.channels[k];
                c.state != CS_NONE && c.reg.enable && c.starts.since.is_none_or(|s| s < recent)
            })
            .collect();
        if held.is_empty() && self.ply.passes.lead.is_some() {
            // the sequence loops on its loop points
            self.ply.exact_from = Some((start, p));
            return;
        }
        if held.is_empty() {
            // every channel starts again each period
            let end = self.ply.frame_at[i + p];
            self.close(start, end);
            return;
        }
        let mut t0 = start;
        for &k in &held {
            let Some(s) = self.ply.channels[k].loop_since() else { return };
            t0 = t0.max(s);
        }
        let mut w = held[0];
        for &k in &held[1..] {
            if self.ply.channels[k].period() > self.ply.channels[w].period() {
                w = k;
            }
        }
        let c = &self.ply.channels[w];
        let upto = self.emitted;
        let Some(first) = c.first_start(t0, upto) else { return };
        let fs = SECONDS_PER_CLOCK * self.rate;
        if let Some(last) = loop_end(first, c.period(), p, &self.ply.frame_at, fs, upto, |t, tol| c.nearest_start(t, tol, upto)) {
            self.close(first, last);
        }
    }

    /// Closes the loop from first to last sample, stopping the tracks and channels.
    fn close(&mut self, first: i64, last: i64) {
        self.ply.close(first, last);
        self.cut = self.ply.cut;
        self.finished = true;
    }

    /// Returns the block recorded by one driver clock advance when produce is set.
    pub fn step(&mut self, produce: bool) -> Option<Vec<i16>> {
        let frozen = self.ply.tempo == 0 && self.ply.tempo_count < 240;
        if !self.ply.any_channel_active() && (self.ply.all_tracks_ended() || frozen) {
            self.finished = true;
            return None;
        }
        let idle = frozen || self.ply.track_ids.iter().all(|&t| self.ply.tracks[t].state[TS_END] || self.ply.tracks[t].wait_chn);
        if idle {
            // an endless note muted for good is released at once
            for c in self.ply.channels.iter_mut() {
                if (CS_DECAY..CS_RELEASE).contains(&c.state)
                    && c.note_length <= 0
                    && (c.reg.format == 3 || c.reg.repeat_mode == 1)
                    && c.reg.volume_mul == 0
                    && !(c.mod_type == 1 && c.mod_depth != 0)
                {
                    c.release();
                }
            }
            match self.ended_at {
                None => self.ended_at = Some(self.total),
                Some(at) => {
                    // the loop is still to be found
                    let waiting = !self.ply.closed && self.settled(true);
                    if (self.total - at) as f64 > self.hold_seconds * self.rate && !waiting {
                        for channel in self.ply.channels.iter_mut() {
                            let in_envelope = channel.state > CS_START && channel.state < CS_RELEASE;
                            if in_envelope && channel.note_length <= 0 && (channel.reg.format == 3 || channel.reg.repeat_mode == 1) {
                                channel.release();
                            }
                        }
                    }
                }
            }
        } else {
            self.ended_at = None;
        }

        let mut n = ((self.next_clock - self.seconds_into) / self.sps) as i64 + 1;
        if n < 1 {
            n = 1;
        }
        let n = n as usize;

        self.ply.now_sample = self.emitted;
        let mut left: Option<Vec<i64>> = None;
        let mut right: Option<Vec<i64>> = None;
        if self.recording && !self.ply.closed {
            self.observe();
            if self.finished {
                // the loop closed on what was already played
                return None;
            }
        }
        // mixed until a sound is heard, so the length pass knows a silent render
        let mix = produce || (self.recording && !self.audible);
        let order: Vec<usize> =
            (0..self.ply.channels.len()).filter(|&i| self.ply.channels[i].state != CS_NONE && self.ply.channels[i].reg.enable).collect();
        for &index in &order {
            self.ply.channels[index].kill_after_block = false;
        }
        // only what is recorded goes to the channels, so their taps follow the output
        let tapping = self.recording && mix;
        if let Some(view) = self.channels.as_mut().filter(|_| tapping) {
            view.begin(n);
        }
        for &index in order.iter() {
            let wave_index = self.ply.channels[index].reg.source;
            let wave = wave_index.and_then(|w| {
                let channel = &self.ply.channels[index];
                channel.reg.archive.and_then(|archive| self.ply.wave_arc.get(archive).and_then(|slot| slot.as_ref()).and_then(|list| list.get(w)))
            });
            let now_sample = self.ply.now_sample;
            let block = self.ply.channels[index].generate_block(n, mix, wave, now_sample);
            let block = block.filter(|_| mix);
            let heard = match (self.channels.as_mut().filter(|_| tapping), &block) {
                (Some(view), Some(block)) => {
                    // the track by its number in the sequence, the number the driver's track masks use
                    let slot = usize::try_from(self.ply.channels[index].track_id).ok().and_then(|t| self.ply.tracks.get(t));
                    let (track, program) = slot.map_or((-1, -1), |t| (i32::from(t.num), t.patch));
                    view.take(index, Owner { track, program }, &block.left, &block.right)
                }
                _ => true,
            };
            if !heard {
                // a muted voice still tells a silent render from a heard one
                self.audible = self.audible || block.as_ref().is_some_and(|b| b.left.iter().chain(&b.right).any(|&v| v != 0));
            }
            if let Some(block) = block.filter(|_| heard) {
                match (&mut left, &mut right) {
                    (Some(l), Some(r)) => {
                        for (target, value) in l.iter_mut().zip(block.left.iter()) {
                            *target += *value;
                        }
                        for (target, value) in r.iter_mut().zip(block.right.iter()) {
                            *target += *value;
                        }
                    }
                    (None, None) => {
                        left = Some(block.left);
                        right = Some(block.right);
                    }
                    _ => {}
                }
            }
            if self.ply.channels[index].kill_after_block {
                self.ply.channels[index].kill();
            }
        }

        if self.recording {
            self.emitted += n as i64;
        }
        let out = if self.recording && mix {
            let left = left.unwrap_or_else(|| vec![0i64; n]);
            let right = right.unwrap_or_else(|| vec![0i64; n]);
            let mut block = Vec::with_capacity(n * 2);
            for k in 0..n {
                block.push(left[k].clamp(-32768, 32767) as i16);
                block.push(right[k].clamp(-32768, 32767) as i16);
            }
            self.audible = self.audible || block.iter().any(|&value| value != 0);
            Some(block).filter(|_| produce)
        } else {
            None
        };
        self.total += n as i64;
        self.seconds_into += n as f64 * self.sps;
        self.ply.now_sample = self.emitted;
        self.ply.timer();
        if self.ply.closed {
            // the longest loop decided as the tracks ran
            self.finished = true;
            self.cut = self.cut.or(self.ply.cut);
        }
        if self.tick0_ran {
            self.recording = true;
        }
        self.tick0_ran = self.ply.ticked;
        self.next_clock += SECONDS_PER_CLOCK;
        out
    }

    /// Returns true when the repetition found the loop of the sound.
    pub fn loop_detected(&self) -> bool {
        self.ply.loop_detected
    }

    /// Renders silently until emitted reaches target or the render ends, returning emitted.
    pub fn fast_forward_to(&mut self, target: i64) -> i64 {
        while !self.finished && self.emitted < target {
            self.step(false);
        }
        self.emitted
    }

    /// Returns the whole sequence rendered.
    pub fn render(mut self) -> Rendered {
        let mut audio = Vec::new();
        while !self.finished {
            if let Some(block) = self.step(true) {
                audio.extend_from_slice(&block);
            }
        }
        if let Some(cut) = self.cut {
            audio.truncate(2 * cut as usize);
        }
        let looped = self.ply.loop_detected;
        let marks = self.loop_marks();
        let refusals = self.ply.refusals.clone();
        let taps = self.channels.as_mut().and_then(Channels::recorded);
        Rendered { audio, looped, loop_marks: marks, refusals, taps }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sdat::sbnk::NoteDef;

    /// A two-note sound on one looping wave, with a rest between the notes.
    fn sound() -> LiveRenderer {
        let blob = vec![0x81, 0x00, 0x3C, 0x7F, 0x30, 0x40, 0x6F, 0x30, 0x3E, 0x7F, 0x60, 0xFF];
        let note = NoteDef {
            record: 1,
            low_note: 0,
            high_note: 127,
            wave: 0,
            wave_archive: 0,
            note_number: 60,
            attack: 127,
            decay: 0,
            sustain: 127,
            release: 0,
            pan: 64,
        };
        let bank = vec![BankEntry { record: 1, notes: vec![note] }];
        let samples = (0..2000).map(|i| ((i as f64 * 0.1).sin() * 8000.0) as i32).collect();
        let wave = DecodedWave { samples, wave_type: 0, looping: 1, loop_start: 0, length: 2000, time: 0 };
        LiveRenderer::new(blob, 0, bank, vec![Some(vec![wave])], 127, 32728.0, 2.0, 0)
    }

    /// Steps to the end, returning the raw samples and the step count.
    fn drain(r: &mut LiveRenderer) -> (Vec<i16>, usize) {
        let mut out = Vec::new();
        let mut steps = 0;
        while !r.finished {
            if let Some(block) = r.step(true) {
                out.extend_from_slice(&block);
            }
            steps += 1;
        }
        (out, steps)
    }

    /// Steps to the end, cut where the sound fell silent as the batch path does.
    fn live_audio(r: &mut LiveRenderer) -> Vec<i16> {
        let (mut audio, _) = drain(r);
        if let Some(cut) = r.cut {
            audio.truncate(2 * cut as usize);
        }
        audio
    }

    #[test]
    fn stepping_equals_the_batch_render() {
        let batch = sound().render();
        assert!(!batch.audio.is_empty());
        let mut r = sound();
        assert_eq!(live_audio(&mut r), batch.audio);
        assert_eq!(r.loop_marks(), batch.loop_marks);
        assert_eq!(r.loop_detected(), batch.looped);
    }

    #[test]
    fn a_clone_at_the_midpoint_continues_as_the_tail() {
        let (full, steps) = drain(&mut sound());
        let mut r = sound();
        let mut head = Vec::new();
        for _ in 0..steps / 2 {
            if let Some(block) = r.step(true) {
                head.extend_from_slice(&block);
            }
        }
        let mut copy = r.clone();
        let (tail, _) = drain(&mut r);
        let (copied, _) = drain(&mut copy);
        assert_eq!(tail, copied);
        head.extend_from_slice(&tail);
        assert_eq!(head, full);
    }

    #[test]
    fn fast_forward_then_continue_equals_the_tail() {
        let (full, _) = drain(&mut sound());
        let mut r = sound();
        let target = (full.len() / 4) as i64;
        let emitted = r.fast_forward_to(target);
        assert!(emitted >= target);
        let (tail, _) = drain(&mut r);
        assert_eq!(tail, full[2 * emitted as usize..]);
        assert_eq!(r.emitted, emitted + (tail.len() / 2) as i64);
    }

    #[test]
    fn silent_steps_then_produced_steps_give_the_tail() {
        let (full, steps) = drain(&mut sound());
        let mut r = sound();
        for _ in 0..steps / 3 {
            assert!(r.step(false).is_none());
        }
        let emitted = r.emitted;
        let (tail, _) = drain(&mut r);
        assert_eq!(tail, full[2 * emitted as usize..]);
    }

    /// Checks every sequence of the SDAT files listed in the live-check environment variable, separated by semicolons.
    #[test]
    #[ignore]
    fn live_matches_batch_on_every_sequence() {
        let Some(list) = std::env::var_os("DUALRIP_LIVE_CHECK") else { return };
        let rate = 44100.0;
        let (mut sounds, mut loops, mut failures) = (0usize, 0usize, Vec::new());
        for path in list.to_string_lossy().split(';').filter(|p| !p.is_empty()) {
            let sdat = crate::open::open_sdat(std::path::Path::new(path)).expect("sdat");
            assert!(sdat.program.is_none(), "{path} has a driver, the batch path uses it");
            // name, blob, start offset, volume, priority, resolved bank
            let mut cases = Vec::new();
            for (index, sequence) in sdat.sequences.iter().enumerate() {
                let Some(file_id) = sequence.file_id else { continue };
                let Some(blob) = sdat.sequence_events(file_id) else { continue };
                let bank_id = sequence.bank_id as usize;
                let target = crate::bankmap::Target { index, bank_id, offset: Some(0) };
                let resolver = crate::bankmap::BankResolver::new(&sdat, &[target], &blob, &[]);
                let resolved = resolver.resolve(&sdat, index, bank_id, 0);
                let name = format!("SSEQ {index}");
                cases.push((name, blob, 0, i32::from(sequence.volume), i32::from(sequence.channel_pressure), resolved));
            }
            for (arc_id, archive) in sdat.sequence_archives.iter().enumerate() {
                let targets: Vec<crate::bankmap::Target> = archive
                    .entries
                    .iter()
                    .enumerate()
                    .map(|(position, entry)| crate::bankmap::Target {
                        index: position,
                        bank_id: entry.bank_id as usize,
                        offset: usize::try_from(entry.offset).ok(),
                    })
                    .collect();
                let resolver = crate::bankmap::BankResolver::new(&sdat, &targets, &archive.events, &[]);
                for (position, entry) in archive.entries.iter().enumerate() {
                    let Ok(offset) = usize::try_from(entry.offset) else { continue };
                    let bank_id = entry.bank_id as usize;
                    let resolved = resolver.resolve(&sdat, position, bank_id, offset);
                    let name = format!("SEQARC {arc_id} {position}");
                    cases.push((name, archive.events.clone(), offset, i32::from(entry.volume), i32::from(entry.channel_pressure), resolved));
                }
            }
            for (name, blob, offset, volume, priority, resolved) in cases {
                let Some((bank, archives)) = sdat.bank(resolved) else { continue };
                // one render per program variable value, as the export does
                let mut sets: Vec<Vec<(u8, i16)>> = Vec::new();
                match crate::bankmap::game_program_variable(&blob, offset).zip(sdat.bank_meta(resolved)) {
                    Some((var, meta)) => {
                        let mut groups: Vec<usize> = Vec::new();
                        for (p, entry) in meta.entries.iter().enumerate() {
                            if !groups.iter().any(|&g| meta.entries[g] == *entry) {
                                groups.push(p);
                            }
                        }
                        sets.extend(groups.into_iter().map(|p| vec![(var, p as i16)]));
                    }
                    None => sets.push(Vec::new()),
                }
                for variables in sets {
                    let make = || {
                        LiveRenderer::with_variables(
                            blob.clone(),
                            offset,
                            bank.clone(),
                            archives.clone(),
                            volume,
                            rate,
                            2.0,
                            priority,
                            &variables,
                            &[],
                        )
                    };
                    let batch = make().render();
                    sounds += 1;
                    if batch.loop_marks.is_some() {
                        loops += 1;
                    }
                    let label = format!("{path} {name} {variables:?}");
                    let mut live = make();
                    let (raw, _) = drain(&mut live);
                    let cut = live.cut.map_or(raw.len(), |c| (2 * c as usize).min(raw.len()));
                    if raw[..cut] != batch.audio[..] {
                        failures.push(format!("{label}: audio"));
                    }
                    if live.loop_marks() != batch.loop_marks || live.loop_detected() != batch.looped {
                        failures.push(format!("{label}: loop"));
                    }
                    let mut head = make();
                    let emitted = head.fast_forward_to((raw.len() / 4) as i64);
                    let mut copy = head.clone();
                    let (tail, _) = drain(&mut head);
                    let (copied, _) = drain(&mut copy);
                    if tail != copied || tail[..] != raw[2 * emitted as usize..] {
                        failures.push(format!("{label}: resume"));
                    }
                    let mut racer = make();
                    racer.fast_forward_to(i64::MAX);
                    if racer.audible != batch.audio.iter().any(|&value| value != 0) {
                        failures.push(format!("{label}: audible"));
                    }
                }
            }
        }
        println!("live check: {sounds} renders, {loops} with loop marks, {} mismatches", failures.len());
        for failure in failures.iter().take(20) {
            println!("mismatch {failure}");
        }
        assert!(failures.is_empty());
    }
}
