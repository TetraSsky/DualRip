//! Renders a sound by running the ROM's sound driver.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::cpu::{CpuError, CpuResult};
use super::driver::{Driver, Mem, Watch, DATA, SHARED};
use super::locate::Entry;
use super::mixer::{Voice, Waves};
use crate::channels::{Channels, Owner};
use crate::choices::Forced;
use crate::period::{digest, loop_end, outlasts, rests_to_jump, Passes, Repetition};
use crate::sdat::cprims::SECONDS_PER_CLOCK;
use crate::sdat::sequencer::{sequence_variables, Player};

/// Size of a player record.
const PLAYER_SIZE: u32 = 0x24;
/// Size of a track record.
const TRACK_SIZE: u32 = 0x40;
/// Size of a voice record.
const VOICE_SIZE: u32 = 0x54;
/// Read position that holds a parked track on the endless rest.
const PARK: u32 = DATA - 0x10;
/// Driver code of an endless rest, where a parked track waits.
const PARK_CODE: [u8; 5] = [0x80, 0xFF, 0xFF, 0xFF, 0x7F];
/// Offset of the wait countdown of a track.
const TRACK_WAIT: usize = 0x20;
/// Offset of the remaining note length of a voice.
const VOICE_LENGTH: usize = 0x34;
/// Offset of the tempo counter of a player.
const PLAYER_TEMPO_COUNTER: usize = 0x1C;
/// Offset of the LFO depth of a voice.
const LFO_DEPTH: usize = 0x2A;
/// Offset of the four LFO counter bytes of a voice.
const LFO_COUNTERS: usize = 0x2E;
/// Offset of a voice's sweep counter.
const SWEEP_COUNTER: usize = 0x14;
/// Offset of a voice's sweep pitch.
const SWEEP_PITCH: usize = 0x32;
/// Offset of the return and loop stack of a track.
const TRACK_STACK: usize = 0x2C;
/// Offset of the loop counters of a track.
const TRACK_LOOP_COUNT: usize = 0x38;
/// Offset of the stack depth of a track.
const TRACK_DEPTH: usize = 0x3B;
/// Offset of the portamento key of a track.
const TRACK_PORTA_KEY: usize = 0x14;
/// Offset of the four channel bytes of a track.
const TRACK_CHANNELS: usize = 0x3C;
/// Flag bit of a track's first byte that marks portamento.
const TRACK_PORTA: u8 = 0x20;
/// Offset of the flags byte of a voice, whose bits from 3 up are pending writes.
const VOICE_SYNC: usize = 3;
/// Offset of the trailing word of a voice record, which the state leaves out.
const VOICE_NEXT: usize = 0x50;
/// Offset of the sequence base address of a track.
const TRACK_BASE: usize = 0x24;
/// Offset of the read position of a track.
const TRACK_POS: usize = 0x28;

/// Kind of a loop stack entry, a call or a loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pushed {
    Call,
    Loop,
}

/// Reads and loop passes of one track, kept by the watch.
#[derive(Clone, Debug, Default)]
struct TrackLog {
    visited: HashMap<u32, (i64, i64)>,
    last: Option<u32>,
    parked: bool,
    stamps: HashMap<u32, (i64, i64)>,
    kinds: HashMap<u32, Pushed>,
    inert_checked: Option<(u32, Vec<(Pushed, u32)>, bool, bool)>,
}

/// Tracks the read position of each track as the driver stores it.
#[derive(Clone, Debug, Default)]
pub struct TrackWatch {
    tracks_at: u32,
    voices_at: u32,
    player: u32,
    now: i64,
    trk: HashMap<u32, TrackLog>,
    passes: Passes,
    /// Variables a draw writes.
    rnd_vars: Arc<HashSet<u32>>,
    heard_vars: Arc<HashSet<u32>>,
    /// Heard variables whose low byte alone matters.
    low_vars: Arc<HashSet<u32>>,
    /// Tick at which each voice's note started.
    born: [i64; 16],
    /// Length in ticks each voice's note started with.
    note_len: [i64; 16],
    /// Whether the exact loop is about to close.
    exact: bool,
    /// Whether the longest loop is decided.
    decided: bool,
    /// Whether the sound's loop was found.
    pub loop_detected: bool,
    loop_start: Option<i64>,
    loop_end: Option<i64>,
    closed: bool,
    /// Track whose commands are being read.
    reading: Option<u32>,
    /// Variables at the last read.
    vars_seen: Option<Vec<u8>>,
    var_writer: HashMap<u32, u32>,
    /// Read position of each track after its last note.
    note_at: HashMap<u32, u32>,
    /// Track and read position of each voice's note.
    voice_note: [Option<(u32, u32)>; 16],
    /// Voice of each track's last note.
    note_voice: HashMap<u32, usize>,
    /// Tick and output sample where the lead's last pass began and ended.
    lead_end: Option<(i64, i64, i64, i64)>,
}

impl TrackWatch {
    /// Parks track t on the endless rest and marks it parked.
    fn park(&mut self, mem: &mut Mem, t: u32) {
        let a = self.tracks_at + t * TRACK_SIZE;
        let _ = mem.w32(a + 0x28, PARK);
        if let Some(st) = self.trk.get_mut(&t) {
            st.parked = true;
            st.last = Some(PARK);
        }
    }

    /// Returns true when track t is parked.
    fn parked(&self, t: u32) -> bool {
        self.trk.get(&t).is_some_and(|s| s.parked)
    }

    /// Returns the track indices listed in the player's table.
    fn player_tracks(&self, mem: &mut Mem) -> Vec<u32> {
        mem.read(self.player + 8, 16).unwrap_or_default().into_iter().filter(|&b| b != 0xFF).map(u32::from).collect()
    }

    /// Returns true when track u has ended or is parked.
    fn ended(&self, mem: &mut Mem, u: u32) -> bool {
        let a = self.tracks_at + u * TRACK_SIZE;
        mem.r8(a).unwrap_or(0) & 1 == 0 || mem.r32(a + 0x28).unwrap_or(0) == 0 || self.parked(u)
    }

    /// Returns true once the sound's loop is found, when track t ends a pass of its loop.
    fn loop_pass(&mut self, mem: &mut Mem, t: u32, start: (i64, i64), at: u32) -> bool {
        let running: Vec<u32> = self
            .player_tracks(mem)
            .into_iter()
            .filter(|&u| {
                self.trk.contains_key(&u) && (u == t || !(self.ended(mem, u) || mem.r8(self.tracks_at + u * TRACK_SIZE).unwrap_or(0) & 0x10 != 0))
            })
            .collect();
        let alive: Vec<u32> = self.player_tracks(mem).into_iter().filter(|&u| self.trk.contains_key(&u) && !self.ended(mem, u)).collect();
        let ends = self.ends(mem, t, &running);
        let (now, tick) = (self.now, i64::from(mem.r32(SHARED + 0x40).unwrap_or(0)));
        if self.passes.ended(t, (start.0, Some(start.1)), now, Some(tick), ends, &running, &alive, i64::from(at)) && !self.closed && !self.exact {
            let first = self.passes.loop_from.unwrap_or(now);
            self.loop_detected = true;
            self.loop_start = Some(first);
            self.loop_end = Some(now);
            self.closed = true;
            self.decided = true;
            let tracks: Vec<u32> = mem.read(self.player + 8, 16).unwrap_or_default().into_iter().filter(|&b| b != 0xFF).map(u32::from).collect();
            for u in tracks {
                if u != t && self.trk.contains_key(&u) && !self.ended(mem, u) {
                    self.park(mem, u);
                }
            }
        } else if self.passes.lead == Some(t) && !self.closed {
            self.lead_end = Some((start.1, start.0, tick, now));
        }
        self.closed
    }

    /// Returns the variables and note ends that track t's pass end holds.
    fn ends(&self, mem: &mut Mem, t: u32, running: &[u32]) -> Vec<i64> {
        let mut v = mem.read(SHARED + 0x20, 32).unwrap_or_default();
        v.extend(mem.read(SHARED + 0x260, 32).unwrap_or_default());
        let other = |i: u32| self.var_writer.get(&i).is_some_and(|&u| u != t && running.contains(&u));
        let mut out: Vec<i64> = (0..32usize)
            .map(|i| {
                if self.rnd_vars.contains(&(i as u32)) || other(i as u32) || !self.heard_vars.contains(&(i as u32)) {
                    i64::MIN
                } else {
                    let high = if self.low_vars.contains(&(i as u32)) { 0 } else { v[2 * i + 1] };
                    i64::from(u16::from_le_bytes([v[2 * i], high]))
                }
            })
            .collect();
        let tick = i64::from(mem.r32(SHARED + 0x40).unwrap_or(0));
        let mut notes: Vec<[i64; 4]> = Vec::new();
        for ch in 0..16usize {
            let c = mem.read(self.voices_at + ch as u32 * VOICE_SIZE, VOICE_SIZE as usize).unwrap_or_default();
            // a released voice no longer points to its track
            let note = self.voice_note[ch];
            if c[3] & 1 == 0 || note.is_some_and(|n| n.0 != t && running.contains(&n.0)) {
                continue;
            }
            let (kind, when) = if c[2] < 3 {
                // held note: remaining length, -1 when it has no end
                let length = i32::from_le_bytes([c[0x34], c[0x35], c[0x36], c[0x37]]);
                (0, if length > 0 { i64::from(length) } else { -1 })
            } else if note.is_some_and(|n| n.0 == t) {
                // its own released notes ring as its draws left them
                continue;
            } else {
                // released voice: ticks since its note started
                (1, tick - self.born[ch])
            };
            notes.push([note.map_or(-1, |n| i64::from(n.0)), note.map_or(-1, |n| i64::from(n.1)), kind, when]);
        }
        notes.sort_unstable();
        out.extend(notes.into_iter().flatten());
        out
    }
}

impl Watch for TrackWatch {
    fn store(&mut self, mem: &mut Mem, addr: u32, value: u32, size: u32) {
        let tick = i64::from(mem.r32(SHARED + 0x40).unwrap_or(0));
        if addr < self.tracks_at {
            let (ch, off) = ((addr - self.voices_at) / VOICE_SIZE, (addr - self.voices_at) % VOICE_SIZE);
            if ch < 16 && off == 0x4C && size == 4 {
                self.born[ch as usize] = tick;
                self.note_len[ch as usize] = i64::MIN;
            }
            // the note-on clears the length, then sets it, in the tick the voice is handed over
            if ch < 16 && off == VOICE_LENGTH as u32 && size == 4 && tick == self.born[ch as usize] {
                self.note_len[ch as usize] = self.note_len[ch as usize].max(i64::from(value as i32));
            }
            if ch < 16 && off == 0x4C && size == 4 && value >= self.tracks_at && value < self.tracks_at + 32 * TRACK_SIZE {
                // the note-on hands the voice to its track
                let t = (value - self.tracks_at) / TRACK_SIZE;
                let at = mem.r32(value + 0x28).unwrap_or(0);
                self.note_at.insert(t, at);
                self.note_voice.insert(t, ch as usize);
                self.voice_note[ch as usize] = Some((t, at));
            }
            return;
        }
        let (t, off) = ((addr - self.tracks_at) / TRACK_SIZE, (addr - self.tracks_at) % TRACK_SIZE);
        let a = self.tracks_at + t * TRACK_SIZE;
        let now = self.now;
        if off == 0x24 && size == 4 {
            self.trk.insert(t, TrackLog::default());
            self.passes.restart(t);
            return;
        }
        if size != 4 || !self.trk.contains_key(&t) {
            return;
        }
        if off == 0x28 {
            // the variables changed since the last read were written by the track that read then
            let mut v = mem.read(SHARED + 0x20, 32).unwrap_or_default();
            v.extend(mem.read(SHARED + 0x260, 32).unwrap_or_default());
            if let (Some(seen), Some(r)) = (self.vars_seen.as_ref(), self.reading) {
                for i in 0..32u32 {
                    let k = 2 * i as usize;
                    if v[k..k + 2] != seen[k..k + 2] {
                        self.var_writer.insert(i, r);
                    }
                }
            }
            self.vars_seen = Some(v);
            self.reading = Some(t);
        }
        let Some(st) = self.trk.get_mut(&t) else { return };
        if (0x2C..0x38).contains(&off) {
            let slot = (off - 0x2C) / 4;
            st.stamps.insert(slot, (now, tick));
            let kind = if value >= 4 && mem.r8(value - 4).unwrap_or(0) == 0x95 { Pushed::Call } else { Pushed::Loop };
            st.kinds.insert(slot, kind);
            return;
        }
        if off != 0x28 {
            return;
        }
        let old = st.last.replace(value);
        let base = mem.r32(a + 0x24).unwrap_or(0);
        let pos = value.wrapping_sub(base);
        let Some(old) = old else { return };
        if value == old.wrapping_add(1) {
            let at = old.wrapping_sub(base);
            st.visited.entry(at).or_insert((now, tick));
            return;
        }
        if st.parked {
            return;
        }
        let goto_dest = mem.r32(old.wrapping_sub(3)).unwrap_or(0) & 0xFF_FFFF;
        let depth = mem.r8(a + 0x3B).unwrap_or(0);
        if mem.r8(old.wrapping_sub(4)).unwrap_or(0) == 0x94 && value == base.wrapping_add(goto_dest) {
            if let Some(&first) = st.visited.get(&pos) {
                if self.loop_pass(mem, t, first, pos) {
                    self.park(mem, t);
                    return;
                }
                if let Some(st) = self.trk.get_mut(&t) {
                    st.visited.clear();
                }
            }
        } else if depth > 0
            && mem.r8(old.wrapping_sub(1)).unwrap_or(0) == 0xFC
            && value == mem.r32(a + 0x2C + 4 * (depth - 1)).unwrap_or(0)
            && mem.r8(a + 0x38 + depth - 1).unwrap_or(1) == 0
        {
            let stamp = st.stamps.get(&(depth - 1)).copied().unwrap_or((now, tick));
            if self.loop_pass(mem, t, stamp, pos) {
                if let Some(st) = self.trk.get_mut(&t) {
                    st.last = Some(old);
                }
                let _ = mem.w32(a + 0x28, old);
                let _ = mem.w8(a + 0x3B, depth - 1);
                return;
            }
            if let Some(st) = self.trk.get_mut(&t) {
                st.stamps.insert(depth - 1, (now, tick));
            }
        }
    }

    /// Returns the value drawn at the same place one loop pass earlier, or value.
    fn random(&mut self, mem: &mut Mem, value: u32) -> u32 {
        let Some(t) = self.reading else { return value };
        let Some(last) = self.trk.get(&t).map(|st| st.last.unwrap_or(0)) else { return value };
        let at = last.wrapping_sub(mem.r32(self.tracks_at + t * TRACK_SIZE + 0x24).unwrap_or(0));
        self.passes.draw(t, at, value, self.now)
    }
}

/// Clears the counters of a voice's state that cannot change its sound.
fn idle_counters(c: &mut [u8]) {
    if c[LFO_DEPTH] == 0 {
        c[LFO_COUNTERS..LFO_COUNTERS + 4].fill(0);
    }
    // the sweep counter runs to the note's length but only moves a pitch that sweeps
    if c[SWEEP_PITCH..SWEEP_PITCH + 2] == [0, 0] {
        c[SWEEP_COUNTER..SWEEP_COUNTER + 4].fill(0);
    }
}

/// Returns the error for a work area that does not match the expected layout.
fn layout_error() -> CpuError {
    CpuError("the driver's work area is not laid out as expected".into())
}

/// Renders a sound by running the driver one frame at a time.
#[derive(Clone)]
pub struct LleRenderer {
    /// Channel view of the mix: taps of each voice or track and the ones muted, None for the plain mix.
    pub channels: Option<Channels>,
    d: Driver<TrackWatch>,
    voices: Vec<Voice>,
    waves: std::sync::Arc<std::sync::Mutex<Waves>>,
    blob: std::sync::Arc<Vec<u8>>,
    seq_at: u32,
    player: u32,
    tracks_at: u32,
    voices_at: u32,
    rate: f64,
    sps: f64,
    hold_seconds: f64,
    seconds_into: f64,
    next_clock: f64,
    first: bool,
    /// Whether frames are being recorded.
    pub recording: bool,
    ticked: bool,
    /// Whether a non-zero sample was rendered.
    pub audible: bool,
    /// Whether the sound has ended.
    pub finished: bool,
    /// Output sample where the sound fell silent for good.
    pub cut: Option<i64>,
    /// Number of driver frames run.
    pub frames: u64,
    total: i64,
    /// Number of output samples emitted.
    pub emitted: i64,
    ended_at: Option<i64>,
    /// Repetition detector fed with each frame's state.
    rep: Repetition,
    /// Output sample of each frame seen by the repetition.
    frame_at: Vec<i64>,
    voiced: Option<usize>, // frames seen up to the last one a voice played in
    frame_samples: f64,
    /// Whether the registers repeat and nothing hidden can change the sound.
    exact: bool,
    /// Tick count at the last frame seen by the repetition.
    last_tick: Option<u32>,
    /// Digest and output sample at each frame end, keyed by tick count.
    states: HashMap<i64, (u128, i64)>,
    /// Tick count of the last state taken.
    state_tick: u32,
    /// Whether any voice has pending writes.
    sync_in_flags: bool,
    /// Output sample and frame count of the exact repetition.
    exact_from: Option<(i64, usize)>,
    /// Start of the lead's first pass within the exact repetition.
    exact_pass: Option<i64>,
}

impl LleRenderer {
    /// Returns a renderer of the sequence at offset, or an error when the driver cannot be set up.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        sections: &[(u32, Vec<u8>)],
        entry: Entry,
        blob: &[u8],
        offset: u32,
        bank: &[u8],
        swars: &[Option<Vec<u8>>],
        volume_db: i32,
        prio: u8,
        rate: f64,
        lead: u32,
        hold_seconds: f64,
        variables: &[(u8, i16)],
        forced: &[Forced],
    ) -> CpuResult<LleRenderer> {
        let player = entry.players;
        let tracks_at = player + 16 * PLAYER_SIZE;
        let voices_at = player - 16 * VOICE_SIZE;
        let mut d: Driver<TrackWatch> = Driver::new(sections, entry)?;
        d.init()?;
        let (seq_at, bank_at) = d.load(blob, bank, swars)?;
        d.hw.mem.write(PARK, &PARK_CODE)?;
        d.hw.watch_range = (voices_at, tracks_at + 32 * TRACK_SIZE);
        let (rnd_vars, heard_vars, low_vars) = sequence_variables(blob, offset as usize);
        let (rnd_vars, heard_vars, low_vars) = (Arc::new(rnd_vars), Arc::new(heard_vars), Arc::new(low_vars));
        let mut passes = Passes::default();
        passes.forced = forced.to_vec();
        d.hw.watch = Some(TrackWatch { tracks_at, voices_at, player, rnd_vars, heard_vars, low_vars, passes, ..TrackWatch::default() });
        d.start(seq_at, offset, bank_at, volume_db, prio)?;
        for &(var, value) in variables {
            let at = if var < 16 { 0x20 + 2 * u32::from(var) } else { 0x260 + 2 * (u32::from(var) - 16) };
            d.hw.mem.w16(SHARED + at, value as u16 as u32)?;
        }
        let mut r = LleRenderer {
            channels: None,
            d,
            voices: (0..16).map(Voice::new).collect(),
            waves: Default::default(),
            blob: std::sync::Arc::new(blob.to_vec()),
            seq_at,
            player,
            tracks_at,
            voices_at,
            rate,
            sps: 1.0 / rate,
            hold_seconds,
            seconds_into: 0.0,
            next_clock: SECONDS_PER_CLOCK,
            first: true,
            recording: false,
            ticked: false,
            audible: false,
            finished: false,
            cut: None,
            frames: 0,
            total: 0,
            emitted: 0,
            ended_at: None,
            rep: Repetition::new(0.0),
            frame_at: Vec::new(),
            voiced: None,
            exact: false,
            frame_samples: SECONDS_PER_CLOCK * rate,
            last_tick: None,
            states: HashMap::new(),
            state_tick: 0,
            sync_in_flags: false,
            exact_from: None,
            exact_pass: None,
        };
        r.check_layout(seq_at, offset, blob.len() as u32)?;
        r.state_tick = r.ticks();
        for _ in 0..lead {
            let n = r.block_len();
            r.seconds_into += n as f64 * r.sps;
            r.next_clock += SECONDS_PER_CLOCK;
        }
        Ok(r)
    }

    /// Returns the driver's memory.
    fn mem(&mut self) -> &mut Mem {
        &mut self.d.hw.mem
    }

    /// Returns an error when the work area does not hold the expected voice and track layout.
    fn check_layout(&mut self, seq: u32, offset: u32, size: u32) -> CpuResult<()> {
        let voices_at = self.voices_at;
        for i in 0..16 {
            if self.mem().r8(voices_at + i * VOICE_SIZE)? != i {
                return Err(layout_error());
            }
        }
        let player = self.player;
        let first = self.mem().r8(player + 8)?;
        if first >= 32 {
            return Err(layout_error());
        }
        let t = self.tracks_at + first * TRACK_SIZE;
        let cur = self.mem().r32(t + 0x28)?;
        if self.mem().r32(t + 0x24)? != seq || !(seq + offset..=seq + size).contains(&cur) {
            return Err(layout_error());
        }
        Ok(())
    }

    /// Returns the number of output samples the next frame covers.
    fn block_len(&self) -> usize {
        (((self.next_clock - self.seconds_into) / self.sps) as i64 + 1).max(1) as usize
    }

    /// Returns the track watch, which is taken out only while a store is handled.
    fn watch(&self) -> &TrackWatch {
        self.d.hw.watch.as_ref().expect("the track watch is only out during a store")
    }

    /// Returns the tracks of the player, or an empty list when the player is inactive.
    fn player_tracks(&mut self) -> Vec<u32> {
        let player = self.player;
        if self.mem().r8(player).unwrap_or(0) & 1 == 0 {
            return Vec::new();
        }
        let raw = self.mem().read(player + 8, 16).unwrap_or_default();
        raw.into_iter().filter(|&b| b != 0xFF).map(u32::from).collect()
    }

    /// Returns true when track t has ended or is parked.
    fn track_ended(&mut self, t: u32) -> bool {
        let a = self.tracks_at + t * TRACK_SIZE;
        self.mem().r8(a).unwrap_or(0) & 1 == 0 || self.mem().r32(a + 0x28).unwrap_or(0) == 0 || self.watch().parked(t)
    }

    /// Returns true when track t is in its wait state.
    fn track_waits(&mut self, t: u32) -> bool {
        let a = self.tracks_at + t * TRACK_SIZE;
        self.mem().r8(a).unwrap_or(0) & 0x10 != 0
    }

    /// Returns true when the tempo is stopped with the tempo counter below its full value.
    fn frozen(&mut self) -> bool {
        let player = self.player;
        self.mem().r16(player + 0x18).unwrap_or(1) == 0 && self.mem().r16(player + 0x1C).unwrap_or(240) < 240
    }

    /// Returns the active flag, envelope stage, note length and track of voice ch.
    fn voice_state(&mut self, ch: usize) -> (bool, u32, i32, Option<u32>) {
        let a = self.voices_at + ch as u32 * VOICE_SIZE;
        let tracks_at = self.tracks_at;
        let mem = self.mem();
        let flags = mem.r8(a + 3).unwrap_or(0);
        let mut track = None;
        if mem.r32(a + 0x48).unwrap_or(0) != 0 {
            let p = mem.r32(a + 0x4C).unwrap_or(0);
            if p >= tracks_at && p < tracks_at + 32 * TRACK_SIZE {
                track = Some((p - tracks_at) / TRACK_SIZE);
            }
        }
        let length = mem.r32(a + 0x34).unwrap_or(0) as i32;
        (flags & 1 != 0, mem.r8(a + 2).unwrap_or(0), length, track)
    }

    /// Parks track t when nothing it can still do changes the sound.
    fn park_if_inert(&mut self, t: u32) {
        let a = self.tracks_at + t * TRACK_SIZE;
        let Some(log) = self.watch().trk.get(&t).cloned() else { return };
        if log.parked {
            return;
        }
        let mem = &mut self.d.hw.mem;
        let flags = mem.r8(a).unwrap_or(0);
        let wait = mem.r32(a + 0x20).unwrap_or(0) as i32;
        if flags & 1 == 0 || flags & 0x10 != 0 || wait <= 0 {
            return;
        }
        let base = mem.r32(a + 0x24).unwrap_or(0);
        let pos = mem.r32(a + 0x28).unwrap_or(0).wrapping_sub(base);
        let depth = mem.r8(a + 0x3B).unwrap_or(0).min(3);
        let stack: Vec<(Pushed, u32)> = (0..depth)
            .map(|i| (log.kinds.get(&i).copied().unwrap_or(Pushed::Loop), mem.r32(a + 0x2C + 4 * i).unwrap_or(0).wrapping_sub(base)))
            .collect();
        let others: Vec<u32> = self.player_tracks().into_iter().filter(|&u| u != t).collect();
        let alone = others.into_iter().all(|u| self.track_ended(u));
        let voiceless = !(0..16).any(|ch| {
            let (active, stage, _, track) = self.voice_state(ch);
            active && track == Some(t) && stage != 3
        });
        let key = (pos, stack.clone(), alone, voiceless);
        if log.inert_checked.as_ref() == Some(&key) {
            return;
        }
        if let Some(st) = self.d.hw.watch.as_mut().and_then(|w| w.trk.get_mut(&t)) {
            st.inert_checked = Some(key);
        }
        if base != self.seq_at {
            return;
        }
        let rets: Vec<usize> = stack.iter().filter(|s| s.0 == Pushed::Call).map(|s| s.1 as usize).collect();
        let loops: Vec<usize> = stack.iter().filter(|s| s.0 == Pushed::Loop).map(|s| s.1 as usize).collect();
        if !Player::scan_can_act(&self.blob, pos as usize, &rets, &loops, alone, voiceless) {
            if let Some(mut w) = self.d.hw.watch.take() {
                w.park(&mut self.d.hw.mem, t);
                self.d.hw.watch = Some(w);
            }
        }
    }

    /// Releases the endless notes once the sound has been idle for the hold time.
    fn hold_endless(&mut self) {
        let tracks = self.player_tracks();
        let idle = self.frozen() || tracks.iter().all(|&t| self.track_ended(t) || self.track_waits(t));
        if !idle {
            self.ended_at = None;
            return;
        }
        // a muted endless note is released at once
        for ch in 0..16 {
            if self.muted_for_good(ch) {
                self.release(ch);
            }
        }
        let Some(since) = self.ended_at else {
            self.ended_at = Some(self.total);
            return;
        };
        if (self.total - since) as f64 <= self.hold_seconds * self.rate {
            return;
        }
        if !self.watch().closed && self.settled(true) {
            return; // the loop is still to be found
        }
        for ch in 0..16 {
            let (active, env, length, _) = self.voice_state(ch);
            let a = self.voices_at + ch as u32 * VOICE_SIZE;
            let started = self.mem().r8(a + 3).unwrap_or(0) & 2 != 0;
            let v = &self.voices[ch];
            if active && !started && env < 3 && length <= 0 && (v.format == 3 || v.repeat_mode == 1) {
                self.release(ch);
            }
        }
    }

    /// Puts voice ch into its release stage with no length.
    fn release(&mut self, ch: usize) {
        let a = self.voices_at + ch as u32 * VOICE_SIZE;
        let mem = self.mem();
        let _ = mem.w8(a + 0x22, 1);
        let _ = mem.w8(a + 2, 3);
        let _ = mem.w32(a + 0x34, u32::MAX);
    }

    /// True when an endless note's volume is 0 and can no longer rise.
    fn muted_for_good(&mut self, ch: usize) -> bool {
        let (active, env, length, _) = self.voice_state(ch);
        let a = self.voices_at + ch as u32 * VOICE_SIZE;
        let silent = self.d.hw.regs[ch * 0x10] & 0x7F == 0;
        let mem = self.mem();
        let started = mem.r8(a + 3).unwrap_or(0) & 2 != 0;
        let tremolo = mem.r8(a + 0x28).unwrap_or(0) == 1 && mem.r8(a + 0x2A).unwrap_or(0) != 0;
        let v = &self.voices[ch];
        active && !started && (1..3).contains(&env) && length <= 0 && (v.format == 3 || v.repeat_mode == 1) && silent && !tremolo
    }

    /// True when track t stays on its note for the rest of its loop pass.
    fn holds(&mut self, t: u32) -> bool {
        if self.track_waits(t) {
            return true;
        }
        let cur = self.tracks_at + t * TRACK_SIZE + 0x28;
        let Some(&at) = self.watch().note_at.get(&t) else { return false };
        let mem = &mut self.d.hw.mem;
        let now = mem.r32(cur).unwrap_or(0);
        // 0x80 is the rest command, 0x94 the jump
        let Some(span) = rests_to_jump(|p| mem.r8(p as u32).ok().map(|b| b as u8), at as usize, 0x80, 0x94, false) else { return false };
        if !span.positions.contains(&(now as usize)) {
            return false;
        }
        // the voice of the track's last note still plays it
        let Some(&ch) = self.watch().note_voice.get(&t) else { return false };
        let w = self.watch();
        if w.voice_note[ch] != Some((t, at)) || !outlasts(w.note_len[ch], &span) {
            return false;
        }
        let voice = self.voices_at + ch as u32 * VOICE_SIZE;
        self.mem().r8(voice + 3).unwrap_or(0) & 1 != 0 && self.watch().trk.get(&t).is_some_and(|st| st.visited.contains_key(&(span.target as u32)))
    }

    // loop search on the hardware state

    /// Feeds the frame's registers and driver state to the repetition, then looks for the loop.
    fn observe(&mut self) {
        // the tempo phase places a running track's next tick
        let mut ticking = false;
        if !self.frozen() {
            for t in self.player_tracks() {
                ticking |= !(self.track_ended(t) || self.track_waits(t));
            }
        }
        let (player, tracks_at, voices_at) = (self.player, self.tracks_at, self.voices_at);
        let mem = &mut self.d.hw.mem;
        let tracks: Vec<u32> = mem.read(player + 8, 16).unwrap_or_default().into_iter().filter(|&b| b != 0xFF).map(u32::from).collect();
        let mut state: Vec<u8> = self.d.hw.regs.to_vec();
        let mut p = mem.read(player, PLAYER_SIZE as usize).unwrap_or_default();
        if !ticking {
            p[PLAYER_TEMPO_COUNTER..PLAYER_TEMPO_COUNTER + 2].fill(0);
        }
        state.extend(p);
        for t in tracks {
            let mut b = mem.read(tracks_at + t * TRACK_SIZE, TRACK_SIZE as usize).unwrap_or_default();
            b[TRACK_WAIT..TRACK_WAIT + 4].fill(0);
            state.extend(b);
        }
        let mut voices = mem.read(voices_at, 16 * VOICE_SIZE as usize).unwrap_or_default();
        for c in voices.chunks_mut(VOICE_SIZE as usize) {
            c[VOICE_LENGTH..VOICE_LENGTH + 4].fill(0);
            idle_counters(c);
        }
        state.extend(voices);
        state.extend(mem.read(SHARED + 0x20, 32).unwrap_or_default());
        state.extend(mem.read(SHARED + 0x260, 32).unwrap_or_default());
        self.frame_at.push(self.emitted);
        let tick = self.ticks();
        // with the tempo at 0 no tick runs again
        let ticked = self.frozen() || Some(tick) != self.last_tick;
        self.last_tick = Some(tick);
        if self.d.hw.active.iter().any(|&a| a) {
            self.voiced = Some(self.frame_at.len());
        }
        self.rep.feed(digest(&state), Vec::new(), Vec::new(), ticked);
        self.loop_by_period();
    }

    /// True when the countdowns left out of the repetition cannot change the sound.
    fn settled(&mut self, heading: bool) -> bool {
        let tracks = self.player_tracks();
        if tracks.is_empty() {
            return false;
        }
        // no tick runs again: no track moves, no note length counts
        let frozen = self.frozen();
        let start = self.rep.periodic_from.map(|f| self.frame_at[f]);
        for &t in &tracks {
            // a pass that drew no value replays from the same state
            let replayed = start.is_some_and(|s| self.watch().trk.contains_key(&t) && self.watch().passes.replayed(t, s));
            if !(frozen || self.track_ended(t) || self.holds(t) || replayed) {
                return false;
            }
        }
        let recent = self.recent();
        for ch in 0..16usize {
            let a = self.voices_at + ch as u32 * VOICE_SIZE;
            // a note of the last period counts down as the one a period before did
            let fresh = recent.is_some_and(|r| self.voices[ch].starts.since.is_some_and(|s| s >= r));
            if self.mem().r8(a + 3).unwrap_or(0) & 1 == 0 || fresh {
                continue;
            }
            // a counting note ends by itself, unless its track holds it
            if !frozen && self.mem().r32(a + VOICE_LENGTH as u32).unwrap_or(0) as i32 > 0 {
                let note = self.watch().voice_note[ch];
                let Some((t, at)) = note else { return false };
                let w = self.watch();
                if w.note_at.get(&t) != Some(&at) || w.note_voice.get(&t) != Some(&ch) || !self.holds(t) {
                    return false;
                }
            }
        }
        let recent = self.recent();
        (0..16).filter(|&ch| self.d.hw.active[ch]).all(|ch| {
            let v = &self.voices[ch];
            recent.is_some_and(|r| v.starts.since.is_some_and(|s| s >= r)) || if heading { v.heads_to_loop() } else { v.in_loop() }
        })
    }

    /// Output sample where the repetition's last period began, or None.
    fn recent(&self) -> Option<i64> {
        self.rep.period.map(|p| self.frame_at[self.frame_at.len() - p])
    }

    /// Sets the sound's loop from the repetition, or ends the sound when no voice plays in it.
    fn loop_by_period(&mut self) {
        if self.watch().closed {
            return;
        }
        self.exact = self.rep.period.is_some() && self.settled(false);
        let (true, Some(p), Some(i)) = (self.exact, self.rep.period, self.rep.periodic_from) else {
            self.exact_from = None;
            self.exact_pass = None;
            return;
        };
        // a period no voice plays in ends the sound, it is not a loop
        if self.voiced.is_none_or(|v| v + p <= self.frame_at.len()) {
            self.cut = Some(self.voiced.map_or(0, |v| self.frame_at[v]));
            if let Some(w) = self.d.hw.watch.as_mut() {
                w.closed = true;
            }
            self.finished = true;
            return;
        }
        self.place(i, p);
    }

    /// Places the loop of a sound that repeats with its period.
    fn place(&mut self, i: usize, p: usize) {
        let start = self.frame_at[i];
        let recent = self.frame_at[self.frame_at.len() - p];
        let held: Vec<usize> = (0..16).filter(|&ch| self.d.hw.active[ch] && self.voices[ch].starts.since.is_none_or(|s| s < recent)).collect();
        if held.is_empty() && self.watch().passes.lead.is_some() {
            // the sequence loops on its loop points
            self.exact_from = Some((start, p));
            return;
        }
        if held.is_empty() {
            // every channel starts again each period
            self.close(start, self.frame_at[i + p]);
            return;
        }
        let mut t0 = start;
        for &ch in &held {
            let Some(s) = self.voices[ch].loop_since() else { return };
            t0 = t0.max(s);
        }
        let mut w = held[0];
        for &ch in &held[1..] {
            if self.voices[ch].period() > self.voices[w].period() {
                w = ch;
            }
        }
        let v = &self.voices[w];
        let Some(first) = v.first_start(t0, self.emitted) else { return };
        if let Some(last) =
            loop_end(first, v.period(), p, &self.frame_at, self.frame_samples, self.emitted, |t, tol| v.nearest_start(t, tol, self.emitted))
        {
            self.close(first, last);
        }
    }

    /// Returns the output sample the last voice played up to.
    fn voice_end(&self) -> i64 {
        self.voiced.map_or(0, |v| self.frame_at.get(v).copied().unwrap_or(self.emitted))
    }

    /// Ends the sound at its loop when no voice plays in it.
    fn unless_silent(&mut self) {
        let voice = self.voice_end();
        if let Some(w) = self.d.hw.watch.as_mut() {
            if w.loop_start.is_some_and(|first| voice <= first) {
                w.loop_detected = false;
                w.loop_start = None;
                w.loop_end = None;
                self.cut = Some(voice);
            }
        }
    }

    /// Closes the loop from output sample first to last and ends the sound.
    fn close(&mut self, first: i64, last: i64) {
        let tracks = self.player_tracks();
        let waiting: Vec<u32> = tracks.iter().copied().filter(|&t| self.watch().trk.contains_key(&t) && !self.track_ended(t)).collect();
        if let Some(mut wt) = self.d.hw.watch.take() {
            wt.loop_detected = true;
            wt.loop_start = Some(first);
            wt.loop_end = Some(last);
            wt.closed = true;
            for t in waiting {
                wt.park(&mut self.d.hw.mem, t);
            }
            self.d.hw.watch = Some(wt);
        }
        for ch in 0..16 {
            self.d.hw.active[ch] = false;
            self.d.hw.regs[ch * 0x10 + 3] &= 0x7F;
        }
        self.unless_silent();
        self.finished = true;
    }

    /// Returns the driver's tick counter.
    fn ticks(&mut self) -> u32 {
        self.mem().r32(SHARED + 0x20 + 0x20).unwrap_or(0)
    }

    /// Returns a digest of the sequencer state the sound can depend on.
    fn seq_state(&mut self) -> u128 {
        let (player, tracks_at, voices_at) = (self.player, self.tracks_at, self.voices_at);
        let (rnd, heard, low) = (self.watch().rnd_vars.clone(), self.watch().heard_vars.clone(), self.watch().low_vars.clone());
        let mem = &mut self.d.hw.mem;
        let mut state = mem.read(player, PLAYER_SIZE as usize).unwrap_or_default();
        state[PLAYER_TEMPO_COUNTER..PLAYER_TEMPO_COUNTER + 2].fill(0);
        let tracks: Vec<u32> = mem.read(player + 8, 16).unwrap_or_default().into_iter().filter(|&b| b != 0xFF).map(u32::from).collect();
        for t in tracks {
            let mut b = mem.read(tracks_at + t * TRACK_SIZE, TRACK_SIZE as usize).unwrap_or_default();
            // a jumping track is at its goto target
            let word = |b: &[u8], at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
            let (mut pos, base) = (word(&b, TRACK_POS), word(&b, TRACK_BASE));
            let mut seen = HashSet::new();
            while mem.r8(pos).unwrap_or(0) == 0x94 && seen.insert(pos) {
                pos = base.wrapping_add(mem.r32(pos.wrapping_add(1)).unwrap_or(0) & 0xFF_FFFF);
            }
            b[TRACK_POS..TRACK_POS + 4].copy_from_slice(&pos.to_le_bytes());
            for i in usize::from(b[TRACK_DEPTH]).min(3)..3 {
                b[TRACK_STACK + 4 * i..TRACK_STACK + 4 * i + 4].fill(0);
                b[TRACK_LOOP_COUNT + i] = 0;
            }
            if b[0] & TRACK_PORTA == 0 {
                b[TRACK_PORTA_KEY] = 0;
            }
            b[TRACK_CHANNELS..TRACK_CHANNELS + 4].fill(0);
            state.extend(b);
        }
        let mut v = mem.read(SHARED + 0x20, 32).unwrap_or_default();
        v.extend(mem.read(SHARED + 0x260, 32).unwrap_or_default());
        for i in 0..32usize {
            if heard.contains(&(i as u32)) && !rnd.contains(&(i as u32)) {
                state.extend_from_slice(&[v[2 * i], if low.contains(&(i as u32)) { 0 } else { v[2 * i + 1] }]);
            } else {
                state.extend_from_slice(&[0, 0]);
            }
        }
        let mut voices: Vec<Vec<u8>> = Vec::new();
        let mut sync_in_flags = self.sync_in_flags;
        for ch in 0..16u32 {
            let mut c = mem.read(voices_at + ch * VOICE_SIZE, VOICE_SIZE as usize).unwrap_or_default();
            if c[3] & 1 == 0 {
                continue;
            }
            c[0] = 0;
            // pending writes of a voice are left out
            sync_in_flags |= c[VOICE_SYNC] & !7 != 0;
            c[VOICE_SYNC] &= 7;
            if !sync_in_flags {
                c[VOICE_SYNC + 1] = 0;
            }
            idle_counters(&mut c);
            c[VOICE_NEXT..VOICE_NEXT + 4].fill(0);
            voices.push(c);
        }
        voices.sort_unstable();
        state.extend(voices.into_iter().flatten());
        self.sync_in_flags = sync_in_flags;
        digest(&state)
    }

    /// Closes the loop when the lead ends a pass in the state it began in.
    fn loop_by_state(&mut self) {
        let tick = self.ticks();
        if self.state_tick == tick {
            return;
        }
        self.state_tick = tick;
        let state = self.seq_state();
        let tick = i64::from(tick);
        self.states.insert(tick, (state, self.emitted));
        let end = self.d.hw.watch.as_mut().and_then(|w| w.lead_end.take());
        let Some((first, start, last, now)) = end else { return };
        if self.watch().closed {
            return;
        }
        if self.exact {
            // either proof closes the loop on the same loop points
            self.exact_on_passes(start, now);
            if self.watch().closed {
                return;
            }
        }
        // a voice playing through the pass is placed by the exact loop
        let held = (0..16).any(|ch| self.d.hw.active[ch] && self.voices[ch].starts.since.is_none_or(|s| s < start));
        if self.states.get(&(first + tick - last)) == Some(&(state, start)) && !held {
            self.close(start, now);
        }
    }

    /// Closes the exact loop on the sequence's loop points, at a whole number of periods.
    fn exact_on_passes(&mut self, start: i64, now: i64) {
        let Some((from, p)) = self.exact_from else { return };
        if self.exact_pass.is_none() && start >= from {
            self.exact_pass = Some(start);
        }
        let Some(b) = self.exact_pass else { return };
        let i = self.frame_at.partition_point(|&s| s < b);
        if now <= b || self.frame_at.get(i) != Some(&b) || (self.frame_at.len() - i) % p != 0 {
            return;
        }
        // a voice playing through the seam is placed by its wave
        if (0..16).any(|ch| self.d.hw.active[ch] && self.voices[ch].starts.since.is_none_or(|s| s < b)) {
            return;
        }
        self.close(b, now);
    }

    /// Runs one driver frame and returns its left and right samples, or None when the frame produces none.
    pub fn step(&mut self, produce: bool) -> CpuResult<Option<(Vec<i64>, Vec<i64>)>> {
        if !self.first {
            self.hold_endless();
        }
        let exact = self.exact;
        if let Some(w) = self.d.hw.watch.as_mut() {
            w.now = self.emitted;
            w.exact = exact;
        }
        self.d.hw.started.clear();
        self.d.step(self.first)?;
        if self.watch().decided {
            // the longest loop decided as the driver ran
            self.unless_silent();
            for ch in 0..16 {
                self.d.hw.active[ch] = false;
                self.d.hw.regs[ch * 0x10 + 3] &= 0x7F;
            }
            self.finished = true;
            return Ok(None);
        }
        self.loop_by_state();
        if self.finished {
            return Ok(None);
        }
        self.first = false;
        self.frames += 1;
        let started = std::mem::take(&mut self.d.hw.started);
        for (ch, regs) in started {
            let mut waves = self.waves.lock().unwrap_or_else(|e| e.into_inner());
            self.voices[ch].start(&regs, &mut self.d.hw.mem, &mut waves, self.emitted);
        }
        for ch in 0..16 {
            if self.d.hw.active[ch] {
                let regs = self.d.hw.regs[ch * 0x10..ch * 0x10 + 0x10].to_vec();
                self.voices[ch].apply(&regs, self.rate);
            }
        }
        if !self.recording && self.ticked {
            self.recording = true;
        }
        self.ticked = self.ticks() > 0;

        let tracks = self.player_tracks();
        for &t in &tracks {
            self.park_if_inert(t);
        }
        let frozen = self.frozen();
        let ended = tracks.iter().all(|&t| self.track_ended(t));
        if !self.d.hw.active.iter().any(|&a| a) && (ended || frozen) {
            self.finished = true;
            return Ok(None);
        }

        let n = self.block_len();
        let mut left: Option<Vec<i64>> = None;
        let mut right: Option<Vec<i64>> = None;
        let now = self.emitted;
        if self.recording && !self.watch().closed {
            self.observe();
            if self.finished {
                // the loop closed on what was already played
                return Ok(None);
            }
        }
        // mixed until a sound is heard, so the length pass knows a silent render
        let mix = self.recording && (produce || !self.audible);
        let order: Vec<usize> = (0..16).filter(|&ch| self.d.hw.active[ch]).collect();
        // the track of each voice, by its number in the sequence as the player's table holds it
        let owners: Vec<i32> = if self.channels.is_some() && mix {
            let player = self.player;
            let numbers = self.mem().read(player + 8, 16).unwrap_or_default();
            (0..16)
                .map(|ch| {
                    // the track that handed the voice its note, a note too short to be seen linked included
                    let slot = self.watch().voice_note[ch].map(|n| n.0);
                    slot.and_then(|s| numbers.iter().position(|&b| b != 0xFF && u32::from(b) == s)).map_or(-1, |k| k as i32)
                })
                .collect()
        } else {
            Vec::new()
        };
        // only what is recorded goes to the channels, so their taps follow the output
        if let Some(view) = self.channels.as_mut().filter(|_| mix) {
            view.begin(n);
        }
        for ch in order {
            let waves = self.waves.lock().unwrap_or_else(|e| e.into_inner());
            let played = self.voices[ch].block(n, mix, &waves, now);
            drop(waves);
            let Some(p) = played else { continue };
            if p.stopped {
                self.d.hw.active[ch] = false;
                self.d.hw.regs[ch * 0x10 + 3] &= 0x7F;
            }
            let heard = match self.channels.as_mut() {
                Some(view) if mix => view.take(ch, Owner { track: owners[ch], program: -1 }, &p.left, &p.right),
                _ => true,
            };
            if !heard {
                // a muted voice still tells a silent render from a heard one
                self.audible = self.audible || p.left.iter().chain(&p.right).any(|&v| v != 0);
            }
            if mix && heard {
                match (&mut left, &mut right) {
                    (Some(l), Some(r)) => {
                        for k in 0..n {
                            l[k] += p.left[k];
                            r[k] += p.right[k];
                        }
                    }
                    _ => {
                        left = Some(p.left);
                        right = Some(p.right);
                    }
                }
            }
        }
        self.total += n as i64;
        self.seconds_into += n as f64 * self.sps;
        self.next_clock += SECONDS_PER_CLOCK;
        if !self.recording {
            return Ok(None);
        }
        self.emitted += n as i64;
        if !mix {
            return Ok(None);
        }
        let (left, right) = (left.unwrap_or_else(|| vec![0; n]), right.unwrap_or_else(|| vec![0; n]));
        self.audible = self.audible || left.iter().chain(&right).any(|&value| value != 0);
        Ok(Some((left, right)).filter(|_| produce))
    }

    /// Returns true when the sound's loop was found.
    pub fn loop_detected(&self) -> bool {
        self.watch().loop_detected
    }

    /// Returns the loop start and end output samples, or None when there is no loop.
    pub fn loop_marks(&self) -> Option<(i64, i64)> {
        let w = self.watch();
        let start = w.loop_start?;
        let end = w.loop_end?;
        (end > start).then_some((start, end))
    }

    /// Runs frames until target output samples are emitted or the sound ends, and returns the emitted count.
    pub fn fast_forward_to(&mut self, target: i64) -> CpuResult<i64> {
        while !self.finished && self.emitted < target {
            self.step(false)?;
        }
        Ok(self.emitted)
    }

    /// Returns the whole sound as interleaved 16-bit stereo, at most max_frames driver frames.
    pub fn render(&mut self, max_frames: u64) -> CpuResult<Vec<i16>> {
        let mut out = Vec::new();
        while !self.finished && self.frames < max_frames {
            if let Some((l, r)) = self.step(true)? {
                for k in 0..l.len() {
                    out.push(l[k].clamp(-32768, 32767) as i16);
                    out.push(r[k].clamp(-32768, 32767) as i16);
                }
            }
        }
        if let Some(cut) = self.cut {
            out.truncate(2 * cut as usize);
        }
        Ok(out)
    }
}

/// Tests of the driver renderer.
#[cfg(test)]
mod tests {
    use super::*;

    /// Plays to the end, returning the interleaved samples before the cut.
    fn drain(r: &mut LleRenderer) -> Vec<i16> {
        let mut out = Vec::new();
        while !r.finished {
            if let Some((l, rr)) = r.step(true).expect("step") {
                for k in 0..l.len() {
                    out.push(l[k].clamp(-32768, 32767) as i16);
                    out.push(rr[k].clamp(-32768, 32767) as i16);
                }
            }
        }
        out
    }

    /// Checks each sound of the ROM named in the environment against the whole render, for resume, length and audibility.
    #[test]
    #[ignore]
    fn live_resumes_match_the_whole_render() {
        let Some(rom) = std::env::var_os("DUALRIP_LLE_LIVE_ROM") else { return };
        let path = std::path::Path::new(&rom);
        let found = crate::open::find_sdats_in_rom(path).expect("sdats");
        let (mut sounds, mut mismatches) = (0usize, Vec::new());
        for slot in &found {
            let sdat = crate::open::open_rom_sdat(path, slot.index).expect("sdat");
            let Some(program) = &sdat.program else { continue };
            for (arc_id, archive) in sdat.sequence_archives.iter().enumerate() {
                for (position, entry) in archive.entries.iter().enumerate() {
                    let Ok(offset) = u32::try_from(entry.offset) else { continue };
                    let Some((bank, swars)) = sdat.raw_bank(entry.bank_id as usize) else { continue };
                    let make = || {
                        LleRenderer::new(
                            &program.sections,
                            program.entry.clone(),
                            &archive.events,
                            offset,
                            &bank,
                            &swars,
                            crate::sdat::cprims::cnv_scale(entry.volume),
                            entry.channel_pressure,
                            44100.0,
                            2,
                            2.0,
                            &[],
                            &[],
                        )
                    };
                    let Ok(fresh) = make() else { continue };
                    sounds += 1;
                    let label = format!("{arc_id}/{position}");
                    let whole = make().expect("renderer").render(u64::MAX).expect("render");
                    let mut live = fresh.clone();
                    let played = drain(&mut live);
                    let total = live.cut.map_or(live.emitted, |cut| cut.min(live.emitted)) as usize;
                    if played[..2 * total.min(played.len() / 2)] != whole[..] {
                        mismatches.push(format!("{label}: live"));
                    }
                    let mut racer = fresh.clone();
                    racer.fast_forward_to(i64::MAX).expect("fast forward");
                    let raced = racer.cut.map_or(racer.emitted, |cut| cut.min(racer.emitted)) as usize;
                    if raced * 2 != whole.len() {
                        mismatches.push(format!("{label}: length pass"));
                    }
                    if racer.audible != whole.iter().any(|&value| value != 0) {
                        mismatches.push(format!("{label}: audible"));
                    }
                    let mut head = fresh.clone();
                    let at = head.fast_forward_to((total / 2) as i64).expect("fast forward") as usize;
                    let rest = drain(&mut head.clone());
                    if 2 * at > played.len() || rest[..] != played[2 * at..] {
                        mismatches.push(format!("{label}: resume"));
                    }
                }
            }
        }
        println!("lle live check: sounds={sounds} mismatches={}", mismatches.len());
        for line in mismatches.iter().take(20) {
            println!("mismatch {line}");
        }
        assert!(mismatches.is_empty());
    }
}
