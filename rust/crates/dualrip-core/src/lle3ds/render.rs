//! Renders a sequence sound through the sound library of a game.

use std::collections::{HashMap, HashSet};

use super::dsp::{HleDsp, FRAME, SOURCES, STRUCTURES};
use super::kernel::{Hooks, View};
use super::player::{Player, SoundFile, REGION, REGION_SIZE};
use super::CtrProgram;
use crate::channels::{Channels, Recorded};
use crate::choices::{forced_at, Forced};
use crate::lle::driver::Mem;
use crate::period::{digest, loop_end, outlasts, rests_to_jump, Passes, Repetition};

/// Output rate of the DSP, in samples per second.
pub const RATE: u32 = 32728;
/// Offset of the sequence data start in a track.
const BASE: u32 = 0x1C;
/// Offset of the read position in a track.
const POS: u32 = 0x20;
/// Driver code of an endless rest, where a parked track waits.
const PARK_CODE: [u8; 5] = [0x80, 0xFF, 0xFF, 0xFF, 0x7F];
/// Command byte of a wait.
const WAIT: u8 = 0x80;
/// Command byte of a jump.
const JUMP: u8 = 0x89;
/// Command byte that starts a loop.
const LOOP_START: u8 = 0xD4;
/// Command byte that ends a loop.
const LOOP_END: u8 = 0xFC;
/// Command byte that ends a track.
const FIN: u8 = 0xFF;
/// Increments that prove a counter is the player's tick counter.
const TICK_PROOF: u32 = 8;
/// How far past a pointer of the track the tick counter may sit.
const TICK_REACH: u32 = 0x400;
/// Words in one DSP source status block.
const STATUS_WORDS: u32 = 6;
/// Steady frames that prove a player word is the tick fraction.
const TEMPO_PROOF: u32 = 16;
/// How far from the tick counter the tick fraction may sit.
const TEMPO_REACH: u32 = 0x200;
/// Steady frames that prove a channel word is an LFO phase counter.
const LFO_PROOF: usize = 6;
/// Offset of the LFO depth, before the phase counter.
const LFO_DEPTH: u32 = 0x14;
/// Offset of the LFO speed in Hz, before the phase counter.
const LFO_SPEED: u32 = 0x10;
/// Offset of the LFO delay, before the phase counter.
const LFO_DELAY: u32 = 0x0C;
/// Offset of the LFO delay counter, before the phase counter.
const LFO_DELAY_COUNT: u32 = 0x04;
/// Command codes of the interpreter that write a variable.
const VAR_WRITES: std::ops::Range<u32> = 0xF080..0xF08C;

/// What a render learned about the driver, kept for later sounds.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Learned {
    /// Index of the start function candidate that worked.
    pub start_candidate: Option<usize>,
    /// Channel offset of the field that counts the remaining note length down.
    pub release_field: Option<u32>,
    /// Track offset of the player pointer, and the offset from it to the tick counter.
    pub tick_field: Option<(u32, u32)>,
    /// Channel offsets of the LFO phase counters.
    pub lfo_fields: Option<Vec<u32>>,
}

/// Reads and loop passes of one track, kept by the render.
#[derive(Clone, Debug)]
struct TrackLog {
    visited: HashMap<u32, (u64, Option<u64>)>,
    last: Option<u32>,
    parked: bool,
    inert: bool, // only waits and the fin left, with no voice
    /// How many times the sequence started this track.
    starts: u32,
}

impl TrackLog {
    /// Returns the log of a track that the sequence started starts times.
    fn new(starts: u32) -> TrackLog {
        TrackLog { visited: HashMap::new(), last: None, parked: false, inert: false, starts }
    }
}

/// Returns the byte at a, or 0 when it is unmapped.
fn r8(mem: &mut Mem, a: u32) -> u8 {
    mem.r8(a).unwrap_or(0) as u8
}

/// Distance between two phases, in turns.
fn turn_gap(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(1.0);
    d.min(1.0 - d)
}

/// Returns the word at a, or 0 when it is unmapped.
fn r32(mem: &mut Mem, a: u32) -> u32 {
    mem.r32(a).unwrap_or(0)
}

/// How a render teaches the driver's fields.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Learn {
    /// The sound is played for its own sake.
    Play,
    /// The sound teaches until one of its notes gets no voice while none has played.
    Glance,
    /// The sound teaches to its end.
    Full,
}

/// Driver state of one sound, tracked from the driver's stores.
struct Rules {
    learned: Learned,
    /// Values the sequence's draws return instead of random ones, by drawing command.
    forced: Vec<Forced>,
    interpreter: u32,
    note_on: u32,
    /// Random draw of the driver, and the start and end of its frame process.
    random: u32,
    frame: (u32, u32),
    lo: u32,
    hi: u32,
    park_at: u32,
    trk: HashMap<u32, TrackLog>,
    vtables: Vec<(u32, u32)>, // tracks the interpreter ran, with their class, in their order
    last_note: HashMap<u32, (i32, u32)>,
    channels: Vec<u32>,
    returns: HashMap<u32, Vec<(u32, i32, u32, u32, Option<i64>)>>, // note-on return address: (track, length, note wait, position, tick)
    fresh: Vec<(u32, i32, Vec<Vec<i32>>)>,
    length_candidates: Option<HashSet<u32>>,
    ticks: HashMap<u32, u32>,
    tick_at: Option<u32>,
    /// The player's tick fraction, the tempo phase between frames.
    tempo_at: Option<u32>,
    tempo_seen: HashMap<u32, (f32, f64, u32, Option<u64>)>, // word -> (last value, its step, frames it held, tick count before them)
    /// A source plays in the frame just made.
    sounding: bool,
    /// Where the sources still short of their looping buffer started.
    unlooped: Vec<u64>,
    pending: Vec<(u32, u32)>,
    begin: Option<u64>,
    voice_end: Option<u64>,
    tracks_end: Option<u64>,
    loop_detected: bool,
    loop_start: Option<u64>,
    loop_end: Option<u64>,
    closed: bool,
    /// Whether the DSP inputs repeat, with nothing hidden that can change them.
    exact: bool,
    /// Span of the lead's last pass end, in output samples, until the next frame.
    lead_end: Option<(i64, i64)>,
    /// Start and frame count of the exact repetition, when the sequence has a loop.
    exact_from: Option<(i64, usize)>,
    /// Start of the lead's first pass within the exact repetition.
    exact_pass: Option<i64>,
    /// Output sample where the sound ends, once its loop closed.
    final_at: Option<u64>,
    /// Whether the sound is played to learn the driver, until it is known.
    learn: bool,
    /// Whether a note got no voice while no voice had played yet.
    voiceless: bool,
    /// Whether a track played a note since the last step.
    noted: bool,
    /// Channel -> recent words, while the LFO counters are unknown.
    lfo_seen: HashMap<u32, Vec<Vec<f64>>>,
    /// Channel -> its first LFO phase in the last frame.
    lfo_last: HashMap<u32, u32>,
    /// Channels the driver updated in the last frame.
    live: Vec<u32>,
    channel_note: HashMap<u32, (u32, u32)>, // channel -> (track, read position after it) of its last note
    /// Channel of each track's last note.
    note_channel: HashMap<u32, u32>,
    /// Channel -> output sample its last note started at.
    channel_since: HashMap<u32, u64>,
    /// Channel -> the length its last note was given.
    channel_length: HashMap<u32, i32>,
    /// Channel -> the tick its last note ends at.
    channel_end: HashMap<u32, i64>,
    /// A float LFO phase gains one rounding per frame.
    rep: Repetition,
    /// Output sample of each frame the repetition saw.
    frame_at: Vec<i64>,
    /// The tick count at the last frame.
    last_tick: Option<u64>,
    /// The track whose commands the driver reads.
    reading: Option<u32>,
    /// A draw since the interpreter last ran.
    drew: bool,
    /// Where draws of the sequence return.
    draw_returns: HashSet<u32>,
    /// Where variable commands return.
    var_returns: HashSet<u32>,
    /// A variable command runs: its stores are watched everywhere.
    var_window: bool,
    /// A draw gave its value.
    var_window_drew: bool,
    /// Where the variables the sequence wrote are.
    var_at: Vec<u32>,
    /// Those a draw wrote.
    var_drawn: HashSet<u32>,
    /// The track whose variable command runs.
    var_track: u32,
    /// The number in the sequence of the variable it writes.
    var_number: u32,
    /// Variable -> its number in the sequence.
    var_index: HashMap<u32, u32>,
    /// Numbers of the variables a command reads, None while unknown.
    heard: Option<HashSet<u8>>,
    /// Heard variables only the low byte of can matter.
    low: HashSet<u8>,
    /// Where the sound's sequence starts in its CSEQ data.
    start: Option<u32>,
    /// Variable -> the track that wrote it last.
    var_writer: HashMap<u32, u32>,
    passes: Passes,
}

impl Rules {
    /// Returns the driver's tick counter, or None when it is not known.
    fn ticks(&self, mem: &mut Mem) -> Option<u64> {
        self.tick_at.map(|a| u64::from(r32(mem, a)))
    }

    /// Records a store that steps a watched counter by one.
    fn watch_tick(&mut self, view: View, mem: &mut Mem, a: u32, v: u32) {
        if !view.guest {
            return;
        }
        if v == r32(mem, a).wrapping_add(1) {
            *self.ticks.entry(a).or_insert(0) += 1;
        } else {
            self.ticks.remove(&a);
        }
    }

    /// Finds the player tick counter as a track field and offset, once proven.
    fn tick_field(&mut self, mem: &mut Mem) {
        if self.learned.tick_field.is_some() || self.vtables.is_empty() {
            return;
        }
        // a track back in its pool no longer points to the player
        let tracks: Vec<u32> = self.vtables.iter().filter(|v| r32(mem, v.0) == v.1).map(|v| v.0).collect();
        if tracks.is_empty() {
            return;
        }
        let mut order: Vec<(u32, u32)> = self.ticks.iter().map(|(&a, &n)| (a, n)).collect();
        order.sort_by_key(|&(a, n)| (std::cmp::Reverse(n), a));
        for (a, n) in order {
            if n < TICK_PROOF {
                break;
            }
            // a track's read position and a channel's elapsed ticks count by one too
            if self.vtables.iter().any(|v| a.wrapping_sub(v.0) < 0x100) || self.channels.iter().any(|&c| a.wrapping_sub(c) < 0x200) {
                continue;
            }
            // the player: one object every live track points to
            for o in (0..0x200).step_by(4) {
                let q = r32(mem, tracks[0] + o);
                if a.wrapping_sub(q) < TICK_REACH && tracks.iter().all(|&u| r32(mem, u + o) == q) {
                    self.learned.tick_field = Some((o, a - q));
                    self.tick_at = Some(a);
                    return;
                }
            }
        }
    }

    /// Finds the player word holding the tempo fraction, once its steps agree with the ticks run.
    fn learn_tempo(&mut self, mem: &mut Mem) {
        let (None, Some(at)) = (self.tempo_at, self.tick_at) else { return };
        let tick = self.ticks(mem);
        for a in (at.wrapping_sub(TEMPO_REACH)..at.wrapping_add(TEMPO_REACH)).step_by(4) {
            let v = f32::from_bits(r32(mem, a));
            if !(0.0..1.0).contains(&v) {
                self.tempo_seen.remove(&a);
                continue;
            }
            let Some(&(last, step, n, t0)) = self.tempo_seen.get(&a) else {
                self.tempo_seen.insert(a, (v, -1.0, 0, tick));
                continue;
            };
            let s = (f64::from(v) - f64::from(last)).rem_euclid(1.0);
            let entry = if step >= 0.0 && turn_gap(s, step) < 1e-6 { (v, step, n + 1, t0) } else { (v, s, 1, self.last_tick) };
            self.tempo_seen.insert(a, entry);
            let (_, step, n, t0) = entry;
            if n < TEMPO_PROOF || step < 1e-3 || step > 1.0 - 1e-3 {
                continue;
            }
            // the ticks those frames ran: one per wrap, whichever way it counts
            let (Some(t), Some(t0)) = (tick, t0) else { continue };
            let ran = t.saturating_sub(t0) as f64;
            if (ran - f64::from(n) * step).abs() <= 1.5 || (ran - f64::from(n) * (1.0 - step)).abs() <= 1.5 {
                self.tempo_at = Some(a);
                return;
            }
        }
    }

    /// True while a track plays on without waiting for its endless note.
    fn ticking(&self, mem: &mut Mem) -> bool {
        self.vtables.iter().any(|&(t, _)| !(self.track_ended(mem, t) || self.stays(mem, t)))
    }

    /// True when track t stays on its endless note.
    fn stays(&self, mem: &mut Mem, t: u32) -> bool {
        if self.sounding && self.voice_looped(t) {
            self.holds(mem, t)
        } else {
            self.track_waits(mem, t)
        }
    }

    /// True when no source the notes of track t started is still short of its looping buffer.
    fn voice_looped(&self, t: u32) -> bool {
        self.live
            .iter()
            .filter(|ch| self.channel_note.get(ch).is_some_and(|n| n.0 == t))
            .all(|ch| self.channel_since.get(ch).is_none_or(|since| !self.unlooped.contains(since)))
    }

    /// Records the track of an interpreter command and the variable it writes.
    fn command(&mut self, view: View, r: &[u32; 16], mem: &mut Mem) {
        // the interpreter runs with the track in r1: the object is a real track
        let t = r[1];
        if !self.vtables.iter().any(|v| v.0 == t) {
            self.vtables.push((t, r32(mem, t)));
            if let (None, Some((o, off))) = (self.tick_at, self.learned.tick_field) {
                self.tick_at = Some(r32(mem, t + o).wrapping_add(off));
            }
        }
        if self.begin.is_none() {
            self.begin = Some(view.now);
            self.read_heard(mem, t);
        }
        let drew = std::mem::take(&mut self.drew);
        if VAR_WRITES.contains(&r[2]) && !self.learn {
            // where the variable command running now stores its result, and whether a draw gave it
            self.var_returns.insert(r[14] & !1);
            self.var_window = true;
            self.var_track = t;
            self.var_number = r[3];
            self.var_window_drew = drew;
        }
    }

    /// Reads the variables the sequence reads, from its start in the CSEQ data.
    fn read_heard(&mut self, mem: &mut Mem, t: u32) {
        let base = r32(mem, t + BASE);
        let Some(start) = self.start else { return };
        if mem.read(base.wrapping_sub(8), 4).ok().as_deref() != Some(b"DATA".as_slice()) {
            return;
        }
        let size = r32(mem, base.wrapping_sub(4)).saturating_sub(8);
        let blob = mem.read(base, size as usize).unwrap_or_default();
        let found = crate::ctr::sequencer::heard_variables(&blob, start as usize);
        self.low = found.as_ref().map(|f| f.1.clone()).unwrap_or_default();
        self.heard = found.map(|f| f.0);
    }

    /// Records a note-on call of a track, to be matched at its return address.
    fn note_on(&mut self, r: &[u32; 16], mem: &mut Mem) {
        // the note-on call takes (parser, track, key, velocity, length, note wait) and returns the channel
        let t = r[1];
        let at = r32(mem, t + POS);
        let length = r32(mem, r[13]) as i32;
        let wait = r32(mem, r[13] + 4);
        let tick = self.ticks(mem).map(|k| k as i64);
        self.returns.entry(r[14] & !1).or_default().push((t, length, wait, at, tick));
    }

    /// Records the notes that the calls returning to pc started, with their channels.
    fn noted(&mut self, pc: u32, r: &[u32; 16], now: u64) {
        let Some(list) = self.returns.remove(&pc) else { return };
        let ch = r[0];
        for (t, length, wait, at, tick) in list {
            self.last_note.insert(t, (length, at));
            if ch == 0 {
                // a note that got no channel leaves none to hold
                self.note_channel.remove(&t);
                self.voiceless |= self.channels.is_empty();
            }
            // a track that plays a note went on: holding starts over
            self.noted = true;
            if ch != 0 && !self.channels.contains(&ch) {
                self.channels.push(ch);
            }
            if ch != 0 {
                self.channel_note.insert(ch, (t, at));
                self.note_channel.insert(t, ch);
                self.channel_since.insert(ch, now);
                self.channel_length.insert(ch, length);
                match tick.filter(|_| length > 0) {
                    Some(k) => self.channel_end.insert(ch, k + i64::from(length)),
                    None => self.channel_end.remove(&ch),
                };
            }
            // a note the track does not wait for counts its own remaining length down in the channel
            if ch != 0 && length > 8 && wait & 0xFF == 0 && self.learned.release_field.is_none() {
                self.fresh.push((ch, length, Vec::new()));
            }
        }
    }

    /// The random value of the sequence, repeated from the same place of an earlier pass, else value.
    fn random_value(&mut self, view: View, mem: &mut Mem, value: u32) -> u32 {
        self.drew = true;
        let Some(t) = self.reading.filter(|t| self.trk.contains_key(t)) else { return value };
        let at = r32(mem, t + POS).wrapping_sub(r32(mem, t + BASE));
        if let Some(raw) = forced_at(&self.forced, at as usize) {
            return raw;
        }
        self.passes.draw(t, at, value, view.now as i64)
    }

    /// Records a new read position of track t, and ends its pass when it jumps back into played code.
    fn position(&mut self, view: View, mem: &mut Mem, t: u32, value: u32) {
        let now = view.now;
        let Some(st) = self.trk.get_mut(&t) else { return };
        let old = st.last.replace(value);
        self.reading = Some(t);
        let base = r32(mem, t + BASE);
        let tick = self.tick_at.map(|a| u64::from(r32(mem, a)));
        let st = self.trk.get_mut(&t).expect("a known track");
        if old.is_none() || Some(value) == old.map(|o| o.wrapping_add(1)) {
            if let Some(old) = old {
                st.visited.entry(old.wrapping_sub(base)).or_insert((now, tick));
                if r8(mem, old) == FIN {
                    self.track_end(now);
                }
            }
            return;
        }
        let old = old.expect("an earlier position");
        if st.parked || !self.vtables.iter().any(|v| v.0 == t) {
            return;
        }
        let dest = value.wrapping_sub(base);
        let target = (u32::from(r8(mem, old.wrapping_sub(3))) << 16)
            | (u32::from(r8(mem, old.wrapping_sub(2))) << 8)
            | u32::from(r8(mem, old.wrapping_sub(1)));
        if r8(mem, old.wrapping_sub(4)) == JUMP && dest == target {
            if let Some(&start) = st.visited.get(&dest) {
                // a jump back into code already played: the sequence loop
                if self.loop_pass(view, mem, t, start, dest) {
                    self.park(view, t);
                    return;
                }
                if let Some(st) = self.trk.get_mut(&t) {
                    st.visited.clear();
                }
            }
        } else if r8(mem, old.wrapping_sub(1)) == LOOP_END && r8(mem, value.wrapping_sub(2)) == LOOP_START && r8(mem, value.wrapping_sub(1)) == 0 {
            // the end of an endless loop
            let start = st.visited.get(&dest).copied().unwrap_or((now, tick));
            if self.loop_pass(view, mem, t, start, dest) {
                // the loop is left: the track goes on after it
                self.pending.push((t + POS, old));
                if let Some(st) = self.trk.get_mut(&t) {
                    st.last = Some(old);
                }
                return;
            }
            if let Some(st) = self.trk.get_mut(&t) {
                st.visited.insert(dest, (now, tick));
            }
        }
    }

    /// Ends a pass of track t at read position at, true once the loop is found.
    fn loop_pass(&mut self, view: View, mem: &mut Mem, t: u32, start: (u64, Option<u64>), at: u32) -> bool {
        let tracks: Vec<u32> = self.vtables.iter().map(|v| v.0).collect();
        // a track the sequence started over does not hold the sound
        let alive: Vec<u32> =
            tracks.iter().copied().filter(|&u| self.trk.get(&u).is_some_and(|s| s.starts == 1) && !self.track_ended(mem, u)).collect();
        let running: Vec<u32> = tracks
            .into_iter()
            .filter(|&u| self.trk.contains_key(&u) && (u == t || (!(self.track_ended(mem, u) || self.stays(mem, u)) && self.trk[&u].starts == 1)))
            .collect();
        let ends = self.ends(view, mem, t, &running);
        let tick = self.ticks(mem).map(|k| k as i64);
        let now = view.now as i64;
        // an exact repetition closes here only if this pass spans it
        let exact = self.exact && self.rep.periodic_from.is_some_and(|f| self.frame_at[f] <= start.0 as i64);
        if self.passes.ended(t, (start.0 as i64, start.1.map(|k| k as i64)), now, tick, ends, &running, &alive, i64::from(at))
            && !self.closed
            && !exact
        {
            let first = self.passes.loop_from.unwrap_or(now);
            self.close(view, mem, first, now);
        } else if self.passes.lead == Some(t) && !self.closed {
            self.lead_end = Some((start.0 as i64, now));
        }
        self.closed
    }

    /// Values held at track t's pass end, besides what it read.
    fn ends(&self, view: View, mem: &mut Mem, t: u32, running: &[u32]) -> Vec<i64> {
        let mut out: Vec<i64> = self
            .var_at
            .iter()
            .map(|&a| {
                let other = self.var_writer.get(&a).is_some_and(|&u| u != t && running.contains(&u));
                let unheard = self.heard.as_ref().is_some_and(|h| !self.var_index.get(&a).is_some_and(|&n| h.contains(&(n as u8))));
                let low = self.var_index.get(&a).is_some_and(|&n| self.low.contains(&(n as u8)));
                if self.var_drawn.contains(&a) || other || unheard {
                    i64::MIN
                } else if low {
                    i64::from(mem.r16(a).unwrap_or(0) & 0xFF)
                } else {
                    i64::from(mem.r16(a).unwrap_or(0))
                }
            })
            .collect();
        let mut notes: Vec<[i64; 4]> = Vec::new();
        for ch in &self.live {
            let note = self.channel_note.get(ch);
            if note.is_some_and(|n| n.0 != t && running.contains(&n.0)) {
                continue;
            }
            let mut left = self.learned.release_field.map_or(0, |rel| r32(mem, ch + rel) as i32);
            // a channel not yet counted down in this tick, read at its end
            if let (Some(&end), Some(tick)) = (self.channel_end.get(ch), self.ticks(mem)) {
                if i64::from(left) == end - tick as i64 + 1 {
                    left -= 1;
                }
            }
            let (kind, when) = if note.is_some_and(|n| n.0 != t && self.stays(mem, n.0)) {
                // held by a track that stays on it
                (2, 0)
            } else if left > 0 {
                // held: what is left of the note
                (0, i64::from(left))
            } else if self.channel_length.get(ch).is_some_and(|&l| l <= 0) {
                // endless
                (0, -1)
            } else if note.is_some_and(|n| n.0 == t) {
                // own finished notes are skipped
                continue;
            } else {
                // over: how long ago it started
                (1, view.now as i64 - self.channel_since.get(ch).map_or(view.now as i64, |&s| s as i64))
            };
            notes.push([note.map_or(-1, |n| i64::from(n.0)), note.map_or(-1, |n| i64::from(n.1)), kind, when]);
        }
        notes.sort_unstable();
        out.extend(notes.into_iter().flatten());
        out
    }

    /// Records that a track ended at output sample now.
    fn track_end(&mut self, now: u64) {
        self.tracks_end = Some(self.tracks_end.unwrap_or(0).max(now));
    }

    /// Parks a track, its notes still play out.
    fn park(&mut self, view: View, t: u32) {
        self.track_end(view.now);
        self.pending.push((t + POS, self.park_at));
        if let Some(st) = self.trk.get_mut(&t) {
            st.parked = true;
            st.last = Some(self.park_at);
        }
    }

    /// Counts a track with only waits and its fin left, and no voice, as ended.
    fn end_if_inert(&mut self, view: View, mem: &mut Mem) {
        let tracks: Vec<u32> = self.vtables.iter().map(|v| v.0).collect();
        for t in tracks {
            if !self.trk.contains_key(&t) || self.track_ended(mem, t) || self.track_waits(mem, t) {
                continue;
            }
            // a note started in the last frame has not moved its phase yet
            let seen = self.frame_at.last().copied().unwrap_or(0);
            if self
                .channel_note
                .iter()
                .any(|(ch, n)| n.0 == t && (self.live.contains(ch) || self.channel_since.get(ch).is_some_and(|&s| s as i64 >= seen)))
            {
                continue;
            }
            let mut pc = r32(mem, t + POS);
            if r8(mem, pc) != WAIT {
                continue; // a fin the driver reads itself
            }
            while r8(mem, pc) == WAIT {
                pc += 1;
                while r8(mem, pc) & 0x80 != 0 {
                    pc += 1;
                }
                pc += 1;
            }
            if r8(mem, pc) == FIN {
                self.track_end(view.now);
                if let Some(st) = self.trk.get_mut(&t) {
                    st.inert = true;
                }
            }
        }
    }

    /// Returns true when track t has ended, parked, or went back to the pool.
    fn track_ended(&self, mem: &mut Mem, t: u32) -> bool {
        if let Some(st) = self.trk.get(&t) {
            // parked, or the driver has read the track's fin
            if st.parked || st.inert || st.last.is_some_and(|l| r8(mem, l.wrapping_sub(1)) == FIN) {
                return true;
            }
        }
        // a finished track goes back to the pool once its notes are done: its object changes class
        let class = self.vtables.iter().find(|v| v.0 == t).map(|v| v.1).unwrap_or(0);
        r32(mem, t) != class
    }

    /// True when a track stays on the endless note it played last.
    fn track_waits(&self, mem: &mut Mem, t: u32) -> bool {
        self.last_note.get(&t).is_some_and(|&(length, at)| length <= 0 && r32(mem, t + POS) == at)
    }

    /// True when a track stays on its last note through the rest of its loop pass.
    fn holds(&self, mem: &mut Mem, t: u32) -> bool {
        if self.track_waits(mem, t) {
            return true;
        }
        let (Some(&(length, at)), Some(st)) = (self.last_note.get(&t), self.trk.get(&t)) else { return false };
        let now = r32(mem, t + POS);
        let Some(span) = rests_to_jump(|p| Some(r8(mem, p as u32)), at as usize, WAIT, JUMP, true) else { return false };
        if !span.positions.contains(&(now as usize)) || !outlasts(i64::from(length), &span) {
            return false;
        }
        // the channel of the track's last note still plays it
        let Some(ch) = self.note_channel.get(&t) else { return false };
        self.live.contains(ch) && self.channel_note.get(ch) == Some(&(t, at)) && st.visited.contains_key(&(span.target as u32))
    }

    // the loop found in what the DSP takes

    /// Returns the audible LFO phases and speeds of the channels the driver updated.
    fn live_channels(&mut self, mem: &mut Mem) -> (Vec<(u64, f64)>, Vec<(u64, u64)>) {
        let Some(fields) = self.learned.lfo_fields.clone().filter(|f| !f.is_empty()) else {
            self.live = self.channels.clone();
            return (Vec::new(), Vec::new());
        };
        let rd = |mem: &mut Mem, a: u32| f64::from(f32::from_bits(r32(mem, a)));
        let mut live = Vec::new();
        for &ch in &self.channels {
            let a = ch + fields[0];
            let phase = r32(mem, a);
            if self.lfo_last.get(&ch) != Some(&phase) || rd(mem, a - LFO_SPEED) == 0.0 {
                live.push(ch);
            }
            self.lfo_last.insert(ch, phase);
        }
        let (mut phases, mut speeds) = (Vec::new(), Vec::new());
        for &ch in &live {
            for &f in &fields {
                if rd(mem, ch + f - LFO_DEPTH) != 0.0 {
                    let id = u64::from(ch) << 32 | u64::from(f);
                    phases.push((id, rd(mem, ch + f)));
                    speeds.push((id, u64::from(r32(mem, ch + f - LFO_SPEED))));
                }
            }
        }
        self.live = live;
        (phases, speeds)
    }

    /// Output sample where the repetition's last period began, or None.
    fn recent(&self) -> Option<i64> {
        self.rep.period.map(|p| self.frame_at[self.frame_at.len() - p])
    }

    /// True when nothing the DSP does not show can change the sound.
    fn settled(&self, mem: &mut Mem, dsp: &HleDsp, heading: bool) -> bool {
        let (Some(fields), Some(rel)) = (self.learned.lfo_fields.as_ref(), self.learned.release_field) else { return false };
        if self.vtables.is_empty() {
            return false;
        }
        // ticks the frames do not show, until the tempo fraction is known
        if self.tempo_at.is_none() && self.ticking(mem) {
            return false;
        }
        let start = self.rep.periodic_from.map(|f| self.frame_at[f]);
        for &(t, _) in &self.vtables {
            let replayed = start.is_some_and(|s| self.trk.contains_key(&t) && self.passes.replayed(t, s));
            if !(self.track_ended(mem, t) || self.holds(mem, t) || replayed) {
                return false;
            }
        }
        let recent = self.recent();
        for &ch in &self.live {
            // a note of the last period counts down as the one a period before did
            if recent.is_some_and(|r| self.channel_since.get(&ch).is_some_and(|&s| s as i64 >= r)) {
                continue;
            }
            // a note counting its length down ends by itself, unless its track holds it to the end of its pass
            if r32(mem, ch + rel) as i32 > 0 {
                let held = self.channel_note.get(&ch).is_some_and(|&(t, at)| {
                    self.last_note.get(&t).is_some_and(|n| n.1 == at) && self.note_channel.get(&t) == Some(&ch) && self.holds(mem, t)
                });
                if !held {
                    return false;
                }
            }
            for &f in fields {
                let a = ch + f;
                if f32::from_bits(r32(mem, a - LFO_DEPTH)) != 0.0 && r32(mem, a - LFO_DELAY_COUNT) < r32(mem, a - LFO_DELAY) {
                    return false;
                }
            }
        }
        dsp.sources
            .iter()
            .filter(|s| s.enabled)
            .all(|s| recent.is_some_and(|r| s.since.is_some_and(|x| x as i64 >= r)) || if heading { s.heads_to_loop() } else { s.in_loop() })
    }

    /// Finds the loop from the first period of the repeated DSP inputs.
    fn loop_by_period(&mut self, view: View, mem: &mut Mem, dsp: &HleDsp) {
        if self.closed {
            return;
        }
        self.exact = self.rep.period.is_some() && self.settled(mem, dsp, false);
        let (true, Some(p), Some(i)) = (self.exact, self.rep.period, self.rep.periodic_from) else {
            self.exact_from = None;
            self.exact_pass = None;
            return;
        };
        let start = self.frame_at[i];
        let recent = self.recent().unwrap_or(start);
        // a period no source plays in ends the sound instead of looping
        if self.voice_end.is_none_or(|v| v as i64 <= recent) {
            self.final_at = Some(self.begin.unwrap_or(0).max(self.voice_end.unwrap_or(0)).max(self.tracks_end.unwrap_or(0)));
            self.closed = true;
            return;
        }
        let held: Vec<usize> = (0..SOURCES).filter(|&k| dsp.sources[k].enabled && dsp.sources[k].since.is_none_or(|x| (x as i64) < recent)).collect();
        if held.is_empty() && self.passes.lead.is_some() {
            // the loop points of the sequence place the loop
            self.exact_from = Some((start, p));
            return;
        }
        if held.is_empty() {
            // every source starts again each period, the sound repeats from the first frame
            let end = self.frame_at[i + p];
            self.close(view, mem, start, end);
            return;
        }
        let mut t0 = start;
        for &k in &held {
            let Some(s) = dsp.sources[k].loop_since() else { return };
            t0 = t0.max(s);
        }
        let mut w = held[0];
        for &k in &held[1..] {
            if dsp.sources[k].period() > dsp.sources[w].period() {
                w = k;
            }
        }
        let src = &dsp.sources[w];
        let upto = view.now as i64;
        let Some(first) = src.first_start(t0, upto) else { return };
        if let Some(last) = loop_end(first, src.period(), p, &self.frame_at, FRAME as f64, upto, |t, tol| src.nearest_start(t, tol, upto)) {
            self.close(view, mem, first, last);
        }
    }

    /// Checks the exact repetition's loop on the sequence loop points, at a pass end.
    fn exact_on_passes(&mut self, view: View, mem: &mut Mem, dsp: &HleDsp, start: i64, now: i64) {
        let Some((from, p)) = self.exact_from else { return };
        if self.exact_pass.is_none() && start >= from {
            self.exact_pass = Some(start);
        }
        let Some(b) = self.exact_pass else { return };
        if now <= b || now != view.now as i64 - FRAME as i64 {
            return;
        }
        let i = self.frame_at.partition_point(|&s| s < b);
        if self.frame_at.get(i) != Some(&b) || (self.frame_at.len() - i) % p != 0 {
            return;
        }
        // a source playing through the seam need not be where its wave was at the pass's start: its wave places the loop
        if dsp.sources.iter().any(|s| s.enabled && s.since.is_none_or(|x| (x as i64) < b)) {
            return;
        }
        self.close(view, mem, b, now);
        if self.loop_detected {
            // the frame after the pass end is played already
            self.final_at = Some(now as u64);
        }
    }

    /// Closes the sound loop from first to last, parking the tracks.
    fn close(&mut self, view: View, mem: &mut Mem, first: i64, last: i64) {
        if self.voice_end.is_none_or(|v| v as i64 <= first) {
            // a loop no source plays in is the end of the sound
            self.final_at = Some(self.begin.unwrap_or(0).max(self.voice_end.unwrap_or(0)).max(self.tracks_end.unwrap_or(0)));
        } else {
            self.loop_detected = true;
            self.loop_start = Some(first as u64);
            self.loop_end = Some(last as u64);
            self.final_at = Some(view.now);
        }
        self.closed = true;
        let tracks: Vec<u32> = self.vtables.iter().map(|v| v.0).collect();
        for t in tracks {
            if self.trk.contains_key(&t) && !self.track_ended(mem, t) {
                self.park(view, t);
            }
        }
    }

    /// Learns the LFO phase counter fields shared by the channels.
    fn learn_lfo_fields(&mut self, mem: &mut Mem) {
        let mut chans = self.channels.clone();
        chans.sort_unstable();
        if chans.len() < 2 {
            return;
        }
        // a field stays inside its channel
        let stride = chans.windows(2).map(|w| w[1] - w[0]).min().unwrap_or(0) as usize / 4;
        let mut found: Vec<Vec<(u32, f64)>> = Vec::new();
        for &ch in &chans {
            let words: Vec<f64> = (0..stride).map(|i| f64::from(f32::from_bits(r32(mem, ch + 4 * i as u32)))).collect();
            let seen = self.lfo_seen.entry(ch).or_default();
            seen.push(words);
            if seen.len() > LFO_PROOF {
                seen.remove(0);
            }
            if seen.len() < LFO_PROOF {
                continue;
            }
            let mut fields = Vec::new();
            for i in (LFO_SPEED / 4) as usize..stride {
                let v: Vec<f64> = seen.iter().map(|x| x[i]).collect();
                if !v.iter().all(|&a| (0.0..1.0).contains(&a)) {
                    continue;
                }
                let d: Vec<f64> = v.windows(2).map(|p| (p[1] - p[0]).rem_euclid(1.0)).collect();
                let speed = seen[seen.len() - 1][i - (LFO_SPEED / 4) as usize];
                // one rounding per frame: the steps agree to the float's last bits
                if d[0] > 0.0 && speed > 0.0 && d.iter().all(|&x| (x - d[0]).abs() < 1e-6) {
                    fields.push((4 * i as u32, d[0] / speed));
                }
            }
            // a channel the driver no longer updates has none
            if !fields.is_empty() {
                found.push(fields);
            }
        }
        if found.len() < 2 {
            return;
        }
        // every counter steps by its speed times the same update time
        let mut common: Vec<u32> = found[0].iter().map(|f| f.0).filter(|f| found.iter().all(|s| s.iter().any(|g| g.0 == *f))).collect();
        common.sort_unstable();
        let per: Vec<f64> = found.iter().flatten().filter(|g| common.contains(&g.0)).map(|g| g.1).collect();
        if !common.is_empty() && per.iter().all(|&k| (k - per[0]).abs() <= 1e-4 * per[0]) {
            self.learned.lfo_fields = Some(common);
        }
    }
}

impl Hooks for Rules {
    fn hooked(&self, pc: u32) -> bool {
        pc == self.interpreter
            || pc == self.note_on
            || self.returns.contains_key(&pc)
            || (pc == self.random && !self.learn)
            || self.draw_returns.contains(&pc)
            || self.var_returns.contains(&pc)
    }

    fn code(&mut self, view: View, r: &mut [u32; 16], mem: &mut Mem, pc: u32) {
        if pc == self.interpreter {
            self.command(view, r, mem);
        }
        if pc == self.note_on {
            self.note_on(r, mem);
        }
        if self.returns.contains_key(&pc) {
            self.noted(pc, r, view.now);
        }
        if pc == self.random && !self.learn {
            // the driver's own draw each frame is left alone
            let lr = r[14] & !1;
            if !(self.frame.0 <= lr && lr < self.frame.1) {
                self.draw_returns.insert(lr);
            }
        }
        if self.draw_returns.remove(&pc) {
            r[0] = self.random_value(view, mem, r[0]);
        }
        if self.var_returns.remove(&pc) {
            self.var_window = false;
        }
    }

    fn watch_all(&self) -> bool {
        self.var_window
    }

    fn store(&mut self, view: View, mem: &mut Mem, a: u32, size: u32, v: u32) {
        if self.var_window && size == 2 {
            if !self.var_at.contains(&a) {
                self.var_at.push(a);
            }
            self.var_writer.insert(a, self.var_track);
            self.var_index.insert(a, self.var_number);
            if self.var_window_drew || self.drew {
                self.var_drawn.insert(a);
            }
        }
        if size != 4 || !(REGION..REGION + REGION_SIZE).contains(&a) {
            return;
        }
        if self.learned.tick_field.is_none() {
            self.watch_tick(view, mem, a, v);
        }
        if !(self.lo..self.hi).contains(&v) {
            return;
        }
        let before = r32(mem, a.wrapping_sub(4));
        if (self.lo..self.hi).contains(&before) {
            self.position(view, mem, a.wrapping_sub(POS), v);
        } else {
            // a sequence start stored alone: the track starts over
            let starts = self.trk.get(&a.wrapping_sub(BASE)).map_or(0, |o| o.starts) + 1;
            self.trk.insert(a.wrapping_sub(BASE), TrackLog::new(starts));
            self.passes.restart(a.wrapping_sub(BASE));
        }
    }

    fn frame(&mut self, view: View, mem: &mut Mem, dsp: &mut HleDsp) {
        self.sounding = dsp.sources.iter().any(|s| s.enabled);
        self.unlooped = dsp.sources.iter().filter(|s| s.enabled && !s.in_loop()).filter_map(|s| s.since).collect();
        if self.sounding {
            self.voice_end = Some(view.frames + FRAME as u64);
        }
        if self.learned.tick_field.is_none() {
            self.tick_field(mem);
        }
        if self.learned.lfo_fields.is_none() {
            self.learn_lfo_fields(mem);
        }
        // a render that learns the driver looks for no loop
        if !self.learn {
            if let Some((start, now)) = self.lead_end.take() {
                if self.exact && !self.closed {
                    self.exact_on_passes(view, mem, dsp, start, now);
                }
            }
            self.frame_at.push(view.now as i64 - FRAME as i64);
            let (phases, speeds) = self.live_channels(mem);
            self.learn_tempo(mem);
            // the tempo phase is heard while a track plays on, so periods must match it
            let tempo = self.tempo_at.filter(|_| self.ticking(mem)).map(|a| r32(mem, a));
            let mut key = Vec::new();
            for s in &dsp.sources {
                s.inputs(&mut key);
            }
            dsp.inputs(&mut key);
            key.extend(self.var_at.iter().map(|&a| u64::from(mem.r16(a).unwrap_or(0))));
            key.extend(tempo.map(|v| u64::from(v) | 1 << 32));
            let bytes: Vec<u8> = key.iter().flat_map(|w| w.to_le_bytes()).collect();
            let tick = self.ticks(mem);
            let ticked = tick.is_some() && tick != self.last_tick;
            self.last_tick = tick;
            self.rep.feed(digest(&bytes), phases, speeds, ticked);
            self.loop_by_period(view, mem, dsp);
        }
    }

    fn writes(&mut self) -> Vec<(u32, u32)> {
        std::mem::take(&mut self.pending)
    }
}

/// Resumable render of one sequence sound, one game frame per step.
pub struct CtrLleRenderer {
    pl: Player,
    rules: Rules,
    hold_seconds: f64,
    /// Whether the sound is played to learn the driver.
    learn: bool,
    /// Whether the render stops at a note that got no voice while none has played.
    glance: bool,
    /// Output samples emitted so far.
    pub emitted: u64,
    /// Whether the render has ended.
    pub finished: bool,
    ended_at: Option<u64>,
    stalled: bool,
    play: HashMap<usize, (u32, u32, bool)>,
}

impl CtrLleRenderer {
    /// Returns a render of the sound at sound_index, booted and started with its files, or an error when the setup fails.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        program: &CtrProgram,
        sound_index: u32,
        archive: &[u8],
        groups: &HashMap<usize, Vec<u8>>,
        files: &[SoundFile],
        hold_seconds: f64,
        learning: Learn,
        forced: Vec<Forced>,
        view: Option<Channels>,
    ) -> Result<CtrLleRenderer, String> {
        let a = program.addresses.clone().ok_or("the sound library was not found")?;
        let (learn, glance) = (learning != Learn::Play, learning == Learn::Glance);
        let mut rules = Rules {
            learned: program.learned.clone(),
            forced,
            interpreter: a.interpreter,
            note_on: a.note_on,
            random: a.random,
            frame: a.frame,
            lo: 0,
            hi: 0,
            park_at: 0,
            trk: HashMap::new(),
            vtables: Vec::new(),
            last_note: HashMap::new(),
            channels: Vec::new(),
            returns: HashMap::new(),
            fresh: Vec::new(),
            length_candidates: None,
            ticks: HashMap::new(),
            tick_at: None,
            tempo_at: None,
            tempo_seen: HashMap::new(),
            sounding: false,
            unlooped: Vec::new(),
            pending: Vec::new(),
            begin: None,
            voice_end: None,
            tracks_end: None,
            loop_detected: false,
            loop_start: None,
            loop_end: None,
            closed: false,
            exact: false,
            lead_end: None,
            exact_from: None,
            exact_pass: None,
            final_at: None,
            learn,
            voiceless: false,
            noted: false,
            lfo_seen: HashMap::new(),
            lfo_last: HashMap::new(),
            live: Vec::new(),
            channel_note: HashMap::new(),
            note_channel: HashMap::new(),
            channel_since: HashMap::new(),
            channel_length: HashMap::new(),
            channel_end: HashMap::new(),
            rep: Repetition::new(2f64.powi(-24)),
            frame_at: Vec::new(),
            last_tick: None,
            reading: None,
            drew: false,
            draw_returns: HashSet::new(),
            var_returns: HashSet::new(),
            var_window: false,
            var_window_drew: false,
            var_at: Vec::new(),
            var_drawn: HashSet::new(),
            var_track: 0,
            var_number: 0,
            var_index: HashMap::new(),
            heard: None,
            low: HashSet::new(),
            start: if learn {
                None
            } else {
                crate::ctr::csar::Csar::parse(archive).ok().and_then(|c| c.sounds.get(sound_index as usize).map(|s| s.start_offset))
            },
            var_writer: HashMap::new(),
            passes: Passes::default(),
        };
        // nothing is watched while the game boots
        let mut pl = Player::new(&program.image, &a, &mut super::kernel::NoHooks, archive, groups, files)?;
        pl.p.k.dsp.channels = view;
        rules.lo = pl.data_lo;
        rules.hi = pl.data_hi;
        rules.park_at = pl.alloc(0x10);
        pl.p.write(rules.park_at, &PARK_CODE)?;
        pl.p.k.watch = Some((REGION, REGION + REGION_SIZE - 1));
        let mut r = CtrLleRenderer {
            pl,
            rules,
            hold_seconds,
            learn,
            glance,
            emitted: 0,
            finished: false,
            ended_at: None,
            stalled: false,
            play: HashMap::new(),
        };
        let sound = r.pl.setup(&mut r.rules, sound_index)?;
        if sound != 0 {
            r.start(sound)?;
        }
        if r.rules.begin.is_none() {
            r.finished = true;
        }
        Ok(r)
    }

    /// Returns the taps recorded over the emitted output, None without a recording channel view.
    pub fn recorded(&mut self) -> Option<Recorded> {
        let mut found = self.pl.p.k.dsp.channels.as_mut()?.recorded()?;
        // the output starts where the sound began and stops where it was emitted
        let step = found.step as u64;
        let from = self.rules.begin.unwrap_or(0).div_ceil(step) as usize;
        let count = self.emitted.div_ceil(step) as usize;
        for tap in found.taps.iter_mut() {
            *tap = tap.iter().skip(from).take(count).copied().collect();
            tap.resize(count, 0);
        }
        Some(found)
    }

    /// What this render learned about the driver.
    pub fn learned(&self) -> Learned {
        self.rules.learned.clone()
    }

    /// Returns true when the loop was found.
    pub fn loop_detected(&self) -> bool {
        self.rules.loop_detected
    }

    /// Starts the prepared sound and waits for its first command, or for the driver to release it.
    fn start(&mut self, sound: u32) -> Result<(), String> {
        let (f, _flag) = self.pl.a.start_candidates[0];
        self.pl.p.call(&mut self.rules, f, &[sound], 200_000_000)?;
        while self.rules.begin.is_none() && self.pl.p.word(self.pl.handle) != 0 {
            self.pl.update(&mut self.rules)?;
        }
        self.rules.learned.start_candidate = Some(0);
        Ok(())
    }

    /// Loop start and end, in samples from the start of the render.
    pub fn loop_marks(&self) -> Option<(u64, u64)> {
        let b = self.rules.begin?;
        let (ls, le) = (self.rules.loop_start?, self.rules.loop_end?);
        (le > ls).then(|| (ls - b, le - b))
    }

    /// Returns the memory of the game.
    fn mem(&mut self) -> &mut Mem {
        &mut self.pl.p.k.mem
    }

    /// Returns the enabled DSP sources, with their buffer, play position and whether they looped.
    fn status(&mut self) -> HashMap<usize, (u32, u32, bool)> {
        if !self.pl.p.k.structures {
            return HashMap::new();
        }
        let mem = &mut self.pl.p.k.mem;
        let mut w = |waddr: u32| mem.r16(super::dsp::DSP_RAM + 0x4_0000 + 2 * waddr).unwrap_or(0);
        let s0 = u32::from(STRUCTURES[0]);
        let r = if (w(s0).wrapping_sub(w(s0 + super::dsp::REGION_STRIDE)) & 0xFFFF) < 0x8000 { 0 } else { 1 };
        let base = u32::from(STRUCTURES[2]) + r * super::dsp::REGION_STRIDE;
        let mut play = HashMap::new();
        for i in 0..SOURCES {
            let a = base + STATUS_WORDS * i as u32;
            if w(a) & 0xFF != 0 {
                // status words: enabled, sync, play position with its high word first, buffer id
                let (buf, pos) = (w(a + 4), (w(a + 2) << 16) | w(a + 3));
                // a loop shorter than a frame starts over within it, the position never goes back
                let wrapped = self.pl.p.k.dsp.sources[i].wrapped;
                let looped = wrapped || self.play.get(&i).is_some_and(|o| o.2 || buf != o.0 || pos < o.1);
                play.insert(i, (buf, pos, looped));
            }
        }
        self.play = play.clone();
        play
    }

    /// Learns the channel field that counts the remaining note length down.
    fn learn_release_field(&mut self) {
        let mut fresh = std::mem::take(&mut self.rules.fresh);
        let mut keep = Vec::new();
        for (ch, length, mut seen) in fresh.drain(..) {
            let bytes = self.mem().read(ch, 512).unwrap_or_else(|_| vec![0; 512]);
            seen.push(bytes.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect());
            if seen.len() < 6 {
                keep.push((ch, length, seen));
                continue;
            }
            let down: HashSet<u32> = (0..128)
                .filter(|&i| {
                    seen.iter().all(|s| 0 <= s[i] && s[i] <= length)
                        && seen.windows(2).all(|p| p[1][i] <= p[0][i])
                        && seen[seen.len() - 1][i] < seen[0][i]
                })
                .map(|i| 4 * i as u32)
                .collect();
            if !down.is_empty() {
                self.rules.length_candidates = Some(match self.rules.length_candidates.take() {
                    None => down,
                    Some(c) => c.intersection(&down).copied().collect(),
                });
            }
        }
        self.rules.fresh = keep;
        if let Some(c) = &self.rules.length_candidates {
            if c.len() == 1 {
                self.rules.learned.release_field = c.iter().next().copied();
            }
        }
    }

    /// Releases endless notes after the hold time, unless the loop is still to come.
    fn hold_endless(&mut self, loop_pending: bool) {
        if std::mem::take(&mut self.rules.noted) {
            self.ended_at = None;
        }
        if self.rules.learned.release_field.is_none() {
            self.learn_release_field();
        }
        let field = self.rules.learned.release_field;
        let status = self.status();
        let tracks: Vec<u32> = self.rules.vtables.iter().map(|v| v.0).collect();
        let all = {
            let (rules, mem) = (&self.rules, &mut self.pl.p.k.mem);
            !tracks.is_empty() && tracks.iter().all(|&t| rules.track_ended(mem, t) || rules.track_waits(mem, t))
        };
        if !all {
            self.ended_at = None;
            self.stalled = false;
            return;
        }
        let now = (self.pl.p.k.dsp.pcm.len() / 2) as u64;
        let Some(at) = self.ended_at else {
            self.ended_at = Some(now);
            return;
        };
        if (now - at) as f64 <= self.hold_seconds * f64::from(RATE) {
            return;
        }
        // a voice unheard through the whole hold does not count once every track ended
        let ended = {
            let (rules, mem) = (&self.rules, &mut self.pl.p.k.mem);
            tracks.iter().all(|&t| rules.track_ended(mem, t))
        };
        self.stalled = status.is_empty() || (ended && self.unheard(&status));
        // only looping waves are held: a one-shot wave ends by itself
        if loop_pending {
            return;
        }
        let Some(field) = field else { return };
        if !status.values().all(|v| v.2) {
            return;
        }
        for ch in self.rules.channels.clone() {
            // endless notes, tied ones included
            if r32(self.mem(), ch + field) as i32 <= 0 {
                let _ = self.mem().w32(ch + field, 1);
            }
        }
    }

    /// Output sample where the sound ends, after its last voice and track.
    fn end(&self) -> u64 {
        if let Some(end) = self.rules.final_at {
            return end;
        }
        let b = self.rules.begin.unwrap_or(0);
        b.max(self.rules.voice_end.unwrap_or(0)).max(self.rules.tracks_end.unwrap_or(0))
    }

    /// True when no enabled source could be heard through the whole hold.
    fn unheard(&self, status: &HashMap<usize, (u32, u32, bool)>) -> bool {
        let hold = self.hold_seconds * f64::from(RATE);
        status.keys().all(|&i| (self.pl.p.k.dsp.sources[i].quiet * super::dsp::FRAME as u64) as f64 > hold)
    }

    /// Returns true when every track has ended and no enabled source is heard.
    fn done(&mut self) -> bool {
        if self.rules.vtables.is_empty() {
            return false;
        }
        let status = self.status();
        if !status.is_empty() {
            return self.stalled && self.unheard(&status);
        }
        if self.stalled {
            return true;
        }
        let tracks: Vec<u32> = self.rules.vtables.iter().map(|v| v.0).collect();
        let (rules, mem) = (&self.rules, &mut self.pl.p.k.mem);
        tracks.iter().all(|&t| rules.track_ended(mem, t))
    }

    /// Advances one game frame and returns the interleaved stereo samples that can no longer change, or None.
    pub fn step(&mut self, produce: bool) -> Result<Option<Vec<i16>>, String> {
        if self.finished {
            return Ok(None);
        }
        let l = &self.rules.learned;
        let known = l.tick_field.is_some() && l.release_field.is_some() && l.lfo_fields.is_some();
        if let Some(end) = self.rules.final_at {
            // the frame the loop closed in plays out first
            if (self.pl.p.k.dsp.pcm.len() / 2) as u64 >= end {
                self.finished = true;
                return Ok(self.emit(end, produce));
            }
        }
        let view = self.pl.p.k.view();
        self.rules.end_if_inert(view, &mut self.pl.p.k.mem);
        // a sequence whose notes get no voice teaches no voice field
        let mute = self.glance && self.rules.voiceless;
        if self.rules.final_at.is_none() && (self.done() || (self.learn && known) || mute) {
            self.finished = true;
            let end = self.end();
            return Ok(self.emit(end, produce));
        }
        // endless notes are held while the loop is still to be found
        let pending = !self.learn && !self.rules.closed && self.rules.settled(&mut self.pl.p.k.mem, &self.pl.p.k.dsp, true);
        self.hold_endless(pending);
        self.pl.update(&mut self.rules)?;
        // trailing silence is held back until a voice or track follows it
        let upto = ((self.pl.p.k.dsp.pcm.len() / 2) as u64).min(self.end());
        Ok(self.emit(upto, produce))
    }

    /// Returns the samples from the emitted position up to upto, or None when there are none.
    fn emit(&mut self, upto: u64, produce: bool) -> Option<Vec<i16>> {
        let b = self.rules.begin?;
        let start = b + self.emitted;
        if upto <= start {
            return None;
        }
        self.emitted = upto - b;
        if !produce {
            return None;
        }
        // the last frame may still be playing out: what is not out yet is silence
        let pcm = &self.pl.p.k.dsp.pcm;
        let end = (2 * upto as usize).min(pcm.len());
        Some(pcm[(2 * start as usize).min(end)..end].to_vec())
    }
}
