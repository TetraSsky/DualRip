//! Finds the loop in the frames a driver hands its sound hardware.

use std::collections::{HashMap, HashSet};

/// Returns the 128-bit FNV-1a hash of a frame's state.
pub fn digest(bytes: &[u8]) -> u128 {
    let mut h: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
    for &b in bytes {
        h ^= u128::from(b);
        h = h.wrapping_mul(0x0000_0000_0100_0000_0000_0000_0000_013B);
    }
    h
}

/// Modulus of the rolling hash, the Mersenne prime 2^61 - 1.
const HASH_MOD: u64 = (1 << 61) - 1;
/// Base of the rolling hash over frame numbers.
const HASH_BASE: u64 = 0x5_DEEC_E66D;

/// Tracks frames fed one at a time and finds the shortest period after which they repeat exactly.
#[derive(Clone, Debug)]
pub struct Repetition {
    /// Phase error one frame may leave on an LFO, in turns.
    rounding: f64,
    /// Number of each distinct frame state.
    numbers: HashMap<u128, usize>,
    /// Number of each frame, in order.
    seq: Vec<usize>,
    /// Frame indexes holding each number.
    seen_at: HashMap<usize, Vec<usize>>,
    /// Hash of the frame numbers so far.
    hash: Vec<u64>,
    /// Power of HASH_BASE for the frame count so far.
    power: Vec<u64>,
    /// Frames so far that a tick ran in.
    ticked: Vec<usize>,
    /// Shortest period after which the frames repeat exactly.
    pub period: Option<usize>,
    /// First frame of that repetition.
    pub periodic_from: Option<usize>,
    /// Audible LFO phases in turns by id, for each frame.
    phases: Vec<Vec<(u64, f64)>>,
    /// Audible LFOs and their speeds in the last frame.
    speeds: Option<Vec<(u64, u64)>>,
    /// Periods ruled out by the LFO turns while the speeds hold.
    rejected: HashSet<usize>,
}

impl Default for Repetition {
    fn default() -> Repetition {
        Repetition::new(0.0)
    }
}

/// Returns the product of a and b modulo HASH_MOD.
fn mul_mod(a: u64, b: u64) -> u64 {
    (u128::from(a) * u128::from(b) % u128::from(HASH_MOD)) as u64
}

impl Repetition {
    /// Returns an empty search whose LFO phase tolerance is rounding turns per frame.
    pub fn new(rounding: f64) -> Repetition {
        Repetition {
            rounding,
            numbers: HashMap::new(),
            seq: Vec::new(),
            seen_at: HashMap::new(),
            hash: vec![0],
            power: vec![1],
            ticked: vec![0],
            period: None,
            periodic_from: None,
            phases: Vec::new(),
            speeds: None,
            rejected: HashSet::new(),
        }
    }

    /// Feeds one frame with its state, LFO phases, speeds and tick flag.
    pub fn feed(&mut self, key: u128, mut phases: Vec<(u64, f64)>, mut speeds: Vec<(u64, u64)>, ticked: bool) {
        speeds.sort_unstable();
        if self.speeds.as_ref() != Some(&speeds) {
            self.speeds = Some(speeds);
            self.rejected.clear();
        }
        phases.sort_by_key(|p| p.0);
        self.phases.push(phases);
        let next = self.numbers.len();
        let x = *self.numbers.entry(key).or_insert(next);
        let n = self.seq.len();
        self.seq.push(x);
        let h = (mul_mod(self.hash[n], HASH_BASE) + x as u64 + 1) % HASH_MOD;
        self.hash.push(h);
        self.power.push(mul_mod(self.power[n], HASH_BASE));
        self.ticked.push(self.ticked[n] + usize::from(ticked));
        if let Some(p) = self.period {
            if self.seq[n - p] == x {
                self.seen_at.entry(x).or_default().push(n);
                return;
            }
            self.period = None;
            self.periodic_from = None;
        }
        // the shortest repeating period is tried first
        let mut seen = self.seen_at.remove(&x).unwrap_or_default();
        for &k in seen.iter().rev() {
            let p = n - k;
            if 2 * p > n + 1 {
                break;
            }
            if self.rejected.contains(&p) || !self.repeats(n + 1 - p, n + 1, p) {
                continue;
            }
            let mut a = n + 1 - p;
            while a > p && self.seq[a - 1] == self.seq[a - 1 - p] {
                a -= 1;
            }
            if self.ticked[n + 1] == self.ticked[a] {
                continue; // no tick ran through it
            }
            if !self.whole_turns(p) {
                // an LFO phase that returns elsewhere rules the period out
                self.rejected.insert(p);
                continue;
            }
            self.period = Some(p);
            self.periodic_from = Some(a - p);
            break;
        }
        seen.push(n);
        self.seen_at.insert(x, seen);
    }

    /// Returns the rolling hash of frames i to j.
    fn segment(&self, i: usize, j: usize) -> u64 {
        (self.hash[j] + HASH_MOD - mul_mod(self.hash[i], self.power[j - i])) % HASH_MOD
    }

    /// True when a span of frames repeats the frames one period before.
    fn repeats(&self, i: usize, j: usize, p: usize) -> bool {
        self.segment(i, j) == self.segment(i - p, j - p) && self.seq[i..j] == self.seq[i - p..j - p]
    }

    /// True when every audible LFO phase is where it was one period ago, within rounding.
    fn whole_turns(&self, p: usize) -> bool {
        let last = self.phases.len() - 1;
        let (now, then) = (&self.phases[last], &self.phases[last - p]);
        if now.len() != then.len() || now.iter().zip(then).any(|(a, b)| a.0 != b.0) {
            return false;
        }
        now.iter().zip(then).all(|(a, b)| {
            let d = (a.1 - b.1).rem_euclid(1.0);
            d.min(1.0 - d) <= p as f64 * self.rounding
        })
    }
}

/// Commands a track reads after a note up to its jump back, when nothing but rests comes in between.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestSpan {
    /// Position of each rest and of the jump.
    pub positions: Vec<usize>,
    /// Ticks the rests wait in all.
    pub ticks: i64,
    /// Position the jump goes to.
    pub target: usize,
}

/// Returns the rests and the jump a track reads from position at, or None when another command comes before the jump.
pub fn rests_to_jump(mut byte: impl FnMut(usize) -> Option<u8>, at: usize, rest: u8, jump: u8, big_endian: bool) -> Option<RestSpan> {
    let (mut positions, mut ticks, mut p) = (Vec::new(), 0i64, at);
    loop {
        let op = byte(p)?;
        positions.push(p);
        if op == jump {
            let b = [byte(p + 1)?, byte(p + 2)?, byte(p + 3)?].map(usize::from);
            let target = if big_endian { b[0] << 16 | b[1] << 8 | b[2] } else { b[0] | b[1] << 8 | b[2] << 16 };
            return Some(RestSpan { positions, ticks, target });
        }
        if op != rest {
            return None;
        }
        // the rest's length, seven bits per byte, high bit continues
        p += 1;
        let mut length = 0i64;
        loop {
            let b = byte(p)?;
            p += 1;
            length = (length << 7) | i64::from(b & 0x7F);
            if b & 0x80 == 0 {
                break;
            }
        }
        ticks += length;
    }
}

/// True when a note of length ticks, zero or less for no end, still sounds once the rests before the jump are over.
pub fn outlasts(length: i64, span: &RestSpan) -> bool {
    length <= 0 || length > span.ticks
}

/// Loop passes of one track.
#[derive(Clone, Debug, Default)]
pub struct TrackPasses {
    /// Number of completed passes.
    pub passes: u32,
    /// First and last output sample of its last pass.
    pub span: Option<(i64, i64)>,
    /// Ticks of its last pass.
    period: i64,
    /// Ticks of its longest loop pass.
    longest: i64,
    /// Output sample of its last own draw.
    drew_at: Option<i64>,
}

/// Loop passes of the tracks, as the sequence plays them.
#[derive(Clone, Debug, Default)]
pub struct Passes {
    /// Pass record of each track.
    pub tracks: HashMap<u32, TrackPasses>,
    draws: HashMap<(u32, u32, u32), u32>,
    drawn: HashMap<(u32, u32, u32), u32>,
    count: HashMap<(u32, u32), u32>,
    sound_passes: u32,
    /// Track whose passes the draws follow.
    pub lead: Option<u32>,
    /// Pass end state to the output sample where its first pass ended.
    entered: HashMap<Vec<i64>, i64>,
    /// Output sample where the sound's loop starts once found.
    pub loop_from: Option<i64>,
    /// Values the draws return instead of random ones, by drawing command.
    pub forced: Vec<crate::choices::Forced>,
}

impl Passes {
    /// Resets the pass record of track t.
    pub fn restart(&mut self, t: u32) {
        self.tracks.insert(t, TrackPasses::default());
    }

    /// Records the end of track t's pass, returning true when the longest loop decides.
    #[allow(clippy::too_many_arguments)]
    pub fn ended(
        &mut self,
        t: u32,
        start: (i64, Option<i64>),
        now: i64,
        tick: Option<i64>,
        mut ends: Vec<i64>,
        running: &[u32],
        alive: &[u32],
        at: i64,
    ) -> bool {
        let Some(tr) = self.tracks.get_mut(&t) else { return false };
        tr.passes += 1;
        tr.span = Some((start.0, now));
        tr.period = match (tick, start.1) {
            (Some(k), Some(s)) => k - s,
            _ => 0,
        };
        tr.longest = tr.period.max(if tr.passes > 2 { tr.longest } else { 0 });
        let longest = tr.longest;
        let loops: Vec<&TrackPasses> = running.iter().filter_map(|u| self.tracks.get(u)).collect();
        if !loops.iter().all(|u| u.passes > 0) || loops.iter().any(|u| u.longest > longest) {
            return false;
        }
        if self.lead != Some(t) {
            // the lead keeps the loop while its loop is as long
            let lead = self.lead.filter(|l| alive.contains(l)).and_then(|l| self.tracks.get(&l));
            if lead.is_some_and(|l| l.longest >= longest) {
                return false;
            }
            self.lead = Some(t);
            self.sound_passes = 0;
            self.entered.clear();
        }
        // the next pass of the longest loop draws what this one drew
        let drawn = std::mem::take(&mut self.drawn);
        self.draws = if self.sound_passes > 0 { drawn } else { HashMap::new() };
        self.count.clear();
        self.sound_passes += 1;
        // a pass that ends as an earlier one did repeats the passes since then
        ends.insert(0, at); // the read position is part of the held state
        if let Some(&from) = self.entered.get(&ends) {
            self.loop_from = Some(from);
            return true;
        }
        self.entered.insert(ends, now);
        false
    }

    /// Returns the value of the next draw of track t at read position at.
    pub fn draw(&mut self, t: u32, at: u32, value: u32, now: i64) -> u32 {
        if let Some(raw) = crate::choices::forced_at(&self.forced, at as usize) {
            return raw;
        }
        let n = {
            let c = self.count.entry((t, at)).or_insert(0);
            *c += 1;
            *c
        };
        let v = match self.draws.get(&(t, at, n)) {
            Some(&v) => v,
            None => {
                if let Some(tr) = self.tracks.get_mut(&t) {
                    tr.drew_at = Some(now);
                }
                value
            }
        };
        self.drawn.insert((t, at, n), v);
        v
    }

    /// Returns true when track t played its last pass from output sample start on, with no draw of its own.
    pub fn replayed(&self, t: u32, start: i64) -> bool {
        self.tracks.get(&t).is_some_and(|tr| tr.span.is_some_and(|(s0, _)| s0 >= start && tr.drew_at.is_none_or(|d| d < s0)))
    }
}

/// Returns the offsets in a block of n samples where the playhead starts a loop over.
pub fn starts(pos0: f64, inc: f64, n: usize, first: f64, every: f64) -> Vec<usize> {
    let mut out = Vec::new();
    let (mut t, mut k) = (first, 0usize);
    loop {
        while k < n && pos0 + inc * (k as f64) < t {
            k += 1;
        }
        if k >= n {
            return out;
        }
        out.push(k);
        t += every;
    }
}

/// Step size of a noise channel, where every position is a loop start.
const NOISE_STEPS: f64 = 1.0;

/// Returns the first loop start and the loop length in positions, or None without a loop.
pub fn loop_steps(format: u32, repeat_mode: u32, total_length: i64, length: i64, ch: usize, pos0: f64) -> Option<(f64, f64)> {
    if format != 3 {
        return (repeat_mode == 1 && length > 0).then_some((total_length as f64, length as f64));
    }
    // a tone: its duty cycle of 8 steps
    let every = if ch < 14 { 8.0 } else { NOISE_STEPS };
    Some((every * ((pos0 / every).floor() + 1.0), every))
}

/// Returns the output samples of the channel's loop, or 0 when it has none.
pub fn wave_period(format: u32, repeat_mode: u32, length: i64, inc: f64, ch: usize) -> f64 {
    if inc <= 0.0 {
        return 0.0;
    }
    if format != 3 {
        return if repeat_mode == 1 && length > 0 { length as f64 / inc } else { 0.0 };
    }
    (if ch < 14 { 8.0 } else { NOISE_STEPS }) / inc
}

/// Returns true when what the channel plays from here starts over and over.
pub fn plays_loop(format: u32, repeat_mode: u32, length: i64, _ch: usize, entered: bool) -> bool {
    format == 3 || (repeat_mode == 1 && length > 0 && entered)
}

/// Output samples where the loop started over since the note began, in order.
#[derive(Clone, Debug, Default)]
pub struct Starts {
    /// Output sample the note started at.
    pub since: Option<i64>,
    /// Logged loop start samples, in order.
    pub list: Vec<i64>,
}

impl Starts {
    /// Restarts the log for a note that starts at output sample now.
    pub fn restart(&mut self, now: i64) {
        self.since = Some(now);
        self.list.clear();
    }

    /// Logs the loop starts in a block of n samples from output sample now.
    pub fn log(&mut self, steps: Option<(f64, f64)>, pos0: f64, inc: f64, n: usize, now: i64, noise: bool) {
        if inc <= 0.0 || noise {
            return;
        }
        if let Some((first, every)) = steps {
            self.list.extend(starts(pos0, inc, n, first, every).into_iter().map(|k| now + k as i64));
        }
    }

    /// Returns the first output sample from t before upto where the loop started over, or None.
    pub fn first(&self, t: i64, upto: i64, noise: bool) -> Option<i64> {
        if noise {
            return (t < upto).then_some(t);
        }
        first_logged(&self.list, t, upto)
    }

    /// Returns the output sample nearest t within tol before upto where the loop started over, or None.
    pub fn nearest(&self, t: i64, tol: f64, upto: i64, noise: bool) -> Option<i64> {
        if noise {
            return (t < upto).then_some(t);
        }
        nearest_logged(&self.list, t, tol, upto)
    }
}

/// Returns the first logged start from t before upto, or None.
pub fn first_logged(starts: &[i64], t: i64, upto: i64) -> Option<i64> {
    let i = starts.partition_point(|&s| s < t);
    starts.get(i).copied().filter(|&s| s < upto)
}

/// Returns the logged start nearest t within tol before upto, or None.
pub fn nearest_logged(starts: &[i64], t: i64, tol: f64, upto: i64) -> Option<i64> {
    let i = starts.partition_point(|&s| (s as f64) < t as f64 - tol);
    starts[i..]
        .iter()
        .copied()
        .take_while(|&s| (s - t) as f64 <= tol)
        .filter(|&s| s < upto && ((s - t).abs() as f64) <= tol)
        .min_by_key(|&s| ((s - t).abs(), s))
}

/// Returns the end sample of the loop from `first`, or None while it is still to be played.
pub fn loop_end(
    first: i64,
    lead_period: f64,
    p: usize,
    frame_at: &[i64],
    frame: f64,
    upto: i64,
    nearest: impl Fn(i64, f64) -> Option<i64>,
) -> Option<i64> {
    let m = ((lead_period / (p as f64 * frame) + 0.5).floor() as usize).max(1);
    let f0 = frame_at.partition_point(|&f| f <= first) - 1;
    if f0 + m * p >= frame_at.len() {
        return None;
    }
    let end = frame_at[f0 + m * p] + first - frame_at[f0];
    if end as f64 + frame / 2.0 >= upto as f64 {
        return None;
    }
    Some(nearest(end, frame / 2.0).unwrap_or(end))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rests_reach_the_jump_back() {
        // rest 38208, jump to 0x0A, as a held note's track ends its pass
        let blob = [0x80, 0x82, 0xAA, 0x40, 0x94, 0x0A, 0x00, 0x00];
        let span = rests_to_jump(|p| blob.get(p).copied(), 0, 0x80, 0x94, false).unwrap();
        assert_eq!(span, RestSpan { positions: vec![0, 4], ticks: 38208, target: 0x0A });
        assert!(outlasts(38400, &span) && outlasts(-1, &span) && !outlasts(38208, &span));
        // a jump right after the note waits no tick
        let span = rests_to_jump(|p| blob.get(p).copied(), 4, 0x80, 0x94, false).unwrap();
        assert_eq!((span.positions, span.ticks), (vec![4], 0));
    }

    #[test]
    fn another_command_breaks_the_span() {
        // rest 1, volume, jump
        let blob = [0x80, 0x01, 0xC1, 0x7F, 0x94, 0x00, 0x00, 0x00];
        assert_eq!(rests_to_jump(|p| blob.get(p).copied(), 0, 0x80, 0x94, false), None);
        // a big-endian jump target, as the 3DS sequences store it
        let blob = [0x80, 0x10, 0x89, 0x00, 0x01, 0x02];
        assert_eq!(rests_to_jump(|p| blob.get(p).copied(), 0, 0x80, 0x89, true).map(|s| s.target), Some(0x0102));
    }
}
