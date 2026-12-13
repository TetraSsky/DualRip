//! 3DS CSEQ sequencer: command grammar, player and track interpreter.

use std::collections::HashMap;
use std::sync::Arc;

use crate::channels::{Channels, Owner};
use crate::choices::{forced_at, Forced};
use crate::ctr::cbnk::Region;
use crate::ctr::cprims::*;
use crate::ctr::voice::Voice;

/// Argument layout of one command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arg {
    None,
    U8,
    S16,
    U16,
    Vl,
    U8U24,
    U24,
}

/// Sample plus the playback parameters a region points at.
#[derive(Clone)]
pub struct SampleRef {
    pub samples: Arc<Vec<i16>>,
    pub rate: f64,
    pub looping: bool,
    pub loop_start: f64,
}

/// Where the player gets its instruments from.
pub trait BankSource: Send + Sync {
    /// Returns the region and sample of one note, None when the bank has none.
    fn lookup(&self, bank_no: usize, program: usize, key: i32, vel: i32) -> Option<(Region, SampleRef)>;

    /// The first lookup failure, if any.
    fn failure(&self) -> Option<String> {
        None
    }
}

/// Returns the argument layout of one command byte.
fn argument_of(cmd: u8) -> Option<Arg> {
    Some(match cmd {
        0x80 | 0x81 => Arg::Vl,
        0x88 => Arg::U8U24,
        0x89 | 0x8A => Arg::U24,
        0xB0..=0xB6 | 0xBD..=0xBF => Arg::U8,
        0xC0..=0xDF => Arg::U8,
        0xE0 | 0xE1 | 0xE3 | 0xE4 => Arg::S16,
        0xFB | 0xFC | 0xFD | 0xFF => Arg::None,
        0xFE => Arg::U16,
        _ => return None,
    })
}

/// Returns the name of one command byte.
pub fn command_name(cmd: u8) -> &'static str {
    match cmd {
        0x80 => "wait",
        0x81 => "prg",
        0x88 => "opentrack",
        0x89 => "jump",
        0x8A => "call",
        0xA0 => "_r",
        0xA1 => "_v",
        0xA2 => "_if",
        0xA3 => "_t",
        0xA4 => "_tr",
        0xA5 => "_tv",
        0xB0 => "timebase",
        0xB1 => "env_hold",
        0xB2 => "monophonic",
        0xB3 => "velocity_range",
        0xB4 => "biquad_type",
        0xB5 => "biquad_value",
        0xB6 => "bank_select",
        0xBD => "mod_phase",
        0xBE => "mod_curve",
        0xBF => "front_bypass",
        0xC0 => "pan",
        0xC1 => "volume",
        0xC2 => "main_volume",
        0xC3 => "transpose",
        0xC4 => "pitchbend",
        0xC5 => "bendrange",
        0xC6 => "prio",
        0xC7 => "notewait",
        0xC8 => "tie",
        0xC9 => "porta",
        0xCA => "mod_depth",
        0xCB => "mod_speed",
        0xCC => "mod_type",
        0xCD => "mod_range",
        0xCE => "porta_sw",
        0xCF => "porta_time",
        0xD0 => "attack",
        0xD1 => "decay",
        0xD2 => "sustain",
        0xD3 => "release",
        0xD4 => "loop_start",
        0xD5 => "volume2",
        0xD6 => "printvar",
        0xD7 => "span",
        0xD8 => "lpf_cutoff",
        0xD9 => "fxsend_a",
        0xDA => "fxsend_b",
        0xDB => "mainsend",
        0xDC => "init_pan",
        0xDD => "mute",
        0xDE => "fxsend_c",
        0xDF => "damper",
        0xE0 => "mod_delay",
        0xE1 => "tempo",
        0xE3 => "sweep_pitch",
        0xE4 => "mod_period",
        0xF0 => "ext",
        0xFB => "env_reset",
        0xFC => "loop_end",
        0xFD => "ret",
        0xFE => "alloctrack",
        0xFF => "fin",
        _ => "?",
    }
}

/// Returns the argument byte count of an extended sub-command.
fn ext_arg_size(sub: u8) -> Option<usize> {
    match sub {
        0x80..=0x95 => Some(3),
        0xA0..=0xB1 => Some(1),
        0xE0..=0xE6 => Some(2),
        _ => None,
    }
}

/// Advances past one full command, prefixes included.
pub fn skip_command(blob: &[u8], at: usize) -> Option<usize> {
    let cmd = *blob.get(at)?;
    let mut pos = at + 1;
    if cmd < 0x80 {
        pos += 1;
        let (_, next) = read_vl(blob, pos);
        return Some(next);
    }
    match cmd {
        0xA0 => Some(skip_inner_noarg(blob, pos)? + 4),
        0xA1 => Some(skip_inner_noarg(blob, pos)? + 1),
        0xA2 => skip_command(blob, pos),
        0xA3 => Some(skip_command(blob, pos)? + 2),
        0xA4 => Some(skip_command(blob, pos)? + 4),
        0xA5 => Some(skip_command(blob, pos)? + 1),
        0xF0 => {
            let sub = *blob.get(pos)?;
            Some(pos + 1 + ext_arg_size(sub)?)
        }
        _ => {
            let arg = argument_of(cmd)?;
            Some(match arg {
                Arg::U8 => pos + 1,
                Arg::S16 | Arg::U16 => pos + 2,
                Arg::Vl => read_vl(blob, pos).1,
                Arg::U24 => pos + 3,
                Arg::U8U24 => pos + 4,
                Arg::None => pos,
            })
        }
    }
}

/// Commands whose argument the driver stores as a byte.
const BYTE_ARGUMENT: [u8; 18] = [0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3, 0xD5];
/// Variable writes whose low byte depends only on low bytes.
const LOW_WRITES: [u8; 8] = [0x80, 0x81, 0x82, 0x83, 0x87, 0x88, 0x89, 0x8A];

/// Returns the variables read on any path from start and their low-byte subset, or None for an unknown command.
#[allow(clippy::type_complexity)]
pub fn heard_variables(blob: &[u8], start: usize) -> Option<(std::collections::HashSet<u8>, std::collections::HashSet<u8>)> {
    let mut heard = std::collections::HashSet::new();
    let mut whole = std::collections::HashSet::new();
    let mut seen = std::collections::HashSet::new();
    let mut todo = vec![start];
    let at = |i: usize| blob.get(i).copied();
    while let Some(mut pc) = todo.pop() {
        let mut cond = false;
        while pc < blob.len() && seen.insert(pc) {
            let c = blob[pc];
            if c == 0xA2 {
                cond = true;
                pc += 1;
                continue;
            }
            let next = skip_command(blob, pc).filter(|&n| n <= blob.len())?;
            match c {
                0x88..=0x8A => {
                    let o = pc + if c == 0x88 { 2 } else { 1 };
                    todo.push((usize::from(at(o)?) << 16) | (usize::from(at(o + 1)?) << 8) | usize::from(at(o + 2)?));
                    if c == 0x89 && !cond {
                        break;
                    }
                }
                0xFD | 0xFF if !cond => break,
                0xF0 if (0x90..=0x95).contains(&at(pc + 1)?) => {
                    heard.insert(at(pc + 2)?);
                    whole.insert(at(pc + 2)?);
                }
                0xF0 if (0x80..=0x8B).contains(&at(pc + 1)?) && !LOW_WRITES.contains(&at(pc + 1)?) => {
                    whole.insert(at(pc + 2)?);
                }
                0xA0 | 0xA1 => {
                    let (inner, sub) = (at(pc + 1)?, at(pc + 2)?);
                    if inner == 0xF0 && (0x90..=0x95).contains(&sub) {
                        heard.insert(at(pc + 3)?);
                        whole.insert(at(pc + 3)?);
                    }
                    if inner == 0xF0 && (0x80..=0x8B).contains(&sub) && !LOW_WRITES.contains(&sub) {
                        whole.insert(at(pc + 3)?);
                    }
                    if c == 0xA1 && !(inner == 0xF0 && sub == 0xE0) {
                        // usercall hands its value to the game
                        let v = at(skip_inner_noarg(blob, pc + 1)?)?;
                        heard.insert(v);
                        if !BYTE_ARGUMENT.contains(&inner) {
                            whole.insert(v);
                        }
                    }
                }
                0xA5 => {
                    heard.insert(at(next - 1)?);
                    whole.insert(at(next - 1)?);
                }
                _ => {}
            }
            pc = next;
            cond = false;
        }
    }
    let low = heard.difference(&whole).copied().collect();
    Some((heard, low))
}

/// Skips an inner command in no-parameter mode, only its fixed lead bytes.
fn skip_inner_noarg(blob: &[u8], at: usize) -> Option<usize> {
    let cmd = *blob.get(at)?;
    let mut pos = at + 1;
    if cmd < 0x80 {
        return Some(pos + 1);
    }
    if cmd == 0x88 {
        return Some(pos + 1);
    }
    if cmd == 0xF0 {
        let sub = *blob.get(pos)?;
        pos += 1;
        if (0x80..=0x95).contains(&sub) {
            pos += 1;
        }
    }
    Some(pos)
}

/// One saved position of a track.
#[derive(Clone)]
enum Saved {
    Call(usize),
    Loop { pos: usize, sample: i64, count: i32 },
}

/// One CSEQ track.
#[derive(Clone)]
pub struct Track {
    pub num: usize,
    pub alive: bool,
    pub state: [bool; 4],
    pub pos: usize,
    pub wait: i32,
    stack: Vec<Saved>,
    pub prio: i32,
    pub patch: usize,
    pub bank_no: usize,
    pub vol: i32,
    pub expr: i32,
    pub pan: i32,
    pub pitch_bend: i32,
    pub pitch_bend_range: i32,
    pub transpose: i32,
    pub porta_key: i32,
    pub porta_time: i32,
    pub sweep_pitch: i32,
    pub a: i32,
    pub d: i32,
    pub s: i32,
    pub r: i32,
    pub mod_type: i32,
    pub mod_depth: i32,
    pub mod_speed: i32,
    pub mod_range: i32,
    pub mod_delay: i32,
    pub last_cmp: bool,
    pub wait_chn: bool,
    pub stuck: bool,
    pub visited: HashMap<usize, i64>,
    pub passes_left: i32,
    over_active: bool,
    over_cmd: u8,
    over_sub: Option<u8>,
    over_value: i32,
    over_extra: i32,
    pending_skip: Option<(usize, usize)>,
}

impl Default for Track {
    fn default() -> Track {
        Track {
            num: 0,
            alive: false,
            state: [false; 4],
            pos: 0,
            wait: 0,
            stack: Vec::new(),
            prio: 0,
            patch: 0,
            bank_no: 0,
            vol: 127,
            expr: 127,
            pan: 0,
            pitch_bend: 0,
            pitch_bend_range: 2,
            transpose: 0,
            porta_key: 60,
            porta_time: 0,
            sweep_pitch: 0,
            a: 0xFF,
            d: 0xFF,
            s: 0xFF,
            r: 0xFF,
            mod_type: 0,
            mod_depth: 0,
            mod_speed: 16,
            mod_range: 1,
            mod_delay: 0,
            last_cmp: true,
            wait_chn: false,
            stuck: false,
            visited: HashMap::new(),
            passes_left: 0,
            over_active: false,
            over_cmd: 0,
            over_sub: None,
            over_value: 0,
            over_extra: 0,
            pending_skip: None,
        }
    }
}

impl Track {
    /// Prepares the track at one offset, the way the driver initialises it.
    pub fn init(&mut self, num: usize, pos: usize, base_prio: i32, loop_passes: i32) {
        *self = Track {
            num,
            alive: true,
            state: [true, false, false, false],
            pos,
            prio: base_prio + 64,
            passes_left: loop_passes - 1,
            ..Track::default()
        };
    }

    /// Reads one byte at the track position and advances past it.
    fn read8(&mut self, blob: &[u8]) -> i32 {
        let value = i32::from(blob.get(self.pos).copied().unwrap_or(0));
        self.pos += 1;
        value
    }

    /// Reads a big-endian u16 at the track position and advances past it.
    fn read16(&mut self, blob: &[u8]) -> i32 {
        let b = |index: usize| i32::from(blob.get(self.pos + index).copied().unwrap_or(0));
        let value = (b(0) << 8) | b(1);
        self.pos += 2;
        value
    }

    /// Reads a big-endian 24-bit value at the track position and advances past it.
    fn read24(&mut self, blob: &[u8]) -> i32 {
        let b = |index: usize| i32::from(blob.get(self.pos + index).copied().unwrap_or(0));
        let value = (b(0) << 16) | (b(1) << 8) | b(2);
        self.pos += 3;
        value
    }

    /// Reads a variable-length value at the track position and advances past it.
    fn read_vl(&mut self, blob: &[u8]) -> i32 {
        let (value, next) = read_vl(blob, self.pos);
        self.pos = next;
        value
    }

    /// Returns the overridden value, or reads one byte when no override is active.
    fn oval8(&mut self, blob: &[u8], extra: bool) -> i32 {
        if self.over_active {
            if extra {
                self.over_extra
            } else {
                self.over_value
            }
        } else {
            self.read8(blob)
        }
    }

    /// Returns the overridden value, or reads a 16-bit value when no override is active.
    fn oval16(&mut self, blob: &[u8]) -> i32 {
        if self.over_active {
            self.over_value
        } else {
            self.read16(blob)
        }
    }

    /// Returns the overridden value, or reads a variable-length value when no override is active.
    fn oval_vl(&mut self, blob: &[u8]) -> i32 {
        if self.over_active {
            self.over_value
        } else {
            self.read_vl(blob)
        }
    }
}

/// The CSEQ player: voices, tracks and the driver clock.
#[derive(Clone)]
pub struct Player {
    pub blob: Arc<[u8]>,
    bank: Arc<dyn BankSource>,
    pub rate: f64,
    pub channel_prio: i32,
    pub base_vol: i32,
    pub loop_passes: i32,
    pub loop_detected: bool,
    pub loop_start_sample: Option<i64>,
    pub loop_end_sample: Option<i64>,
    pub tempo: i32,
    pub tempo_count: f64,
    pub timebase: i32,
    pub master_vol: i32,
    pub ticked: bool,
    pub now_sample: i64,
    pub variables: [i32; 32],
    pub rng: Rng,
    /// Values the draws return instead of random ones, by drawing command.
    pub forced: Vec<Forced>,
    /// Channel view of the mix: taps of each voice or track and the ones muted, None for the plain mix.
    pub channels: Option<Channels>,
    /// A muted voice sounded in the last block, so the render is not silent.
    pub muted_sound: bool,
    pub tracks: Vec<Track>,
    pub active: Vec<usize>,
    pub voices: Vec<Voice>,
    pub unapplied: HashMap<&'static str, usize>,
}

/// Number of software voices the player allocates.
pub const NUM_VOICES: usize = 24;

impl Player {
    /// Returns a player over one sequence blob.
    pub fn new(blob: Vec<u8>, bank: Arc<dyn BankSource>, rate: f64, channel_prio: i32, loop_passes: i32, base_vol: i32) -> Player {
        Player {
            blob: Arc::from(blob),
            bank,
            rate,
            channel_prio,
            base_vol: cnv_sust(base_vol),
            loop_passes,
            loop_detected: false,
            loop_start_sample: None,
            loop_end_sample: None,
            tempo: 120,
            tempo_count: 0.0,
            timebase: 48,
            master_vol: 0,
            ticked: false,
            now_sample: 0,
            variables: [-1; 32],
            rng: Rng::default(),
            forced: Vec::new(),
            channels: None,
            muted_sound: false,
            tracks: (0..16).map(|_| Track::default()).collect(),
            active: Vec::new(),
            voices: vec![Voice::default(); NUM_VOICES],
            unapplied: HashMap::new(),
        }
    }

    /// Returns the next random value, or the value forced for the drawing command read up to position at.
    pub fn draw(&mut self, at: usize) -> u32 {
        let random = self.rng.calc();
        forced_at(&self.forced, at).unwrap_or(random)
    }

    /// Notes one command the driver could not apply.
    pub fn note_unapplied(&mut self, name: &'static str) {
        *self.unapplied.entry(name).or_insert(0) += 1;
    }

    /// The first bank lookup failure, if any.
    pub fn bank_failure(&self) -> Option<String> {
        self.bank.failure()
    }

    /// Starts the sequence at one offset.
    pub fn setup(&mut self, start_offset: usize) {
        let prio = self.channel_prio;
        let passes = self.loop_passes;
        self.tracks[0].init(0, start_offset, prio, passes);
        self.active = vec![0];
    }

    /// Opens a numbered track at one offset.
    pub fn open_track(&mut self, num: usize, pos: usize) {
        if num > 0 && num < 16 && !self.active.contains(&num) {
            let prio = self.channel_prio;
            let passes = self.loop_passes;
            self.tracks[num].init(num, pos, prio, passes);
            self.active.push(num);
        }
    }

    /// Returns the index of the weakest voice for a priority, or None when that voice outranks it.
    fn voice_alloc(&mut self, priority: i32) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (index, voice) in self.voices.iter().enumerate() {
            match best {
                None => best = Some(index),
                Some(current) => {
                    let a = (voice.prio, voice.vol);
                    let b = (self.voices[current].prio, self.voices[current].vol);
                    if a < b {
                        best = Some(index);
                    }
                }
            }
        }
        let index = best?;
        if priority < self.voices[index].prio {
            return None;
        }
        self.voices[index].note_length = -1;
        self.voices[index].vol = 1 << 30;
        Some(index)
    }

    /// Records one loop pass.
    pub fn mark_loop(&mut self, start: i64, end: i64) {
        if self.loop_start_sample.is_none() {
            self.loop_start_sample = Some(start);
            self.loop_end_sample = Some(end);
        } else if end > self.loop_end_sample.unwrap_or(0) {
            self.loop_end_sample = Some(end);
        }
    }

    /// Returns the ticks needed for one driver tick.
    pub fn tick_threshold(&self) -> f64 {
        240.0 * 48.0 / f64::from(self.timebase)
    }

    /// Advances the clock and runs the tracks that are due.
    pub fn run(&mut self) {
        let threshold = self.tick_threshold();
        while self.tempo_count >= threshold {
            self.tempo_count -= threshold;
            self.ticked = true;
            let mut index = 0;
            while index < self.active.len() {
                let num = self.active[index];
                let mut track = std::mem::take(&mut self.tracks[num]);
                track.run(self);
                self.tracks[num] = track;
                index += 1;
            }
        }
        self.tempo_count += f64::from(self.tempo);
    }

    /// Runs one driver timer callback.
    pub fn timer(&mut self) {
        for index in 0..self.voices.len() {
            self.update_voice(index);
        }
        self.run();
    }

    /// Returns true when every active track is finished.
    pub fn all_tracks_ended(&self) -> bool {
        self.active.iter().all(|&index| self.tracks[index].state[TS_END] || self.tracks[index].stuck)
    }

    /// Returns true when any voice still plays.
    pub fn any_voice_active(&self) -> bool {
        self.voices.iter().any(|voice| voice.state != CS_NONE)
    }

    /// Advances the envelope, LFO, pitch and pan of one voice by one tick.
    fn update_voice(&mut self, index: usize) {
        let voice = &mut self.voices[index];
        let mut state = voice.state;
        if state == CS_NONE {
            return;
        }
        if state == CS_START {
            voice.ampl = AMPL_THRESHOLD;
            state = CS_ATTACK;
            voice.state = state;
        }
        if state == CS_ATTACK {
            let mut new_ampl = voice.ampl;
            let old_ampl = voice.ampl >> 7;
            loop {
                new_ampl = cdiv(new_ampl * voice.attack_lvl, 256);
                if (new_ampl >> 7) != old_ampl {
                    break;
                }
            }
            voice.ampl = new_ampl;
            if voice.ampl == 0 {
                voice.state = CS_DECAY;
            }
        } else if state == CS_DECAY {
            voice.ampl -= voice.decay_rate;
            let sustain = cnv_sust(voice.sustain_lvl) << 7;
            if voice.ampl <= sustain {
                voice.ampl = sustain;
                voice.state = CS_SUSTAIN;
            }
        } else if state == CS_RELEASE {
            voice.ampl -= voice.release_rate;
            if voice.ampl <= AMPL_THRESHOLD {
                voice.kill();
                return;
            }
        }

        let mut mod_param = 0i32;
        let mut modulating = voice.mod_depth != 0;
        if modulating && voice.mod_delay_cnt < voice.mod_delay {
            voice.mod_delay_cnt += 1;
            modulating = false;
        }
        if modulating {
            mod_param = cnv_sine(voice.mod_counter >> 8) * voice.mod_range * voice.mod_depth;
            if voice.mod_type == 1 {
                mod_param = (mod_param * 60) >> 14;
            } else {
                mod_param >>= 8;
            }
            let mut counter = voice.mod_counter + (voice.mod_speed << 6);
            while counter >= 0x8000 {
                counter -= 0x8000;
            }
            voice.mod_counter = counter;
        }

        let mut total_adj = voice.ext_tune;
        if modulating && voice.mod_type == 0 {
            total_adj += mod_param;
        }
        if voice.sweep_pitch != 0 && voice.sweep_len != 0 && voice.sweep_cnt <= voice.sweep_len {
            total_adj += cdiv(voice.sweep_pitch * (voice.sweep_len - voice.sweep_cnt), voice.sweep_len);
            if !voice.manual_sweep {
                voice.sweep_cnt += 1;
            }
        }
        let ratio = if total_adj != 0 { 2.0f64.powf(f64::from(total_adj) / 768.0) } else { 1.0 };
        voice.inc = voice.base_rate * voice.pitch_mul * ratio / self.rate;

        let mut total_vol = (voice.ampl >> 7) + voice.ext_ampl + voice.velocity + voice.region_vol;
        if modulating && voice.mod_type == 1 {
            total_vol += mod_param;
        }
        let total_vol = total_vol.clamp(-AMPL_K, 0);
        let amp = 10.0f64.powf(f64::from(total_vol) / 160.0);
        voice.vol = (amp * f64::from(1 << 20)) as i32;

        let mut pan = voice.pan + voice.ext_pan;
        if modulating && voice.mod_type == 2 {
            pan += mod_param;
        }
        let pan = (pan + 64).clamp(0, 127) as f64;
        voice.vol_l = if pan <= 64.0 { amp } else { amp * (127.0 - pan) / 63.0 };
        voice.vol_r = if pan >= 64.0 { amp } else { amp * pan / 64.0 };
    }

    /// Mixes one block from every active voice.
    pub fn generate(&mut self, n: usize, produce: bool) -> (Vec<f64>, Vec<f64>) {
        let mut out_l = vec![0.0; n];
        let mut out_r = vec![0.0; n];
        // with a channel view, each voice is mixed apart first to be tapped
        let mut voice_l = vec![0.0; if self.channels.is_some() { n } else { 0 }];
        let mut voice_r = voice_l.clone();
        if let Some(view) = self.channels.as_mut().filter(|_| produce) {
            view.begin(n);
        }
        self.muted_sound = false;

        for index in 0..self.voices.len() {
            if self.voices[index].state == CS_NONE || self.voices[index].inc <= 0.0 {
                continue;
            }
            let track_state = {
                let track_id = self.voices[index].track_id;
                if track_id >= 0 && (track_id as usize) < 16 {
                    let track = &self.tracks[track_id as usize];
                    Some((track.state[TS_END], track.stuck, track.wait_chn))
                } else {
                    None
                }
            };
            let voice = &self.voices[index];
            let cut_at_wrap = voice.note_length <= 0
                && (CS_ATTACK..=CS_SUSTAIN).contains(&voice.state)
                && track_state.map(|(ended, stuck, waiting)| ended || stuck || waiting).unwrap_or(true);
            let ln = voice.samples.len();
            let mut pos = voice.pos;
            let inc = voice.inc;
            let loop_start = voice.loop_start;
            let looping = voice.looping;

            if !produce {
                // same position steps as the mixing loop below, so the state stays exact
                let mut dead = false;
                for _ in 0..n {
                    if pos >= ln as f64 {
                        if looping && !cut_at_wrap {
                            pos = loop_start + (pos - ln as f64);
                            if pos >= ln as f64 {
                                pos = loop_start;
                            }
                        } else {
                            dead = true;
                            break;
                        }
                    }
                    pos += inc;
                }
                self.voices[index].pos = pos;
                if dead || self.voices[index].dead_wrap {
                    self.voices[index].kill();
                }
                continue;
            }

            let vol_l = voice.vol_l;
            let vol_r = voice.vol_r;
            let samples = voice.samples.clone();
            let mut dead = false;
            let apart = self.channels.is_some();
            let (target_l, target_r) = if apart {
                voice_l.iter_mut().for_each(|v| *v = 0.0);
                voice_r.iter_mut().for_each(|v| *v = 0.0);
                (&mut voice_l, &mut voice_r)
            } else {
                (&mut out_l, &mut out_r)
            };
            for step in 0..n {
                if pos >= ln as f64 {
                    if looping && !cut_at_wrap {
                        pos = loop_start + (pos - ln as f64);
                        if pos >= ln as f64 {
                            pos = loop_start;
                        }
                    } else {
                        dead = true;
                        break;
                    }
                }
                let base = (pos.floor().max(0.0)) as usize;
                let frac = pos - base as f64;
                let s0 = f64::from(samples.get(base).copied().unwrap_or(0));
                let s1 = if base + 1 < ln {
                    f64::from(samples[base + 1])
                } else if looping {
                    f64::from(samples.get(loop_start as usize).copied().unwrap_or(0))
                } else {
                    0.0
                };
                let value = s0 + (s1 - s0) * frac;
                target_l[step] += value * vol_l;
                target_r[step] += value * vol_r;
                pos += inc;
            }
            if let Some(view) = self.channels.as_mut() {
                let track = self.voices[index].track_id;
                let program = usize::try_from(track).ok().and_then(|t| self.tracks.get(t)).map_or(-1, |t| t.patch as i32);
                let left: Vec<i64> = voice_l.iter().map(|v| v.round() as i64).collect();
                let right: Vec<i64> = voice_r.iter().map(|v| v.round() as i64).collect();
                if view.take(index, Owner { track, program }, &left, &right) {
                    for k in 0..n {
                        out_l[k] += voice_l[k];
                        out_r[k] += voice_r[k];
                    }
                } else if left.iter().chain(&right).any(|&v| v != 0) {
                    // a muted voice still tells a silent render from a heard one
                    self.muted_sound = true;
                }
            }
            self.voices[index].pos = pos;
            if dead || self.voices[index].dead_wrap {
                self.voices[index].kill();
            }
        }

        self.now_sample += n as i64;
        (out_l, out_r)
    }
}

impl Track {
    /// Applies the track parameters to one voice.
    fn apply_to_voice(&self, master_vol: i32, base_vol: i32, voice: &mut Voice) {
        let final_vol = master_vol + base_vol + cnv_sust(self.vol) + cnv_sust(self.expr);
        voice.ext_ampl = final_vol.clamp(-AMPL_K, i32::MAX);
        voice.ext_pan = self.pan;
        voice.ext_tune = (voice.key - voice.org_key) * 64 + ((self.pitch_bend * self.pitch_bend_range) >> 1);
        voice.mod_type = self.mod_type;
        voice.mod_speed = self.mod_speed;
        voice.mod_depth = self.mod_depth;
        voice.mod_range = self.mod_range;
        voice.mod_delay = self.mod_delay;
    }

    /// Pushes the track parameters to every voice it owns.
    fn push_params(&self, ply: &mut Player) {
        let master_vol = ply.master_vol;
        let base_vol = ply.base_vol;
        for index in 0..ply.voices.len() {
            if ply.voices[index].state > CS_NONE && ply.voices[index].track_id == self.num as i32 {
                self.apply_to_voice(master_vol, base_vol, &mut ply.voices[index]);
            }
        }
    }

    /// Releases every voice of this track.
    fn release_all(&self, ply: &mut Player) {
        for voice in ply.voices.iter_mut() {
            if voice.state > CS_NONE && voice.track_id == self.num as i32 && voice.state != CS_RELEASE {
                voice.release();
            }
        }
    }

    /// Starts a note on a newly allocated voice, returning its index.
    fn note_on(&mut self, ply: &mut Player, key: i32, vel: i32, length: i32, gate: Option<i32>) -> Option<usize> {
        let found = ply.bank.lookup(self.bank_no, self.patch, key, vel)?;
        let (region, sample) = found;
        let index = ply.voice_alloc(self.prio)?;
        {
            let voice = &mut ply.voices[index];
            voice.state = CS_START;
            voice.track_id = self.num as i32;
            voice.prio = self.prio;
            voice.key = key;
            voice.org_key = i32::from(region.org_key);
            voice.velocity = cnv_sust(vel);
            voice.region_vol = cnv_sust(i32::from(region.volume));
            voice.pan = i32::from(region.pan) - 64;
            voice.mod_delay_cnt = 0;
            voice.mod_counter = 0;
            voice.note_length = length;
            voice.samples = sample.samples.clone();
            voice.base_rate = sample.rate;
            voice.pitch_mul = f64::from(region.pitch);
            voice.looping = sample.looping;
            voice.loop_start = sample.loop_start;
            voice.pos = 0.0;
            voice.inc = 0.0;
            voice.dead_wrap = false;
            voice.attack_lvl = cnv_attack(if self.a == 0xFF { i32::from(region.attack) } else { self.a });
            voice.decay_rate = cnv_fall(if self.d == 0xFF { i32::from(region.decay) } else { self.d });
            voice.sustain_lvl = if self.s == 0xFF { i32::from(region.sustain) } else { self.s };
            voice.release_rate = cnv_fall(if self.r == 0xFF { i32::from(region.release) } else { self.r });
        }
        let (master_vol, base_vol) = (ply.master_vol, ply.base_vol);
        self.apply_to_voice(master_vol, base_vol, &mut ply.voices[index]);
        self.update_porta(ply, index, gate.unwrap_or(length));
        self.porta_key = key;
        Some(index)
    }

    /// Retunes the voice already playing this track's note, or starts a note when none plays.
    fn note_on_tie(&mut self, ply: &mut Player, key: i32, vel: i32, gate: i32) -> Option<usize> {
        let found = ply.voices.iter().position(|voice| voice.state > CS_NONE && voice.track_id == self.num as i32 && voice.state != CS_RELEASE);
        let Some(index) = found else {
            return self.note_on(ply, key, vel, -1, Some(gate));
        };
        {
            let voice = &mut ply.voices[index];
            voice.prio = self.prio;
            voice.key = key;
            voice.velocity = cnv_sust(vel);
            voice.mod_delay_cnt = 0;
            voice.mod_counter = 0;
        }
        let (master_vol, base_vol) = (ply.master_vol, ply.base_vol);
        self.apply_to_voice(master_vol, base_vol, &mut ply.voices[index]);
        self.update_porta(ply, index, gate);
        self.porta_key = key;
        Some(index)
    }

    /// Sets the portamento sweep of one voice from the track state.
    fn update_porta(&self, ply: &mut Player, index: usize, gate: i32) {
        let voice = &mut ply.voices[index];
        voice.manual_sweep = false;
        voice.sweep_pitch = self.sweep_pitch;
        voice.sweep_cnt = 0;
        if !self.state[TS_PORTA] {
            voice.sweep_len = 0;
            return;
        }
        let diff = (self.porta_key - voice.key) << 22;
        voice.sweep_pitch += diff >> 16;
        if self.porta_time == 0 {
            voice.sweep_len = if gate == i32::MIN { voice.note_length } else { gate };
            voice.manual_sweep = true;
        } else {
            let squared = self.porta_time * self.porta_time;
            voice.sweep_len = (voice.sweep_pitch.abs() * squared) >> 11;
        }
    }

    /// Counts down note lengths and manual sweeps.
    fn tick_lengths(&self, ply: &mut Player) {
        for voice in ply.voices.iter_mut() {
            if voice.track_id != self.num as i32 {
                continue;
            }
            if voice.state > CS_START {
                if voice.state < CS_RELEASE && voice.note_length > 0 {
                    voice.note_length -= 1;
                    if voice.note_length == 0 {
                        voice.release();
                    }
                }
                if voice.manual_sweep && voice.sweep_cnt < voice.sweep_len {
                    voice.sweep_cnt += 1;
                }
            }
        }
    }

    /// Runs one driver tick of this track.
    pub fn run(&mut self, ply: &mut Player) {
        self.tick_lengths(ply);
        if self.state[TS_END] {
            return;
        }
        if self.wait_chn {
            let playing = ply.voices.iter().any(|voice| voice.state != CS_NONE && voice.track_id == self.num as i32);
            if playing {
                return;
            }
            self.wait_chn = false;
        }
        if self.wait < 0 {
            self.stuck = true;
            return;
        }
        if self.wait > 0 {
            self.wait -= 1;
            if self.wait > 0 {
                return;
            }
        }
        let mut guard = 0usize;
        while self.wait == 0 {
            guard += 1;
            if guard > 100_000 || self.pos >= ply.blob.len() {
                self.state[TS_END] = true;
                return;
            }
            if let Some((skip, at)) = self.pending_skip {
                if self.pos == at {
                    self.pos += skip;
                    self.pending_skip = None;
                }
            }
            let cmd = if self.over_active {
                self.over_cmd
            } else {
                if !self.visited.contains_key(&self.pos) {
                    self.visited.insert(self.pos, ply.now_sample);
                }
                let value = ply.blob.get(self.pos).copied().unwrap_or(0);
                self.pos += 1;
                value
            };

            if cmd < 0x80 {
                let key = (i32::from(cmd) + self.transpose) & 0xFF;
                let vel = self.oval8(&ply.blob, true);
                let length = self.oval_vl(&ply.blob);
                if self.state[TS_NOTEWAIT] {
                    self.wait = length;
                }
                let voice = if self.state[TS_TIE] { self.note_on_tie(ply, key, vel, length) } else { self.note_on(ply, key, vel, length, None) };
                if self.state[TS_NOTEWAIT] && length == 0 && voice.is_some() {
                    self.wait_chn = true;
                    if cmd != 0xA0 && cmd != 0xA1 {
                        self.over_active = false;
                    }
                    return;
                }
            } else if cmd == 0x80 {
                self.wait = self.oval_vl(&ply.blob);
            } else if cmd == 0x81 {
                let program = self.oval_vl(&ply.blob);
                self.patch = (program & 0xFF) as usize;
                if program >> 8 != 0 {
                    self.bank_no = ((program >> 8) & 3) as usize;
                }
            } else if cmd == 0x88 {
                let num = self.read8(&ply.blob) as usize;
                let dest = self.read24(&ply.blob) as usize;
                ply.open_track(num, dest);
            } else if cmd == 0x89 {
                let dest = self.read24(&ply.blob) as usize;
                if let Some(&sample) = self.visited.get(&dest) {
                    ply.loop_detected = true;
                    ply.mark_loop(sample, ply.now_sample);
                    if self.passes_left > 0 {
                        self.passes_left -= 1;
                        self.visited.clear();
                        self.pos = dest;
                    } else {
                        self.state[TS_END] = true;
                        return;
                    }
                } else {
                    self.pos = dest;
                }
            } else if cmd == 0x8A {
                let dest = self.read24(&ply.blob) as usize;
                if self.stack.len() < 3 {
                    self.stack.push(Saved::Call(self.pos));
                    self.pos = dest;
                }
            } else if cmd == 0xFD {
                if let Some(Saved::Call(position)) = self.stack.last() {
                    self.pos = *position;
                    self.stack.pop();
                }
            } else if cmd == 0xFF {
                self.state[TS_END] = true;
                self.release_all(ply);
                return;
            } else if cmd == 0xFE {
                self.read16(&ply.blob);
            } else if cmd == 0xB0 {
                let timebase = self.oval8(&ply.blob, false);
                ply.timebase = if timebase == 0 { 48 } else { timebase };
            } else if cmd == 0xD4 {
                let count = self.oval8(&ply.blob, false);
                if self.stack.len() < 3 {
                    self.stack.push(Saved::Loop { pos: self.pos, sample: ply.now_sample, count });
                }
            } else if cmd == 0xFC {
                if let Some(Saved::Loop { pos, sample, count }) = self.stack.last().cloned() {
                    if count == 0 {
                        ply.loop_detected = true;
                        ply.mark_loop(sample, ply.now_sample);
                        if self.passes_left > 0 {
                            self.passes_left -= 1;
                            if let Some(Saved::Loop { pos: rpos, .. }) = self.stack.last_mut() {
                                *rpos = self.pos;
                                if let Some(Saved::Loop { sample: s, .. }) = self.stack.last_mut() {
                                    *s = ply.now_sample;
                                }
                            }
                            self.pos = pos;
                        } else {
                            self.stack.pop();
                        }
                    } else {
                        let left = count - 1;
                        if left > 0 {
                            if let Some(Saved::Loop { count: c, .. }) = self.stack.last_mut() {
                                *c = left;
                            }
                            self.pos = pos;
                        } else {
                            self.stack.pop();
                        }
                    }
                }
            } else if cmd == 0xC0 {
                self.pan = self.oval8(&ply.blob, false) - 64;
                self.push_params(ply);
            } else if cmd == 0xC1 {
                self.vol = self.oval8(&ply.blob, false);
                self.push_params(ply);
            } else if cmd == 0xD5 {
                self.expr = self.oval8(&ply.blob, false);
                self.push_params(ply);
            } else if cmd == 0xC2 {
                ply.master_vol = cnv_sust(self.oval8(&ply.blob, false));
                let active = ply.active.clone();
                for index in active {
                    if index == self.num {
                        self.push_params(ply);
                        continue;
                    }
                    let track = std::mem::take(&mut ply.tracks[index]);
                    track.push_params(ply);
                    ply.tracks[index] = track;
                }
            } else if cmd == 0xC3 {
                self.transpose = s8(self.oval8(&ply.blob, false));
            } else if cmd == 0xC4 {
                self.pitch_bend = s8(self.oval8(&ply.blob, false));
                self.push_params(ply);
            } else if cmd == 0xC5 {
                self.pitch_bend_range = self.read8(&ply.blob);
                self.push_params(ply);
            } else if cmd == 0xC6 {
                self.prio = (ply.channel_prio + self.read8(&ply.blob)) & 0xFF;
            } else if cmd == 0xC7 {
                self.state[TS_NOTEWAIT] = self.read8(&ply.blob) != 0;
            } else if cmd == 0xC8 {
                self.state[TS_TIE] = self.read8(&ply.blob) != 0;
                self.release_all(ply);
            } else if cmd == 0xC9 {
                self.porta_key = (self.read8(&ply.blob) + self.transpose) & 0xFF;
                self.state[TS_PORTA] = true;
            } else if cmd == 0xCE {
                self.state[TS_PORTA] = self.read8(&ply.blob) != 0;
            } else if cmd == 0xCF {
                self.porta_time = self.oval8(&ply.blob, false);
            } else if cmd == 0xE3 {
                self.sweep_pitch = s16(self.oval16(&ply.blob));
                self.state[TS_PORTA] = true;
            } else if cmd == 0xCA {
                self.mod_depth = self.oval8(&ply.blob, false);
                self.push_params(ply);
            } else if cmd == 0xCB {
                self.mod_speed = self.oval8(&ply.blob, false);
                self.push_params(ply);
            } else if cmd == 0xCC {
                self.mod_type = self.read8(&ply.blob);
                self.push_params(ply);
            } else if cmd == 0xCD {
                self.mod_range = self.read8(&ply.blob);
                self.push_params(ply);
            } else if cmd == 0xE0 {
                self.mod_delay = self.oval16(&ply.blob);
                self.push_params(ply);
            } else if cmd == 0xE1 {
                ply.tempo = self.oval16(&ply.blob);
            } else if cmd == 0xD0 {
                self.a = self.oval8(&ply.blob, false);
            } else if cmd == 0xD1 {
                self.d = self.oval8(&ply.blob, false);
            } else if cmd == 0xD2 {
                self.s = self.oval8(&ply.blob, false);
            } else if cmd == 0xD3 {
                self.r = self.oval8(&ply.blob, false);
            } else if cmd == 0xB6 {
                self.bank_no = (self.oval8(&ply.blob, false) & 3) as usize;
            } else if cmd == 0xD9 || cmd == 0xDA || cmd == 0xDB {
                self.oval8(&ply.blob, false);
                ply.note_unapplied(command_name(cmd));
            } else if cmd == 0xA0 || cmd == 0xA1 {
                self.over_cmd = self.read8(&ply.blob) as u8;
                self.over_sub = None;
                if self.over_cmd < 0x80 || self.over_cmd == 0x88 {
                    self.over_extra = self.read8(&ply.blob);
                } else if self.over_cmd == 0xF0 {
                    let sub = self.read8(&ply.blob) as u8;
                    self.over_sub = Some(sub);
                    if (0x80..=0x95).contains(&sub) {
                        self.over_extra = self.read8(&ply.blob);
                    }
                }
                if cmd == 0xA0 {
                    let low = s16(self.read16(&ply.blob));
                    let high = s16(self.read16(&ply.blob));
                    let span = high - low + 1;
                    if span == 0 {
                        ply.note_unapplied("_r_span0");
                        self.over_value = low;
                    } else {
                        let draw = ply.draw(self.pos) as i32;
                        self.over_value = (draw - cdiv(draw, span) * span) + low;
                    }
                } else {
                    let slot = self.read8(&ply.blob) & 0x1F;
                    self.over_value = ply.variables[slot as usize];
                }
                self.over_active = true;
                continue;
            } else if cmd == 0xA2 {
                if !self.last_cmp {
                    self.pos = skip_command(&ply.blob, self.pos).unwrap_or(ply.blob.len());
                }
            } else if cmd == 0xA3 || cmd == 0xA4 || cmd == 0xA5 {
                ply.note_unapplied(command_name(cmd));
                let inner_end = skip_command(&ply.blob, self.pos).unwrap_or(ply.blob.len());
                let skip = match cmd {
                    0xA3 => 2,
                    0xA4 => 4,
                    _ => 1,
                };
                self.pending_skip = Some((skip, inner_end));
                continue;
            } else if cmd == 0xF0 {
                let sub = if self.over_active { self.over_sub.unwrap_or(0) } else { self.read8(&ply.blob) as u8 };
                if !(0x80..=0x95).contains(&sub) {
                    if !self.over_active {
                        self.pos += ext_arg_size(sub).unwrap_or(0);
                    }
                    let name = match sub {
                        0xE0 => "ext_e0",
                        0xE1 => "ext_e1",
                        _ => "ext_other",
                    };
                    ply.note_unapplied(name);
                    if cmd != 0xA0 && cmd != 0xA1 {
                        self.over_active = false;
                    }
                    continue;
                }
                let variable = if self.over_active { self.over_extra & 0x1F } else { self.read8(&ply.blob) & 0x1F };
                let value = s16(self.oval16(&ply.blob));
                let mut current = ply.variables[variable as usize];
                let mut comparison: Option<bool> = None;
                match sub {
                    0x80 => current = value,
                    0x81 => current = s16(current + value),
                    0x82 => current = s16(current - value),
                    0x83 => current = s16(current * value),
                    0x84 => {
                        if value != 0 {
                            current = s16(cdiv(current, value));
                        }
                    }
                    0x85 => {
                        current = if value < 0 { s16(current >> (-value)) } else { s16(current << value) };
                    }
                    0x86 => {
                        let draw = ply.draw(self.pos) as i32;
                        current = if value < 0 { -(draw % (-value + 1)) } else { draw % (value + 1) };
                    }
                    0x87 => current = s16(current & value),
                    0x88 => current = s16(current | value),
                    0x89 => current = s16(current ^ value),
                    0x8A => current = s16(!value),
                    0x8B => {
                        if value != 0 {
                            current = s16(current % value);
                        }
                    }
                    0x90..=0x95 => {
                        comparison = Some(match sub {
                            0x90 => current == value,
                            0x91 => current >= value,
                            0x92 => current > value,
                            0x93 => current <= value,
                            0x94 => current < value,
                            _ => current != value,
                        });
                    }
                    _ => {}
                }
                if let Some(result) = comparison {
                    self.last_cmp = result;
                } else if (0x80..=0x8B).contains(&sub) {
                    ply.variables[variable as usize] = current;
                }
            } else {
                let Some(arg) = argument_of(cmd) else {
                    self.state[TS_END] = true;
                    return;
                };
                match arg {
                    Arg::U8 => {
                        self.oval8(&ply.blob, false);
                    }
                    Arg::S16 | Arg::U16 => {
                        self.oval16(&ply.blob);
                    }
                    Arg::Vl => {
                        self.oval_vl(&ply.blob);
                    }
                    Arg::U24 => {
                        self.read24(&ply.blob);
                    }
                    Arg::U8U24 => {
                        self.read8(&ply.blob);
                        self.read24(&ply.blob);
                    }
                    Arg::None => {}
                }
                ply.note_unapplied(command_name(cmd));
            }

            if cmd != 0xA0 && cmd != 0xA1 {
                self.over_active = false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_usercall_value_is_not_heard() {
        let blob = [
            0xF0, 0x80, 0x00, 0x00, 0x00, 0xA1, 0xF0, 0xE0, 0x00, 0xF0, 0x81, 0x00, 0x00, 0x01, 0xF0, 0x95, 0x20, 0xFF, 0xFF, 0xA2, 0xA1, 0xC3, 0x20,
            0xFF,
        ];
        assert_eq!(heard_variables(&blob, 0), Some((std::collections::HashSet::from([0x20]), std::collections::HashSet::new())));
        assert_eq!(heard_variables(&[0x07], 0), None);
    }

    #[test]
    fn a_variable_read_by_a_byte_argument_is_seen_by_its_low_byte() {
        let blob = [0xA1, 0xC3, 0x04, 0xF0, 0x82, 0x04, 0x01, 0x00, 0xFF];
        let low = std::collections::HashSet::from([0x04]);
        assert_eq!(heard_variables(&blob, 0), Some((low.clone(), low)));
        let blob = [0xA1, 0xC3, 0x04, 0xF0, 0x84, 0x04, 0x02, 0x00, 0xFF];
        assert_eq!(heard_variables(&blob, 0), Some((std::collections::HashSet::from([0x04]), std::collections::HashSet::new())));
    }
}
