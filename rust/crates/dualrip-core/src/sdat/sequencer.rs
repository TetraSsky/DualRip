//! SSEQ bytecode interpreter: tracks, channels, tempo and the driver's state machine.

use super::channel::put;
use crate::period::{Passes, Repetition};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use super::channel::{Channel, TrackView};
use super::cprims::{
    cdiv, cnv_attack, cnv_fall, cnv_sust, s16, s8, CS_NONE, CS_RELEASE, CS_START, F_UPDTMR, F_UPDVOL, NOISE_CHN_ORDER, PCM_CHN_ORDER, PSG_CHN_ORDER,
    SCHANNEL_ENABLE, SOUND_FORMAT_PSG, SOUND_ONE_SHOT, SOUND_REPEAT, TF_LEN, TF_MOD, TF_PAN, TF_TIMER, TF_VOL, TS_ALLOC, TS_END, TS_NOTEWAIT,
    TS_PORTA, TS_TIE,
};
use super::sbnk::BankEntry;
use super::swar::DecodedWave;

/// Returns the variable-length integer at pc and the position after it.
pub fn read_vl(blob: &[u8], mut pc: usize) -> (i64, usize) {
    let mut value: i64 = 0;
    while let Some(&byte) = blob.get(pc) {
        pc += 1;
        value = (value << 7) | i64::from(byte & 0x7F);
        if byte & 0x80 == 0 {
            break;
        }
    }
    (value, pc)
}

/// Flag in a byte count: the command has a variable-length argument.
pub const VARIABLE_BYTE_COUNT: u16 = 1 << 7;
/// Flag in a byte count: the command has a sub-command byte.
pub const EXTRA_BYTE: u16 = 1 << 6;

/// Returns the argument byte count of an opcode, with the flags above.
pub fn command_byte_count(cmd: u8) -> u16 {
    if cmd < 0x80 {
        return VARIABLE_BYTE_COUNT | 1;
    }
    match cmd {
        0x80 | 0x81 => VARIABLE_BYTE_COUNT,
        0xC0..=0xD7 => 1,
        0xE0 | 0xE1 | 0xE3 | 0xFE => 2,
        0x93 => 4,
        0x94 | 0x95 | 0xB0..=0xB6 | 0xB8..=0xBD => 3,
        0xA1 => EXTRA_BYTE | 1,
        0xA0 => EXTRA_BYTE | 4,
        _ => 0,
    }
}

/// Returns whether a command is inert, where `alone` makes variable writes inert too.
fn is_inert(cmd: u8, alone: bool) -> bool {
    matches!(cmd, 0x80 | 0x81 | 0xC3 | 0xC6 | 0xC7 | 0xCF | 0xD0..=0xD4 | 0xD6 | 0xE3 | 0xFC | 0xFE | 0xB8..=0xBD)
        || (alone && (0xB0..=0xB6).contains(&cmd))
}

/// Commands that store their argument in a byte, seeing a variable by its low byte only.
const BYTE_ARGUMENT: [u8; 18] = [0xC0, 0xC1, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC9, 0xCA, 0xCB, 0xCC, 0xCD, 0xCF, 0xD0, 0xD1, 0xD2, 0xD3, 0xD5];
/// Variable writes whose low byte depends only on low bytes: set, add, sub and mul.
const LOW_WRITES: [u8; 4] = [0xB0, 0xB1, 0xB2, 0xB3];

/// Returns the drawn, heard and low-byte-only variables reachable from start.
pub fn sequence_variables(blob: &[u8], start: usize) -> (HashSet<u32>, HashSet<u32>, HashSet<u32>) {
    let mut drawn = HashSet::new();
    let mut heard = HashSet::new();
    let mut whole = HashSet::new();
    let mut seen = HashSet::new();
    let mut todo = vec![start];
    let at = |i: usize| u32::from(blob[i]);
    while let Some(mut pc) = todo.pop() {
        let mut cond = false;
        while pc < blob.len() && seen.insert(pc) {
            let c = blob[pc];
            if (c == 0xA0 || c == 0xA1) && pc + 2 < blob.len() {
                let inner = blob[pc + 1];
                let extra = usize::from(inner < 0x80 || (0xB0..=0xBD).contains(&inner));
                if (c == 0xA0 && (0xB0..=0xB6).contains(&inner)) || inner == 0xB6 {
                    drawn.insert(at(pc + 2) & 0x1F);
                }
                if (0xB8..=0xBD).contains(&inner) {
                    // a comparison reads its variable
                    heard.insert(at(pc + 2) & 0x1F);
                    whole.insert(at(pc + 2) & 0x1F);
                }
                if (0xB0..=0xB6).contains(&inner) && !LOW_WRITES.contains(&inner) {
                    whole.insert(at(pc + 2) & 0x1F);
                }
                if c == 0xA1 && pc + 2 + extra < blob.len() {
                    // the argument it takes from a variable
                    heard.insert(at(pc + 2 + extra) & 0x1F);
                    if !BYTE_ARGUMENT.contains(&inner) {
                        whole.insert(at(pc + 2 + extra) & 0x1F);
                    }
                }
                pc += if c == 0xA0 { 6 } else { 3 } + extra;
                cond = false;
                continue;
            }
            if c == 0xA2 {
                // If: both outcomes are followed
                cond = true;
                pc += 1;
                continue;
            }
            if c == 0xB6 && pc + 1 < blob.len() {
                drawn.insert(at(pc + 1) & 0x1F);
            }
            if (0xB8..=0xBD).contains(&c) && pc + 1 < blob.len() {
                heard.insert(at(pc + 1) & 0x1F);
            }
            if (0xB0..=0xBD).contains(&c) && !LOW_WRITES.contains(&c) && pc + 1 < blob.len() {
                whole.insert(at(pc + 1) & 0x1F);
            }
            if matches!(c, 0x93..=0x95) && pc + 4 < blob.len() {
                let o = if c == 0x93 { 2 } else { 1 };
                todo.push((at(pc + o) | at(pc + o + 1) << 8 | at(pc + o + 2) << 16) as usize);
                if c == 0x94 && !cond {
                    break;
                }
                pc += if c == 0x93 { 5 } else { 4 };
            } else if c == 0xFD || c == 0xFF {
                if !cond {
                    break;
                }
                pc += 1;
            } else {
                let nb = command_byte_count(c);
                pc += 1 + usize::from(nb & !(VARIABLE_BYTE_COUNT | EXTRA_BYTE));
                if nb & VARIABLE_BYTE_COUNT != 0 {
                    pc = read_vl(blob, pc).1;
                }
            }
            cond = false;
        }
    }
    let low = heard.difference(&whole).copied().collect();
    (drawn, heard, low)
}

/// Linear congruential generator of the driver's random values.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u32,
}

impl Default for Rng {
    fn default() -> Rng {
        Rng { state: 0x1234_5678 }
    }
}

impl Rng {
    /// Returns the next pseudo-random value in the driver's sequence.
    pub fn calc(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.state >> 16) & 0xFFFF
    }
}

/// One entry of a track's call or loop stack.
#[derive(Debug, Clone, Copy)]
enum StackEntry {
    Call(usize),
    Loop { position: usize, sample: (i64, i64) },
}

/// One SSEQ track and its state between ticks.
#[derive(Debug, Clone, Default)]
pub struct TrackState {
    /// Track id.
    pub track_id: i32,
    /// Flags: allocated, note wait, portamento, tie, ended.
    pub state: [bool; 5],
    /// Track number from its call.
    pub num: u8,
    /// Channel priority.
    pub prio: i32,
    /// Start position of the track.
    pub start_pos: usize,
    /// Read position.
    pub pos: usize,
    stack: [Option<StackEntry>; 3],
    stack_pos: usize,
    loop_count: [u8; 3],
    over_active: bool,
    over_cmd: u8,
    over_value: i64,
    over_extra: u8,
    last_comparison: bool,
    /// Ticks left to wait.
    pub wait: i32,
    /// Instrument number.
    pub patch: i32,
    porta_key: i32,
    porta_time: i32,
    sweep_pitch: i32,
    /// Track volume.
    pub vol: u8,
    /// Track expression.
    pub expr: u8,
    /// Track pan.
    pub pan: i32,
    pitch_bend_range: i32,
    pitch_bend: i32,
    transpose: i32,
    a: u8,
    d: u8,
    s: u8,
    r: u8,
    mod_type: i32,
    mod_speed: i32,
    mod_depth: i32,
    mod_range: i32,
    mod_delay: i32,
    /// Parameters changed since the last update.
    pub update_flags: [bool; 5],
    /// Ticks run in the frame.
    pub frame_ticks: i32,
    /// Waiting for its note channels to finish.
    pub wait_chn: bool,
    /// Read position right after its last note.
    pub note_at: Option<usize>,
    /// Length in ticks of its last note.
    pub note_len: i64,
    /// Channel of its last note.
    pub note_chn: Option<usize>,
    /// Read positions seen, with the time of each.
    pub visited: HashMap<usize, (i64, i64)>,
}

impl TrackState {
    /// Appends the track state the loop's repetition compares, without its held countdown.
    pub fn state(&self, out: &mut Vec<u8>) {
        let stack: Vec<i64> = self
            .stack
            .iter()
            .flat_map(|e| match e {
                None => [0, -1],
                Some(StackEntry::Call(p)) => [1, *p as i64],
                Some(StackEntry::Loop { position, .. }) => [2, *position as i64],
            })
            .collect();
        put(out, &stack);
        put(
            out,
            &[
                i64::from(self.track_id),
                i64::from(self.num),
                i64::from(self.prio),
                self.start_pos as i64,
                self.pos as i64,
                self.stack_pos as i64,
                i64::from(self.loop_count[0]),
                i64::from(self.loop_count[1]),
                i64::from(self.loop_count[2]),
                i64::from(self.over_active),
                i64::from(self.over_cmd),
                self.over_value,
                i64::from(self.over_extra),
                i64::from(self.last_comparison),
                i64::from(self.patch),
                i64::from(self.porta_key),
                i64::from(self.porta_time),
                i64::from(self.sweep_pitch),
                i64::from(self.vol),
                i64::from(self.expr),
                i64::from(self.pan),
                i64::from(self.pitch_bend_range),
                i64::from(self.pitch_bend),
                i64::from(self.transpose),
                i64::from(self.a),
                i64::from(self.d),
                i64::from(self.s),
                i64::from(self.r),
                i64::from(self.mod_type),
                i64::from(self.mod_speed),
                i64::from(self.mod_depth),
                i64::from(self.mod_range),
                i64::from(self.mod_delay),
                i64::from(self.wait_chn),
            ],
        );
        put(out, &self.state.map(i64::from));
    }

    /// Appends the track state for the sequencer, without what the driver never reads.
    pub fn seq_state(&self, out: &mut Vec<u8>) {
        let stack: Vec<i64> = self
            .stack
            .iter()
            .take(self.stack_pos)
            .flat_map(|e| match e {
                None => [0, -1],
                Some(StackEntry::Call(p)) => [1, *p as i64],
                Some(StackEntry::Loop { position, .. }) => [2, *position as i64],
            })
            .collect();
        put(out, &stack);
        let porta_key = if self.state[TS_PORTA] { i64::from(self.porta_key) } else { -1 };
        put(out, &self.loop_count.iter().take(self.stack_pos).map(|&c| i64::from(c)).collect::<Vec<i64>>());
        put(
            out,
            &[
                i64::from(self.track_id),
                i64::from(self.num),
                i64::from(self.prio),
                self.start_pos as i64,
                self.pos as i64,
                self.stack_pos as i64,
                i64::from(self.over_active),
                i64::from(self.over_cmd),
                self.over_value,
                i64::from(self.over_extra),
                i64::from(self.last_comparison),
                i64::from(self.wait),
                i64::from(self.patch),
                porta_key,
                i64::from(self.porta_time),
                i64::from(self.sweep_pitch),
                i64::from(self.vol),
                i64::from(self.expr),
                i64::from(self.pan),
                i64::from(self.pitch_bend_range),
                i64::from(self.pitch_bend),
                i64::from(self.transpose),
                i64::from(self.a),
                i64::from(self.d),
                i64::from(self.s),
                i64::from(self.r),
                i64::from(self.mod_type),
                i64::from(self.mod_speed),
                i64::from(self.mod_depth),
                i64::from(self.mod_range),
                i64::from(self.mod_delay),
                i64::from(self.wait_chn),
            ],
        );
        put(out, &self.state.map(i64::from));
    }

    /// Returns the fields a channel reads while it updates.
    fn view(&self) -> TrackView {
        TrackView {
            track_id: self.track_id,
            vol: self.vol,
            expr: self.expr,
            pan: self.pan,
            pitch_bend: self.pitch_bend,
            pitch_bend_range: self.pitch_bend_range,
            porta_key: self.porta_key,
            porta_time: self.porta_time,
            porta_on: self.state[TS_PORTA],
            sweep_pitch: self.sweep_pitch,
            mod_type: self.mod_type,
            mod_speed: self.mod_speed,
            mod_depth: self.mod_depth,
            mod_range: self.mod_range,
            mod_delay: self.mod_delay,
            a: self.a,
            d: self.d,
            s: self.s,
            r: self.r,
            frame_ticks: self.frame_ticks,
        }
    }
}

/// Player of one SSEQ event blob, with its tracks, channels and loop state.
#[derive(Clone)]
pub struct Player {
    /// Event blob of the sequence.
    pub blob: Arc<[u8]>,
    /// Bank entries.
    pub bank: Arc<[BankEntry]>,
    /// Wave archives per slot.
    pub wave_arc: Arc<[Option<Vec<DecodedWave>>]>,
    /// Output sample rate.
    pub sample_rate: f64,
    /// A loop was found.
    pub loop_detected: bool,
    /// Output sample the loop starts at.
    pub loop_start_sample: Option<i64>,
    /// Output sample the loop ends at.
    pub loop_end_sample: Option<i64>,
    /// Sound is closed, no more ticks run.
    pub closed: bool,
    /// True when the sound repeats exactly.
    pub exact: bool,
    /// Driver ticks run so far.
    pub ticks: i64,
    /// A driver tick ran in the last step.
    pub ticked: bool,
    /// Output sample of the current block.
    pub now_sample: i64,
    /// Player priority.
    pub prio: i32,
    /// Tempo set by the sequence.
    pub tempo: i32,
    /// Tempo accumulator.
    pub tempo_count: i32,
    /// Tempo rate, 0x100 is one.
    pub tempo_rate: i32,
    /// Master volume.
    pub master_vol: i32,
    /// Sequence volume.
    pub sseq_vol: i32,
    /// Sequence variables.
    pub variables: [i32; 32],
    /// Random generator.
    pub rng: Rng,
    /// Variables a draw writes.
    pub rnd_vars: HashSet<u32>,
    /// Variables a command reads.
    pub heard_vars: HashSet<u32>,
    /// Variables whose low byte alone can matter.
    pub low_vars: HashSet<u32>,
    /// Track that wrote the variable last.
    pub var_writer: HashMap<usize, usize>,
    /// Loop passes of the tracks.
    pub passes: Passes,
    /// Track states.
    pub tracks: Vec<TrackState>,
    /// Ids of the live tracks.
    pub track_ids: Vec<usize>,
    /// Hardware channels.
    pub channels: Vec<Channel>,
    /// Refused notes by reason and count.
    pub refusals: Vec<(&'static str, i32)>,
    /// Repetition finder over the fed frames.
    pub rep: Repetition,
    /// Output sample of each frame the repetition saw.
    pub frame_at: Vec<i64>,
    /// Frames seen up to the last one a voice played in.
    pub voiced: Option<usize>,
    /// Output sample where the sound fell silent for good, or None while it has not.
    pub cut: Option<i64>,
    /// Tick count at each frame the repetition saw.
    pub tick_at: Vec<i64>,
    /// Digest and output sample at each tick count.
    pub states: HashMap<i64, (u128, i64)>,
    /// Tick count the last state was taken at.
    pub state_tick: i64,
    /// Start and end of the lead's last pass, as tick and output sample pairs.
    pub lead_end: Option<(i64, i64, i64, i64)>,
    /// Output sample and frame count of the exact repetition.
    pub exact_from: Option<(i64, usize)>,
    /// Start of the lead's first pass within the exact repetition.
    pub exact_pass: Option<i64>,
}

impl Player {
    /// Returns a player over one event blob, its bank and its wave archives.
    pub fn new(
        blob: Vec<u8>,
        bank: Vec<BankEntry>,
        wave_arc: Vec<Option<Vec<DecodedWave>>>,
        sample_rate: f64,
        sseq_vol: i32,
        player_prio: i32,
    ) -> Player {
        Player {
            blob: Arc::from(blob),
            bank: Arc::from(bank),
            wave_arc: Arc::from(wave_arc),
            sample_rate,
            loop_detected: false,
            loop_start_sample: None,
            loop_end_sample: None,
            closed: false,
            exact: false,
            ticks: 0,
            ticked: false,
            now_sample: 0,
            prio: player_prio,
            tempo: 120,
            tempo_count: 0,
            tempo_rate: 0x100,
            master_vol: 0,
            sseq_vol,
            variables: [-1; 32],
            rng: Rng::default(),
            rnd_vars: HashSet::new(),
            heard_vars: HashSet::new(),
            low_vars: HashSet::new(),
            var_writer: HashMap::new(),
            passes: Passes::default(),
            tracks: (0..32).map(|_| TrackState::default()).collect(),
            track_ids: Vec::new(),
            channels: (0..16).map(Channel::new).collect(),
            refusals: Vec::new(),
            rep: Repetition::new(0.0),
            frame_at: Vec::new(),
            voiced: None,
            cut: None,
            tick_at: Vec::new(),
            states: HashMap::new(),
            state_tick: 0,
            lead_end: None,
            exact_from: None,
            exact_pass: None,
        }
    }

    /// Starts the first track at the entry point.
    pub fn setup(&mut self, start_offset: usize) {
        (self.rnd_vars, self.heard_vars, self.low_vars) = sequence_variables(&self.blob, start_offset);
        let track = self.track_alloc().unwrap_or(0);
        self.init_track(track, start_offset, 0);
        self.track_ids = vec![track];
    }

    /// Sets fresh state for a track.
    fn init_track(&mut self, tracker: usize, pos: usize, num: u8) {
        self.passes.restart(tracker as u32);
        let prio = self.prio + 64;
        let track = &mut self.tracks[tracker];
        track.track_id = tracker as i32;
        track.num = num;
        track.start_pos = pos;
        track.state = [false; 5];
        track.state[TS_ALLOC] = true;
        track.state[TS_NOTEWAIT] = true;
        track.prio = prio;
        track.pos = pos;
        track.stack_pos = 0;
        track.stack = [None; 3];
        track.loop_count = [0; 3];
        track.wait = 0;
        track.patch = 0;
        track.porta_key = 60;
        track.porta_time = 0;
        track.sweep_pitch = 0;
        track.vol = 127;
        track.expr = 127;
        track.pan = 0;
        track.pitch_bend_range = 2;
        track.pitch_bend = 0;
        track.transpose = 0;
        track.a = 0xFF;
        track.d = 0xFF;
        track.s = 0xFF;
        track.r = 0xFF;
        track.mod_type = 0;
        track.mod_range = 1;
        track.mod_speed = 16;
        track.mod_delay = 0;
        track.mod_depth = 0;
        track.wait_chn = false;
        track.visited = HashMap::new();
        track.note_at = None;
        track.note_len = 0;
        track.note_chn = None;
        track.over_active = false;
        track.last_comparison = true;
        track.update_flags = [false; 5];
    }

    /// Returns the first free track slot, reset, or None when all are taken.
    pub fn track_alloc(&mut self) -> Option<usize> {
        for index in 0..self.tracks.len() {
            if !self.tracks[index].state[TS_ALLOC] {
                self.tracks[index] = TrackState::default();
                self.tracks[index].state[TS_ALLOC] = true;
                return Some(index);
            }
        }
        None
    }

    /// Returns the channel the driver would hand out for a note of the given type and priority, or -1 when the priority is too low.
    pub fn channel_alloc(&mut self, kind: usize, priority: i32) -> i32 {
        // kind 0 is PCM, 1 PSG, 2 noise
        let order: &[usize] = match kind {
            0 => &PCM_CHN_ORDER,
            1 => &PSG_CHN_ORDER,
            _ => &NOISE_CHN_ORDER,
        };
        let mut current: i32 = -1;
        for &candidate in order {
            if current != -1 {
                let this = &self.channels[candidate];
                let cur = &self.channels[current as usize];
                if this.prio >= cur.prio {
                    if this.prio != cur.prio {
                        continue;
                    }
                    if cur.vol <= this.vol {
                        continue;
                    }
                }
            }
            current = candidate as i32;
        }
        if current == -1 || priority < self.channels[current as usize].prio {
            return -1;
        }
        let slot = &mut self.channels[current as usize];
        slot.note_length = -1;
        slot.vol = 127 << 4;
        current
    }

    /// Takes a voice for a note whose wave is missing, leaving it idle at full volume.
    fn alloc_failed(&mut self, kind: usize, priority: i32) {
        let n = self.channel_alloc(kind, priority);
        if n < 0 {
            return;
        }
        let slot = &mut self.channels[n as usize];
        if slot.state != CS_NONE {
            slot.linked = false;
            slot.dropped = true;
        }
        slot.prio = 0;
        slot.vol = 127 << 4;
    }

    /// Records the end of a track's loop pass, returning true once the sound's loop is found.
    fn loop_pass(&mut self, tracker: usize, start: (i64, i64), at: usize) -> bool {
        let running: Vec<u32> = self
            .track_ids
            .iter()
            .copied()
            .filter(|&u| u == tracker || !(self.tracks[u].state[TS_END] || self.tracks[u].wait_chn))
            .map(|u| u as u32)
            .collect();
        let alive: Vec<u32> = self.track_ids.iter().copied().filter(|&u| !self.tracks[u].state[TS_END]).map(|u| u as u32).collect();
        let ends = self.ends(tracker, &running);
        let (now, tick) = (self.now_sample, self.ticks);
        if self.passes.ended(tracker as u32, (start.0, Some(start.1)), now, Some(tick), ends, &running, &alive, at as i64)
            && !self.closed
            && !self.exact
        {
            let first = self.passes.loop_from.unwrap_or(now);
            self.close(first, now);
        } else if self.passes.lead == Some(tracker as u32) && !self.closed {
            self.lead_end = Some((start.1, start.0, tick, now));
        }
        self.closed
    }

    /// Digest of the sequencer state the sound can depend on.
    fn seq_state(&self) -> u128 {
        let mut state = Vec::new();
        for &t in &self.track_ids {
            self.tracks[t].seq_state(&mut state);
        }
        put(
            &mut state,
            &[i64::from(self.tempo), i64::from(self.tempo_rate), i64::from(self.master_vol), i64::from(self.sseq_vol), i64::from(self.prio)],
        );
        let vars: Vec<i64> = (0..32)
            .map(|i| if self.heard_vars.contains(&(i as u32)) && !self.rnd_vars.contains(&(i as u32)) { self.seen_variable(i) } else { i64::MIN })
            .collect();
        put(&mut state, &vars);
        put(&mut state, &self.track_ids.iter().map(|&t| t as i64).collect::<Vec<i64>>());
        let mut chans: Vec<Vec<u8>> = self.channels.iter().filter(|c| c.state != CS_NONE).map(|c| c.seq_state()).collect();
        chans.sort_unstable();
        state.extend(chans.into_iter().flatten());
        crate::period::digest(&state)
    }

    /// Finds the sound's loop once the lead ends a pass in the state it began in.
    fn loop_by_state(&mut self) {
        if self.state_tick == self.ticks {
            return;
        }
        self.state_tick = self.ticks;
        let state = self.seq_state();
        self.states.insert(self.ticks, (state, self.now_sample));
        let Some((first, start, last, now)) = self.lead_end.take() else { return };
        if self.closed {
            return;
        }
        if self.exact {
            // either proof closes the loop on the same loop points
            self.exact_on_passes(start, now);
            if self.closed {
                return;
            }
        }
        // a channel playing through the whole pass is placed by the exact loop
        let held = self.channels.iter().any(|c| c.state != CS_NONE && c.reg.enable && c.starts.since.is_none_or(|s| s < start));
        if self.states.get(&(first + self.ticks - last)) == Some(&(state, start)) && !held {
            self.close(start, now);
        }
    }

    /// Closes the loop on the sequence's loop points, from the lead's first pass start.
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
        // a channel playing through the seam is placed by its wave
        if self.channels.iter().any(|c| c.state != CS_NONE && c.reg.enable && c.starts.since.is_none_or(|s| s < b)) {
            return;
        }
        self.close(b, now);
    }

    /// Returns the variable as the sequence sees it, its low byte alone when nothing reads more.
    fn seen_variable(&self, i: usize) -> i64 {
        let v = i64::from(self.variables[i]);
        if self.low_vars.contains(&(i as u32)) {
            v & 0xFF
        } else {
            v
        }
    }

    /// Returns the state a track's pass end holds besides what it read.
    fn ends(&self, t: usize, running: &[u32]) -> Vec<i64> {
        let other = |i: usize| self.var_writer.get(&i).is_some_and(|&u| u != t && running.contains(&(u as u32)));
        let mut out: Vec<i64> = (0..32)
            .map(|i| {
                if self.rnd_vars.contains(&(i as u32)) || other(i) || !self.heard_vars.contains(&(i as u32)) {
                    i64::MIN
                } else {
                    self.seen_variable(i)
                }
            })
            .collect();
        let mut notes: Vec<[i64; 4]> = Vec::new();
        for c in &self.channels {
            // a released voice no longer follows its track
            let (owner, at) = c.note_pos.map_or((-1, -1), |p| (p.0 as i64, p.1 as i64));
            if c.state == CS_NONE || (owner >= 0 && owner != t as i64 && running.contains(&(owner as u32))) {
                continue;
            }
            if c.state >= CS_RELEASE && owner == t as i64 {
                continue; // its own released notes ring as its draws left them
            }
            let (kind, when) =
                if c.state < CS_RELEASE { (0, if c.note_length > 0 { i64::from(c.note_length) } else { -1 }) } else { (1, self.ticks - c.born) };
            notes.push([owner, at, kind, when]);
        }
        notes.sort_unstable();
        out.extend(notes.into_iter().flatten());
        out
    }

    /// Closes the loop from first to last sample, stopping the tracks and channels.
    pub fn close(&mut self, first: i64, last: i64) {
        let voice = self.voiced.map_or(0, |v| self.frame_at.get(v).copied().unwrap_or(self.now_sample));
        if voice <= first {
            // a loop no voice plays in is the end of the sound
            self.cut = Some(voice);
        } else {
            self.loop_detected = true;
            self.loop_start_sample = Some(first);
            self.loop_end_sample = Some(last);
        }
        self.closed = true;
        for i in 0..self.track_ids.len() {
            let t = self.track_ids[i];
            self.tracks[t].state[TS_END] = true;
        }
        for c in self.channels.iter_mut() {
            c.kill();
        }
    }

    /// Returns the value of a draw, from the longest loop's previous pass or the driver's own.
    fn draw(&mut self, trk: &mut TrackState) -> u32 {
        let value = self.rng.calc();
        self.passes.draw(trk.track_id as u32, trk.pos as u32, value, self.now_sample)
    }

    /// Runs the driver ticks due, 240 tempo units per tick.
    pub fn run(&mut self) {
        while self.tempo_count >= 240 {
            self.tempo_count -= 240;
            self.ticked = true;
            self.ticks += 1;
            let mut index = 0;
            while index < self.track_ids.len() {
                let track = self.track_ids[index];
                self.run_track(track);
                index += 1;
            }
        }
        self.tempo_count += (self.tempo * self.tempo_rate) >> 8;
    }

    /// Pushes pending track changes into the channels.
    pub fn update_tracks(&mut self) {
        let master = self.master_vol;
        let sseq = self.sseq_vol;
        for channel in self.channels.iter_mut() {
            let track_id = channel.track_id;
            if track_id < 0 || track_id as usize >= self.tracks.len() {
                continue;
            }
            let view = self.tracks[track_id as usize].view();
            let flags = self.tracks[track_id as usize].update_flags;
            channel.update_track(&view, flags, view.frame_ticks, master, sseq);
        }
        for track in self.tracks.iter_mut() {
            track.update_flags = [false; 5];
            track.frame_ticks = 0;
        }
    }

    /// Runs one mixer tick over the tracks, the channels and the sequencer.
    pub fn timer(&mut self) {
        self.update_tracks();
        let (rate, now) = (self.sample_rate, self.now_sample);
        for channel in self.channels.iter_mut() {
            channel.update(rate, now);
        }
        self.run();
        if self.ticked {
            self.rng.calc();
        }
        self.loop_by_state();
    }

    /// Returns true when every track has ended.
    pub fn all_tracks_ended(&self) -> bool {
        self.track_ids.iter().all(|&t| self.tracks[t].state[TS_END])
    }

    /// Returns true when any channel still holds a note.
    pub fn any_channel_active(&self) -> bool {
        self.channels.iter().any(|c| c.state != CS_NONE && c.hw_done == 0)
    }

    /// Counts a refused note-on by reason, returning -1.
    fn refuse(&mut self, reason: &'static str) -> i32 {
        match self.refusals.iter_mut().find(|(name, _)| *name == reason) {
            Some((_, count)) => *count += 1,
            None => self.refusals.push((reason, 1)),
        }
        -1
    }

    /// Starts a note, returning the channel it took or a negative code.
    fn note_on(&mut self, key: i32, vel: i32, length: i32, gate: Option<i32>, view: &TrackView, patch: i32, prio: i32) -> i32 {
        if patch < 0 || patch as usize >= self.bank.len() {
            return self.refuse("patch out of table");
        }
        let patch = patch as usize;
        let record = self.bank[patch].record;
        let entry_notes = self.bank[patch].notes.len();
        let mut note_index: Option<usize> = None;
        let mut f_record = record;
        if record == 16 {
            if entry_notes == 0 {
                return self.refuse("key out of range");
            }
            let first_low = self.bank[patch].notes[0].low_note as i32;
            let last_high = self.bank[patch].notes[entry_notes - 1].high_note as i32;
            if !(first_low <= key && key <= last_high) {
                return self.refuse("key out of range");
            }
            let index = (key - first_low) as usize;
            note_index = Some(index);
            f_record = (self.bank[patch].notes[index].record & 0xFF) as u8;
        } else if record == 17 {
            for (index, note) in self.bank[patch].notes.iter().enumerate() {
                if key <= note.high_note as i32 {
                    note_index = Some(index);
                    break;
                }
            }
            let Some(index) = note_index else { return self.refuse("key out of range") };
            f_record = (self.bank[patch].notes[index].record & 0xFF) as u8;
        }

        let mut psg_channel = None;
        let mut is_pcm = true;
        if f_record == 0 {
            return self.refuse("patch empty in bank");
        } else if f_record == 1 {
            if note_index.is_none() {
                note_index = Some(0);
            }
        } else if f_record < 4 {
            is_pcm = false;
            if note_index.is_none() {
                note_index = Some(0);
            }
            if f_record == 3 {
                let channel = self.channel_alloc(2, prio);
                if channel < 0 {
                    return self.refuse("no free channel");
                }
                let slot = &mut self.channels[channel as usize];
                slot.temp_cr = SOUND_FORMAT_PSG | SCHANNEL_ENABLE;
                slot.square = false;
                psg_channel = Some(channel as usize);
            } else {
                let channel = self.channel_alloc(1, prio);
                if channel < 0 {
                    return self.refuse("no free channel");
                }
                let wave = self.bank[patch].notes[note_index.unwrap()].wave;
                let slot = &mut self.channels[channel as usize];
                slot.temp_cr = SOUND_FORMAT_PSG | SCHANNEL_ENABLE | ((u32::from(wave) & 0x7) << 24);
                slot.square = true;
                psg_channel = Some(channel as usize);
            }
            let channel_index = psg_channel.unwrap();
            let slot = &mut self.channels[channel_index];
            // fixed PSG timer reload
            slot.temp_timer = 8006;
            slot.start_pos = -1.0;
        } else {
            return self.refuse("unsupported record");
        }

        let picked = note_index.unwrap_or(0);
        let wave_slot = self.bank[patch].notes[picked].wave as usize;
        let archive_slot = self.bank[patch].notes[picked].wave_archive as usize;
        let channel_index;
        if is_pcm {
            let archive = self.wave_arc.get(archive_slot).and_then(|slot| slot.as_ref());
            let Some(archive) = archive else {
                self.alloc_failed(0, prio);
                return self.refuse("wave archive slot empty");
            };
            if wave_slot >= archive.len() {
                self.alloc_failed(0, prio);
                return self.refuse("wave index out of range");
            }
            let wave = &archive[wave_slot];
            let (wave_type, looping, time, loop_start, length) = (wave.wave_type, wave.looping, wave.time, wave.loop_start, wave.length);
            let channel = self.channel_alloc(0, prio);
            if channel < 0 {
                return self.refuse("no free channel");
            }
            channel_index = channel as usize;
            let cr = ((u32::from(wave_type) & 3) << 29) | if looping != 0 { SOUND_REPEAT } else { SOUND_ONE_SHOT } | SCHANNEL_ENABLE;
            let slot = &mut self.channels[channel_index];
            slot.temp_cr = cr;
            slot.temp_source = Some(wave_slot);
            slot.temp_archive = Some(archive_slot);
            slot.temp_timer = u32::from(time);
            slot.temp_repeat = loop_start;
            slot.temp_length = length;
            slot.start_pos = -3.0;
            slot.square = false;
        } else {
            channel_index = psg_channel.unwrap();
        }

        let picked_note = &self.bank[patch].notes[picked];
        let attack = if view.a == 0xFF { picked_note.attack } else { view.a };
        let decay = if view.d == 0xFF { picked_note.decay } else { view.d };
        let sustain = if view.s == 0xFF { picked_note.sustain } else { view.s };
        let release = if view.r == 0xFF { picked_note.release } else { view.r };
        let note_key = picked_note.note_number;
        let note_pan = picked_note.pan;
        let slot = &mut self.channels[channel_index];
        slot.state = CS_START;
        slot.loop_pass_sample = None;
        slot.born = self.ticks;
        slot.track_id = view.track_id;
        slot.linked = true;
        slot.len_pending = 0;
        slot.len_from = view.frame_ticks;
        slot.start_released = false;
        slot.hw_done = 0;
        slot.dropped = false;
        slot.flags = [false; 3];
        slot.prio = prio;
        slot.key = key;
        slot.org_key = i32::from(note_key);
        slot.velocity = cnv_sust(vel as u8) as i32;
        slot.pan = i32::from(note_pan) - 64;
        slot.mod_delay_cnt = 0;
        slot.mod_counter = 0;
        slot.note_length = length;
        slot.attack_lvl = cnv_attack(attack) as i32;
        slot.decay_rate = cnv_fall(decay) as i32;
        slot.sustain_lvl = i32::from(sustain);
        slot.release_rate = cnv_fall(release) as i32;
        let master = self.master_vol;
        let sseq = self.sseq_vol;
        slot.update_vol(master, sseq, view);
        slot.update_pan(view);
        slot.update_tune(view);
        slot.update_mod(view);
        slot.update_porta(view, gate.or(Some(length)));
        channel_index as i32
    }

    /// Retunes the channel already playing this track's note, or starts a note when none plays.
    fn note_on_tie(&mut self, key: i32, vel: i32, gate: i32, view: &TrackView, track: usize, patch: i32, prio: i32) -> i32 {
        let mut found = -1i32;
        for (index, channel) in self.channels.iter().enumerate() {
            if channel.linked && channel.track_id == track as i32 && channel.state > CS_NONE && channel.state != CS_RELEASE {
                found = index as i32;
                break;
            }
        }
        let master = self.master_vol;
        let sseq = self.sseq_vol;
        if found == -1 {
            return self.note_on(key, vel, -1, Some(gate), view, patch, prio);
        }
        let slot = &mut self.channels[found as usize];
        slot.flags = [false; 3];
        slot.key = key;
        slot.velocity = cnv_sust(vel as u8) as i32;
        if view.a != 0xFF {
            slot.attack_lvl = cnv_attack(view.a) as i32;
        }
        if view.d != 0xFF {
            slot.decay_rate = cnv_fall(view.d) as i32;
        }
        if view.s != 0xFF {
            slot.sustain_lvl = i32::from(view.s);
        }
        if view.r != 0xFF {
            slot.release_rate = cnv_fall(view.r) as i32;
        }
        slot.update_vol(master, sseq, view);
        slot.update_tune(view);
        slot.update_mod(view);
        slot.update_porta(view, Some(gate));
        slot.len_from = view.frame_ticks;
        slot.flags[F_UPDTMR] = true;
        slot.flags[F_UPDVOL] = true;
        found
    }

    /// Releases the track's voices and frees them from it.
    fn release_all_notes(&mut self, track: usize, view: &TrackView, flags: [bool; 5]) {
        let master = self.master_vol;
        let sseq = self.sseq_vol;
        for channel in self.channels.iter_mut() {
            if channel.linked && channel.track_id == track as i32 {
                if channel.state > CS_NONE && channel.state != CS_RELEASE {
                    channel.apply_track(view, flags, master, sseq);
                }
                if channel.state > CS_NONE && channel.state != CS_RELEASE {
                    channel.release();
                }
                channel.linked = false;
                channel.len_pending = (view.frame_ticks - channel.len_from).max(0);
            }
        }
    }

    /// Runs one track until it waits.
    fn run_track(&mut self, tracker: usize) {
        let mut trk = std::mem::take(&mut self.tracks[tracker]);
        self.tracks[tracker].state[TS_ALLOC] = true;
        trk.update_flags[TF_LEN] = true;
        trk.frame_ticks += 1;
        if trk.state[TS_END] {
            self.tracks[tracker] = trk;
            return;
        }
        if trk.wait_chn {
            let busy = self.channels.iter().any(|c| c.linked && c.track_id == tracker as i32 && c.state != CS_NONE);
            if busy {
                self.tracks[tracker] = trk;
                return;
            }
            trk.wait_chn = false;
        }
        if trk.wait != 0 {
            trk.wait -= 1;
            if trk.wait != 0 {
                self.tracks[tracker] = trk;
                return;
            }
        }
        let mut guard = 0;
        while trk.wait == 0 {
            guard += 1;
            // stops a track that loops without ever waiting
            if guard > 100_000 || trk.pos >= self.blob.len() {
                trk.state[TS_END] = true;
                break;
            }
            let cmd = if trk.over_active {
                trk.over_cmd
            } else {
                if !trk.visited.contains_key(&trk.pos) {
                    trk.visited.insert(trk.pos, (self.now_sample, self.ticks));
                }
                let value = self.blob[trk.pos];
                trk.pos += 1;
                value
            };
            let view = trk.view();
            let prio = trk.prio;
            let patch = trk.patch;
            if cmd < 0x80 {
                let key = ((i32::from(cmd) + trk.transpose) & 0xFF) as i32;
                let vel = self.oval_read8(&mut trk, true);
                let length = self.oval_read_vl(&mut trk) as i32;
                if trk.state[TS_NOTEWAIT] {
                    trk.wait = length;
                }
                // a tied note keeps the voice and the note that took it, as in the driver
                let tied = trk.state[TS_TIE]
                    && self.channels.iter().any(|c| c.linked && c.track_id == tracker as i32 && c.state > CS_NONE && c.state != CS_RELEASE);
                let channel = if trk.state[TS_TIE] {
                    self.note_on_tie(key, vel as i32, length, &view, tracker, patch, prio)
                } else {
                    self.note_on(key, vel as i32, length, None, &view, patch, prio)
                };
                if channel >= 0 {
                    trk.porta_key = key;
                    if !tied {
                        trk.note_at = Some(trk.pos);
                        trk.note_len = i64::from(length);
                        trk.note_chn = Some(channel as usize);
                        self.channels[channel as usize].note_pos = Some((tracker, trk.pos));
                    }
                }
                if trk.state[TS_NOTEWAIT] && length == 0 && channel >= 0 {
                    trk.wait_chn = true;
                    if cmd != 0xA0 && cmd != 0xA1 {
                        trk.over_active = false;
                    }
                    self.tracks[tracker] = trk;
                    return;
                }
            } else {
                match cmd {
                    0x93 => {
                        let num = self.blob.get(trk.pos).copied().unwrap_or(0);
                        trk.pos += 1;
                        let position = read24(&self.blob, trk.pos);
                        trk.pos += 3;
                        if let Some(allocated) = self.track_alloc() {
                            self.init_track(allocated, position, num);
                            self.track_ids.push(allocated);
                        }
                    }
                    0x80 => {
                        trk.wait = self.oval_read_vl(&mut trk) as i32;
                    }
                    0x81 => {
                        trk.patch = self.oval_read_vl(&mut trk) as i32;
                    }
                    0x94 => {
                        let dest = read24(&self.blob, trk.pos) as usize;
                        trk.pos += 3;
                        if let Some(&first) = trk.visited.get(&dest) {
                            if self.loop_pass(tracker, first, dest) {
                                trk.state[TS_END] = true;
                                break;
                            }
                            trk.visited.clear();
                            trk.pos = dest;
                        } else {
                            trk.pos = dest;
                        }
                    }
                    0x95 => {
                        let dest = read24(&self.blob, trk.pos) as usize;
                        trk.pos += 3;
                        if trk.stack_pos < 3 {
                            trk.stack[trk.stack_pos] = Some(StackEntry::Call(trk.pos));
                            trk.stack_pos += 1;
                            trk.pos = dest;
                        }
                    }
                    0xFD => {
                        if trk.stack_pos > 0 {
                            if let Some(StackEntry::Call(position)) = trk.stack[trk.stack_pos - 1] {
                                trk.stack_pos -= 1;
                                trk.pos = position;
                            }
                        }
                    }
                    0xC0 => {
                        trk.pan = (self.oval_read8(&mut trk, false) - 64) as i32;
                        trk.update_flags[TF_PAN] = true;
                    }
                    0xC1 => {
                        trk.vol = self.oval_read8(&mut trk, false) as u8;
                        trk.update_flags[TF_VOL] = true;
                    }
                    0xC2 => {
                        let value = self.oval_read8(&mut trk, false);
                        self.master_vol = cnv_sust(value as u8) as i32;
                        for index in 0..self.track_ids.len() {
                            let tid = self.track_ids[index];
                            self.tracks[tid].update_flags[TF_VOL] = true;
                        }
                        trk.update_flags[TF_VOL] = true;
                    }
                    0xC6 => {
                        let value = self.read8(&mut trk);
                        trk.prio = (self.prio + i32::from(value)) & 0xFF;
                    }
                    0xC7 => {
                        let value = self.read8(&mut trk);
                        trk.state[TS_NOTEWAIT] = value != 0;
                    }
                    0xC8 => {
                        let value = self.read8(&mut trk);
                        trk.state[TS_TIE] = value != 0;
                        self.release_all_notes(tracker, &trk.view(), trk.update_flags);
                    }
                    0xD5 => {
                        trk.expr = self.oval_read8(&mut trk, false) as u8;
                        trk.update_flags[TF_VOL] = true;
                    }
                    0xE1 => {
                        trk.pos += 2;
                        let tempo = read16(&self.blob, trk.pos - 2);
                        self.tempo = tempo;
                    }
                    0xFF => {
                        trk.state[TS_END] = true;
                        self.release_all_notes(tracker, &trk.view(), trk.update_flags);
                        break;
                    }
                    0xD4 => {
                        let value = self.oval_read8(&mut trk, false);
                        if trk.stack_pos < 3 {
                            trk.loop_count[trk.stack_pos] = value as u8;
                            trk.stack[trk.stack_pos] = Some(StackEntry::Loop { position: trk.pos, sample: (self.now_sample, self.ticks) });
                            trk.stack_pos += 1;
                        }
                    }
                    0xFC => {
                        if trk.stack_pos > 0 {
                            if let Some(StackEntry::Loop { position, sample }) = trk.stack[trk.stack_pos - 1] {
                                let previous = trk.loop_count[trk.stack_pos - 1];
                                if previous == 0 {
                                    if self.loop_pass(tracker, sample, position) {
                                        trk.stack_pos -= 1;
                                    } else {
                                        trk.stack[trk.stack_pos - 1] = Some(StackEntry::Loop { position, sample: (self.now_sample, self.ticks) });
                                        trk.pos = position;
                                    }
                                } else {
                                    trk.loop_count[trk.stack_pos - 1] = previous - 1;
                                    if previous - 1 != 0 {
                                        trk.pos = position;
                                    } else {
                                        trk.stack_pos -= 1;
                                    }
                                }
                            }
                        }
                    }
                    0xC3 => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.transpose = s8(value as i32);
                    }
                    0xC4 => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.pitch_bend = s8(value as i32);
                        trk.update_flags[TF_TIMER] = true;
                    }
                    0xC5 => {
                        let value = self.read8(&mut trk);
                        trk.pitch_bend_range = i32::from(value);
                        trk.update_flags[TF_TIMER] = true;
                    }
                    0xD0 => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.a = value as u8;
                    }
                    0xD1 => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.d = value as u8;
                    }
                    0xD2 => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.s = value as u8;
                    }
                    0xD3 => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.r = value as u8;
                    }
                    0xC9 => {
                        let value = self.read8(&mut trk);
                        trk.porta_key = ((i32::from(value) + trk.transpose) & 0xFF) as i32;
                        trk.state[TS_PORTA] = true;
                    }
                    0xCE => {
                        let value = self.read8(&mut trk);
                        trk.state[TS_PORTA] = value != 0;
                    }
                    0xCF => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.porta_time = value as i32;
                    }
                    0xE3 => {
                        let value = self.oval_read16(&mut trk);
                        trk.sweep_pitch = s16(value);
                    }
                    0xCA => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.mod_depth = value as i32;
                        trk.update_flags[TF_MOD] = true;
                    }
                    0xCB => {
                        let value = self.oval_read8(&mut trk, false);
                        trk.mod_speed = value as i32;
                        trk.update_flags[TF_MOD] = true;
                    }
                    0xCC => {
                        let value = self.read8(&mut trk);
                        trk.mod_type = i32::from(value);
                        trk.update_flags[TF_MOD] = true;
                    }
                    0xCD => {
                        let value = self.read8(&mut trk);
                        trk.mod_range = i32::from(value);
                        trk.update_flags[TF_MOD] = true;
                    }
                    0xE0 => {
                        trk.mod_delay = self.oval_read16(&mut trk);
                        trk.update_flags[TF_MOD] = true;
                    }
                    0xA0 => {
                        trk.over_active = true;
                        trk.over_cmd = self.read8(&mut trk);
                        if (0xB0..=0xBD).contains(&trk.over_cmd) || trk.over_cmd < 0x80 {
                            trk.over_extra = self.read8(&mut trk);
                        }
                        trk.pos += 4;
                        let low = read16(&self.blob, trk.pos - 4);
                        let high = read16(&self.blob, trk.pos - 2);
                        let low = s16(low);
                        let high = s16(high);
                        let random = self.draw(&mut trk) as i32;
                        let scaled = random.wrapping_mul(high - low + 1);
                        trk.over_value = i64::from((scaled >> 16) + low);
                    }
                    0xA1 => {
                        trk.over_active = true;
                        trk.over_cmd = self.read8(&mut trk);
                        if (0xB0..=0xBD).contains(&trk.over_cmd) || trk.over_cmd < 0x80 {
                            trk.over_extra = self.read8(&mut trk);
                        }
                        let variable = self.read8(&mut trk) & 0x1F;
                        trk.over_value = i64::from(self.variables[variable as usize]);
                    }
                    0xB0..=0xB6 => {
                        let extra = self.oval_read8(&mut trk, true);
                        let var_no = (s8(extra as i32) & 0x1F) as usize;
                        let value = s16(self.oval_read16(&mut trk));
                        let mut var = self.variables[var_no];
                        match cmd {
                            0xB0 => var = value,
                            0xB1 => var = s16(var + value),
                            0xB2 => var = s16(var - value),
                            0xB3 => var = s16(var * value),
                            0xB4 => {
                                if value != 0 {
                                    var = s16(cdiv(i64::from(var), i64::from(value)) as i32);
                                }
                            }
                            0xB5 => {
                                var = if value < 0 { s16(var >> (-value)) } else { s16(var << value) };
                            }
                            _ => {
                                let r = self.draw(&mut trk) as i32;
                                let span = if value < 0 { s16(-value) } else { value };
                                let drawn = (r * (span + 1)) >> 16;
                                var = s16(if value < 0 { -drawn } else { drawn });
                            }
                        }
                        self.variables[var_no] = var;
                        self.var_writer.insert(var_no, tracker);
                    }
                    0xB8..=0xBD => {
                        let extra = self.oval_read8(&mut trk, true);
                        let var_no = (s8(extra as i32) & 0x1F) as usize;
                        let value = s16(self.oval_read16(&mut trk));
                        let var = self.variables[var_no];
                        trk.last_comparison = match cmd {
                            0xB8 => var == value,
                            0xB9 => var >= value,
                            0xBA => var > value,
                            0xBB => var <= value,
                            0xBC => var < value,
                            _ => var != value,
                        };
                    }
                    0xA2 => {
                        if !trk.last_comparison {
                            let next_cmd = self.read8(&mut trk);
                            let mut bytes = command_byte_count(next_cmd);
                            let variable_bytes = bytes & VARIABLE_BYTE_COUNT != 0;
                            let extra_byte = bytes & EXTRA_BYTE != 0;
                            bytes &= !(VARIABLE_BYTE_COUNT | EXTRA_BYTE);
                            if extra_byte {
                                let extra = self.read8(&mut trk);
                                if (0xB0..=0xBD).contains(&extra) || extra < 0x80 {
                                    bytes += 1;
                                }
                            }
                            trk.pos += bytes as usize;
                            if variable_bytes {
                                let (_value, next) = read_vl(&self.blob, trk.pos);
                                trk.pos = next;
                            }
                        }
                    }
                    _ => {
                        let bytes = command_byte_count(cmd);
                        if bytes == 0 && cmd != 0xD6 && cmd != 0xD7 {
                            trk.state[TS_END] = true;
                            break;
                        }
                        trk.pos += (bytes & !(VARIABLE_BYTE_COUNT | EXTRA_BYTE)) as usize;
                        if bytes & VARIABLE_BYTE_COUNT != 0 {
                            let (_value, next) = read_vl(&self.blob, trk.pos);
                            trk.pos = next;
                        }
                    }
                }
            }
            if cmd != 0xA0 && cmd != 0xA1 {
                trk.over_active = false;
            }
        }
        if !trk.state[TS_END] && !trk.wait_chn && trk.wait > 0 && !self.can_act(&trk) {
            trk.state[TS_END] = true;
        }
        self.tracks[tracker] = trk;
    }

    /// Returns whether any code reachable from the track's position holds a command that is not inert.
    fn can_act(&self, trk: &TrackState) -> bool {
        let mut rets = Vec::new();
        let mut loops = Vec::new();
        for entry in trk.stack[..trk.stack_pos].iter().flatten() {
            match entry {
                StackEntry::Call(position) => rets.push(*position),
                StackEntry::Loop { position, .. } => loops.push(*position),
            }
        }
        let alone = self.track_ids.iter().all(|&u| u as i32 == trk.track_id || self.tracks[u as usize].state[TS_END]);
        let voiceless = !self.channels.iter().any(|c| c.track_id == trk.track_id && c.state > CS_NONE && c.state != CS_RELEASE);
        Self::scan_can_act(&self.blob, trk.pos, &rets, &loops, alone, voiceless)
    }

    /// Returns true when a path from start reaches a command that is not inert.
    pub(crate) fn scan_can_act(blob: &[u8], start: usize, rets: &[usize], loops: &[usize], alone: bool, voiceless: bool) -> bool {
        let mut seen = std::collections::HashSet::new();
        let mut todo = vec![start];
        while let Some(start) = todo.pop() {
            let mut pc = start;
            let mut cond = false;
            while !seen.contains(&pc) {
                let Some(&c) = blob.get(pc) else { return true };
                if (c == 0x94 || c == 0x95) && pc + 4 > blob.len() {
                    return true;
                }
                seen.insert(pc);
                match c {
                    0xA1 => {
                        let Some(&inner) = blob.get(pc + 1) else { return true };
                        if !is_inert(inner, alone) {
                            return true;
                        }
                        pc += 3 + usize::from((0xB0..=0xBD).contains(&inner));
                    }
                    0xA2 => {
                        cond = true;
                        pc += 1;
                        continue;
                    }
                    0x94 => {
                        if cond {
                            todo.push(pc + 4);
                        }
                        pc = read24(blob, pc + 1);
                    }
                    0x95 => {
                        todo.push(read24(blob, pc + 1));
                        pc += 4;
                    }
                    0xFF if voiceless => {
                        if !cond {
                            break;
                        }
                        pc += 1;
                    }
                    0xFD => {
                        if rets.is_empty() {
                            todo.push(pc + 1);
                        } else {
                            todo.extend(rets.iter().copied());
                        }
                        if !cond {
                            break;
                        }
                        pc += 1;
                    }
                    _ if is_inert(c, alone) => {
                        if c == 0xFC {
                            todo.extend(loops.iter().copied());
                        }
                        let bytes = command_byte_count(c);
                        pc += 1 + usize::from(bytes & !(VARIABLE_BYTE_COUNT | EXTRA_BYTE));
                        if bytes & VARIABLE_BYTE_COUNT != 0 {
                            if pc >= blob.len() {
                                return true;
                            }
                            let (_value, next) = read_vl(blob, pc);
                            pc = next;
                        }
                    }
                    _ => return true,
                }
                cond = false;
            }
        }
        false
    }

    /// Returns the byte at the read position, or the pending variable's value when one overrides it.
    fn oval_read8(&self, trk: &mut TrackState, extra: bool) -> i64 {
        if trk.over_active {
            return if extra { i64::from(trk.over_extra) } else { trk.over_value };
        }
        let value = i64::from(self.blob.get(trk.pos).copied().unwrap_or(0));
        trk.pos += 1;
        value
    }

    /// Returns the variable-length value at the read position, or the pending variable's value when one overrides it.
    fn oval_read_vl(&self, trk: &mut TrackState) -> i64 {
        if trk.over_active {
            return trk.over_value;
        }
        let (value, next) = read_vl(&self.blob, trk.pos);
        trk.pos = next;
        value
    }

    /// Returns the sixteen-bit value at the read position, or the pending variable's value when one overrides it.
    fn oval_read16(&self, trk: &mut TrackState) -> i32 {
        if trk.over_active {
            return trk.over_value as i32;
        }
        let value = read16(&self.blob, trk.pos);
        trk.pos += 2;
        value
    }

    /// Returns the byte at the read position and moves past it.
    fn read8(&self, trk: &mut TrackState) -> u8 {
        let value = self.blob.get(trk.pos).copied().unwrap_or(0);
        trk.pos += 1;
        value
    }
}

/// Returns the little-endian 16-bit value at `at`, zero past the end.
fn read16(blob: &[u8], at: usize) -> i32 {
    i32::from(blob.get(at).copied().unwrap_or(0)) | (i32::from(blob.get(at + 1).copied().unwrap_or(0)) << 8)
}

/// Returns the little-endian 24-bit value at `at`, zero past the end.
fn read24(blob: &[u8], at: usize) -> usize {
    (blob.get(at).copied().unwrap_or(0) as usize)
        | ((blob.get(at + 1).copied().unwrap_or(0) as usize) << 8)
        | ((blob.get(at + 2).copied().unwrap_or(0) as usize) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn player(blob: &[u8]) -> Player {
        Player::new(blob.to_vec(), Vec::new(), Vec::new(), 32728.0, 0, 0)
    }

    #[test]
    fn a_patch_command_sets_the_track_patch() {
        let mut ply = player(&[0x81, 0x01, 0xFF]);
        ply.setup(0);
        for _ in 0..4 {
            ply.timer();
        }
        assert_eq!(ply.tracks[0].patch, 1);
    }

    #[test]
    fn a_tie_and_a_portamento_key_are_read_in_order() {
        let mut ply = player(&[0x81, 0x01, 0xC8, 0x01, 0xC9, 60, 0xFF]);
        ply.setup(0);
        for _ in 0..4 {
            ply.timer();
        }
        assert_eq!(ply.tracks[0].patch, 1);
        assert!(ply.tracks[0].state[TS_TIE]);
        assert_eq!(ply.tracks[0].porta_key, 60);
    }

    #[test]
    fn a_note_without_a_bank_is_refused() {
        let mut ply = player(&[0x40, 0x7F, 0x00, 0xFF]);
        ply.setup(0);
        for _ in 0..4 {
            ply.timer();
        }
        assert_eq!(ply.refusals.len(), 1, "{:?}", ply.refusals);
        assert!(!ply.any_channel_active());
    }

    #[test]
    fn a_random_value_scales_the_draw() {
        let r = Rng::default().calc() as i32;
        for (lo, hi) in [(0i32, 9i32), (-32768, 32767), (5, 4)] {
            let (l, h) = ((lo as u16).to_le_bytes(), (hi as u16).to_le_bytes());
            let mut ply = player(&[0xA0, 0xB0, 0x00, l[0], l[1], h[0], h[1], 0xFF]);
            ply.setup(0);
            ply.run_track(0);
            assert_eq!(ply.variables[0], (r.wrapping_mul(hi - lo + 1) >> 16) + lo);
        }
    }

    #[test]
    fn a_program_from_an_unset_variable_plays_nothing() {
        let bank = vec![crate::sdat::sbnk::BankEntry { record: 1, notes: Vec::new() }];
        let mut ply = Player::new(vec![0xA1, 0x81, 0x00, 0x3C, 0x7F, 0x01, 0xFF], bank, Vec::new(), 32728.0, 0, 0);
        ply.setup(0);
        ply.run_track(0);
        assert_eq!(ply.tracks[0].patch, -1);
        assert_eq!(ply.refusals, vec![("patch out of table", 1)]);
    }

    #[test]
    fn only_compared_or_taken_variables_are_heard() {
        // addvar v1 += 1, setvar v2 = 0, cmp v3 == 5, A1: transpose from v4, fin
        let blob = [0xB1, 0x01, 0x01, 0x00, 0xB0, 0x02, 0x00, 0x00, 0xB8, 0x03, 0x05, 0x00, 0xA1, 0xC3, 0x04, 0xFF];
        let (drawn, heard, low) = sequence_variables(&blob, 0);
        assert!(drawn.is_empty());
        assert_eq!(heard, HashSet::from([3, 4]));
        // v4 only reaches a byte argument, its low byte alone. A division makes it whole
        assert_eq!(low, HashSet::from([4]));
        let blob = [0xB4, 0x04, 0x02, 0x00, 0xA1, 0xC3, 0x04, 0xFF];
        assert!(sequence_variables(&blob, 0).2.is_empty());
    }

    #[test]
    fn a_track_left_with_only_inert_code() {
        let can_act = |code: &[u8]| {
            let mut blob = code.to_vec();
            blob.extend([0x80, 0x81, 0xFF, 0x7F, 0x94, code.len() as u8, 0x00, 0x00]);
            let mut ply = player(&blob);
            ply.setup(0);
            ply.can_act(&ply.tracks[0])
        };
        assert!(!can_act(&[]));
        assert!(!can_act(&[0x81, 0x05, 0xC3, 0x02, 0xD3, 0x7F]));
        assert!(can_act(&[0xC1, 0x1E]));
        assert!(can_act(&[0x3C, 0x7F, 0x01]));
        // a fin with no voice to release is heard nowhere
        assert!(!can_act(&[0xA2, 0xFF]));
        assert!(can_act(&[0xFD, 0xC1, 0x1E]));
        assert!(!can_act(&[0xB1, 0x01, 0x01, 0x00, 0xA2, 0xB0, 0x01, 0x00, 0x00]));
        assert!(Player::scan_can_act(&[0xB1, 0x01, 0x01, 0x00, 0x94, 0x00, 0x00, 0x00], 0, &[], &[], false, false));
        assert!(!Player::scan_can_act(&[0x80, 0x10, 0xFF], 0, &[], &[], false, true));
        assert!(Player::scan_can_act(&[0x80, 0x10, 0xFF], 0, &[], &[], false, false));
        assert!(can_act(&[0xA0, 0xB0, 0x01, 0x00, 0x00, 0x01, 0x00]));
    }

    #[test]
    fn per_frame_rules_of_the_driver() {
        let mut ply = player(&[0xE3, 0x40, 0xFF, 0xFF]);
        ply.setup(0);
        ply.run_track(0);
        assert_eq!(ply.tracks[0].sweep_pitch, -192);
        assert!(!ply.tracks[0].state[TS_PORTA]);

        let chn = &mut ply.channels[0];
        chn.state = CS_START;
        chn.track_id = 0;
        chn.linked = true;
        chn.attack_lvl = 200;
        chn.mod_depth = 0;
        chn.mod_speed = 16;
        chn.mod_delay = 0;
        chn.mod_counter = 0;
        chn.update(32728.0, 0);
        let threshold = super::super::cprims::AMPL_THRESHOLD;
        assert_eq!(chn.state, super::super::cprims::CS_ATTACK);
        assert_eq!(chn.ampl, cdiv(i64::from(threshold) * 200, 256) as i32);
        assert_eq!(chn.mod_counter, 16 << 6);
    }

    fn hold_voice(ply: &mut Player, length: i32) {
        let chn = &mut ply.channels[0];
        chn.state = super::super::cprims::CS_SUSTAIN;
        chn.track_id = 0;
        chn.linked = true;
        chn.note_length = length;
        chn.reg.enable = true;
    }

    #[test]
    fn the_engine_follows_the_later_driver() {
        let mut ply = player(&[0xC9, 60, 0x80, 0x10]);
        ply.setup(0);
        hold_voice(&mut ply, -1);
        ply.run_track(0);
        assert!(ply.channels[0].state != CS_RELEASE && ply.channels[0].linked);

        let r = Rng::default().calc() as i32;
        let mut ply = player(&[0xB6, 0x00, 0xFB, 0xFF, 0xFF]);
        ply.setup(0);
        ply.run_track(0);
        assert_eq!(ply.variables[0], -((r * 6) >> 16));
    }
}
