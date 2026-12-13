//! Channel synthesis: ADSR state machine, sample playback and mixing.

use super::cprims::{
    calc_voldiv_shift, cdiv, cnv_sine, cnv_sust, s16, timer_adjust, AMPL_K, AMPL_THRESHOLD, ARM7_CLOCK, CS_ATTACK, CS_DECAY, CS_NONE, CS_RELEASE,
    CS_START, CS_SUSTAIN, F_UPDPAN, F_UPDTMR, F_UPDVOL,
};
use super::tables::{GETVOLTBL, WAVEDUTYTBL};
use crate::period::{loop_steps, plays_loop, wave_period, Starts};

/// Appends each value as eight little-endian bytes to a state.
pub fn put(state: &mut Vec<u8>, values: &[i64]) {
    for v in values {
        state.extend_from_slice(&v.to_le_bytes());
    }
}

/// The control register fields of one channel, decoded.
#[derive(Debug, Clone, Default)]
pub struct Reg {
    /// Volume multiplier, seven bits.
    pub volume_mul: i32,
    /// Volume divider shift, two bits.
    pub volume_div: i32,
    /// Pan, seven bits.
    pub panning: i32,
    /// PSG duty index, three bits.
    pub wave_duty: i32,
    /// Repeat mode, two bits.
    pub repeat_mode: i32,
    /// Wave format, two bits.
    pub format: i32,
    /// Enable flag.
    pub enable: bool,
    /// Wave source slot.
    pub source: Option<usize>,
    /// Wave archive slot.
    pub archive: Option<usize>,
    /// Timer reload.
    pub timer: i32,
    /// PSG noise shift register.
    pub psg_x: i32,
    /// Last PSG output level.
    pub psg_last: i32,
    /// Sample count of the last PSG level.
    pub psg_last_count: i32,
    /// Playhead position in samples.
    pub sample_position: f64,
    /// Playhead step per output sample.
    pub sample_increase: f64,
    /// Loop start in samples.
    pub loop_start: i32,
    /// Loop length in samples.
    pub length: i32,
    /// Total length in samples.
    pub total_length: i32,
}

impl Reg {
    /// Clears the control register fields, leaving the playback state alone.
    pub fn clear_cr(&mut self) {
        self.volume_mul = 0;
        self.volume_div = 0;
        self.panning = 0;
        self.wave_duty = 0;
        self.repeat_mode = 0;
        self.format = 0;
        self.enable = false;
    }

    /// Decodes a control register word into the fields.
    pub fn set_cr(&mut self, cr: u32) {
        self.volume_mul = (cr & 0x7F) as i32;
        self.volume_div = ((cr >> 8) & 0x03) as i32;
        self.panning = ((cr >> 16) & 0x7F) as i32;
        self.wave_duty = ((cr >> 24) & 0x07) as i32;
        self.repeat_mode = ((cr >> 27) & 0x03) as i32;
        self.format = ((cr >> 29) & 0x03) as i32;
        self.enable = (cr >> 31) & 1 == 1;
    }
}

/// Track fields one channel reads while updating.
#[derive(Debug, Clone, Copy, Default)]
pub struct TrackView {
    /// Track the channel belongs to.
    pub track_id: i32,
    /// Track volume.
    pub vol: u8,
    /// Track expression.
    pub expr: u8,
    /// Track pan.
    pub pan: i32,
    /// Pitch bend.
    pub pitch_bend: i32,
    /// Pitch bend range.
    pub pitch_bend_range: i32,
    /// Portamento target key.
    pub porta_key: i32,
    /// Portamento time.
    pub porta_time: i32,
    /// Portamento flag.
    pub porta_on: bool,
    /// Portamento sweep pitch.
    pub sweep_pitch: i32,
    /// Modulation target: 0 pitch, 1 volume, 2 pan.
    pub mod_type: i32,
    /// Modulation speed.
    pub mod_speed: i32,
    /// Modulation depth.
    pub mod_depth: i32,
    /// Modulation range.
    pub mod_range: i32,
    /// Modulation delay in ticks.
    pub mod_delay: i32,
    /// Attack byte.
    pub a: u8,
    /// Decay byte.
    pub d: u8,
    /// Sustain byte.
    pub s: u8,
    /// Release byte.
    pub r: u8,
    /// Ticks in the frame.
    pub frame_ticks: i32,
}

/// One hardware sound channel and its note state.
#[derive(Debug, Clone)]
pub struct Channel {
    /// Hardware channel number.
    pub chn_id: usize,
    /// Control register fields.
    pub reg: Reg,
    /// Control register word of the note.
    pub temp_cr: u32,
    /// Wave source slot of the note.
    pub temp_source: Option<usize>,
    /// Wave archive slot of the note.
    pub temp_archive: Option<usize>,
    /// Timer reload of the note.
    pub temp_timer: u32,
    /// Loop start of the note.
    pub temp_repeat: u32,
    /// Length of the note wave.
    pub temp_length: u32,
    /// Envelope state, one of the CS constants.
    pub state: i32,
    /// Track id, -1 when unassigned.
    pub track_id: i32,
    /// Channel priority.
    pub prio: i32,
    /// Portamento length follows the note length.
    pub manual_sweep: bool,
    /// Update flags: volume, pan, timer.
    pub flags: [bool; 3],
    /// Note pan.
    pub pan: i32,
    /// Amplitude from the volumes and expression.
    pub ext_ampl: i32,
    /// Note velocity.
    pub velocity: i32,
    /// Pan from the track.
    pub ext_pan: i32,
    /// Note key.
    pub key: i32,
    /// Envelope amplitude.
    pub ampl: i32,
    /// Pitch offset from the key and the pitch bend.
    pub ext_tune: i32,
    /// Original key of the wave.
    pub org_key: i32,
    /// Modulation target: 0 pitch, 1 volume, 2 pan.
    pub mod_type: i32,
    /// Modulation speed.
    pub mod_speed: i32,
    /// Modulation depth.
    pub mod_depth: i32,
    /// Modulation range.
    pub mod_range: i32,
    /// Modulation delay in ticks.
    pub mod_delay: i32,
    /// Ticks of modulation delay elapsed.
    pub mod_delay_cnt: i32,
    /// LFO phase counter.
    pub mod_counter: i32,
    /// Portamento sweep length in ticks.
    pub sweep_len: i32,
    /// Portamento sweep ticks elapsed.
    pub sweep_cnt: i32,
    /// Portamento sweep pitch.
    pub sweep_pitch: i32,
    /// Attack multiplier, out of 256.
    pub attack_lvl: i32,
    /// Sustain level byte.
    pub sustain_lvl: i32,
    /// Amplitude lost per tick in decay.
    pub decay_rate: i32,
    /// Amplitude lost per tick in release.
    pub release_rate: i32,
    /// Note length in ticks, -1 when open.
    pub note_length: i32,
    /// Volume after the envelope.
    pub vol: i32,
    /// Note is killed after the current block.
    pub kill_after_block: bool,
    /// Track and read position right after its note.
    pub note_pos: Option<(usize, usize)>,
    /// Tick its note started at.
    pub born: i64,
    /// Where its loop started over since its note began.
    pub starts: Starts,
    /// Output sample the loop started over at, once a pass has begun.
    pub loop_pass_sample: Option<i64>,
    /// Note is linked to its track.
    pub linked: bool,
    /// Ticks of note length pending.
    pub len_pending: i32,
    /// Tick the length count starts from.
    pub len_from: i32,
    /// Timer is rounded to four steps.
    pub square: bool,
    /// Note was released before its start ran.
    pub start_released: bool,
    /// Countdown until the hardware channel is done.
    pub hw_done: i32,
    /// Note is dropped at the next update.
    pub dropped: bool,
    /// Playhead position at the start.
    pub start_pos: f64,
}

impl Default for Channel {
    fn default() -> Channel {
        Channel {
            chn_id: 0,
            reg: Reg::default(),
            temp_cr: 0,
            temp_source: None,
            temp_archive: None,
            temp_timer: 0,
            temp_repeat: 0,
            temp_length: 0,
            state: CS_NONE,
            track_id: -1,
            prio: 0,
            manual_sweep: false,
            flags: [false; 3],
            pan: 0,
            ext_ampl: 0,
            velocity: 0,
            ext_pan: 0,
            key: 0,
            ampl: 0,
            ext_tune: 0,
            org_key: 0,
            mod_type: 0,
            mod_speed: 0,
            mod_depth: 0,
            mod_range: 0,
            mod_delay: 0,
            mod_delay_cnt: 0,
            mod_counter: 0,
            sweep_len: 0,
            sweep_cnt: 0,
            sweep_pitch: 0,
            attack_lvl: 0,
            sustain_lvl: 0x7F,
            decay_rate: 0,
            release_rate: 0xFFFF,
            note_length: -1,
            vol: 0,
            kill_after_block: false,
            born: 0,
            note_pos: None,
            starts: Starts::default(),
            loop_pass_sample: None,
            linked: false,
            len_pending: 0,
            len_from: 0,
            square: false,
            start_released: false,
            hw_done: 0,
            dropped: false,
            start_pos: -3.0,
        }
    }
}

/// Left and right output samples of one block.
#[derive(Debug, Default)]
pub struct Block {
    /// Left output samples.
    pub left: Vec<i64>,
    /// Right output samples.
    pub right: Vec<i64>,
}

impl Channel {
    /// Returns the output samples of its loop, or 0 when it has none.
    pub fn period(&self) -> f64 {
        let r = &self.reg;
        wave_period(r.format as u32, r.repeat_mode as u32, i64::from(r.length), r.sample_increase, self.chn_id)
    }

    /// Returns true when what it plays from here starts over and over.
    pub fn in_loop(&self) -> bool {
        let r = &self.reg;
        plays_loop(r.format as u32, r.repeat_mode as u32, i64::from(r.length), self.chn_id, self.loop_pass_sample.is_some())
    }

    /// Returns true when it plays a loop or its playhead reaches one.
    pub fn heads_to_loop(&self) -> bool {
        self.in_loop() || self.period() > 0.0
    }

    /// Returns the output sample from which it plays its loop, or None.
    pub fn loop_since(&self) -> Option<i64> {
        if self.reg.format == 3 {
            self.starts.since
        } else {
            self.loop_pass_sample
        }
    }

    /// Returns true for a noise channel.
    fn noise(&self) -> bool {
        self.reg.format == 3 && self.chn_id >= 14
    }

    /// Returns the first loop start from t before upto, or None.
    pub fn first_start(&self, t: i64, upto: i64) -> Option<i64> {
        self.starts.first(t, upto, self.noise())
    }

    /// Returns the loop start nearest t within tol before upto, or None.
    pub fn nearest_start(&self, t: i64, tol: f64, upto: i64) -> Option<i64> {
        self.starts.nearest(t, tol, upto, self.noise())
    }

    /// Appends the state the loop's repetition compares, without the playhead and the held note countdown.
    pub fn state(&self, out: &mut Vec<u8>) {
        let r = &self.reg;
        let opt = |o: Option<usize>| o.map_or(-1, |v| v as i64);
        // an LFO of no depth is heard nowhere, so its counters are left out
        let lfo = |v: i32| if self.mod_depth != 0 { i64::from(v) } else { 0 };
        put(
            out,
            &[
                i64::from(r.volume_mul),
                i64::from(r.volume_div),
                i64::from(r.panning),
                i64::from(r.wave_duty),
                i64::from(r.repeat_mode),
                i64::from(r.format),
                i64::from(r.enable),
                opt(r.source),
                opt(r.archive),
                i64::from(r.timer),
                r.sample_increase.to_bits() as i64,
                i64::from(r.loop_start),
                i64::from(r.length),
                i64::from(r.total_length),
            ],
        );
        put(
            out,
            &[
                self.chn_id as i64,
                i64::from(self.temp_cr),
                opt(self.temp_source),
                opt(self.temp_archive),
                i64::from(self.temp_timer),
                i64::from(self.temp_repeat),
                i64::from(self.temp_length),
                i64::from(self.state),
                i64::from(self.track_id),
                i64::from(self.prio),
                i64::from(self.manual_sweep),
                i64::from(self.pan),
                i64::from(self.ext_ampl),
                i64::from(self.velocity),
                i64::from(self.ext_pan),
                i64::from(self.key),
                i64::from(self.ampl),
                i64::from(self.ext_tune),
                i64::from(self.org_key),
                i64::from(self.mod_type),
                i64::from(self.mod_speed),
                i64::from(self.mod_depth),
                i64::from(self.mod_range),
                i64::from(self.mod_delay),
                lfo(self.mod_delay_cnt),
                lfo(self.mod_counter),
                i64::from(self.sweep_len),
                i64::from(self.sweep_cnt),
                i64::from(self.sweep_pitch),
                i64::from(self.attack_lvl),
                i64::from(self.sustain_lvl),
                i64::from(self.decay_rate),
                i64::from(self.release_rate),
                i64::from(self.vol),
                i64::from(self.linked),
                i64::from(self.len_pending),
                i64::from(self.square),
                i64::from(self.start_released),
                i64::from(self.hw_done),
                i64::from(self.dropped),
                self.start_pos.to_bits() as i64,
            ],
        );
    }

    /// Returns the playback state of the channel without its number, for the sequencer state.
    pub fn seq_state(&self) -> Vec<u8> {
        let mut out = Vec::new();
        let opt = |o: Option<usize>| o.map_or(-1, |v| v as i64);
        let lfo = |v: i32| if self.mod_depth != 0 { i64::from(v) } else { 0 };
        // the envelope of a note about to start is not heard
        let ampl = if self.state == CS_START { 0 } else { i64::from(self.ampl) };
        put(
            &mut out,
            &[
                i64::from(self.temp_cr),
                opt(self.temp_source),
                opt(self.temp_archive),
                i64::from(self.temp_timer),
                i64::from(self.temp_repeat),
                i64::from(self.temp_length),
                i64::from(self.state),
                i64::from(self.track_id),
                i64::from(self.prio),
                i64::from(self.manual_sweep),
                i64::from(self.pan),
                i64::from(self.ext_ampl),
                i64::from(self.velocity),
                i64::from(self.ext_pan),
                i64::from(self.key),
                ampl,
                i64::from(self.ext_tune),
                i64::from(self.org_key),
                i64::from(self.mod_type),
                i64::from(self.mod_speed),
                i64::from(self.mod_depth),
                i64::from(self.mod_range),
                i64::from(self.mod_delay),
                lfo(self.mod_delay_cnt),
                lfo(self.mod_counter),
                i64::from(self.sweep_len),
                i64::from(self.sweep_cnt),
                i64::from(self.sweep_pitch),
                i64::from(self.attack_lvl),
                i64::from(self.sustain_lvl),
                i64::from(self.decay_rate),
                i64::from(self.release_rate),
                i64::from(self.vol),
                i64::from(self.linked),
                i64::from(self.len_pending),
                i64::from(self.square),
                i64::from(self.start_released),
                i64::from(self.hw_done),
                i64::from(self.dropped),
                self.start_pos.to_bits() as i64,
                i64::from(self.note_length),
            ],
        );
        out
    }

    /// Returns a fresh channel bound to its index.
    pub fn new(chn_id: usize) -> Channel {
        Channel { chn_id, ..Channel::default() }
    }

    /// Sets the external amplitude from the master, sequence and track volumes and the expression.
    pub fn update_vol(&mut self, master_vol: i32, sseq_vol: i32, view: &TrackView) {
        let mut final_vol = master_vol + sseq_vol;
        final_vol += cnv_sust(view.vol) + cnv_sust(view.expr);
        if final_vol < -AMPL_K {
            final_vol = -AMPL_K;
        }
        self.ext_ampl = final_vol;
    }

    /// Sets the external pan from the track.
    pub fn update_pan(&mut self, view: &TrackView) {
        self.ext_pan = view.pan;
    }

    /// Sets the pitch offset from the key and the pitch bend.
    pub fn update_tune(&mut self, view: &TrackView) {
        let mut tune = (self.key - self.org_key) * 64;
        tune += (view.pitch_bend * view.pitch_bend_range) >> 1;
        self.ext_tune = tune;
    }

    /// Sets the modulation parameters from the track.
    pub fn update_mod(&mut self, view: &TrackView) {
        self.mod_type = view.mod_type;
        self.mod_speed = view.mod_speed;
        self.mod_depth = view.mod_depth;
        self.mod_range = view.mod_range;
        self.mod_delay = view.mod_delay;
    }

    /// Sets the portamento sweep from the track and the note length.
    pub fn update_porta(&mut self, view: &TrackView, gate: Option<i32>) {
        self.manual_sweep = false;
        self.sweep_pitch = view.sweep_pitch;
        self.sweep_cnt = 0;
        if view.porta_on {
            self.sweep_pitch = s16(self.sweep_pitch + (((view.porta_key - self.key) << 22) >> 16));
        }
        if view.porta_time == 0 {
            self.sweep_len = gate.unwrap_or(self.note_length);
            self.manual_sweep = true;
        } else {
            let squared = view.porta_time * view.porta_time;
            self.sweep_len = (self.sweep_pitch.abs() * squared) >> 11;
        }
    }

    /// Enters the release stage.
    pub fn release(&mut self) {
        self.note_length = -1;
        self.prio = 1;
        if self.state == CS_START {
            self.start_released = true;
        } else {
            self.state = CS_RELEASE;
        }
    }

    /// Drops the note entirely.
    pub fn kill(&mut self) {
        self.state = CS_NONE;
        self.hw_done = 0;
        self.dropped = false;
        self.linked = false;
        self.track_id = -1;
        self.prio = 0;
        self.reg.clear_cr();
        self.vol = 0;
        self.note_length = -1;
    }

    /// Steps the note length and the manual sweep over the given ticks.
    fn step_length(&mut self, ticks: i32) {
        for _ in 0..ticks {
            if self.state != CS_RELEASE && !self.start_released {
                self.note_length -= 1;
                if self.note_length == 0 {
                    self.release();
                }
            }
            // the driver leaves the counter of a note with no sweep at 0
            if self.manual_sweep && self.sweep_pitch != 0 && self.sweep_cnt < self.sweep_len {
                self.sweep_cnt += 1;
            }
        }
    }

    /// Takes the track's pending parameter changes.
    pub fn update_track(&mut self, view: &TrackView, tf: [bool; 5], frame_ticks: i32, master_vol: i32, sseq_vol: i32) {
        if self.track_id == -1 {
            return;
        }
        let ticks = (frame_ticks - self.len_from).max(0);
        self.len_from = 0;
        if !self.linked {
            if self.len_pending > 0 {
                self.step_length(self.len_pending);
                self.len_pending = 0;
            }
            return;
        }
        if !tf.iter().any(|&flag| flag) {
            return;
        }
        let was_release = self.state == CS_RELEASE;
        if ticks > 0 {
            self.step_length(ticks);
        }
        if was_release {
            return;
        }
        self.apply_track(view, tf, master_vol, sseq_vol);
    }

    /// Takes the parameter changes the track flagged.
    pub fn apply_track(&mut self, view: &TrackView, tf: [bool; 5], master_vol: i32, sseq_vol: i32) {
        if tf[super::cprims::TF_VOL] {
            self.update_vol(master_vol, sseq_vol, view);
            self.flags[F_UPDVOL] = true;
        }
        if tf[super::cprims::TF_PAN] {
            self.update_pan(view);
            self.flags[F_UPDPAN] = true;
        }
        if tf[super::cprims::TF_TIMER] {
            self.update_tune(view);
            self.flags[F_UPDTMR] = true;
        }
        if tf[super::cprims::TF_MOD] {
            let old = self.mod_type;
            let new = view.mod_type;
            self.update_mod(view);
            for kind in [old, new] {
                let flag = if kind == 0 {
                    F_UPDTMR
                } else if kind == 2 {
                    F_UPDPAN
                } else {
                    F_UPDVOL
                };
                self.flags[flag] = true;
            }
        }
    }

    /// Advances the envelope and recomputes the control register.
    pub fn update(&mut self, sample_rate: f64, now: i64) {
        if self.dropped {
            self.kill();
            self.vol = 127 << 4;
            return;
        }
        if self.state == CS_START {
            self.hw_done = 0;
        }
        if self.hw_done > 0 {
            self.hw_done -= 1;
            if self.hw_done == 0 {
                self.kill();
                return;
            }
        }
        if self.state > CS_START && !self.reg.enable && self.hw_done == 0 {
            self.kill();
            return;
        }
        let not_in_sustain = self.state != CS_SUSTAIN;
        let in_start = self.state == CS_START;
        let pitch_sweep = self.sweep_pitch != 0 && self.sweep_len != 0 && self.sweep_cnt <= self.sweep_len;
        let mut modulation = self.mod_depth != 0;
        let mut vol_need = self.flags[F_UPDVOL] || not_in_sustain;
        let mut pan_need = self.flags[F_UPDPAN] || in_start;
        let mut tmr_need = self.flags[F_UPDTMR] || in_start || pitch_sweep;
        let mut mod_param = 0i32;

        let mut st = self.state;
        if st == CS_NONE {
            return;
        }
        if st == CS_START {
            self.reg.clear_cr();
            self.reg.sample_position = self.start_pos;
            self.reg.psg_x = 0x7FFF;
            self.reg.psg_last = 0;
            self.reg.psg_last_count = 0;
            self.reg.source = self.temp_source;
            self.reg.archive = self.temp_archive;
            self.reg.loop_start = self.temp_repeat as i32;
            self.reg.length = self.temp_length as i32;
            self.reg.total_length = self.reg.loop_start + self.reg.length;
            self.starts.restart(now);
            self.ampl = AMPL_THRESHOLD;
            st = if self.start_released { CS_RELEASE } else { CS_ATTACK };
            self.start_released = false;
            self.state = st;
        }
        if st == CS_ATTACK {
            self.ampl = cdiv(i64::from(self.ampl) * i64::from(self.attack_lvl), 256) as i32;
            if self.ampl == 0 {
                self.state = CS_DECAY;
            }
        } else if st == CS_DECAY {
            self.ampl -= self.decay_rate;
            let sustain_target = cnv_sust(self.sustain_lvl as u8) << 7;
            if self.ampl <= sustain_target {
                self.ampl = sustain_target;
                self.state = CS_SUSTAIN;
            }
        } else if st == CS_RELEASE {
            self.ampl -= self.release_rate;
        }

        let in_delay = self.mod_delay_cnt < self.mod_delay;
        if in_delay {
            self.mod_delay_cnt += 1;
            modulation = false;
        }

        if modulation {
            // modulation target: 0 pitch, 1 volume, 2 pan
            if self.mod_type == 0 {
                tmr_need = true;
            } else if self.mod_type == 1 {
                vol_need = true;
            } else {
                pan_need = true;
            }
            mod_param = cnv_sine((self.mod_counter >> 8) as u8) * self.mod_range * self.mod_depth;
            if self.mod_type == 1 {
                mod_param = (mod_param * 60) >> 14;
            } else {
                mod_param >>= 8;
            }
        }
        if !in_delay {
            let mut counter = self.mod_counter + (self.mod_speed << 6);
            while counter >= 0x8000 {
                counter -= 0x8000;
            }
            self.mod_counter = counter;
        }

        if self.state == CS_RELEASE {
            let mut total = (self.ampl >> 7) + self.ext_ampl + self.velocity;
            if modulation && self.mod_type == 1 {
                total += mod_param;
            }
            if total <= -AMPL_K {
                self.kill();
                return;
            }
        }

        if tmr_need {
            let mut total_adj = self.ext_tune;
            if modulation && self.mod_type == 0 {
                total_adj += mod_param;
            }
            if pitch_sweep {
                let ln = self.sweep_len;
                let cnt = self.sweep_cnt;
                total_adj += cdiv(i64::from(self.sweep_pitch) * i64::from(ln - cnt), i64::from(ln)) as i32;
                if !self.manual_sweep {
                    self.sweep_cnt += 1;
                }
            }
            let mut tmr = self.temp_timer;
            if total_adj != 0 {
                tmr = timer_adjust(tmr, total_adj);
            }
            if self.square {
                tmr &= 0xFFFC;
            }
            self.reg.timer = (-(tmr as i32)) & 0xFFFF;
            self.reg.sample_increase = (ARM7_CLOCK / (sample_rate * 2.0)) / f64::from(0x10000u32.wrapping_sub(self.reg.timer as u32));
            self.flags[F_UPDTMR] = false;
        }

        if vol_need || pan_need {
            let mut cr = self.temp_cr;
            if vol_need {
                let mut total_vol = (self.ampl >> 7) + self.ext_ampl + self.velocity;
                if modulation && self.mod_type == 1 {
                    total_vol += mod_param;
                }
                total_vol += AMPL_K;
                total_vol = total_vol.clamp(0, AMPL_K);
                cr &= !(0x7F | (3 << 8));
                cr |= GETVOLTBL[total_vol as usize];
                if total_vol < AMPL_K - 240 {
                    cr |= 3 << 8;
                } else if total_vol < AMPL_K - 120 {
                    cr |= 2 << 8;
                } else if total_vol < AMPL_K - 60 {
                    cr |= 1 << 8;
                }
                self.vol = ((((cr & 0x7F) << 4) as i32) >> calc_voldiv_shift(((cr >> 8) & 3) as i32)) as i32;
                self.flags[F_UPDVOL] = false;
            }
            if pan_need {
                let mut real_pan = self.pan + self.ext_pan;
                if modulation && self.mod_type == 2 {
                    real_pan += mod_param;
                }
                real_pan += 64;
                real_pan = real_pan.clamp(0, 127);
                cr &= !(0x7F << 16);
                cr |= (real_pan as u32) << 16;
                self.flags[F_UPDPAN] = false;
            }
            self.temp_cr = cr;
            self.reg.set_cr(cr);
            if self.hw_done > 0 {
                self.reg.enable = false;
            }
        }
    }

    /// Advances `n` samples, returning the mixed block when `produce` is set.
    pub fn generate_block(&mut self, n: usize, produce: bool, wave: Option<&super::swar::DecodedWave>, now_sample: i64) -> Option<Block> {
        let inc = self.reg.sample_increase;
        let pos0 = self.reg.sample_position;
        if inc <= 0.0 {
            return None;
        }
        let positions: Vec<f64> = (0..n).map(|k| pos0 + inc * k as f64).collect();
        let mut block = Block::default();
        if produce {
            block.left = vec![0i64; n];
            block.right = vec![0i64; n];
        }
        let mut samples: Vec<i64> = vec![0i64; n];
        let r = &self.reg;
        let steps = loop_steps(r.format as u32, r.repeat_mode as u32, i64::from(r.total_length), i64::from(r.length), self.chn_id, pos0);
        let noise = self.noise();
        self.starts.log(steps, pos0, inc, n, now_sample, noise);

        // format 3 is PSG, the other formats are sample playback
        if self.reg.format != 3 {
            let total_len = i64::from(self.reg.total_length);
            let loop_start = i64::from(self.reg.loop_start);
            let loop_len = i64::from(self.reg.length);
            if produce {
                let data: &[i32] = wave.map(|w| w.samples.as_slice()).unwrap_or(&[]);
                let hi = data.len() as i64 - 1;
                for (k, &position) in positions.iter().enumerate() {
                    let fpos = position.floor();
                    let mut idx0 = fpos as i64;
                    let mut valid = idx0 >= 0;
                    let idx1;
                    if self.reg.repeat_mode == 1 && loop_len > 0 {
                        if idx0 >= total_len {
                            idx0 = loop_start + (idx0 - loop_start).rem_euclid(loop_len);
                        }
                        let mut one = idx0 + 1;
                        if one >= total_len {
                            one = loop_start + (one - loop_start).rem_euclid(loop_len);
                        }
                        idx1 = one;
                    } else {
                        valid &= idx0 < total_len;
                        idx1 = (idx0 + 1).min(total_len - 1);
                    }
                    let idx0c = idx0.clamp(0, hi) as usize;
                    let idx1c = idx1.clamp(0, hi) as usize;
                    let d0 = i64::from(*data.get(idx0c).unwrap_or(&0));
                    let d1 = i64::from(*data.get(idx1c).unwrap_or(&0));
                    let frac = position - fpos;
                    let mut value = (d0 as f64 + frac * (d1 - d0) as f64) as i64;
                    if !valid {
                        value = 0;
                    }
                    samples[k] = value;
                }
            }
            if self.reg.repeat_mode == 1 && self.loop_pass_sample.is_none() && inc > 0.0 {
                if pos0 + inc * n as f64 > loop_start as f64 {
                    let k0 = if pos0 >= loop_start as f64 { 0 } else { ((loop_start as f64 - pos0) / inc).ceil() as i64 };
                    if k0 < n as i64 {
                        self.loop_pass_sample = Some(now_sample + k0);
                    }
                }
            }
            let mut new_pos = pos0 + inc * n as f64;
            if self.reg.repeat_mode == 1 && loop_len > 0 {
                while new_pos >= total_len as f64 {
                    new_pos -= loop_len as f64;
                }
            }
            self.reg.sample_position = new_pos;
            if self.reg.repeat_mode != 1 && new_pos >= total_len as f64 && self.hw_done == 0 {
                self.hw_done = 2;
                self.reg.enable = false;
            }
        } else if self.chn_id < 8 {
            self.reg.sample_position = pos0 + inc * n as f64;
        } else if self.chn_id < 14 {
            if produce {
                let duty_start = (self.reg.wave_duty * 8) as usize;
                for (k, &position) in positions.iter().enumerate() {
                    let idx = position.floor() as i64;
                    if idx < 0 {
                        samples[k] = 0;
                    } else {
                        let at = duty_start + (idx & 0x7) as usize;
                        samples[k] = i64::from(*WAVEDUTYTBL.get(at).unwrap_or(&0));
                    }
                }
            }
            self.reg.sample_position = pos0 + inc * n as f64;
        } else {
            let mut psg_x = self.reg.psg_x;
            let mut psg_last = self.reg.psg_last;
            let mut psg_last_count = self.reg.psg_last_count;
            for (k, &position) in positions.iter().enumerate() {
                let cur = position.floor() as i64;
                if cur < 0 {
                    continue;
                }
                if i64::from(psg_last_count) != cur {
                    let steps = cur - i64::from(psg_last_count);
                    for _ in 0..steps {
                        if psg_x & 1 != 0 {
                            psg_x = (psg_x >> 1) ^ 0x6000;
                            psg_last = -0x7FFF;
                        } else {
                            psg_x >>= 1;
                            psg_last = 0x7FFF;
                        }
                    }
                    psg_last_count = cur as i32;
                }
                if produce {
                    samples[k] = i64::from(psg_last);
                }
            }
            self.reg.psg_x = psg_x;
            self.reg.psg_last = psg_last;
            self.reg.psg_last_count = psg_last_count;
            self.reg.sample_position = pos0 + inc * n as f64;
        }

        if !produce {
            return None;
        }

        let mut datashift = self.reg.volume_div;
        if datashift == 3 {
            datashift = 4;
        }
        if self.reg.volume_mul != 127 {
            for value in samples.iter_mut() {
                *value = (*value * i64::from(self.reg.volume_mul)) >> 7;
            }
        }
        for value in samples.iter_mut() {
            *value >>= datashift;
        }
        let panning = i64::from(self.reg.panning);
        for (k, &value) in samples.iter().enumerate() {
            let left = if panning == 0 { value } else { (value * (127 - panning)) >> 7 };
            let right = if panning == 127 { value } else { (value * panning) >> 7 };
            block.left[k] = left;
            block.right[k] = if panning == 0 { 0 } else { right };
            if panning == 127 {
                block.left[k] = 0;
            }
        }
        Some(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn looping_channel() -> Channel {
        let mut channel = Channel::new(4);
        channel.state = CS_SUSTAIN;
        channel.note_length = -1;
        channel.reg.format = 2;
        channel.reg.repeat_mode = 1;
        channel.reg.loop_start = 96;
        channel.reg.length = 4720;
        channel.reg.total_length = 4816;
        channel.reg.sample_increase = 0.68;
        channel.reg.volume_mul = 127;
        channel
    }

    #[test]
    fn a_loop_starts_over_once_a_loop_on() {
        let mut channel = looping_channel();
        let wave = crate::sdat::swar::DecodedWave { samples: vec![1000; 4816], wave_type: 2, looping: 1, loop_start: 96, length: 4720, time: 0 };
        let mut now = 0i64;
        for _ in 0..200 {
            channel.generate_block(170, true, Some(&wave), now);
            now += 170;
        }
        let starts = &channel.starts.list;
        // one loop of 4720 positions at 0.68 per sample, from the first wrap
        assert!(((starts[1] - starts[0]) as f64 - 4720.0 / 0.68).abs() <= 1.0, "{starts:?}");
        assert!(channel.loop_pass_sample.is_some());
    }
}
