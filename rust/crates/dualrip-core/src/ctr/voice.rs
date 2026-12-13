//! CSEQ software voice state and its release and reset transitions.

use std::sync::Arc;

use crate::ctr::cprims::{CS_NONE, CS_RELEASE};

/// One CSEQ software voice.
#[derive(Clone)]
pub struct Voice {
    pub state: i32,
    pub track_id: i32,
    pub prio: i32,
    pub key: i32,
    pub org_key: i32,
    pub velocity: i32,
    pub pan: i32,
    pub ampl: i32,
    pub ext_ampl: i32,
    pub ext_pan: i32,
    pub ext_tune: i32,
    pub attack_lvl: i32,
    pub decay_rate: i32,
    pub sustain_lvl: i32,
    pub release_rate: i32,
    pub note_length: i32,
    pub samples: Arc<Vec<i16>>,
    pub base_rate: f64,
    pub pitch_mul: f64,
    pub looping: bool,
    pub loop_start: f64,
    pub pos: f64,
    pub inc: f64,
    pub vol_l: f64,
    pub vol_r: f64,
    pub vol: i32,
    pub mod_type: i32,
    pub mod_speed: i32,
    pub mod_depth: i32,
    pub mod_range: i32,
    pub mod_delay: i32,
    pub mod_delay_cnt: i32,
    pub mod_counter: i32,
    pub sweep_pitch: i32,
    pub sweep_len: i32,
    pub sweep_cnt: i32,
    pub manual_sweep: bool,
    pub region_vol: i32,
    pub dead_wrap: bool,
}

impl Default for Voice {
    fn default() -> Voice {
        Voice {
            state: CS_NONE,
            track_id: -1,
            prio: 0,
            key: 0,
            org_key: 0,
            velocity: 0,
            pan: 0,
            ampl: 0,
            ext_ampl: 0,
            ext_pan: 0,
            ext_tune: 0,
            attack_lvl: 0,
            decay_rate: 0,
            sustain_lvl: 0,
            release_rate: 0,
            note_length: -1,
            samples: Arc::new(Vec::new()),
            base_rate: 0.0,
            pitch_mul: 1.0,
            looping: false,
            loop_start: 0.0,
            pos: 0.0,
            inc: 0.0,
            vol_l: 0.0,
            vol_r: 0.0,
            vol: 0,
            mod_type: 0,
            mod_speed: 0,
            mod_depth: 0,
            mod_range: 0,
            mod_delay: 0,
            mod_delay_cnt: 0,
            mod_counter: 0,
            sweep_pitch: 0,
            sweep_len: 0,
            sweep_cnt: 0,
            manual_sweep: false,
            region_vol: 0,
            dead_wrap: false,
        }
    }
}

impl Voice {
    /// Enters the release state with priority 1 and no note length.
    pub fn release(&mut self) {
        self.note_length = -1;
        self.prio = 1;
        self.state = CS_RELEASE;
    }

    /// Resets the voice to the idle state.
    pub fn kill(&mut self) {
        self.state = CS_NONE;
        self.track_id = -1;
        self.prio = 0;
        self.vol = 0;
        self.note_length = -1;
    }
}
