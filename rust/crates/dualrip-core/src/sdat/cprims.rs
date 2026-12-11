//! DSP primitives: fixed-point conversions the channel engine applies to bank bytes.

use super::tables::{ATTACK_LUT, GETPITCHTBL, SCALE_LUT, SINE_LUT, SUST_LUT};

/// ARM7 clock in Hz.
pub const ARM7_CLOCK: f64 = 33_513_982.0;

/// Seconds per sound driver tick at the ARM7 clock.
pub const SECONDS_PER_CLOCK: f64 = 64.0 * 2728.0 / ARM7_CLOCK;

/// Full amplitude range of a voice in the driver's volume units.
pub const AMPL_K: i32 = 723;

/// Amplitude a voice starts its attack from.
pub const AMPL_THRESHOLD: i32 = -AMPL_K * 128;

/// Channel state: no note.
pub const CS_NONE: i32 = 0;
/// Channel state: note start, before the attack.
pub const CS_START: i32 = 1;
/// Channel state: attack phase.
pub const CS_ATTACK: i32 = 2;
/// Channel state: decay phase.
pub const CS_DECAY: i32 = 3;
/// Channel state: sustain phase.
pub const CS_SUSTAIN: i32 = 4;
/// Channel state: release phase.
pub const CS_RELEASE: i32 = 5;

/// Order in which PCM voices take hardware channels.
pub const PCM_CHN_ORDER: [usize; 16] = [4, 5, 6, 7, 2, 0, 3, 1, 8, 9, 10, 11, 14, 12, 15, 13];
/// Order in which PSG voices take hardware channels.
pub const PSG_CHN_ORDER: [usize; 6] = [8, 9, 10, 11, 12, 13];
/// Order in which noise voices take hardware channels.
pub const NOISE_CHN_ORDER: [usize; 2] = [14, 15];

/// Repeat mode bit of a channel control word.
pub const SOUND_REPEAT: u32 = 1 << 27;
/// One-shot mode bit of a channel control word.
pub const SOUND_ONE_SHOT: u32 = 1 << 28;
/// Enable bit of a channel control word.
pub const SCHANNEL_ENABLE: u32 = 1 << 31;
/// Format field value of a PSG channel control word, in bits 29 and 30.
pub const SOUND_FORMAT_PSG: u32 = 3 << 29;

/// Index of the volume update flag.
pub const F_UPDVOL: usize = 0;
/// Index of the pan update flag.
pub const F_UPDPAN: usize = 1;
/// Index of the timer update flag.
pub const F_UPDTMR: usize = 2;

/// Index of the volume field in a track's update flags.
pub const TF_VOL: usize = 0;
/// Index of the pan field in a track's update flags.
pub const TF_PAN: usize = 1;
/// Index of the timer field in a track's update flags.
pub const TF_TIMER: usize = 2;
/// Index of the modulation field in a track's update flags.
pub const TF_MOD: usize = 3;
/// Index of the note length field in a track's update flags.
pub const TF_LEN: usize = 4;

/// Index of the allocated flag in a track's state.
pub const TS_ALLOC: usize = 0;
/// Index of the waiting-for-note flag in a track's state.
pub const TS_NOTEWAIT: usize = 1;
/// Index of the portamento flag in a track's state.
pub const TS_PORTA: usize = 2;
/// Index of the tie flag in a track's state.
pub const TS_TIE: usize = 3;
/// Index of the ended flag in a track's state.
pub const TS_END: usize = 4;

/// Returns a divided by b, truncating toward zero.
pub fn cdiv(a: i64, b: i64) -> i64 {
    a / b
}

/// Returns x as a signed eight-bit value.
pub fn s8(x: i32) -> i32 {
    ((x + 0x80) & 0xFF) - 0x80
}

/// Returns x as a signed sixteen-bit value.
pub fn s16(x: i32) -> i32 {
    ((x + 0x8000) & 0xFFFF) - 0x8000
}

/// Returns the envelope step of an attack byte.
pub fn cnv_attack(attk: u8) -> u32 {
    let attk = if attk & 0x80 != 0 { 0 } else { attk };
    if attk >= 0x6D {
        ATTACK_LUT[0x7F - attk as usize]
    } else {
        u32::from(0xFF - attk)
    }
}

/// Returns the envelope step of a decay or release byte.
pub fn cnv_fall(fall: u8) -> u32 {
    let fall = if fall & 0x80 != 0 { 0 } else { fall };
    if fall == 0x7F {
        return 0xFFFF;
    }
    if fall == 0x7E {
        return 0x3C00;
    }
    if fall < 0x32 {
        return (u32::from(fall) << 1 | 1) & 0xFFFF;
    }
    (0x1E00 / (0x7E - u32::from(fall))) & 0xFFFF
}

/// Returns the fixed-point level of a scale byte.
pub fn cnv_scale(scale: u8) -> i32 {
    let scale = if scale & 0x80 != 0 { 0x7F } else { scale };
    SCALE_LUT[scale as usize]
}

/// Returns the fixed-point level of a sustain byte.
pub fn cnv_sust(sust: u8) -> i32 {
    let sust = if sust & 0x80 != 0 { 0x7F } else { sust };
    SUST_LUT[sust as usize]
}

/// Returns the sine value at a 128-step phase.
pub fn cnv_sine(arg: u8) -> i32 {
    let arg = arg & 0x7F;
    if arg <= 32 {
        SINE_LUT[arg as usize] as i32
    } else if arg <= 64 {
        SINE_LUT[(64 - arg) as usize] as i32
    } else if arg <= 96 {
        -(SINE_LUT[(arg - 64) as usize] as i32)
    } else {
        -(SINE_LUT[(128 - arg) as usize] as i32)
    }
}

/// Returns the timer reload of a base timer bent by pitch, clamped to 0x10..0xFFFF.
pub fn timer_adjust(basetmr: u32, pitch: i32) -> u32 {
    let mut shift: i32 = 0;
    let mut pitch = -pitch;
    // 0x300 pitch units per octave
    while pitch < 0 {
        shift -= 1;
        pitch += 0x300;
    }
    while pitch >= 0x300 {
        shift += 1;
        pitch -= 0x300;
    }
    let index = pitch as usize;
    let factor = u64::from(GETPITCHTBL.get(index).copied().unwrap_or(0)) + 0x10000;
    let mut tmr = u64::from(basetmr) * factor;
    shift -= 16;
    if shift <= 0 {
        tmr >>= -shift;
    } else if shift < 32 {
        if tmr >> (32 - shift) != 0 {
            return 0xFFFF;
        }
        tmr = tmr.checked_shl(shift as u32).unwrap_or(u64::MAX);
    } else {
        return 0xFFFF;
    }
    if tmr < 0x10 {
        return 0x10;
    }
    if tmr > 0xFFFF {
        return 0xFFFF;
    }
    tmr as u32
}

/// Returns the volume divider shift for x, capped at four.
pub fn calc_voldiv_shift(x: i32) -> i32 {
    if x < 3 {
        x
    } else {
        4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_byte_round_trips_through_its_signed_form() {
        assert_eq!(s8(0), 0);
        assert_eq!(s8(127), 127);
        assert_eq!(s8(128), -128);
        assert_eq!(s8(255), -1);
        assert_eq!(s16(0x8000), -32768);
        assert_eq!(s16(0xFFFF), -1);
    }

    #[test]
    fn a_zero_attack_is_the_fastest_and_high_bytes_wrap_to_it() {
        assert_eq!(cnv_attack(0x80), cnv_attack(0));
        assert!(cnv_attack(0) >= cnv_attack(0x7F));
    }

    #[test]
    fn the_two_top_decay_bytes_are_special_cased() {
        assert_eq!(cnv_fall(0x7F), 0xFFFF);
        assert_eq!(cnv_fall(0x7E), 0x3C00);
        assert_eq!(cnv_fall(0x80), cnv_fall(0));
    }

    #[test]
    fn the_sine_is_anti_symmetric_around_a_quarter_turn() {
        assert_eq!(cnv_sine(0), 0);
        for phase in 1..64u8 {
            assert_eq!(cnv_sine(64 + phase), -cnv_sine(64 - phase), "phase {phase}");
        }
    }

    #[test]
    fn a_timer_stays_inside_the_reload_range() {
        for base in [1u32, 0x10, 0xFFFF] {
            for pitch in [-0x500, 0, 0x500] {
                let value = timer_adjust(base, pitch);
                assert!((0x10..=0xFFFF).contains(&value), "base {base} pitch {pitch}");
            }
        }
    }
}
