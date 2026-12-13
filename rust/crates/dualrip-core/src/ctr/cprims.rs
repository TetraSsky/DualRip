//! 3DS CSEQ driver math: integer ops, envelope conversions and lookup tables.

/// Silence floor of the driver attenuation scale.
pub const AMPL_K: i32 = 723;
/// Attenuation at which a released voice counts as silent.
pub const AMPL_THRESHOLD: i32 = -AMPL_K * 128;
/// Driver timer rate in hertz.
pub const DRIVER_HZ: f64 = 192.03;

/// Voice state: idle.
pub const CS_NONE: i32 = 0;
/// Voice state: note just started.
pub const CS_START: i32 = 1;
/// Voice state: attack stage.
pub const CS_ATTACK: i32 = 2;
/// Voice state: decay stage.
pub const CS_DECAY: i32 = 3;
/// Voice state: sustain stage.
pub const CS_SUSTAIN: i32 = 4;
/// Voice state: release stage.
pub const CS_RELEASE: i32 = 5;

/// Track state flag: the track waits for its note to finish.
pub const TS_NOTEWAIT: usize = 0;
/// Track state flag: portamento is active.
pub const TS_PORTA: usize = 1;
/// Track state flag: the next note is tied to the current one.
pub const TS_TIE: usize = 2;
/// Track state flag: the track has ended.
pub const TS_END: usize = 3;

/// Attack curve for the top attack values, indexed by 0x7F minus the attack value.
const ATTACK_LUT: [i32; 19] = [0, 1, 5, 14, 26, 38, 51, 63, 73, 84, 92, 100, 109, 116, 123, 127, 132, 137, 143];

/// Sustain level table, indexed by the seven-bit sustain value.
#[rustfmt::skip]
const SUST_LUT: [i32; 128] = [
    -32768, -722, -721, -651, -601, -562, -530, -503, -480, -460, -442, -425, -410, -396, -383,
    -371, -360, -349, -339, -330, -321, -313, -305, -297, -289, -282, -276, -269, -263, -257, -251,
    -245, -239, -234, -229, -224, -219, -214, -210, -205, -201, -196, -192, -188, -184, -180, -176,
    -173, -169, -165, -162, -158, -155, -152, -149, -145, -142, -139, -136, -133, -130, -127, -125,
    -122, -119, -116, -114, -111, -109, -106, -103, -101, -99, -96, -94, -91, -89, -87, -85, -82,
    -80, -78, -76, -74, -72, -70, -68, -66, -64, -62, -60, -58, -56, -54, -52, -50, -49, -47, -45,
    -43, -42, -40, -38, -36, -35, -33, -31, -30, -28, -27, -25, -23, -22, -20, -19, -17, -16, -14,
    -13, -11, -10, -8, -7, -6, -4, -3, -1, 0,
];

/// Quarter-wave sine table of 33 entries, peaking at 127.
#[rustfmt::skip]
const SINE_LUT: [i32; 33] = [
    0, 6, 12, 19, 25, 31, 37, 43, 49, 54, 60, 65, 71, 76, 81, 85, 90, 94, 98, 102, 106, 109, 112,
    115, 117, 120, 122, 123, 125, 126, 126, 127, 127,
];

/// Returns the sine of one driver angle unit, in the driver's fixed point scale.
pub fn cnv_sine(arg: i32) -> i32 {
    let arg = arg & 0x7F;
    if arg <= 32 {
        SINE_LUT[arg as usize]
    } else if arg <= 64 {
        SINE_LUT[(64 - arg) as usize]
    } else if arg <= 96 {
        -SINE_LUT[(arg - 64) as usize]
    } else {
        -SINE_LUT[(128 - arg) as usize]
    }
}

/// Returns the division truncating toward zero.
pub fn cdiv(a: i32, b: i32) -> i32 {
    if b == 0 {
        return 0;
    }
    ((i64::from(a) / i64::from(b)) as i32).clamp(i32::MIN, i32::MAX)
}

/// Sign-extends one byte.
pub fn s8(value: i32) -> i32 {
    ((value + 0x80) & 0xFF) - 0x80
}

/// Sign-extends one halfword.
pub fn s16(value: i32) -> i32 {
    ((value + 0x8000) & 0xFFFF) - 0x8000
}

/// Returns the attack value in the driver's envelope scale.
pub fn cnv_attack(mut attack: i32) -> i32 {
    if attack & 0x80 != 0 {
        attack = 0;
    }
    if attack >= 0x6D {
        ATTACK_LUT[(0x7F - attack) as usize]
    } else {
        0xFF - attack
    }
}

/// Returns the fall value in the driver's envelope scale.
pub fn cnv_fall(mut fall: i32) -> i32 {
    if fall & 0x80 != 0 {
        fall = 0;
    }
    if fall == 0x7F {
        return 0xFFFF;
    }
    if fall == 0x7E {
        return 0x3C00;
    }
    if fall < 0x32 {
        return ((fall << 1) + 1) & 0xFFFF;
    }
    (0x1E00 / (0x7E - fall)) & 0xFFFF
}

/// Returns the sustain value in the driver's envelope scale.
pub fn cnv_sust(mut sustain: i32) -> i32 {
    if sustain & 0x80 != 0 {
        sustain = 0x7F;
    }
    SUST_LUT[(sustain & 0x7F) as usize]
}

/// Reads one variable-length value, seven bits per byte, high bit continues.
pub fn read_vl(blob: &[u8], pc: usize) -> (i32, usize) {
    let mut value = 0i32;
    let mut position = pc;
    loop {
        let Some(&byte) = blob.get(position) else { return (value, position) };
        position += 1;
        value = (value << 7) | i32::from(byte & 0x7F);
        if byte & 0x80 == 0 {
            return (value, position);
        }
    }
}

/// The driver's linear congruential generator.
#[derive(Clone)]
pub struct Rng {
    state: u32,
}

impl Default for Rng {
    fn default() -> Rng {
        Rng { state: 0x1234_5678 }
    }
}

impl Rng {
    /// Returns one draw, the driver's sixteen-bit value.
    pub fn calc(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(0x1966_0D).wrapping_add(0x3C6E_F35F);
        self.state >> 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sine_table_folds_the_four_quadrants() {
        assert_eq!(cnv_sine(0), 0);
        assert_eq!(cnv_sine(32), 127);
        assert_eq!(cnv_sine(64), 0);
        assert_eq!(cnv_sine(96), -127);
        assert_eq!(cnv_sine(127), -6);
        assert_eq!(cnv_sine(160), cnv_sine(32));
    }

    #[test]
    fn the_envelope_conversions_match_the_tables() {
        assert_eq!(cnv_attack(0x7F), 0);
        assert_eq!(cnv_attack(0x6D), 143);
        assert_eq!(cnv_attack(0x80), 0xFF);
        assert_eq!(cnv_attack(0x10), 0xEF);
        assert_eq!(cnv_fall(0x7F), 0xFFFF);
        assert_eq!(cnv_fall(0x7E), 0x3C00);
        assert_eq!(cnv_fall(0x10), 0x21);
        assert_eq!(cnv_fall(0x50), 0x1E00 / 0x2E);
        assert_eq!(cnv_sust(0), -32768);
        assert_eq!(cnv_sust(0x7F), 0);
        assert_eq!(cnv_sust(0x80), 0);
    }

    #[test]
    fn division_truncates_toward_zero() {
        assert_eq!(cdiv(7, 2), 3);
        assert_eq!(cdiv(-7, 2), -3);
        assert_eq!(cdiv(7, -2), -3);
        assert_eq!(cdiv(-7, -2), 3);
    }

    #[test]
    fn a_variable_length_value_reads_seven_bits_per_byte() {
        assert_eq!(read_vl(&[0x01], 0), (1, 1));
        assert_eq!(read_vl(&[0x81, 0x02], 0), (130, 2));
        assert_eq!(read_vl(&[0xFF, 0x7F], 0), (16383, 2));
    }

    #[test]
    fn the_generator_advances_the_driver_state() {
        let mut rng = Rng::default();
        let first = rng.calc();
        let second = rng.calc();
        assert_ne!(first, second);
        assert!(first <= 0xFFFF);
    }
}
