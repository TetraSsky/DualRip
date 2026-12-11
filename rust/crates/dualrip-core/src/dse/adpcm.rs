//! IMA-ADPCM decoding, the format DSE banks use for their samples.

/// IMA-ADPCM step size table.
#[rustfmt::skip]
pub(crate) const STEP: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73,
    80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

/// IMA-ADPCM step index adjustment, indexed by the four-bit code.
pub(crate) const INDEX: [i32; 16] = [-1, -1, -1, -1, 2, 4, 6, 8, -1, -1, -1, -1, 2, 4, 6, 8];

/// Decodes IMA-ADPCM bytes to samples, four bytes of preamble first.
pub fn decode(data: &[u8]) -> Vec<i16> {
    if data.len() < 4 {
        return Vec::new();
    }
    let predictor = i16::from_le_bytes([data[0], data[1]]) as i32;
    let mut index = ((data[2] as i32) | (data[3] as i32) << 8) & 0x7F;
    let body = &data[4..];
    let mut out = Vec::with_capacity(body.len() * 2 + 1);
    out.push(predictor as i16);
    let mut sample = predictor;
    for byte in body {
        for nibble in [byte & 0x0F, byte >> 4] {
            let step = STEP[index as usize];
            let mut diff = step >> 3;
            if nibble & 4 != 0 {
                diff += step;
            }
            if nibble & 2 != 0 {
                diff += step >> 1;
            }
            if nibble & 1 != 0 {
                diff += step >> 2;
            }
            if nibble & 8 != 0 {
                diff = -diff;
            }
            sample = (sample + diff).clamp(-32768, 32767);
            out.push(sample as i16);
            index = (index + INDEX[nibble as usize]).clamp(0, 88);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_input_gives_no_sample() {
        assert!(decode(&[]).is_empty());
        assert!(decode(&[0, 0, 0]).is_empty());
    }

    #[test]
    fn preamble_is_the_first_sample() {
        let samples = decode(&[0x34, 0x12, 0x00, 0x00]);
        assert_eq!(samples, vec![0x1234]);
    }

    #[test]
    fn a_negative_predictor_stays_negative() {
        let samples = decode(&[0xFE, 0xFF, 0x00, 0x00]);
        assert_eq!(samples, vec![-2]);
    }

    #[test]
    fn a_zero_nibble_moves_by_one_eighth_of_the_step() {
        let samples = decode(&[0x00, 0x00, 0x00, 0x00, 0x00]);
        assert_eq!(samples, vec![0, 0, 0]);
    }

    #[test]
    fn the_step_index_moves_in_a_known_direction() {
        let samples = decode(&[0x00, 0x00, 0x00, 0x00, 0x07, 0x07]);
        assert_eq!(samples.len(), 5);
        assert!(samples[1] > samples[0]);
    }

    #[test]
    fn output_is_clamped_to_sixteen_bits() {
        let samples = decode(&[0xFF, 0x7F, 0x58, 0x00, 0x77, 0x77, 0x77, 0x77]);
        assert!(samples.iter().all(|&s| s > 0));
        assert_eq!(samples[0], 32767);
    }
}
