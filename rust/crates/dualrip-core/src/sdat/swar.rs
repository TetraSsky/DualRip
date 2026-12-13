//! SWAR wave archive: the waveform headers of one archive, and their samples.

use crate::dse::adpcm::{INDEX, STEP};

/// Offset of the waveform count.
const RECORD_COUNT: usize = 0x38;
/// Offset of the waveform offset table.
const RECORD_TABLE: usize = 0x3C;

/// Returns the payload size in bytes of the waveform at offset at.
fn payload_size(data: &[u8], at: usize) -> usize {
    // offsets and lengths count four-byte words
    let loop_offset = u32::from(u16_at(data, at + 6)) as usize;
    let non_loop_length = u32_at(data, at + 8) as usize;
    (loop_offset + non_loop_length) * 4
}

/// Returns the IMA-ADPCM samples of a block that starts with its four-byte preamble.
pub(crate) fn decode_adpcm(raw: &[u8]) -> Vec<i32> {
    if raw.len() < 4 {
        return Vec::new();
    }
    let mut predictor = i16::from_le_bytes([raw[0], raw[1]]) as i32;
    let mut index = (u16::from_le_bytes([raw[2], raw[3]]) as i32).min(88);
    let mut out = Vec::with_capacity((raw.len() - 4) * 2);
    for byte in &raw[4..] {
        for nibble in [byte & 0x0F, byte >> 4] {
            let step = STEP[index as usize];
            index = (index + INDEX[nibble as usize]).clamp(0, 88);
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
                predictor -= diff;
            } else {
                predictor += diff;
            }
            predictor = predictor.clamp(-32768, 32767);
            out.push(predictor);
        }
    }
    out
}

/// Returns the samples of the waveform at offset at, scaled to the int16 range.
pub fn decode(data: &[u8], at: usize) -> Vec<i32> {
    let wave_type = data.get(at).copied().unwrap_or(0);
    let size = payload_size(data, at);
    let raw = crate::slice(data, at + 12, at + 12 + size);
    // 0 is PCM8, 1 is PCM16, the others are IMA-ADPCM
    match wave_type {
        0 => raw.iter().map(|&byte| i32::from(byte as i8) << 8).collect(),
        1 => raw.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as i32).collect(),
        _ => decode_adpcm(raw),
    }
}

/// Header of one waveform in an SWAR archive.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Swav {
    /// Offset of the waveform in the archive.
    pub offset: usize,
    /// Wave type byte.
    pub wave_type: u8,
    /// Loop flag.
    pub looping: u8,
    /// Sample rate in Hz.
    pub sample_rate: u16,
    /// Time field of the header.
    pub time: u16,
    /// Loop start, scaled by the encoding.
    pub loop_start: u32,
    /// Length, scaled by the encoding.
    pub length: u32,
}

/// Returns the little-endian u16 at an offset, or 0 when it lies past the end.
fn u16_at(data: &[u8], at: usize) -> u16 {
    match data.get(at..at + 2) {
        Some(bytes) => u16::from_le_bytes([bytes[0], bytes[1]]),
        None => 0,
    }
}

/// Returns the little-endian u32 at an offset, or 0 when it lies past the end.
fn u32_at(data: &[u8], at: usize) -> u32 {
    match data.get(at..at + 4) {
        Some(bytes) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        None => 0,
    }
}

impl Swav {
    /// Returns the header of the waveform at offset at, with loop start and length scaled by its encoding.
    pub fn parse(data: &[u8], at: usize) -> Swav {
        let wave_type = data.get(at).copied().unwrap_or(0);
        let loop_offset = u32::from(u16_at(data, at + 6));
        let non_loop_length = u32_at(data, at + 8);
        let (loop_start, length) = match wave_type {
            0 => (loop_offset.saturating_mul(4), non_loop_length.saturating_mul(4)),
            1 => (loop_offset.saturating_mul(2), non_loop_length.saturating_mul(2)),
            _ => {
                // ADPCM loop offset counts from one
                let start = if loop_offset > 0 { (loop_offset - 1).saturating_mul(8) } else { 0 };
                (start, non_loop_length.saturating_mul(8))
            }
        };
        Swav {
            offset: at,
            wave_type,
            looping: data.get(at + 1).copied().unwrap_or(0),
            sample_rate: u16_at(data, at + 2),
            time: u16_at(data, at + 4),
            loop_start,
            length,
        }
    }
}

/// Returns the waveform headers of an SWAR blob.
pub fn parse(data: &[u8]) -> Vec<Swav> {
    let count = match data.get(RECORD_COUNT..RECORD_COUNT + 4) {
        Some(bytes) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize,
        None => return Vec::new(),
    };
    let room = data.len().saturating_sub(RECORD_TABLE) / 4;
    let mut waves = Vec::with_capacity(count.min(room));
    for index in 0..count.min(room) {
        let at = u32_at(data, RECORD_TABLE + index * 4) as usize;
        waves.push(Swav::parse(data, at));
    }
    waves
}

/// A waveform header with its samples decoded.
#[derive(Debug, Clone)]
pub struct DecodedWave {
    /// Decoded samples.
    pub samples: Vec<i32>,
    /// Wave type byte.
    pub wave_type: u8,
    /// Loop flag.
    pub looping: u8,
    /// Loop start, scaled by the encoding.
    pub loop_start: u32,
    /// Length, scaled by the encoding.
    pub length: u32,
    /// Time field of the header.
    pub time: u16,
}

impl DecodedWave {
    /// Returns the waveform at offset at with its samples decoded.
    pub fn parse(data: &[u8], at: usize) -> DecodedWave {
        let header = Swav::parse(data, at);
        DecodedWave {
            samples: decode(data, at),
            wave_type: header.wave_type,
            looping: header.looping,
            loop_start: header.loop_start,
            length: header.length,
            time: header.time,
        }
    }
}

/// Returns every waveform of an SWAR archive, decoded.
pub fn parse_decoded(data: &[u8]) -> Vec<DecodedWave> {
    parse(data).iter().map(|wave| DecodedWave::parse(data, wave.offset)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn swar_bytes() -> Vec<u8> {
        let mut data = vec![0u8; 0x80];
        data[RECORD_COUNT..RECORD_COUNT + 4].copy_from_slice(&2u32.to_le_bytes());
        data[RECORD_TABLE..RECORD_TABLE + 4].copy_from_slice(&0x60u32.to_le_bytes());
        data[RECORD_TABLE + 4..RECORD_TABLE + 8].copy_from_slice(&0x70u32.to_le_bytes());

        data[0x60] = 0;
        data[0x61] = 1;
        data[0x62..0x64].copy_from_slice(&8000u16.to_le_bytes());
        data[0x64..0x66].copy_from_slice(&100u16.to_le_bytes());
        data[0x66..0x68].copy_from_slice(&4u16.to_le_bytes());
        data[0x68..0x6C].copy_from_slice(&8u32.to_le_bytes());

        data[0x70] = 2;
        data[0x72..0x74].copy_from_slice(&32728u16.to_le_bytes());
        data[0x76..0x78].copy_from_slice(&3u16.to_le_bytes());
        data[0x78..0x7C].copy_from_slice(&5u32.to_le_bytes());
        data
    }

    #[test]
    fn headers_are_read_per_wave() {
        let waves = parse(&swar_bytes());
        assert_eq!(waves.len(), 2);
        assert_eq!(waves[0].wave_type, 0);
        assert!(waves[0].looping == 1);
        assert_eq!(waves[0].sample_rate, 8000);
        assert_eq!(waves[0].time, 100);
        assert_eq!(waves[1].wave_type, 2);
        assert_eq!(waves[1].sample_rate, 32728);
    }

    #[test]
    fn spans_scale_with_the_encoding() {
        let waves = parse(&swar_bytes());
        assert_eq!(waves[0].loop_start, 16);
        assert_eq!(waves[0].length, 32);
        assert_eq!(waves[1].loop_start, 16);
        assert_eq!(waves[1].length, 40);
    }
}
