//! STRM streamed audio: its header and its per-channel blocks.

use super::swar;
use crate::pytext::{repr_bytes, unpack_short};

/// Offset of the HEAD block.
const HEAD_OFF: usize = 0x10;
/// Offset of the stream fields inside the HEAD block.
const FIELDS_OFF: usize = 0x18;
/// Data offset the header must declare.
const DATA_START: usize = 0x68;
/// Bytes of the IMA-ADPCM preamble at the start of a block.
const ADPCM_PREAMBLE: usize = 4;

/// Wave type of 8-bit PCM.
pub const WAVE_PCM8: u8 = 0;
/// Wave type of 16-bit PCM.
pub const WAVE_PCM16: u8 = 1;
/// Wave type of IMA-ADPCM.
pub const WAVE_ADPCM: u8 = 2;

/// A parsed STRM stream, its header fields and blocks.
#[derive(Debug, Clone)]
pub struct Strm {
    /// Wave type byte.
    pub wave_type: u8,
    /// Loop flag.
    pub looping: bool,
    /// Channel count.
    pub channels: usize,
    /// Sample rate in Hz.
    pub sample_rate: u16,
    /// Time field of the header.
    pub time: u16,
    /// First sample of the loop.
    pub loop_start: u32,
    /// Sample count per channel.
    pub num_samples: u32,
    /// Block count per channel.
    pub num_blocks: u32,
    /// Size of each block but the last, in bytes.
    pub block_size: u32,
    /// Samples in each block but the last.
    pub block_samples: u32,
    /// Size of the last block, in bytes.
    pub last_block_size: u32,
    /// Samples in the last block.
    pub last_block_samples: u32,
    blocks: Vec<Vec<Vec<u8>>>,
}

/// Returns the little-endian u32 at an offset, or 0 when it lies past the end.
fn u32_at(data: &[u8], at: usize) -> u32 {
    match data.get(at..at + 4) {
        Some(bytes) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
        None => 0,
    }
}

impl Strm {
    /// Returns the stream parsed from its header and blocks, or the error text when they are malformed.
    pub fn parse(data: &[u8]) -> Result<Strm, String> {
        if data.get(0..4) != Some(b"STRM") {
            let magic = &data[..data.len().min(4)];
            return Err(format!("not a STRM file (magic {})", repr_bytes(magic)));
        }
        if data.get(HEAD_OFF..HEAD_OFF + 4) != Some(b"HEAD") {
            return Err("missing STRM HEAD block".to_string());
        }
        if let Some(text) = unpack_short(data.len(), HEAD_OFF + 4, 4) {
            return Err(text);
        }
        let head_size = u32_at(data, HEAD_OFF + 4) as usize;
        if let Some(text) = unpack_short(data.len(), FIELDS_OFF, 40) {
            return Err(text);
        }
        let fields = &data[FIELDS_OFF..FIELDS_OFF + 40];
        let wave_type = fields[0];
        let looping = fields[1] != 0;
        let channels = fields[2] as usize;
        let sample_rate = u16::from_le_bytes([fields[4], fields[5]]);
        let time = u16::from_le_bytes([fields[6], fields[7]]);
        let loop_start = u32::from_le_bytes([fields[8], fields[9], fields[10], fields[11]]);
        let num_samples = u32::from_le_bytes([fields[12], fields[13], fields[14], fields[15]]);
        let data_offset = u32::from_le_bytes([fields[16], fields[17], fields[18], fields[19]]);
        if data_offset as usize != DATA_START {
            return Err(format!("unexpected STRM data offset {data_offset:#x}"));
        }
        let num_blocks = u32_at(data, FIELDS_OFF + 20);
        let block_size = u32_at(data, FIELDS_OFF + 24);
        let block_samples = u32_at(data, FIELDS_OFF + 28);
        let last_block_size = u32_at(data, FIELDS_OFF + 32);
        let last_block_samples = u32_at(data, FIELDS_OFF + 36);

        let body = HEAD_OFF + head_size;
        if data.get(body..body + 4) != Some(b"DATA") {
            return Err("missing STRM DATA block".to_string());
        }
        if let Some(text) = unpack_short(data.len(), body + 4, 4) {
            return Err(text);
        }
        let size = u32_at(data, body + 4) as usize;
        let raw = crate::slice(data, body + 8, body + size);

        let one_block = num_blocks == 1 && wave_type == WAVE_ADPCM;
        let mut blocks = vec![Vec::new(); channels];
        let mut position = 0usize;
        for index in 0..num_blocks as usize {
            let mut length = if index + 1 == num_blocks as usize { last_block_size } else { block_size } as usize;
            if one_block {
                // a single ADPCM block: its size excludes the preamble
                length += ADPCM_PREAMBLE;
            }
            for channel in 0..channels {
                let slice = crate::slice(raw, position, position + length).to_vec();
                blocks[channel].push(slice);
                position += length;
            }
            // blocks are padded to four bytes
            position += (4 - position % 4) % 4;
        }

        Ok(Strm {
            wave_type,
            looping,
            channels,
            sample_rate,
            time,
            loop_start,
            num_samples,
            num_blocks,
            block_size,
            block_samples,
            last_block_size,
            last_block_samples,
            blocks,
        })
    }

    /// Returns the wave type the decoder cannot read, when decoding would reach it.
    pub fn unsupported_codec(&self) -> Option<u8> {
        let known = matches!(self.wave_type, WAVE_PCM8 | WAVE_PCM16 | WAVE_ADPCM);
        let decodes = self.channels > 0 && self.num_blocks > 0 && self.num_samples > 0;
        (!known && decodes).then_some(self.wave_type)
    }

    /// Returns the codec name shown by the metadata views.
    pub fn codec_name(&self) -> String {
        match self.wave_type {
            WAVE_PCM8 => "PCM8".to_string(),
            WAVE_PCM16 => "PCM16".to_string(),
            WAVE_ADPCM => "IMA-ADPCM".to_string(),
            other => format!("{other:#x}"),
        }
    }

    /// Returns the loop points in samples, or None when the stream does not loop.
    pub fn loop_points(&self) -> Option<(u32, u32)> {
        if self.looping {
            Some((self.loop_start, self.num_samples))
        } else {
            None
        }
    }

    /// Returns the samples of one channel, cut or padded to the sample count.
    fn decode_channel(&self, channel: usize) -> Vec<i16> {
        let mut out: Vec<i16> = Vec::with_capacity(self.num_samples as usize);
        for block in &self.blocks[channel] {
            if out.len() >= self.num_samples as usize {
                break;
            }
            match self.wave_type {
                WAVE_PCM8 => out.extend(block.iter().map(|&byte| (byte as i8 as i16) << 8)),
                WAVE_PCM16 => out.extend(block.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]]))),
                _ => {
                    let decoded = swar::decode_adpcm(block);
                    out.extend(decoded.iter().map(|&value| value.clamp(-32768, 32767) as i16));
                }
            }
        }
        out.resize(self.num_samples as usize, 0);
        out.truncate(self.num_samples as usize);
        out
    }

    /// Returns the interleaved samples with the stream's own channel count.
    pub fn decode(&self) -> Vec<i16> {
        let channels: Vec<Vec<i16>> = (0..self.channels).map(|c| self.decode_channel(c)).collect();
        let frames = self.num_samples as usize;
        let mut out = Vec::with_capacity(frames * self.channels);
        for frame in 0..frames {
            for channel in &channels {
                out.push(channel.get(frame).copied().unwrap_or(0));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pcm8_stream() -> Vec<u8> {
        let mut data = vec![0u8; DATA_START + 8 + 4];
        data[0..4].copy_from_slice(b"STRM");
        data[HEAD_OFF..HEAD_OFF + 4].copy_from_slice(b"HEAD");
        data[HEAD_OFF + 4..HEAD_OFF + 8].copy_from_slice(&0x58u32.to_le_bytes());
        data[FIELDS_OFF] = WAVE_PCM8;
        data[FIELDS_OFF + 2] = 1;
        data[FIELDS_OFF + 4..FIELDS_OFF + 6].copy_from_slice(&8000u16.to_le_bytes());
        data[FIELDS_OFF + 12..FIELDS_OFF + 16].copy_from_slice(&4u32.to_le_bytes());
        data[FIELDS_OFF + 16..FIELDS_OFF + 20].copy_from_slice(&(DATA_START as u32).to_le_bytes());
        data[FIELDS_OFF + 20..FIELDS_OFF + 24].copy_from_slice(&1u32.to_le_bytes());
        data[FIELDS_OFF + 24..FIELDS_OFF + 28].copy_from_slice(&4u32.to_le_bytes());
        data[FIELDS_OFF + 28..FIELDS_OFF + 32].copy_from_slice(&4u32.to_le_bytes());
        data[FIELDS_OFF + 32..FIELDS_OFF + 36].copy_from_slice(&4u32.to_le_bytes());
        data[FIELDS_OFF + 36..FIELDS_OFF + 40].copy_from_slice(&4u32.to_le_bytes());
        let body = HEAD_OFF + 0x58;
        data[body..body + 4].copy_from_slice(b"DATA");
        data[body + 4..body + 8].copy_from_slice(&12u32.to_le_bytes());
        data[body + 8..body + 12].copy_from_slice(&[0x10, 0xF0, 0x00, 0x7F]);
        data
    }

    #[test]
    fn header_fields_are_read() {
        let stream = Strm::parse(&pcm8_stream()).unwrap();
        assert_eq!(stream.wave_type, WAVE_PCM8);
        assert_eq!(stream.channels, 1);
        assert_eq!(stream.sample_rate, 8000);
        assert_eq!(stream.num_samples, 4);
        assert_eq!(stream.loop_points(), None);
    }

    #[test]
    fn pcm8_samples_are_scaled() {
        let stream = Strm::parse(&pcm8_stream()).unwrap();
        let samples = stream.decode();
        assert_eq!(samples.len(), 4);
        assert_eq!(samples[0], 0x1000);
        assert_eq!(samples[1], -0x1000);
    }

    #[test]
    fn a_wrong_magic_is_refused() {
        assert_eq!(Strm::parse(b"nope").unwrap_err(), "not a STRM file (magic b'nope')");
    }

    #[test]
    fn a_short_header_names_the_read() {
        let mut data = pcm8_stream();
        data.truncate(0x20);
        assert_eq!(
            Strm::parse(&data).unwrap_err(),
            "unpack_from requires a buffer of at least 64 bytes for unpacking 40 bytes at offset 24 (actual buffer size is 32)"
        );
    }

    #[test]
    fn an_unknown_codec_fails_only_when_samples_are_decoded() {
        let mut data = pcm8_stream();
        data[FIELDS_OFF] = 3;
        let stream = Strm::parse(&data).unwrap();
        assert_eq!(stream.unsupported_codec(), Some(3));
        assert_eq!(Strm::parse(&pcm8_stream()).unwrap().unsupported_codec(), None);
    }
}
