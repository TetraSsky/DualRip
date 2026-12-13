//! SADL streamed audio: Procyon ADPCM frames decoded to 16-bit samples.

use super::Error;

/// Bytes per ADPCM frame, each decoding to 30 samples.
const BLOCK: usize = 0x10;

/// Predictor coefficient pairs, indexed by the high nibble of the frame header.
#[rustfmt::skip]
const COEFFICIENTS: [(i64, i64); 16] = [
    (0, 0), (60, 0), (115, -52), (98, -55), (122, -60),
    (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0), (0, 0),
];

/// Parsed SADL header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stream {
    pub loop_flag: u8,
    pub channels: u8,
    pub codec: u8,
    pub sample_rate: u32,
    pub data_size: u32,
    pub start_offset: u32,
    pub loop_start_byte: u32,
    pub body_size: u32,
}

/// Integer division truncating toward zero.
fn cdiv(a: i64, b: i64) -> i64 {
    a / b
}

/// Clamps a value to the signed 16-bit range.
fn clamp16(value: i64) -> i64 {
    value.clamp(-32768, 32767)
}

/// Returns the signed value of the low nibble of a byte.
fn s4_low(byte: u8) -> i64 {
    let value = byte & 0x0F;
    ((value & 7) as i64) - ((value & 8) as i64)
}

/// Returns the signed value of the high nibble of a byte.
fn s4_high(byte: u8) -> i64 {
    let value = (byte >> 4) & 0x0F;
    ((value & 7) as i64) - ((value & 8) as i64)
}

impl Stream {
    /// Returns the codec name the metadata views show.
    pub fn codec_name(&self) -> String {
        match self.codec {
            0xB0 => "Procyon".to_string(),
            0x70 | 0x00 => "IMA".to_string(),
            other => format!("{other:#x}"),
        }
    }

    /// Returns the header fields of a SADL stream, or an error when the data is not one or is truncated.
    pub fn parse(data: &[u8]) -> Result<Stream, Error> {
        if data.get(0..4) != Some(b"sadl") {
            return Err(Error::NotSadl);
        }
        let flags = *data.get(0x33).ok_or(Error::Truncated)?;
        let start_offset = read_u32(data, 0x48)?;
        let data_size = read_u32(data, 0x40)?;
        Ok(Stream {
            loop_flag: *data.get(0x31).ok_or(Error::Truncated)?,
            channels: *data.get(0x32).ok_or(Error::Truncated)?,
            codec: flags & 0xF0,
            sample_rate: if flags & 0x06 == 0x04 { 32728 } else { 16364 },
            data_size,
            start_offset,
            loop_start_byte: read_u32(data, 0x54)?,
            body_size: data_size.wrapping_sub(start_offset),
        })
    }

    /// Returns the frames of one channel in the body.
    pub fn frames_per_channel(&self) -> u32 {
        let channels = self.channels.max(1) as u32;
        self.body_size / channels / BLOCK as u32
    }

    /// Returns the duration in samples of one channel.
    pub fn num_samples(&self) -> u32 {
        self.frames_per_channel() * 30
    }

    /// Returns the loop points in per-channel samples, or None when the stream does not loop.
    pub fn loop_points(&self) -> Option<(u32, u32)> {
        if self.loop_flag == 0 {
            return None;
        }
        let channels = self.channels.max(1) as u32;
        let start = (self.loop_start_byte.wrapping_sub(self.start_offset)) / channels / BLOCK as u32 * 30;
        Some((start, self.num_samples()))
    }
}

/// Reads a little-endian u32 at offset at, or a truncation error when out of range.
fn read_u32(data: &[u8], at: usize) -> Result<u32, Error> {
    let bytes = data.get(at..at + 4).ok_or(Error::Truncated)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Decodes one channel's samples, in frame order for that channel.
fn decode_channel(body: &[u8], channel: usize, channels: usize) -> Vec<i16> {
    let frames = body.len() / BLOCK;
    let mut out = Vec::with_capacity(frames / channels.max(1) * 30);
    let (mut hist1, mut hist2) = (0i64, 0i64);
    let mut frame_index = channel;
    while frame_index < frames {
        let frame = &body[frame_index * BLOCK..frame_index * BLOCK + BLOCK];
        let header = frame[0x0F] ^ 0x80;
        let scale = 12i64 - i64::from(header & 0x0F);
        let index = usize::from((header >> 4) & 0x0F);
        let (coef1, coef2) = COEFFICIENTS[index];
        for i in 0..30 {
            let nibble = frame[i / 2] ^ 0x80;
            let mut s = if i & 1 == 1 { s4_high(nibble) } else { s4_low(nibble) };
            s <<= 12;
            s = if scale < 0 { s << (-scale) } else { s >> scale };
            s = cdiv(hist1 * coef1 + hist2 * coef2 + 32, 64) + s * 64;
            hist2 = hist1;
            hist1 = s;
            out.push(cdiv(clamp16(cdiv(s + 32, 64)), 64) as i16 * 64);
        }
        frame_index += channels.max(1);
    }
    out
}

/// Decodes a SADL stream to its rate, interleaved samples and loop points.
pub fn decode(data: &[u8]) -> Result<(u32, Vec<i16>, Option<(u32, u32)>), Error> {
    let stream = Stream::parse(data)?;
    if stream.codec != 0xB0 {
        return Err(Error::UnsupportedCodec(stream.codec));
    }
    let start = stream.start_offset as usize;
    let end = (stream.start_offset + stream.body_size) as usize;
    let body = data.get(start..end.min(data.len())).unwrap_or(&[]);
    let channels = stream.channels.max(1) as usize;
    let decoded: Vec<Vec<i16>> = (0..channels).map(|c| decode_channel(body, c, channels)).collect();
    let (left, right) = if channels == 1 { (&decoded[0], &decoded[0]) } else { (&decoded[0], &decoded[1]) };
    let frames = left.len().min(right.len());
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        out.push(left[i]);
        out.push(right[i]);
    }
    Ok((stream.sample_rate, out, stream.loop_points()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream_bytes(body: &[u8], channels: u8, flags: u8, loop_flag: u8) -> Vec<u8> {
        let start = 0x58usize;
        let mut data = vec![0u8; start];
        data[0..4].copy_from_slice(b"sadl");
        data[0x31] = loop_flag;
        data[0x32] = channels;
        data[0x33] = flags;
        data[0x40..0x44].copy_from_slice(&(start as u32 + body.len() as u32).to_le_bytes());
        data[0x48..0x4C].copy_from_slice(&(start as u32).to_le_bytes());
        data[0x54..0x58].copy_from_slice(&(start as u32 + 16).to_le_bytes());
        data.extend_from_slice(body);
        data
    }

    #[test]
    fn rejects_a_file_without_the_magic() {
        assert_eq!(Stream::parse(b"nope").unwrap_err(), Error::NotSadl);
    }

    #[test]
    fn header_fields_follow_the_flag_bits() {
        let data = stream_bytes(&[0u8; 16], 1, 0xB4, 0);
        let stream = Stream::parse(&data).unwrap();
        assert_eq!(stream.codec, 0xB0);
        assert_eq!(stream.channels, 1);
        assert_eq!(stream.sample_rate, 32728);
        assert_eq!(stream.body_size, 16);
        assert_eq!(stream.frames_per_channel(), 1);
        assert_eq!(stream.num_samples(), 30);
        assert_eq!(stream.loop_points(), None);
    }

    #[test]
    fn a_16364_hz_stream_is_flagged_by_bit_two() {
        let data = stream_bytes(&[0u8; 16], 1, 0xB0, 0);
        assert_eq!(Stream::parse(&data).unwrap().sample_rate, 16364);
    }

    #[test]
    fn loop_points_are_measured_from_the_body_start() {
        let data = stream_bytes(&[0u8; 32], 1, 0xB4, 1);
        let stream = Stream::parse(&data).unwrap();
        assert_eq!(stream.loop_points(), Some((30, 60)));
    }

    #[test]
    fn a_second_channel_is_deinterleaved_by_frame() {
        let mut body = vec![0u8; 32];
        body[15] = 0x80;
        body[31] = 0x80;
        let data = stream_bytes(&body, 2, 0xB4, 0);
        let stream = Stream::parse(&data).unwrap();
        assert_eq!(stream.frames_per_channel(), 1);
        let (_rate, samples, _loop) = decode(&data).unwrap();
        assert_eq!(samples.len(), 60);
    }

    #[test]
    fn another_codec_is_refused() {
        let data = stream_bytes(&[0u8; 16], 1, 0x74, 0);
        assert!(matches!(decode(&data), Err(Error::UnsupportedCodec(0x70))));
    }

    #[rustfmt::skip]
    const REFERENCE_SAMPLES: [i16; 60] = [
        3072, -7104, 7168, -3008, -5056, 1024, -960, 5120, 4096, -6080, -8128, -1984, -4032, 2048,
        0, 6144, 1024, -7104, 2048, -6080, 3072, -5056, 4096, -4032, 5120, -3008, 6144, -1984, 7168,
        -960, 0, 0, 0, -192, 64, -192, 64, -192, 128, -192, 128, -192, 192, -192, 192, -192, -192,
        -192, -192, -192, -128, -192, -128, -192, -64, -192, -64, -192, 0, -192,
    ];

    #[rustfmt::skip]
    const TWO_FRAMES: [u8; 32] = [
        0x13, 0x57, 0x9B, 0xDF, 0x24, 0x68, 0xAC, 0xE0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77,
        0x2A, 0x8F, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
        0x0E, 0x35,
    ];

    #[test]
    fn decoded_samples_match_the_reference() {
        let data = stream_bytes(&TWO_FRAMES, 1, 0xB4, 0);
        let (_rate, samples, _loop) = decode(&data).unwrap();
        let left: Vec<i16> = samples.iter().step_by(2).copied().collect();
        assert_eq!(left, REFERENCE_SAMPLES.to_vec());
    }
}
