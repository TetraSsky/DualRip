//! 3DS MADP streams (.mca): header, per-channel DSP-ADPCM coefficients and interleaved sample data.

use crate::ctr::cstm::{DspChannelInfo, StreamInfo, CODEC_DSP_ADPCM};
use crate::dse::Error;

/// Bytes taken by the parameters of one channel.
const CHANNEL_SPACING: usize = 0x30;
/// Bytes taken by one entry of the seek table before the coefficients.
const CUE_SIZE: usize = 0x14;

/// Returns the little-endian u16 at offset.
fn u16_at(data: &[u8], offset: usize) -> Result<u16, Error> {
    let bytes = data.get(offset..offset + 2).ok_or(Error::Truncated)?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Returns the little-endian u32 at offset.
fn u32_at(data: &[u8], offset: usize) -> Result<u32, Error> {
    let bytes = data.get(offset..offset + 4).ok_or(Error::Truncated)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Returns the stream info of a MADP file, laid out as interleaved blocks so the CSTM decoder reads it.
pub fn parse_info(data: &[u8]) -> Result<StreamInfo, Error> {
    if data.get(0..4) != Some(b"MADP") {
        return Err(Error::NotCtr);
    }
    let version = u16_at(data, 0x04)?;
    let channels = usize::from(u16_at(data, 0x08)?);
    let interleave = usize::from(u16_at(data, 0x0A)?);
    let num_samples = u32_at(data, 0x0C)?;
    let sample_rate = u32_at(data, 0x10)?;
    let loop_start = u32_at(data, 0x14)?;
    let loop_end = u32_at(data, 0x18)?.min(num_samples);
    let stream_size = u32_at(data, 0x20)? as usize;
    let head_size = match version {
        3 => data.len().checked_sub(stream_size).ok_or(Error::Truncated)?,
        _ => u32_at(data, 0x1C)? as usize,
    };
    let cues = if version >= 4 { usize::from(u16_at(data, 0x28)?) } else { 0 };
    let coefs_start = head_size.checked_sub(CHANNEL_SPACING * channels).ok_or(Error::Truncated)?;
    let stream_offset = match version {
        3 => head_size,
        4 => data.len().checked_sub(stream_size).ok_or(Error::Truncated)?,
        5 => u32_at(data, coefs_start.checked_sub(4).ok_or(Error::Truncated)?)? as usize,
        other => return Err(Error::Text(format!("unsupported MADP version {other}"))),
    };
    if channels == 0 || interleave == 0 || interleave % 8 != 0 {
        return Err(Error::Truncated);
    }
    let mut channel_info = Vec::with_capacity(channels);
    for channel in 0..channels {
        let at = coefs_start + cues * CUE_SIZE + channel * CHANNEL_SPACING;
        let mut info = DspChannelInfo::default();
        for (index, slot) in info.coefs.iter_mut().enumerate() {
            *slot = u16_at(data, at + index * 2)? as i16;
        }
        channel_info.push(Some(info));
    }
    let looping = loop_end > 0;
    // playback jumps back at the loop end, so the samples after it are never heard
    let sample_count = if looping { loop_end } else { num_samples };
    let frame = (interleave * channels) as u32;
    let block_samples = (interleave / 8 * 14) as u32;
    Ok(StreamInfo {
        codec: CODEC_DSP_ADPCM,
        loop_flag: u8::from(looping),
        num_channels: channels as u8,
        sample_rate,
        loop_start,
        sample_count,
        num_blocks: (stream_size as u32).div_ceil(frame),
        block_size: interleave as u32,
        block_samples,
        last_block_size: interleave as u32,
        last_block_samples: block_samples,
        last_block_padded: interleave as u32,
        sample_data_off: stream_offset,
        channels: channel_info,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns a version 5 stereo header with one seek entry and two silent blocks.
    fn sample_file() -> Vec<u8> {
        let head = 0x30 + 2 * CHANNEL_SPACING;
        let data_at = 0xC0usize;
        let mut data = vec![0u8; data_at + 0x200];
        data[0..4].copy_from_slice(b"MADP");
        data[0x04..0x06].copy_from_slice(&5u16.to_le_bytes());
        data[0x08..0x0A].copy_from_slice(&2u16.to_le_bytes());
        data[0x0A..0x0C].copy_from_slice(&0x100u16.to_le_bytes());
        for (at, value) in [(0x0C, 448u32), (0x10, 32728), (0x14, 14), (0x18, 420), (0x1C, head as u32), (0x20, 0x200)] {
            data[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        data[0x28..0x2A].copy_from_slice(&1u16.to_le_bytes());
        data[0x2C..0x30].copy_from_slice(&(data_at as u32).to_le_bytes());
        data[0x30 + CUE_SIZE..0x32 + CUE_SIZE].copy_from_slice(&1234i16.to_le_bytes());
        data[0x30 + CUE_SIZE + CHANNEL_SPACING..0x32 + CUE_SIZE + CHANNEL_SPACING].copy_from_slice(&(-55i16).to_le_bytes());
        data
    }

    #[test]
    fn a_version_5_header_reads_its_layout() {
        let info = parse_info(&sample_file()).expect("parsed");
        assert_eq!((info.num_channels, info.sample_rate, info.loop_flag, info.loop_start, info.sample_count), (2, 32728, 1, 14, 420));
        assert_eq!((info.sample_data_off, info.num_blocks, info.block_size, info.block_samples), (0xC0, 1, 0x100, 448));
        assert_eq!(info.channels[0].as_ref().unwrap().coefs[0], 1234);
        assert_eq!(info.channels[1].as_ref().unwrap().coefs[0], -55);
    }

    #[test]
    fn a_stream_without_loop_keeps_every_sample() {
        let mut data = sample_file();
        data[0x18..0x1C].copy_from_slice(&0u32.to_le_bytes());
        let info = parse_info(&data).expect("parsed");
        assert_eq!((info.loop_flag, info.sample_count), (0, 448));
    }

    #[test]
    fn interleaved_blocks_decode_per_channel() {
        let (info, channels) = crate::ctr::cstm::decode_stream(&sample_file()).expect("decoded");
        assert_eq!(info.sample_count, 420);
        assert_eq!(channels.len(), 2);
        assert!(channels.iter().all(|channel| channel.len() == 420 && channel.iter().all(|&value| value == 0)));
    }

    #[test]
    fn a_file_that_is_not_madp_is_refused() {
        let mut data = sample_file();
        data[0] = b'X';
        assert!(parse_info(&data).is_err());
    }
}
