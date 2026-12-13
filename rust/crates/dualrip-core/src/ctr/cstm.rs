//! 3DS CSTM streams: stream info, DSP-ADPCM decoding and per-block channel data.

use crate::dse::Error;

/// Section identifier of the INFO block.
const SECTION_INFO: u16 = 0x4000;
/// Section identifier of the sample data.
const SECTION_DATA: u16 = 0x4002;

/// Reference type of the DSP-ADPCM parameters of a channel.
const REF_DSP_ADPCM_INFO: u16 = 0x0300;
/// Reference type of the sample data location.
const REF_SAMPLE_DATA: u16 = 0x1F00;

/// Codec id of 8-bit PCM.
pub const CODEC_PCM8: u8 = 0;
/// Codec id of 16-bit PCM.
pub const CODEC_PCM16: u8 = 1;
/// Codec id of DSP-ADPCM.
pub const CODEC_DSP_ADPCM: u8 = 2;
/// Codec id of IMA-ADPCM.
pub const CODEC_IMA_ADPCM: u8 = 3;

/// DSP-ADPCM parameters of one channel.
#[derive(Debug, Clone, Default)]
pub struct DspChannelInfo {
    pub coefs: [i16; 16],
    pub pred_scale: u16,
    pub hist1: i16,
    pub hist2: i16,
    pub loop_pred_scale: u16,
    pub loop_hist1: i16,
    pub loop_hist2: i16,
}

/// The INFO block of a CSTM file.
#[derive(Debug, Clone, Default)]
pub struct StreamInfo {
    pub codec: u8,
    pub loop_flag: u8,
    pub num_channels: u8,
    pub sample_rate: u32,
    pub loop_start: u32,
    pub sample_count: u32,
    pub num_blocks: u32,
    pub block_size: u32,
    pub block_samples: u32,
    pub last_block_size: u32,
    pub last_block_samples: u32,
    pub last_block_padded: u32,
    pub sample_data_off: usize,
    pub channels: Vec<Option<DspChannelInfo>>,
}

impl StreamInfo {
    /// Returns the duration in seconds, from the sample count and the rate.
    pub fn seconds(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            f64::from(self.sample_count) / f64::from(self.sample_rate)
        }
    }
}

/// Returns the stream info from the INFO block of a CSTM file.
pub fn parse_info(data: &[u8]) -> Result<StreamInfo, Error> {
    if data.get(0..4) != Some(b"CSTM") {
        return Err(Error::NotCtr);
    }
    let bom = crate::ctr::csar::u16_at(data, 0x04).ok_or(Error::Truncated)?;
    if bom != 0xFEFF {
        return Err(Error::NotCtr);
    }
    let sections = crate::ctr::csar::sections(data)?;
    let find = |id: u16| sections.iter().find(|(section, _, _)| *section == id).map(|(_, offset, _)| *offset);
    let info_off = find(SECTION_INFO).ok_or(Error::Truncated)?;
    let data_off = find(SECTION_DATA).ok_or(Error::Truncated)?;
    if data.get(info_off..info_off + 4) != Some(b"INFO") {
        return Err(Error::Truncated);
    }
    let base = info_off + 0x08;
    let mut refs = [0i32; 3];
    for (index, slot) in refs.iter_mut().enumerate() {
        let (_, offset) = crate::ctr::csar::read_ref(data, base + index * 8).ok_or(Error::Truncated)?;
        *slot = offset;
    }
    let stream_ref = refs[0];
    let channel_ref = refs[2];
    let si = (base as i64 + i64::from(stream_ref)) as usize;

    let byte = |at: usize| -> Result<u8, Error> { data.get(at).copied().ok_or(Error::Truncated) };
    let word = |at: usize| -> Result<u32, Error> { crate::ctr::csar::u32_at(data, at).ok_or(Error::Truncated) };
    let mut info = StreamInfo {
        codec: byte(si)?,
        loop_flag: byte(si + 1)?,
        num_channels: byte(si + 2)?,
        sample_rate: word(si + 4)?,
        loop_start: word(si + 8)?,
        sample_count: word(si + 12)?,
        num_blocks: word(si + 16)?,
        block_size: word(si + 20)?,
        block_samples: word(si + 24)?,
        last_block_size: word(si + 28)?,
        last_block_samples: word(si + 32)?,
        last_block_padded: word(si + 36)?,
        ..StreamInfo::default()
    };
    let (reference, offset) = crate::ctr::csar::read_ref(data, si + 0x30).ok_or(Error::Truncated)?;
    if reference != REF_SAMPLE_DATA {
        return Err(Error::Truncated);
    }
    info.sample_data_off = data_off + 8 + offset.max(0) as usize;

    if channel_ref >= 0 {
        let table = (base as i64 + i64::from(channel_ref)) as usize;
        let count = word(table)? as usize;
        for index in 0..count {
            let (_, channel_offset) = crate::ctr::csar::read_ref(data, table + 4 + index * 8).ok_or(Error::Truncated)?;
            let channel = (table as i64 + i64::from(channel_offset)) as usize;
            let (reference, offset) = crate::ctr::csar::read_ref(data, channel).ok_or(Error::Truncated)?;
            if info.codec == CODEC_DSP_ADPCM {
                if reference != REF_DSP_ADPCM_INFO {
                    return Err(Error::Truncated);
                }
                info.channels.push(Some(parse_dsp_channel(data, (channel as i64 + i64::from(offset)) as usize)?));
            } else {
                info.channels.push(None);
            }
        }
    }
    Ok(info)
}

/// Reads the DSP-ADPCM parameters of the channel at offset off.
fn parse_dsp_channel(data: &[u8], off: usize) -> Result<DspChannelInfo, Error> {
    let mut info = DspChannelInfo::default();
    for (index, slot) in info.coefs.iter_mut().enumerate() {
        let bytes = data.get(off + index * 2..off + index * 2 + 2).ok_or(Error::Truncated)?;
        *slot = i16::from_le_bytes([bytes[0], bytes[1]]);
    }
    let at = off + 0x20;
    let bytes = data.get(at..at + 0x0E).ok_or(Error::Truncated)?;
    let read_i16 = |index: usize| i16::from_le_bytes([bytes[index], bytes[index + 1]]);
    info.pred_scale = u16::from_le_bytes([bytes[0], bytes[1]]);
    info.hist1 = read_i16(2);
    info.hist2 = read_i16(4);
    info.loop_pred_scale = u16::from_le_bytes([bytes[6], bytes[7]]);
    info.loop_hist1 = read_i16(8);
    info.loop_hist2 = read_i16(10);
    Ok(info)
}

/// Decodes up to count samples from DSP-ADPCM frames, each a header byte and up to seven data bytes.
pub fn decode_dsp_adpcm(raw: &[u8], coefs: &[i16; 16], hist1: i16, hist2: i16, count: usize) -> Vec<i16> {
    let mut out = Vec::with_capacity(count);
    let mut position = 0usize;
    let mut hist1 = i32::from(hist1);
    let mut hist2 = i32::from(hist2);
    while out.len() < count {
        let Some(&header) = raw.get(position) else { break };
        position += 1;
        let scale = 1i32 << (header & 0x0F);
        let index = ((header >> 4) as usize) * 2;
        let c1 = i32::from(coefs.get(index).copied().unwrap_or(0));
        let c2 = i32::from(coefs.get(index + 1).copied().unwrap_or(0));
        let frame = (count - out.len()).min(14);
        let take = (frame + 1) / 2;
        for &byte in crate::ctr::csar::slice(raw, position, position + take) {
            for nibble in [byte >> 4, byte & 0x0F] {
                if out.len() >= count {
                    break;
                }
                let nibble = if nibble >= 8 { i32::from(nibble) - 16 } else { i32::from(nibble) };
                let value = ((nibble * scale * 2048) + 1024 + c1 * hist1 + c2 * hist2) >> 11;
                let sample = value.clamp(-32768, 32767) as i16;
                out.push(sample);
                hist2 = hist1;
                hist1 = i32::from(sample);
            }
        }
        position += take;
    }
    out
}

/// Returns the stream info of a CSTM or MADP file, chosen by its magic.
pub fn parse_stream(data: &[u8]) -> Result<StreamInfo, Error> {
    if data.starts_with(b"MADP") {
        crate::ctr::mca::parse_info(data)
    } else {
        parse_info(data)
    }
}

/// Decodes a CSTM or MADP file to its stream info and one sample column per channel.
pub fn decode_stream(data: &[u8]) -> Result<(StreamInfo, Vec<Vec<i16>>), Error> {
    decode_blocks(data, parse_stream(data)?)
}

/// Decodes the interleaved blocks a stream info describes to one sample column per channel.
fn decode_blocks(data: &[u8], info: StreamInfo) -> Result<(StreamInfo, Vec<Vec<i16>>), Error> {
    let channels = info.num_channels as usize;
    let mut out: Vec<Vec<i16>> = vec![Vec::new(); channels];
    if info.codec == CODEC_IMA_ADPCM {
        return Err(Error::Truncated);
    }
    let mut history: Vec<(i16, i16)> = info
        .channels
        .iter()
        .map(|channel| match channel {
            Some(channel) => (channel.hist1, channel.hist2),
            None => (0, 0),
        })
        .collect();
    let mut position = info.sample_data_off;
    let mut remaining = info.sample_count;
    for block in 0..info.num_blocks {
        let last = block == info.num_blocks - 1;
        let block_size = if last { info.last_block_size } else { info.block_size } as usize;
        let padded = if last { info.last_block_padded } else { info.block_size } as usize;
        let samples = (info.block_samples.min(remaining)) as usize;
        for channel in 0..channels {
            let raw = crate::ctr::csar::slice(data, position, position + block_size);
            match info.codec {
                CODEC_DSP_ADPCM => {
                    let (h1, h2) = history[channel];
                    let coefs = info.channels[channel].as_ref().map(|c| c.coefs).unwrap_or([0; 16]);
                    let decoded = decode_dsp_adpcm(raw, &coefs, h1, h2, samples);
                    if let Some(&last_sample) = decoded.last() {
                        let previous = if decoded.len() > 1 { decoded[decoded.len() - 2] } else { h1 };
                        history[channel] = (last_sample, previous);
                    }
                    out[channel].extend_from_slice(&decoded);
                }
                CODEC_PCM16 => {
                    for index in 0..samples {
                        let bytes = raw.get(index * 2..index * 2 + 2).unwrap_or(&[0, 0]);
                        out[channel].push(i16::from_le_bytes([bytes[0], bytes[1]]));
                    }
                }
                _ => {
                    for &byte in crate::ctr::csar::slice(raw, 0, samples) {
                        out[channel].push((byte as i16) << 8);
                    }
                }
            }
            position += padded;
        }
        remaining = remaining.saturating_sub(samples as u32);
    }
    Ok((info, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_stream() -> Vec<u8> {
        let mut data = vec![0u8; 0x300];
        data[0..4].copy_from_slice(b"CSTM");
        data[0x04..0x06].copy_from_slice(&0xFEFFu16.to_le_bytes());
        data[0x0C..0x10].copy_from_slice(&0x300u32.to_le_bytes());
        data[0x10..0x12].copy_from_slice(&2u16.to_le_bytes());
        for (index, (id, offset, size)) in [(0x4000u16, 0x40u32, 0x100u32), (0x4002, 0x200, 0x100)].iter().enumerate() {
            let at = 0x14 + index * 0x0C;
            data[at..at + 2].copy_from_slice(&id.to_le_bytes());
            data[at + 4..at + 8].copy_from_slice(&offset.to_le_bytes());
            data[at + 8..at + 12].copy_from_slice(&size.to_le_bytes());
        }
        data[0x40..0x44].copy_from_slice(b"INFO");
        let base = 0x48i64;
        data[base as usize..base as usize + 2].copy_from_slice(&0x4100u16.to_le_bytes());
        data[base as usize + 4..base as usize + 8].copy_from_slice(&((0x60 - base) as i32).to_le_bytes());
        data[base as usize + 8..base as usize + 10].copy_from_slice(&0x4101u16.to_le_bytes());
        data[base as usize + 12..base as usize + 16].copy_from_slice(&(-1i32).to_le_bytes());
        data[base as usize + 16..base as usize + 18].copy_from_slice(&0x4102u16.to_le_bytes());
        data[base as usize + 20..base as usize + 24].copy_from_slice(&(-1i32).to_le_bytes());

        let si = 0x60usize;
        data[si] = 1;
        data[si + 1] = 0;
        data[si + 2] = 1;
        for (index, value) in [32728u32, 0, 4, 1, 8, 4, 8, 4, 8, 0, 0].iter().enumerate() {
            let at = si + 4 + index * 4;
            data[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
        data[si + 0x30..si + 0x32].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[si + 0x34..si + 0x38].copy_from_slice(&0i32.to_le_bytes());
        for (index, value) in [1000i16, -1000, 2000, -2000].iter().enumerate() {
            let at = 0x208 + index * 2;
            data[at..at + 2].copy_from_slice(&value.to_le_bytes());
        }
        data
    }

    #[test]
    fn a_pcm16_stream_decodes_its_samples() {
        let data = sample_stream();
        let (info, channels) = decode_stream(&data).expect("decoded");
        assert_eq!(info.codec, CODEC_PCM16);
        assert_eq!(info.num_channels, 1);
        assert_eq!(info.sample_rate, 32728);
        assert_eq!(info.sample_count, 4);
        assert_eq!(info.sample_data_off, 0x208);
        assert_eq!(channels, vec![vec![1000, -1000, 2000, -2000]]);
    }

    #[test]
    fn dsp_adpcm_matches_the_reference_frame() {
        let mut coefs = [0i16; 16];
        coefs[0] = 300;
        coefs[1] = 200;
        let raw = [0x00u8, 0x13, 0x57, 0x9B, 0xDF, 0x24, 0x68, 0xAC];
        let decoded = decode_dsp_adpcm(&raw, &coefs, 0, 0, 14);
        assert_eq!(decoded, vec![1i16, 3, 6, 8, -5, -5, -4, -2, 1, 4, 7, -7, -6, -6]);
    }

    #[test]
    fn a_file_that_is_not_a_stream_is_refused() {
        let mut data = sample_stream();
        data[3] = b'X';
        assert!(parse_info(&data).is_err());
    }
}
