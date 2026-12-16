//! 3DS CWAV waves and CWAR wave archives.

use crate::dse::Error;

/// Codec id of 8-bit PCM.
const CODEC_PCM8: u8 = 0;
/// Codec id of 16-bit PCM.
const CODEC_PCM16: u8 = 1;
/// Codec id of DSP-ADPCM.
const CODEC_DSP_ADPCM: u8 = 2;

/// One decoded wave: mono samples plus its loop points.
pub struct Wave {
    pub rate: u32,
    pub looping: bool,
    pub loop_start: u32,
    pub loop_end: u32,
    pub samples: Vec<i16>,
}

impl Wave {
    /// Decodes a CWAV blob into one wave, mixing multichannel down to mono.
    pub fn parse(data: &[u8]) -> Result<Wave, Error> {
        let (info, mut channels) = CwavInfo::decode(data)?;
        let samples = if channels.len() == 1 {
            channels.pop().unwrap_or_default()
        } else {
            let length = channels.first().map(|c| c.len()).unwrap_or(0);
            (0..length)
                .map(|index| {
                    let sum: i32 = channels.iter().map(|c| i32::from(c.get(index).copied().unwrap_or(0))).sum();
                    sum.div_euclid(channels.len() as i32) as i16
                })
                .collect()
        };
        Ok(Wave { rate: info.rate, looping: info.looping, loop_start: info.loop_start, loop_end: info.loop_end, samples })
    }
}

/// The header of one CWAV: how its samples are stored, its rate, its loop and where each channel lies.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CwavInfo {
    /// Codec id: 0 PCM8, 1 PCM16, 2 DSP-ADPCM.
    pub codec: u8,
    /// Whether the wave loops.
    pub looping: bool,
    /// Sample rate in Hz.
    pub rate: u32,
    /// Loop start in frames.
    pub loop_start: u32,
    /// End of the wave in frames, the loop's end too.
    pub loop_end: u32,
    /// Offset of each channel's record in the blob.
    pub channels: Vec<usize>,
    /// Offset of the DATA block in the blob.
    data_off: usize,
}

impl CwavInfo {
    /// Reads the header of a CWAV blob without decoding its samples.
    pub fn parse(data: &[u8]) -> Result<CwavInfo, Error> {
        if data.get(0..4) != Some(b"CWAV") {
            return Err(Error::NotCtr);
        }
        let sections = crate::ctr::csar::sections(data)?;
        let find = |id: u16| sections.iter().find(|(section, _, _)| *section == id).map(|(_, offset, _)| *offset);
        let info = find(0x7000).ok_or(Error::Truncated)?;
        let data_off = find(0x7001).ok_or(Error::Truncated)?;
        let codec = *data.get(info + 8).ok_or(Error::Truncated)?;
        let looping = *data.get(info + 9).ok_or(Error::Truncated)? != 0;
        let rate = crate::ctr::csar::u32_at(data, info + 0x0C).ok_or(Error::Truncated)?;
        let loop_start = crate::ctr::csar::u32_at(data, info + 0x10).ok_or(Error::Truncated)?;
        let loop_end = crate::ctr::csar::u32_at(data, info + 0x14).ok_or(Error::Truncated)?;
        let table = info + 0x1C;
        let count = crate::ctr::csar::u32_at(data, table).ok_or(Error::Truncated)? as usize;
        let mut channels = Vec::with_capacity(count);
        for index in 0..count {
            let (_, channel_offset) = crate::ctr::csar::read_ref(data, table + 4 + index * 8).ok_or(Error::Truncated)?;
            channels.push((table as i64 + i64::from(channel_offset)) as usize);
        }
        Ok(CwavInfo { codec, looping, rate, loop_start, loop_end, channels, data_off })
    }

    /// Returns the name of the codec the samples are stored with.
    pub fn encoding(&self) -> &'static str {
        match self.codec {
            CODEC_PCM8 => "PCM8",
            CODEC_PCM16 => "PCM16",
            CODEC_DSP_ADPCM => "DSP-ADPCM",
            _ => "unknown",
        }
    }

    /// Decodes every channel of a CWAV blob as it stores them, with its header.
    pub fn decode(data: &[u8]) -> Result<(CwavInfo, Vec<Vec<i16>>), Error> {
        let info = CwavInfo::parse(data)?;
        let loop_end = info.loop_end;
        let mut channels: Vec<Vec<i16>> = Vec::with_capacity(info.channels.len());
        for &channel in &info.channels {
            let (_, sample_offset) = crate::ctr::csar::read_ref(data, channel).ok_or(Error::Truncated)?;
            let sample_at = info.data_off + 8 + sample_offset.max(0) as usize;
            let samples = match info.codec {
                CODEC_DSP_ADPCM => {
                    let (reference, codec_offset) = crate::ctr::csar::read_ref(data, channel + 8).ok_or(Error::Truncated)?;
                    if reference != 0x0300 {
                        return Err(Error::Truncated);
                    }
                    let at = (channel as i64 + i64::from(codec_offset)) as usize;
                    let mut coefs = [0i16; 16];
                    for (slot, value) in coefs.iter_mut().enumerate() {
                        let bytes = data.get(at + slot * 2..at + slot * 2 + 2).ok_or(Error::Truncated)?;
                        *value = i16::from_le_bytes([bytes[0], bytes[1]]);
                    }
                    let history = data.get(at + 0x22..at + 0x26).ok_or(Error::Truncated)?;
                    let h1 = i16::from_le_bytes([history[0], history[1]]);
                    let h2 = i16::from_le_bytes([history[2], history[3]]);
                    let count = loop_end as usize;
                    let length = (count + 13) / 14 * 8 + 8;
                    let raw = crate::ctr::csar::slice(data, sample_at, sample_at + length);
                    crate::ctr::cstm::decode_dsp_adpcm(raw, &coefs, h1, h2, count)
                }
                CODEC_PCM16 => {
                    let mut out = Vec::with_capacity(loop_end as usize);
                    for index in 0..loop_end as usize {
                        let bytes = data.get(sample_at + index * 2..sample_at + index * 2 + 2).unwrap_or(&[0, 0]);
                        out.push(i16::from_le_bytes([bytes[0], bytes[1]]));
                    }
                    out
                }
                CODEC_PCM8 => {
                    crate::ctr::csar::slice(data, sample_at, sample_at + loop_end as usize).iter().map(|&byte| (byte as i16) << 8).collect()
                }
                _ => return Err(Error::Truncated),
            };
            channels.push(samples);
        }
        Ok((info, channels))
    }
}

/// Returns every CWAV blob of one CWAR archive.
pub fn parse_cwar(data: &[u8]) -> Result<Vec<&[u8]>, Error> {
    if data.get(0..4) != Some(b"CWAR") {
        return Err(Error::NotCtr);
    }
    let sections = crate::ctr::csar::sections(data)?;
    let find = |id: u16| sections.iter().find(|(section, _, _)| *section == id).map(|(_, offset, _)| *offset);
    let info = find(0x6800).ok_or(Error::Truncated)?;
    let file_off = find(0x6801).ok_or(Error::Truncated)?;
    let table = info + 8;
    let count = crate::ctr::csar::u32_at(data, table).ok_or(Error::Truncated)? as usize;
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let at = table + 4 + index * 0x0C;
        let offset = crate::ctr::csar::u32_at(data, at + 4).ok_or(Error::Truncated)? as usize;
        let size = crate::ctr::csar::u32_at(data, at + 8).ok_or(Error::Truncated)? as usize;
        let start = file_off + 8 + offset;
        out.push(crate::ctr::csar::slice(data, start, start + size));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_wave() -> Vec<u8> {
        let mut data = vec![0u8; 0x300];
        data[0..4].copy_from_slice(b"CWAV");
        data[0x10..0x12].copy_from_slice(&2u16.to_le_bytes());
        for (index, (id, offset)) in [(0x7000u16, 0x40u32), (0x7001, 0x180)].iter().enumerate() {
            let at = 0x14 + index * 0x0C;
            data[at..at + 2].copy_from_slice(&id.to_le_bytes());
            data[at + 4..at + 8].copy_from_slice(&offset.to_le_bytes());
            data[at + 8..at + 12].copy_from_slice(&0x80u32.to_le_bytes());
        }
        let info = 0x40usize;
        data[info..info + 4].copy_from_slice(b"INFO");
        data[info + 8] = CODEC_PCM16;
        data[info + 9] = 0;
        data[info + 0x0C..info + 0x10].copy_from_slice(&32728u32.to_le_bytes());
        data[info + 0x10..info + 0x14].copy_from_slice(&0u32.to_le_bytes());
        data[info + 0x14..info + 0x18].copy_from_slice(&4u32.to_le_bytes());
        let table = info + 0x1C;
        data[table..table + 4].copy_from_slice(&1u32.to_le_bytes());
        data[table + 4..table + 6].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[table + 8..table + 12].copy_from_slice(&((0x70i64 - table as i64) as i32).to_le_bytes());
        data[0x70..0x72].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0x74..0x78].copy_from_slice(&0i32.to_le_bytes());
        data[0x78..0x7A].copy_from_slice(&0x0300u16.to_le_bytes());
        data[0x7C..0x80].copy_from_slice(&0i32.to_le_bytes());
        for (index, value) in [500i16, -500, 1500, -1500].iter().enumerate() {
            let at = 0x188 + index * 2;
            data[at..at + 2].copy_from_slice(&value.to_le_bytes());
        }
        data
    }

    #[test]
    fn a_wave_exposes_its_rate_loop_and_samples() {
        let data = sample_wave();
        let wave = Wave::parse(&data).expect("parsed");
        assert_eq!(wave.rate, 32728);
        assert!(!wave.looping);
        assert_eq!((wave.loop_start, wave.loop_end), (0, 4));
        assert_eq!(wave.samples, vec![500, -500, 1500, -1500]);
    }

    #[test]
    fn a_stereo_wave_keeps_both_channels_as_stored() {
        let mut data = sample_wave();
        let table = 0x40 + 0x1C;
        data[table..table + 4].copy_from_slice(&2u32.to_le_bytes());
        data[table + 12..table + 14].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[table + 16..table + 20].copy_from_slice(&((0x90i64 - table as i64) as i32).to_le_bytes());
        data[0x90..0x92].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0x94..0x98].copy_from_slice(&8i32.to_le_bytes());
        data[0x98..0x9A].copy_from_slice(&0x0300u16.to_le_bytes());
        for (index, value) in [100i16, 300, -100, -300].iter().enumerate() {
            let at = 0x190 + index * 2;
            data[at..at + 2].copy_from_slice(&value.to_le_bytes());
        }
        let (info, channels) = CwavInfo::decode(&data).expect("decoded");
        assert_eq!((info.encoding(), info.channels.len()), ("PCM16", 2));
        assert_eq!(channels, vec![vec![500, -500, 1500, -1500], vec![100, 300, -100, -300]]);
        assert_eq!(Wave::parse(&data).expect("parsed").samples, vec![300, -100, 700, -900]);
    }

    #[test]
    fn a_wave_archive_yields_its_blobs() {
        let mut data = vec![0u8; 0x100];
        data[0..4].copy_from_slice(b"CWAR");
        data[0x10..0x12].copy_from_slice(&2u16.to_le_bytes());
        for (index, (id, offset)) in [(0x6800u16, 0x40u32), (0x6801, 0x80)].iter().enumerate() {
            let at = 0x14 + index * 0x0C;
            data[at..at + 2].copy_from_slice(&id.to_le_bytes());
            data[at + 4..at + 8].copy_from_slice(&offset.to_le_bytes());
            data[at + 8..at + 12].copy_from_slice(&0x40u32.to_le_bytes());
        }
        data[0x40..0x44].copy_from_slice(b"INFO");
        data[0x48..0x4C].copy_from_slice(&1u32.to_le_bytes());
        data[0x4C..0x4E].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0x50..0x54].copy_from_slice(&0x10u32.to_le_bytes());
        data[0x54..0x58].copy_from_slice(&4i32.to_le_bytes());
        data[0x98..0x9C].copy_from_slice(b"CWAV");
        let blobs = parse_cwar(&data).expect("parsed");
        assert_eq!(blobs.len(), 1);
        assert_eq!(&blobs[0][..4], b"CWAV");
    }
}
