//! Wwise encoded media (.wem): the RIFF header and its DSP-ADPCM channels.

use crate::ctr::cstm::decode_dsp_adpcm;
use crate::dse::Error;

/// Format tag of the platform ADPCM.
const FORMAT_ADPCM: u16 = 0x0002;
/// Bytes of the fmt extension before the channel parameters.
const EXTRA_HEAD: usize = 0x0C;
/// Bytes of the DSP parameters of one channel.
const CHANNEL_SIZE: usize = 0x2E;
/// Bytes of one DSP-ADPCM frame.
const FRAME_BYTES: usize = 8;
/// Samples of one DSP-ADPCM frame.
const FRAME_SAMPLES: usize = 14;

/// How the channels of a wave share its data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// One frame of each channel in turn, the layout of streamed and prefetched media.
    Frames,
    /// Each channel whole after the previous one, the layout of media held in a bank.
    Whole,
}

/// DSP-ADPCM parameters of one channel.
#[derive(Debug, Clone, Copy, Default)]
pub struct Channel {
    /// Predictor coefficients.
    pub coefs: [i16; 16],
    /// First history sample.
    pub hist1: i16,
    /// Second history sample.
    pub hist2: i16,
}

/// The header of a wave and where its data lies.
#[derive(Debug, Clone)]
pub struct Wem {
    /// Sample rate in Hz.
    pub rate: u32,
    /// Samples of each channel.
    pub samples: usize,
    /// Parameters of each channel.
    pub channels: Vec<Channel>,
    /// Offset of the sample data in the file.
    pub data_offset: usize,
    /// Size of the sample data the header declares.
    pub data_size: usize,
}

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

impl Wem {
    /// Parses the RIFF header of a wave.
    pub fn parse(data: &[u8]) -> Result<Wem, Error> {
        if data.get(0..4) != Some(b"RIFF") || data.get(8..12) != Some(b"WAVE") {
            return Err(Error::Text("not a Wwise wave".into()));
        }
        let mut format = None;
        let mut sample_data = None;
        let mut at = 12;
        while at + 8 <= data.len() {
            let size = u32_at(data, at + 4)? as usize;
            match &data[at..at + 4] {
                b"fmt " => format = Some(at + 8),
                b"data" => {
                    sample_data = Some((at + 8, size));
                    break;
                }
                _ => {}
            }
            at += 8 + size + (size & 1);
        }
        let format = format.ok_or(Error::Text("wave without a fmt chunk".into()))?;
        let (data_offset, data_size) = sample_data.ok_or(Error::Text("wave without a data chunk".into()))?;
        let tag = u16_at(data, format)?;
        let count = usize::from(u16_at(data, format + 2)?);
        let rate = u32_at(data, format + 4)?;
        let extra = usize::from(u16_at(data, format + 0x10)?);
        if tag != FORMAT_ADPCM || count == 0 || extra != EXTRA_HEAD + CHANNEL_SIZE * count {
            return Err(Error::Text(format!("unsupported Wwise codec {tag:#06x} with {extra} extra bytes")));
        }
        let samples = u32_at(data, format + 0x18)? as usize;
        let mut channels = Vec::with_capacity(count);
        for index in 0..count {
            let at = format + 0x1C + index * CHANNEL_SIZE;
            let mut channel = Channel::default();
            for (slot, coef) in channel.coefs.iter_mut().enumerate() {
                *coef = u16_at(data, at + slot * 2)? as i16;
            }
            channel.hist1 = u16_at(data, at + 0x24)? as i16;
            channel.hist2 = u16_at(data, at + 0x26)? as i16;
            channels.push(channel);
        }
        Ok(Wem { rate, samples, channels, data_offset, data_size })
    }

    /// Returns whether the file holds less sample data than its header declares, the prefetched start of a stream.
    pub fn is_partial(&self, data: &[u8]) -> bool {
        self.data_offset + self.data_size > data.len()
    }

    /// Decodes every channel of the wave in a layout.
    pub fn decode(&self, data: &[u8], layout: Layout) -> Vec<Vec<i16>> {
        let raw = crate::slice(data, self.data_offset, self.data_offset + self.data_size);
        let count = self.channels.len();
        self.channels
            .iter()
            .enumerate()
            .map(|(index, channel)| {
                let bytes: Vec<u8> = match layout {
                    Layout::Whole => {
                        let size = self.data_size / count;
                        crate::slice(raw, index * size, (index + 1) * size).to_vec()
                    }
                    Layout::Frames => raw
                        .chunks(FRAME_BYTES * count)
                        .filter_map(|frame| frame.get(index * FRAME_BYTES..(index + 1) * FRAME_BYTES))
                        .flatten()
                        .copied()
                        .collect(),
                };
                let samples = self.samples.min(bytes.len() / FRAME_BYTES * FRAME_SAMPLES);
                decode_dsp_adpcm(&bytes, &channel.coefs, channel.hist1, channel.hist2, samples)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns a wave of two channels holding one silent frame each, its first channel's frame scale 1 and its second's 2.
    fn stereo() -> Vec<u8> {
        let mut fmt = vec![0u8; 0x1C + 2 * CHANNEL_SIZE];
        fmt[0..2].copy_from_slice(&FORMAT_ADPCM.to_le_bytes());
        fmt[2..4].copy_from_slice(&2u16.to_le_bytes());
        fmt[4..8].copy_from_slice(&32000u32.to_le_bytes());
        fmt[0x10..0x12].copy_from_slice(&((EXTRA_HEAD + 2 * CHANNEL_SIZE) as u16).to_le_bytes());
        fmt[0x18..0x1C].copy_from_slice(&14u32.to_le_bytes());
        let first = [0x01u8, 0, 0, 0, 0, 0, 0, 0];
        let second = [0x02u8, 0, 0, 0, 0, 0, 0, 0];
        let samples: Vec<u8> = [first, second].concat();
        let mut out = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
        out.extend_from_slice(&(fmt.len() as u32).to_le_bytes());
        out.extend_from_slice(&fmt);
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(samples.len() as u32).to_le_bytes());
        out.extend_from_slice(&samples);
        out
    }

    #[test]
    fn a_wave_header_gives_its_rate_samples_and_channels() {
        let data = stereo();
        let wem = Wem::parse(&data).unwrap();
        assert_eq!((wem.rate, wem.samples, wem.channels.len(), wem.data_size), (32000, 14, 2, 16));
        assert!(!wem.is_partial(&data));
        assert!(wem.is_partial(&data[..data.len() - 1]));
    }

    #[test]
    fn both_layouts_give_each_channel_its_own_frame() {
        let data = stereo();
        let wem = Wem::parse(&data).unwrap();
        for layout in [Layout::Frames, Layout::Whole] {
            let channels = wem.decode(&data, layout);
            assert_eq!(channels.iter().map(Vec::len).collect::<Vec<_>>(), vec![14, 14]);
        }
    }

    #[test]
    fn another_codec_is_refused() {
        let mut data = stereo();
        data[20] = 0x01;
        assert!(Wem::parse(&data).is_err());
    }
}
