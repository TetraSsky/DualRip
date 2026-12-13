//! Sample bank files: a count, an offset table and samples behind a header of rate, volume, codec and loop region, played by the game's own engine.

/// The sample banks of a ROM, with the loop decisions of the game's engine.
pub mod archive;
/// Locates the game engine's loop decisions in the ARM9 program by the shape of its code.
pub mod engine;

/// Bytes of a sample header.
pub const HEADER: usize = 0x18;

/// Encoding of a sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Codec {
    /// Signed 8-bit samples.
    Pcm8,
    /// Signed 16-bit samples.
    Pcm16,
    /// IMA-ADPCM with a four-byte preamble.
    Adpcm,
}

impl Codec {
    /// Returns the codec of the format field, two bits from bit 1.
    fn of(field: u8) -> Option<Codec> {
        match (field >> 1) & 3 {
            0 => Some(Codec::Pcm8),
            1 => Some(Codec::Pcm16),
            2 => Some(Codec::Adpcm),
            _ => None,
        }
    }

    /// Returns the name shown for the codec.
    pub fn name(self) -> &'static str {
        match self {
            Codec::Pcm8 => "PCM8",
            Codec::Pcm16 => "PCM16",
            Codec::Adpcm => "IMA-ADPCM",
        }
    }

    /// Returns the samples of the bytes, the ADPCM preamble included.
    fn decode(self, raw: &[u8]) -> Vec<i16> {
        match self {
            Codec::Pcm8 => raw.iter().map(|&byte| i16::from(byte as i8) << 8).collect(),
            Codec::Pcm16 => raw.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]])).collect(),
            Codec::Adpcm => crate::sdat::swar::decode_adpcm(raw).into_iter().map(|value| value.clamp(-32768, 32767) as i16).collect(),
        }
    }

    /// Returns the sample index of a byte offset in the data, the ADPCM preamble counted as offset 0.
    fn sample_at(self, byte: usize) -> usize {
        match self {
            Codec::Pcm8 => byte,
            Codec::Pcm16 => byte / 2,
            Codec::Adpcm => byte.saturating_sub(4) * 2,
        }
    }
}

/// Header of one sample in a bank file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// Offset of the header in the file.
    pub offset: usize,
    /// Bytes of sample data after the header.
    pub size: usize,
    /// Sample rate in Hz.
    pub rate: u32,
    /// Volume, the engine clamping it to 127.
    pub volume: u16,
    /// Priority among the channels.
    pub priority: u8,
    /// Encoding of the data.
    pub codec: Codec,
    /// Loop start as the hardware counts it: words for ADPCM, bytes for PCM.
    pub loop_start: u32,
    /// End of the played data in the same unit, the hardware stopping or looping there.
    pub length: u32,
}

impl Entry {
    /// Returns the bytes of data the hardware plays from a bank, up to its length.
    fn played_bytes(&self) -> usize {
        let bytes = match self.codec {
            Codec::Adpcm => self.length as usize * 4,
            Codec::Pcm8 | Codec::Pcm16 => self.length as usize,
        };
        bytes.min(self.size)
    }

    /// Returns the byte offset of the loop start in the data.
    fn loop_byte(&self) -> usize {
        match self.codec {
            Codec::Adpcm => self.loop_start as usize * 4,
            Codec::Pcm8 | Codec::Pcm16 => self.loop_start as usize,
        }
    }
}

/// Returns the little-endian u32 at offset, or None when it lies past the end.
fn u32_at(data: &[u8], offset: usize) -> Option<u32> {
    let bytes = data.get(offset..offset + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Returns the samples of a bank file, or None when the bytes are not one.
pub fn parse(data: &[u8]) -> Option<Vec<Entry>> {
    let count = u32_at(data, 0)? as usize;
    if count == 0 || 4 + 4 * count > data.len() {
        return None;
    }
    let mut offsets = (0..count).map(|k| u32_at(data, 4 + 4 * k).map(|o| o as usize)).collect::<Option<Vec<usize>>>()?;
    offsets.push(data.len());
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let (offset, end) = (offsets[k], offsets[k + 1]);
        if offset < 4 + 4 * count || end < offset + HEADER {
            return None;
        }
        let size = u32_at(data, offset)? as usize;
        let rate = u32_at(data, offset + 8)?;
        let format = data[offset + 0xF];
        // the pointer field is filled by the engine when the file is loaded
        if u32_at(data, offset + 4)? != 0 || format & !6 != 0 || size > end - offset - HEADER || rate == 0 {
            return None;
        }
        out.push(Entry {
            offset,
            size,
            rate,
            volume: u16::from_le_bytes([data[offset + 0xC], data[offset + 0xD]]),
            priority: data[offset + 0xE],
            codec: Codec::of(format)?,
            loop_start: u32_at(data, offset + 0x10)?,
            length: u32_at(data, offset + 0x14)?,
        });
    }
    Some(out)
}

/// Returns the samples of an entry and its loop points in samples.
///
/// A streamed file plays its whole data and loops back to its first sample, a bank file plays up to its length and loops from its loop start.
pub fn decode(data: &[u8], entry: &Entry, streamed: bool, looping: bool) -> (Vec<i16>, Option<(usize, usize)>) {
    let start = entry.offset + HEADER;
    let bytes = if streamed { entry.size } else { entry.played_bytes() };
    let samples = entry.codec.decode(crate::slice(data, start, start + bytes));
    let marks = match (looping, streamed) {
        (false, _) => None,
        (true, true) => Some((0, samples.len())),
        (true, false) => Some((entry.codec.sample_at(entry.loop_byte()).min(samples.len()), samples.len())),
    };
    (samples, marks.filter(|(a, b)| a < b))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a bank file with one PCM8 sample of the given bytes.
    fn one_sample(bytes: &[u8], loop_start: u32) -> Vec<u8> {
        let mut data = vec![0u8; 8];
        data[0..4].copy_from_slice(&1u32.to_le_bytes());
        data[4..8].copy_from_slice(&8u32.to_le_bytes());
        let mut header = [0u8; HEADER];
        header[0..4].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        header[8..12].copy_from_slice(&16000u32.to_le_bytes());
        header[0xC] = 0x60;
        header[0x10..0x14].copy_from_slice(&loop_start.to_le_bytes());
        header[0x14..0x18].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
        data.extend_from_slice(&header);
        data.extend_from_slice(bytes);
        data
    }

    #[test]
    fn a_bank_file_lists_its_samples() {
        let data = one_sample(&[1, 2, 3, 4], 2);
        let entries = parse(&data).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].rate, 16000);
        assert_eq!(entries[0].codec, Codec::Pcm8);
        assert_eq!(entries[0].volume, 0x60);
    }

    #[test]
    fn a_file_with_a_filled_pointer_is_refused() {
        let mut data = one_sample(&[1, 2, 3, 4], 0);
        data[12] = 1;
        assert!(parse(&data).is_none());
    }

    #[test]
    fn loops_start_at_the_loop_field_in_banks_and_at_zero_in_streams() {
        let data = one_sample(&[1, 2, 3, 4], 2);
        let entry = &parse(&data).unwrap()[0];
        assert_eq!(decode(&data, entry, false, true).1, Some((2, 4)));
        assert_eq!(decode(&data, entry, true, true).1, Some((0, 4)));
        assert_eq!(decode(&data, entry, false, false).1, None);
    }

    #[test]
    fn adpcm_offsets_skip_the_preamble() {
        assert_eq!(Codec::Adpcm.sample_at(4), 0);
        assert_eq!(Codec::Adpcm.sample_at(8), 8);
    }
}
