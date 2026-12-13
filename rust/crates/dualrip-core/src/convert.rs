//! Export file formats: the RIFF file as written, or the same samples and loop in a looping container.

/// Samples per channel of one STRM block.
const STRM_BLOCK_SAMPLES: usize = 0x800;
/// Clock the DS timer value of a rate divides.
const DS_TIMER_CLOCK: f64 = 16_756_991.0;
/// Alignment of each channel's samples in a CWAV data block.
const CWAV_ALIGN: usize = 0x20;

/// File format of exported sounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AudioFormat {
    /// RIFF/WAVE with the loop in a smpl chunk.
    #[default]
    Wav,
    /// The same RIFF/WAVE bytes under the extension of a looping wave.
    Lwav,
    /// 3DS CWAV in 16-bit PCM.
    Bcwav,
    /// DS STRM in 16-bit PCM.
    Strm,
}

impl AudioFormat {
    /// Returns the format of a name, or None when it is unknown.
    pub fn parse(name: &str) -> Option<AudioFormat> {
        match name.to_ascii_lowercase().as_str() {
            "wav" => Some(AudioFormat::Wav),
            "lwav" => Some(AudioFormat::Lwav),
            "bcwav" => Some(AudioFormat::Bcwav),
            "strm" => Some(AudioFormat::Strm),
            _ => None,
        }
    }

    /// Returns the file extension of the format.
    pub fn extension(self) -> &'static str {
        match self {
            AudioFormat::Wav => "wav",
            AudioFormat::Lwav => "lwav",
            AudioFormat::Bcwav => "bcwav",
            AudioFormat::Strm => "strm",
        }
    }
}

/// Samples, channel count, rate and loop of a RIFF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decoded {
    /// Interleaved 16-bit samples.
    pub samples: Vec<i16>,
    /// Channel count.
    pub channels: usize,
    /// Sample rate in Hz.
    pub rate: u32,
    /// Loop start and exclusive end in frames.
    pub loop_points: Option<(usize, usize)>,
}

impl Decoded {
    /// Returns the frame count.
    fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1)
    }

    /// Returns the samples of one channel up to frame end.
    fn channel(&self, channel: usize, end: usize) -> Vec<i16> {
        self.samples.iter().skip(channel).step_by(self.channels.max(1)).take(end).copied().collect()
    }

    /// Returns the frames a looping container keeps: up to the loop end, which it reads as its length.
    fn kept(&self) -> usize {
        self.loop_points.map_or(self.frames(), |(_, end)| end.min(self.frames()))
    }
}

/// Returns the little-endian u16 at offset, or 0 past the end.
fn u16_at(data: &[u8], at: usize) -> u16 {
    data.get(at..at + 2).map_or(0, |b| u16::from_le_bytes([b[0], b[1]]))
}

/// Returns the little-endian u32 at offset, or 0 past the end.
fn u32_at(data: &[u8], at: usize) -> u32 {
    data.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Returns the samples and loop of a 16-bit RIFF file, or None when it is not one.
pub fn read_wav(data: &[u8]) -> Option<Decoded> {
    if data.get(0..4) != Some(b"RIFF") || data.get(8..12) != Some(b"WAVE") {
        return None;
    }
    let (mut channels, mut rate, mut samples, mut loop_points) = (0usize, 0u32, None, None);
    let mut at = 12;
    while at + 8 <= data.len() {
        let size = u32_at(data, at + 4) as usize;
        let body = crate::slice(data, at + 8, at + 8 + size);
        match &data[at..at + 4] {
            b"fmt " => {
                if u16_at(body, 0) != 1 || u16_at(body, 14) != 16 {
                    return None;
                }
                channels = usize::from(u16_at(body, 2));
                rate = u32_at(body, 4);
            }
            b"data" => samples = Some(body.chunks_exact(2).map(|p| i16::from_le_bytes([p[0], p[1]])).collect::<Vec<i16>>()),
            b"smpl" if u32_at(body, 28) > 0 => {
                // the loop end of the chunk is the last frame played
                loop_points = Some((u32_at(body, 44) as usize, u32_at(body, 48) as usize + 1));
            }
            _ => {}
        }
        at += 8 + size + size % 2;
    }
    let samples = samples?;
    (channels > 0).then_some(Decoded { samples, channels, rate, loop_points })
}

/// Returns the file name and bytes of a RIFF file in the given format, the RIFF file unchanged when it cannot be read.
pub fn convert(name: &str, wav: Vec<u8>, format: AudioFormat) -> (String, Vec<u8>) {
    let stem = name.strip_suffix(".wav").unwrap_or(name);
    let renamed = format!("{stem}.{}", format.extension());
    match format {
        AudioFormat::Wav => (name.to_string(), wav),
        AudioFormat::Lwav => (renamed, wav),
        AudioFormat::Bcwav | AudioFormat::Strm => match read_wav(&wav) {
            Some(decoded) => {
                let bytes = if format == AudioFormat::Bcwav { cwav(&decoded) } else { strm(&decoded) };
                (renamed, bytes)
            }
            None => (name.to_string(), wav),
        },
    }
}

/// Returns n rounded up to a multiple of align.
fn align(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

/// Returns a CWAV file of 16-bit PCM samples, looping when the sound loops.
pub fn cwav(sound: &Decoded) -> Vec<u8> {
    let frames = sound.kept();
    let channels = sound.channels;
    let header = 0x40usize;
    // INFO: 0x1C of fields, the channel table, then one 0x14 info record per channel
    let table = 0x1C;
    let info_size = align(table + 4 + 8 * channels + 0x14 * channels, CWAV_ALIGN);
    let stride = align(frames * 2, CWAV_ALIGN);
    let data_size = CWAV_ALIGN + stride * channels;
    let total = header + info_size + data_size;
    let mut out = vec![0u8; total];
    let put16 = |out: &mut Vec<u8>, at: usize, v: u16| out[at..at + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |out: &mut Vec<u8>, at: usize, v: u32| out[at..at + 4].copy_from_slice(&v.to_le_bytes());
    out[0..4].copy_from_slice(b"CWAV");
    put16(&mut out, 4, 0xFEFF);
    put16(&mut out, 6, header as u16);
    put32(&mut out, 8, 0x0201_0000);
    put32(&mut out, 0xC, total as u32);
    put16(&mut out, 0x10, 2);
    for (k, (id, offset, size)) in [(0x7000u16, header, info_size), (0x7001, header + info_size, data_size)].into_iter().enumerate() {
        let at = 0x14 + 0xC * k;
        put16(&mut out, at, id);
        put32(&mut out, at + 4, offset as u32);
        put32(&mut out, at + 8, size as u32);
    }
    let info = header;
    out[info..info + 4].copy_from_slice(b"INFO");
    put32(&mut out, info + 4, info_size as u32);
    // codec 1 is 16-bit PCM
    out[info + 8] = 1;
    out[info + 9] = u8::from(sound.loop_points.is_some());
    put32(&mut out, info + 0xC, sound.rate);
    put32(&mut out, info + 0x10, sound.loop_points.map_or(0, |(start, _)| start.min(frames)) as u32);
    put32(&mut out, info + 0x14, frames as u32);
    let at = info + table;
    put32(&mut out, at, channels as u32);
    for c in 0..channels {
        let record = table + 4 + 8 * channels + 0x14 * c;
        put16(&mut out, at + 4 + 8 * c, 0x7100);
        put32(&mut out, at + 4 + 8 * c + 4, (record - table) as u32);
        let r = info + record;
        put16(&mut out, r, 0x1F00);
        // sample offsets count from the data block's payload, after its eight-byte header
        put32(&mut out, r + 4, (CWAV_ALIGN - 8 + stride * c) as u32);
        // no codec information for PCM
        put32(&mut out, r + 0xC, u32::MAX);
    }
    let data = header + info_size;
    out[data..data + 4].copy_from_slice(b"DATA");
    put32(&mut out, data + 4, data_size as u32);
    for c in 0..channels {
        let start = data + CWAV_ALIGN + stride * c;
        for (k, v) in sound.channel(c, frames).into_iter().enumerate() {
            put16(&mut out, start + 2 * k, v as u16);
        }
    }
    out
}

/// Returns a STRM file of 16-bit PCM samples in blocks, looping when the sound loops.
pub fn strm(sound: &Decoded) -> Vec<u8> {
    let frames = sound.kept();
    let channels = sound.channels;
    let blocks = frames.div_ceil(STRM_BLOCK_SAMPLES).max(1);
    let last_samples = frames - (blocks - 1) * STRM_BLOCK_SAMPLES;
    let block_bytes = STRM_BLOCK_SAMPLES * 2;
    let last_padded = align(last_samples * 2, 4);
    let payload = ((blocks - 1) * block_bytes + last_padded) * channels;
    let (head, data) = (0x10usize, 0x60usize);
    let total = data + 8 + payload;
    let mut out = vec![0u8; total];
    let put16 = |out: &mut Vec<u8>, at: usize, v: u16| out[at..at + 2].copy_from_slice(&v.to_le_bytes());
    let put32 = |out: &mut Vec<u8>, at: usize, v: u32| out[at..at + 4].copy_from_slice(&v.to_le_bytes());
    out[0..4].copy_from_slice(b"STRM");
    put16(&mut out, 4, 0xFEFF);
    put16(&mut out, 6, 0x0100);
    put32(&mut out, 8, total as u32);
    put16(&mut out, 0xC, 0x10);
    put16(&mut out, 0xE, 2);
    out[head..head + 4].copy_from_slice(b"HEAD");
    put32(&mut out, head + 4, 0x50);
    let f = head + 8;
    // wave type 1 is 16-bit PCM
    out[f] = 1;
    out[f + 1] = u8::from(sound.loop_points.is_some());
    out[f + 2] = channels as u8;
    put16(&mut out, f + 4, sound.rate.min(u32::from(u16::MAX)) as u16);
    put16(&mut out, f + 6, (DS_TIMER_CLOCK / f64::from(sound.rate.max(1))).round().min(f64::from(u16::MAX)) as u16);
    put32(&mut out, f + 8, sound.loop_points.map_or(0, |(start, _)| start.min(frames)) as u32);
    put32(&mut out, f + 0xC, frames as u32);
    put32(&mut out, f + 0x10, (data + 8) as u32);
    put32(&mut out, f + 0x14, blocks as u32);
    put32(&mut out, f + 0x18, block_bytes as u32);
    put32(&mut out, f + 0x1C, STRM_BLOCK_SAMPLES as u32);
    // the last block size is the stride between its channels, padding included
    put32(&mut out, f + 0x20, last_padded as u32);
    put32(&mut out, f + 0x24, last_samples as u32);
    out[data..data + 4].copy_from_slice(b"DATA");
    put32(&mut out, data + 4, (8 + payload) as u32);
    let planar: Vec<Vec<i16>> = (0..channels).map(|c| sound.channel(c, frames)).collect();
    let mut at = data + 8;
    for b in 0..blocks {
        let (first, bytes) = (b * STRM_BLOCK_SAMPLES, if b + 1 == blocks { last_padded } else { block_bytes });
        for samples in &planar {
            let end = (first + STRM_BLOCK_SAMPLES).min(frames);
            for (k, v) in samples[first..end].iter().enumerate() {
                put16(&mut out, at + 2 * k, *v as u16);
            }
            at += bytes;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns a stereo sound of n frames counting up, looping from frame 3.
    fn sound(n: usize) -> Decoded {
        Decoded { samples: (0..2 * n as i16).collect(), channels: 2, rate: 32000, loop_points: Some((3, n)) }
    }

    #[test]
    fn a_riff_file_reads_back_with_its_loop() {
        let wav = crate::wav::encode(&[1, 2, 3, 4, 5, 6], 2, 22050, Some((1, 3)));
        let decoded = read_wav(&wav).unwrap();
        assert_eq!(decoded.channels, 2);
        assert_eq!(decoded.rate, 22050);
        assert_eq!(decoded.loop_points, Some((1, 3)));
    }

    #[test]
    fn a_cwav_reads_back_as_the_same_samples() {
        let s = sound(5000);
        let wave = crate::ctr::cwave::Wave::parse(&cwav(&s)).unwrap();
        assert!(wave.looping);
        assert_eq!((wave.loop_start, wave.loop_end, wave.rate), (3, 5000, 32000));
        // the reader mixes channels to mono
        assert_eq!(wave.samples[10], ((20 + 21) / 2) as i16);
    }

    #[test]
    fn a_strm_reads_back_as_the_same_samples() {
        // an odd last block is padded between its channels
        let s = sound(5001);
        let parsed = crate::sdat::strm::Strm::parse(&strm(&s)).unwrap();
        assert_eq!(parsed.loop_points(), Some((3, 5001)));
        assert_eq!(parsed.decode(), s.samples);
    }

    #[test]
    fn the_extension_follows_the_format() {
        assert_eq!(convert("a.wav", Vec::new(), AudioFormat::Lwav).0, "a.lwav");
        assert_eq!(convert("a.wav", Vec::new(), AudioFormat::Strm).0, "a.wav");
    }
}
