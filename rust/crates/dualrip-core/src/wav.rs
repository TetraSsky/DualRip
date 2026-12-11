//! RIFF writer: 16-bit PCM with the loop points in a smpl chunk.

/// Returns a RIFF/WAVE file of interleaved 16-bit samples, with a smpl chunk when a loop is given.
pub fn encode(samples: &[i16], channels: u16, rate: u32, delay_loop: Option<(u32, u32)>) -> Vec<u8> {
    let block_align = channels * 2;
    let mut fmt = Vec::with_capacity(16);
    fmt.extend_from_slice(&1u16.to_le_bytes());
    fmt.extend_from_slice(&channels.to_le_bytes());
    fmt.extend_from_slice(&rate.to_le_bytes());
    fmt.extend_from_slice(&(rate * block_align as u32).to_le_bytes());
    fmt.extend_from_slice(&block_align.to_le_bytes());
    fmt.extend_from_slice(&16u16.to_le_bytes());

    let mut chunks: Vec<(&[u8; 4], Vec<u8>)> = Vec::new();
    let mut payload = Vec::new();
    let data: Vec<u8> = samples.iter().flat_map(|value| value.to_le_bytes()).collect();
    chunks.push((b"fmt ", fmt));
    chunks.push((b"data", data));
    if let Some((start, end)) = delay_loop {
        // smpl header (36 bytes), then one loop (24 bytes)
        let mut smpl = Vec::with_capacity(60);
        for value in [0u32, 0, 1_000_000_000 / rate, 60, 0, 0, 0, 1, 0] {
            smpl.extend_from_slice(&value.to_le_bytes());
        }
        let last = end.saturating_sub(1).max(start);
        for value in [0u32, 0, start, last, 0, 0] {
            smpl.extend_from_slice(&value.to_le_bytes());
        }
        chunks.push((b"smpl", smpl));
    }
    for (id, body) in &chunks {
        payload.extend_from_slice(*id);
        payload.extend_from_slice(&(body.len() as u32).to_le_bytes());
        payload.extend_from_slice(body);
        if body.len() % 2 == 1 {
            payload.push(0);
        }
    }
    let mut out = Vec::with_capacity(payload.len() + 12);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(4 + payload.len() as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(&payload);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn u32_at(data: &[u8], at: usize) -> u32 {
        u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
    }

    #[test]
    fn header_carries_the_riff_and_fmt_fields() {
        let file = encode(&[0, 0, 1, -1], 2, 32728, None);
        assert_eq!(&file[0..4], b"RIFF");
        assert_eq!(u32_at(&file, 4) as usize, file.len() - 8);
        assert_eq!(&file[8..12], b"WAVE");
        assert_eq!(&file[12..16], b"fmt ");
        assert_eq!(u32_at(&file, 16), 16);
        assert_eq!(u16::from_le_bytes([file[20], file[21]]), 1);
        assert_eq!(u16::from_le_bytes([file[22], file[23]]), 2);
        assert_eq!(u32_at(&file, 24), 32728);
        assert_eq!(u32_at(&file, 28), 32728 * 4);
        assert_eq!(u16::from_le_bytes([file[32], file[33]]), 4);
        assert_eq!(u16::from_le_bytes([file[34], file[35]]), 16);
        assert_eq!(&file[36..40], b"data");
        assert_eq!(u32_at(&file, 40), 8);
    }

    #[test]
    fn a_loop_adds_the_smpl_chunk_with_an_inclusive_end() {
        let file = encode(&[0, 0], 2, 32728, Some((100, 500)));
        let at = file.windows(4).position(|w| w == b"smpl").expect("smpl chunk");
        assert_eq!(u32_at(&file, at + 4), 60);
        assert_eq!(u32_at(&file, at + 8 + 8), 1_000_000_000 / 32728);
        assert_eq!(u32_at(&file, at + 8 + 9 * 4 + 8), 100);
        assert_eq!(u32_at(&file, at + 8 + 9 * 4 + 12), 499);
    }

    #[test]
    fn an_odd_chunk_is_padded() {
        let file = encode(&[7], 1, 8000, None);
        assert_eq!(u32_at(&file, 40), 2);
        assert_eq!(file.len(), 12 + 8 + 16 + 8 + 2);
    }

    #[test]
    fn samples_are_little_endian_and_interleaved() {
        let file = encode(&[1, -2], 2, 8000, None);
        let data = &file[44..];
        assert_eq!(i16::from_le_bytes([data[0], data[1]]), 1);
        assert_eq!(i16::from_le_bytes([data[2], data[3]]), -2);
    }
}
