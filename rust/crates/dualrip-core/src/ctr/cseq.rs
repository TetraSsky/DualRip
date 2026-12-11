//! 3DS CSEQ sequences: the DATA bytecode and the LABL entry points.

use crate::dse::Error;

/// One parsed sequence: its bytecode and its named entry points.
pub struct Sequence {
    pub blob: Vec<u8>,
    pub labels: Vec<(String, i32)>,
}

impl Sequence {
    /// Returns the offset of one named entry point.
    pub fn label(&self, name: &str) -> Option<i32> {
        self.labels.iter().find(|(label, _)| label == name).map(|(_, offset)| *offset)
    }
}

/// Returns the DATA payload and the LABL entry points of a CSEQ file.
pub fn parse_cseq(data: &[u8]) -> Result<Sequence, Error> {
    if data.get(0..4) != Some(b"CSEQ") {
        return Err(Error::NotCtr);
    }
    let sections = crate::ctr::csar::sections(data)?;
    let mut blob = Vec::new();
    let mut labels = Vec::new();
    for (_, offset, size) in &sections {
        match data.get(*offset..*offset + 4) {
            Some(b"DATA") => {
                blob = data.get(offset + 8..offset + size).ok_or(Error::Truncated)?.to_vec();
            }
            Some(b"LABL") => {
                let base = offset + 8;
                let count = crate::ctr::csar::u32_at(data, base).ok_or(Error::Truncated)? as usize;
                for index in 0..count {
                    let (_, entry_offset) = crate::ctr::csar::read_ref(data, base + 4 + index * 8).ok_or(Error::Truncated)?;
                    let entry = (base as i64 + i64::from(entry_offset)) as usize;
                    let (_, data_offset) = crate::ctr::csar::read_ref(data, entry).ok_or(Error::Truncated)?;
                    let length = crate::ctr::csar::u32_at(data, entry + 8).ok_or(Error::Truncated)? as usize;
                    let name: String = data.get(entry + 12..entry + 12 + length).ok_or(Error::Truncated)?.iter().map(|&byte| byte as char).collect();
                    labels.push((name, data_offset));
                }
            }
            _ => {}
        }
    }
    Ok(Sequence { blob, labels })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cseq() -> Vec<u8> {
        let mut data = vec![0u8; 0x200];
        data[0..4].copy_from_slice(b"CSEQ");
        data[0x10..0x12].copy_from_slice(&2u16.to_le_bytes());
        for (index, (offset, size)) in [(0x40u32, 0x20u32), (0x80, 0x40)].iter().enumerate() {
            let at = 0x14 + index * 0x0C;
            data[at..at + 2].copy_from_slice(&(0x5000u16 + index as u16).to_le_bytes());
            data[at + 4..at + 8].copy_from_slice(&offset.to_le_bytes());
            data[at + 8..at + 12].copy_from_slice(&size.to_le_bytes());
        }
        data[0x40..0x44].copy_from_slice(b"DATA");
        data[0x48..0x4C].copy_from_slice(&[0xFF, 0x80, 0x00, 0xFF]);

        data[0x80..0x84].copy_from_slice(b"LABL");
        let base = 0x88usize;
        data[base..base + 4].copy_from_slice(&1u32.to_le_bytes());
        data[base + 4..base + 6].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[base + 8..base + 12].copy_from_slice(&0x10i32.to_le_bytes());
        let entry = base + 0x10;
        data[entry..entry + 2].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[entry + 4..entry + 8].copy_from_slice(&0i32.to_le_bytes());
        data[entry + 8..entry + 12].copy_from_slice(&4u32.to_le_bytes());
        data[entry + 12..entry + 16].copy_from_slice(b"MAIN");
        data
    }

    #[test]
    fn a_cseq_exposes_its_bytecode_and_labels() {
        let data = sample_cseq();
        let sequence = parse_cseq(&data).expect("parsed");
        assert_eq!(sequence.blob.len(), 24);
        assert_eq!(&sequence.blob[..4], &[0xFF, 0x80, 0x00, 0xFF]);
        assert_eq!(sequence.labels, vec![("MAIN".to_string(), 0)]);
        assert_eq!(sequence.label("MAIN"), Some(0));
        assert_eq!(sequence.label("TAIL"), None);
    }

    #[test]
    fn a_file_that_is_not_a_cseq_is_refused() {
        let mut data = sample_cseq();
        data[0] = b'X';
        assert!(parse_cseq(&data).is_err());
    }
}
