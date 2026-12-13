//! SBNK instrument bank: one record per slot, mapped to notes or key ranges.

/// Offset of the slot count.
const RECORD_COUNT: usize = 0x38;
/// Offset of the first slot record, four bytes each.
const RECORD_TABLE: usize = 0x3C;

/// A key range of a bank slot and the wave it plays.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoteDef {
    /// Record word the note came from.
    pub record: u16,
    /// Lowest key of the range.
    pub low_note: u8,
    /// Highest key of the range.
    pub high_note: u8,
    /// Wave index in its wave archive.
    pub wave: u16,
    /// Wave archive slot of the bank.
    pub wave_archive: u16,
    /// Root note of the wave.
    pub note_number: u8,
    /// Attack byte of the envelope.
    pub attack: u8,
    /// Decay byte of the envelope.
    pub decay: u8,
    /// Sustain byte of the envelope.
    pub sustain: u8,
    /// Release byte of the envelope.
    pub release: u8,
    /// Pan byte of the note.
    pub pan: u8,
}

/// The notes of one bank slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankEntry {
    /// Record type byte of the slot.
    pub record: u8,
    /// Note mappings of the slot.
    pub notes: Vec<NoteDef>,
}

/// Returns the little-endian u16 at an offset, or 0 when it lies past the end.
fn u16_at(data: &[u8], at: usize) -> u16 {
    match data.get(at..at + 2) {
        Some(bytes) => u16::from_le_bytes([bytes[0], bytes[1]]),
        None => 0,
    }
}

/// Returns the note definition of twelve bytes at offset at, for the keys low to high.
fn note_fields(data: &[u8], at: usize, low: u8, high: u8, record: u16) -> NoteDef {
    NoteDef {
        record,
        low_note: low,
        high_note: high,
        wave: u16_at(data, at),
        wave_archive: u16_at(data, at + 2),
        note_number: data.get(at + 4).copied().unwrap_or(0),
        attack: data.get(at + 5).copied().unwrap_or(0),
        decay: data.get(at + 6).copied().unwrap_or(0),
        sustain: data.get(at + 7).copied().unwrap_or(0),
        release: data.get(at + 8).copied().unwrap_or(0),
        pan: data.get(at + 9).copied().unwrap_or(0),
    }
}

/// Returns the note definition at offset at, preceded by its record word.
fn range_note(data: &[u8], at: usize, low: u8, high: u8) -> NoteDef {
    let record = u16_at(data, at);
    note_fields(data, at + 2, low, high, record)
}

/// Returns one entry per slot of an SBNK blob.
pub fn parse(data: &[u8]) -> Vec<BankEntry> {
    let count = match data.get(RECORD_COUNT..RECORD_COUNT + 4) {
        Some(bytes) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize,
        None => return Vec::new(),
    };
    let room = data.len().saturating_sub(RECORD_TABLE) / 4;
    let count = count.min(room);
    let mut entries = Vec::with_capacity(count);
    let mut at = RECORD_TABLE;
    for _ in 0..count {
        let record = data.get(at).copied().unwrap_or(0);
        let offset = u16_at(data, at + 1) as usize;
        at += 4;
        let mut entry = BankEntry { record, notes: Vec::new() };
        // 0 is empty, 16 maps each key of a range, 17 holds up to eight key ranges
        match record {
            0 => {}
            16 => {
                let low = data.get(offset).copied().unwrap_or(0);
                let high = data.get(offset + 1).copied().unwrap_or(0);
                let mut p = offset + 2;
                for key in low..=high {
                    entry.notes.push(range_note(data, p, key, key));
                    p += 12;
                }
            }
            17 => {
                let ranges = crate::slice(data, offset, offset + 8);
                let mut p = offset + 8;
                for (index, &high) in ranges.iter().enumerate() {
                    if high == 0 {
                        break;
                    }
                    let low = if index == 0 { 0 } else { ranges[index - 1].wrapping_add(1) };
                    entry.notes.push(range_note(data, p, low, high));
                    p += 12;
                }
            }
            _ => entry.notes.push(note_fields(data, offset, 0, 127, u16::from(record))),
        }
        entries.push(entry);
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a bank with one direct slot, one key-range slot and one multi-range slot.
    fn bank_bytes() -> Vec<u8> {
        let mut data = vec![0u8; 0x100];
        data[RECORD_COUNT..RECORD_COUNT + 4].copy_from_slice(&3u32.to_le_bytes());
        data[RECORD_TABLE] = 5;
        data[RECORD_TABLE + 1..RECORD_TABLE + 3].copy_from_slice(&0x60u16.to_le_bytes());
        data[RECORD_TABLE + 4] = 16;
        data[RECORD_TABLE + 5..RECORD_TABLE + 7].copy_from_slice(&0x70u16.to_le_bytes());
        data[RECORD_TABLE + 8] = 17;
        data[RECORD_TABLE + 9..RECORD_TABLE + 11].copy_from_slice(&0x90u16.to_le_bytes());

        data[0x60..0x62].copy_from_slice(&1u16.to_le_bytes());
        data[0x62..0x64].copy_from_slice(&2u16.to_le_bytes());
        data[0x64] = 60;
        data[0x65] = 3;

        data[0x70] = 60;
        data[0x71] = 61;
        data[0x72..0x74].copy_from_slice(&7u16.to_le_bytes());
        data[0x74..0x76].copy_from_slice(&7u16.to_le_bytes());
        data[0x78] = 60;
        data[0x7E..0x80].copy_from_slice(&8u16.to_le_bytes());
        data[0x80..0x82].copy_from_slice(&8u16.to_le_bytes());
        data[0x84] = 61;

        data[0x90] = 40;
        data[0x91] = 80;
        data[0x98..0x9A].copy_from_slice(&9u16.to_le_bytes());
        data[0x9A..0x9C].copy_from_slice(&9u16.to_le_bytes());
        data[0x9E] = 50;
        data[0xA4..0xA6].copy_from_slice(&10u16.to_le_bytes());
        data[0xA6..0xA8].copy_from_slice(&10u16.to_le_bytes());
        data[0xAA] = 70;
        data
    }

    #[test]
    fn a_direct_record_maps_every_key_to_one_wave() {
        let entries = parse(&bank_bytes());
        assert_eq!(entries.len(), 3);
        assert_eq!(entries[0].record, 5);
        assert_eq!(entries[0].notes.len(), 1);
        assert_eq!(entries[0].notes[0].low_note, 0);
        assert_eq!(entries[0].notes[0].high_note, 127);
        assert_eq!(entries[0].notes[0].wave, 1);
        assert_eq!(entries[0].notes[0].note_number, 60);
        assert_eq!(entries[0].notes[0].attack, 3);
    }

    #[test]
    fn a_key_range_record_maps_one_note_per_key() {
        let entries = parse(&bank_bytes());
        assert_eq!(entries[1].notes.len(), 2);
        assert_eq!(entries[1].notes[0].low_note, 60);
        assert_eq!(entries[1].notes[0].high_note, 60);
        assert_eq!(entries[1].notes[0].wave, 7);
        assert_eq!(entries[1].notes[1].high_note, 61);
        assert_eq!(entries[1].notes[1].wave, 8);
    }

    #[test]
    fn a_multi_range_record_chains_its_boundaries() {
        let entries = parse(&bank_bytes());
        assert_eq!(entries[2].notes.len(), 2);
        assert_eq!(entries[2].notes[0].low_note, 0);
        assert_eq!(entries[2].notes[0].high_note, 40);
        assert_eq!(entries[2].notes[1].low_note, 41);
        assert_eq!(entries[2].notes[1].high_note, 80);
        assert_eq!(entries[2].notes[1].note_number, 70);
    }
}
