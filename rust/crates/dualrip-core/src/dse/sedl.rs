//! SEDL parsing: sequenced sound effects, several sequences per file.

use super::smdl::{flatten_track, Event};
use super::Error;

/// One sound effect sequence, with its tick resolution and track data.
#[derive(Debug, Clone)]
pub struct Sequence {
    pub tpqn: u16,
    pub tracks: Vec<Vec<u8>>,
}

impl Sequence {
    /// Returns the events of all tracks, sorted by tick.
    pub fn flatten(&self) -> Vec<Event> {
        let mut events = Vec::new();
        for (track_id, track) in self.tracks.iter().enumerate() {
            events.extend(flatten_track(track_id as u8, track));
        }
        events.sort_by_key(|event| event.tick());
        events
    }
}

/// Reads a little-endian u16 at offset at, None when out of range.
fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*data.get(at)?, *data.get(at + 1)?]))
}

/// Reads a little-endian u32 at offset at, None when out of range.
fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes([*data.get(at)?, *data.get(at + 1)?, *data.get(at + 2)?, *data.get(at + 3)?]))
}

/// Returns the offsets of every occurrence of a four-byte token.
fn find_all(data: &[u8], token: &[u8; 4]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut at = 0usize;
    while at + 4 <= data.len() {
        if data[at..at + 4] == *token {
            out.push(at);
        }
        at += 1;
    }
    out
}

/// Returns true for a four-aligned chunk with its declared length inside the file.
fn valid_chunk(data: &[u8], at: usize, magic: &[u8; 4]) -> bool {
    if data.get(at..at + 4) != Some(magic) || at % 4 != 0 {
        return false;
    }
    match u32_at(data, at + 0x0C) {
        Some(len) => at + 0x10 + len as usize <= data.len(),
        None => false,
    }
}

/// Returns the ticks per quarter note from the parameter block ahead of a track chunk, 48 when absent.
fn tpqn_before(data: &[u8], track_offset: usize) -> u16 {
    let low = track_offset.saturating_sub(0x40).max(0x40);
    let mut at = track_offset as isize - 6;
    while at >= low as isize {
        let o = at as usize;
        if data.get(o) == Some(&1) && data.get(o + 1) == Some(&0) && data.get(o + 4) == Some(&1) && data.get(o + 5) == Some(&0xFF) {
            return u16_at(data, o + 2).unwrap_or(48);
        }
        at -= 1;
    }
    48
}

/// Parses a SEDL file into its effect sequences, in file order.
pub fn parse_sedl(data: &[u8]) -> Result<Vec<Sequence>, Error> {
    if data.get(0..4) != Some(b"sedl") {
        return Err(Error::NotSedl);
    }
    let mut marks: Vec<(usize, bool)> = Vec::new();
    for offset in find_all(data, b"trk ") {
        if valid_chunk(data, offset, b"trk ") {
            marks.push((offset, true));
        }
    }
    for offset in find_all(data, b"eoc ") {
        if valid_chunk(data, offset, b"eoc ") {
            marks.push((offset, false));
        }
    }
    marks.sort();
    let mut sequences = Vec::new();
    let mut current: Vec<Vec<u8>> = Vec::new();
    let mut tpqn = 48u16;
    for (offset, is_track) in marks {
        if is_track {
            if current.is_empty() {
                tpqn = tpqn_before(data, offset);
            }
            let len = match u32_at(data, offset + 0x0C) {
                Some(len) => len as usize,
                None => return Err(Error::Truncated),
            };
            let start = offset + 0x14;
            let end = offset + 0x10 + len;
            let events = data.get(start..end).ok_or(Error::Truncated)?.to_vec();
            current.push(events);
        } else if !current.is_empty() {
            sequences.push(Sequence { tpqn, tracks: std::mem::take(&mut current) });
        }
    }
    if !current.is_empty() {
        sequences.push(Sequence { tpqn, tracks: current });
    }
    Ok(sequences)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dse::smdl::Event;

    fn chunk(data: &mut Vec<u8>, at: usize, magic: &[u8; 4], events: &[u8]) {
        while data.len() < at + 0x10 {
            data.push(0);
        }
        data[at..at + 4].copy_from_slice(magic);
        let len = (4 + events.len()) as u32;
        data[at + 0x0C..at + 0x10].copy_from_slice(&len.to_le_bytes());
        data.extend_from_slice(&[0u8; 4]);
        data.extend_from_slice(events);
    }

    fn sedl_with(events: &[u8]) -> Vec<u8> {
        let mut data = b"sedl".to_vec();
        chunk(&mut data, 0x40, b"trk ", events);
        let end = (data.len() + 3) & !3;
        chunk(&mut data, end, b"eoc ", &[]);
        data
    }

    #[test]
    fn one_effect_between_a_track_chunk_and_an_end_chunk() {
        let sequences = parse_sedl(&sedl_with(&[0x40, 0x22, 0x98])).unwrap();
        assert_eq!(sequences.len(), 1);
        assert_eq!(sequences[0].tpqn, 48);
        assert_eq!(sequences[0].tracks.len(), 1);
    }

    #[test]
    fn two_track_groups_give_two_effects() {
        let mut data = b"sedl".to_vec();
        chunk(&mut data, 0x40, b"trk ", &[0x40, 0x22, 0x98]);
        let first_end = (data.len() + 3) & !3;
        chunk(&mut data, first_end, b"eoc ", &[]);
        let second = (data.len() + 3) & !3;
        chunk(&mut data, second, b"trk ", &[0x41, 0x22, 0x98]);
        let second_end = (data.len() + 3) & !3;
        chunk(&mut data, second_end, b"eoc ", &[]);
        assert_eq!(parse_sedl(&data).unwrap().len(), 2);
    }

    #[test]
    fn rejects_a_file_without_the_magic() {
        assert_eq!(parse_sedl(b"nope").unwrap_err(), Error::NotSedl);
    }

    #[test]
    fn events_of_an_effect_are_flattened() {
        let sequences = parse_sedl(&sedl_with(&[0x40, 0x22, 0x98])).unwrap();
        let events = sequences[0].flatten();
        assert_eq!(events.first(), Some(&Event::On { tick: 0, track: 0, midi: 2, velocity: 0x40 }));
    }
}
