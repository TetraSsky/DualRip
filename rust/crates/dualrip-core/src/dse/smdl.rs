//! SMDL sequence parsing: song and track chunks and their event bytecode.

use super::Error;

/// Rest length in ticks for each pause opcode, from 0x80 to 0x8F.
pub const PAUSE_TICKS: [i64; 16] = [96, 72, 64, 48, 36, 32, 24, 18, 16, 12, 9, 8, 6, 4, 3, 2];

/// Returns the argument byte count of a parameter opcode, zero when the opcode carries no argument.
pub fn param_len(op: u8) -> usize {
    match op {
        0xAB | 0x95 | 0x9C | 0xA9 | 0xAA | 0xB1 | 0xB2 | 0xB3 | 0xB5 | 0xB6 | 0xBC | 0xBE | 0xBF | 0xC0 | 0xC3 | 0xD0 | 0xD1 | 0xD2 | 0xDB | 0xDF
        | 0xE1 | 0xE7 | 0xE9 | 0xEF | 0xF6 => 1,
        0xCB | 0xF8 | 0xA8 | 0xB4 | 0xD5 | 0xD6 | 0xD8 | 0xF2 => 2,
        0xAF | 0xD4 | 0xE2 | 0xEA | 0xF3 => 3,
        0xDD | 0xE5 | 0xED | 0xF1 => 4,
        0xDC | 0xE4 | 0xEC | 0xF0 => 5,
        _ => 0,
    }
}

/// One timeline event, already resolved to absolute ticks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    On { tick: i64, track: u8, midi: i32, velocity: u8 },
    Off { tick: i64, track: u8, midi: i32 },
    Tempo { tick: i64, bpm: u8 },
    Program { tick: i64, track: u8, program: u8 },
    Bend { tick: i64, track: u8, value: i16 },
    BendRange { tick: i64, track: u8, value: u8 },
    Volume { tick: i64, track: u8, value: u8 },
    Expression { tick: i64, track: u8, value: u8 },
    Pan { tick: i64, track: u8, value: u8 },
}

impl Event {
    /// Returns the absolute tick of the event.
    pub fn tick(&self) -> i64 {
        match self {
            Event::On { tick, .. }
            | Event::Off { tick, .. }
            | Event::Tempo { tick, .. }
            | Event::Program { tick, .. }
            | Event::Bend { tick, .. }
            | Event::BendRange { tick, .. }
            | Event::Volume { tick, .. }
            | Event::Expression { tick, .. }
            | Event::Pan { tick, .. } => *tick,
        }
    }

    /// Returns the one-line text form of the event.
    pub fn line(&self) -> String {
        match self {
            Event::On { tick, track, midi, velocity } => {
                format!("{tick} on {track} {midi} {velocity}")
            }
            Event::Off { tick, track, midi } => format!("{tick} off {track} {midi}"),
            Event::Tempo { tick, bpm } => format!("{tick} tempo {bpm}"),
            Event::Program { tick, track, program } => format!("{tick} prog {track} {program}"),
            Event::Bend { tick, track, value } => format!("{tick} bend {track} {value}"),
            Event::BendRange { tick, track, value } => format!("{tick} bend_range {track} {value}"),
            Event::Volume { tick, track, value } => format!("{tick} vol {track} {value}"),
            Event::Expression { tick, track, value } => format!("{tick} expr {track} {value}"),
            Event::Pan { tick, track, value } => format!("{tick} pan {track} {value}"),
        }
    }
}

/// A parsed SMDL sequence, with its resolution and raw track data.
#[derive(Debug, Clone)]
pub struct Smdl {
    pub tpqn: u16,
    pub tracks: Vec<Vec<u8>>,
}

/// Reads a little-endian u16 at offset at, None when out of range.
fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*data.get(at)?, *data.get(at + 1)?]))
}

/// Reads a little-endian u32 at offset at, None when out of range.
fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes([*data.get(at)?, *data.get(at + 1)?, *data.get(at + 2)?, *data.get(at + 3)?]))
}

impl Smdl {
    /// Returns the sequence of an SMDL file, its resolution and track data, or an error when it is not one.
    pub fn parse(data: &[u8]) -> Result<Smdl, Error> {
        if data.get(0..4) != Some(b"smdl") {
            return Err(Error::NotSmdl);
        }
        if data.get(0x40..0x44) != Some(b"song") {
            return Err(Error::NoSongChunk);
        }
        let tpqn = u16_at(data, 0x40 + 0x12).ok_or(Error::Truncated)?;
        let track_count = *data.get(0x40 + 0x16).ok_or(Error::Truncated)?;
        let mut tracks = Vec::with_capacity(track_count as usize);
        let mut at = 0x40 + 0x40;
        for _ in 0..track_count {
            while at < data.len() && data.get(at..at + 4) != Some(b"trk ") {
                at += 1;
            }
            let chunk_len = u32_at(data, at + 0x0C).ok_or(Error::Truncated)? as usize;
            let start = at + 0x10 + 4;
            let end = at + 0x10 + chunk_len;
            let events = data.get(start..end).ok_or(Error::Truncated)?.to_vec();
            tracks.push(events);
            at = (at + 0x10 + chunk_len + 3) & !3;
        }
        Ok(Smdl { tpqn, tracks })
    }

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

/// Walks one track's bytecode into timeline events.
pub fn flatten_track(track_id: u8, ev: &[u8]) -> Vec<Event> {
    let mut out = Vec::new();
    let mut p = 0usize;
    let mut cur: i64 = 0;
    let mut octave: i64 = 0;
    let mut last_len: u32 = 0;
    let mut last_delay: i64 = 0;
    let at = |index: usize| ev.get(index).copied();
    while p < ev.len() {
        let b = ev[p];
        p += 1;
        if b <= 0x7F {
            let Some(nd) = at(p) else { break };
            p += 1;
            let nbp = (nd >> 6) as usize;
            octave += ((nd >> 4) & 3) as i64 - 2;
            let note = (nd & 0x0F) as i32;
            let dur: u32 = if nbp > 0 {
                let mut value: u32 = 0;
                let mut ok = true;
                for _ in 0..nbp {
                    match at(p) {
                        Some(byte) => value = (value << 8) | byte as u32,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                    p += 1;
                }
                if !ok {
                    break;
                }
                last_len = value;
                value
            } else {
                last_len
            };
            let midi = (12 * octave + note as i64) as i32;
            out.push(Event::On { tick: cur, track: track_id, midi, velocity: b });
            if dur != 0xFF_FFFF {
                out.push(Event::Off { tick: cur + dur as i64, track: track_id, midi });
            }
        } else if (0x80..=0x8F).contains(&b) {
            last_delay = PAUSE_TICKS[(b - 0x80) as usize];
            cur += last_delay;
        } else if b == 0x90 {
            cur += last_delay;
        } else if b == 0x91 {
            let Some(value) = at(p) else { break };
            p += 1;
            last_delay += value as i64;
            cur += last_delay;
        } else if b == 0x92 {
            let Some(value) = at(p) else { break };
            p += 1;
            last_delay = value as i64;
            cur += last_delay;
        } else if b == 0x93 {
            let (Some(lo), Some(hi)) = (at(p), at(p + 1)) else { break };
            p += 2;
            last_delay = lo as i64 | (hi as i64) << 8;
            cur += last_delay;
        } else if b == 0x94 {
            let (Some(a), Some(b2), Some(c)) = (at(p), at(p + 1), at(p + 2)) else { break };
            p += 3;
            last_delay = a as i64 | (b2 as i64) << 8 | (c as i64) << 16;
            cur += last_delay;
        } else if b == 0x98 {
            break;
        } else if b == 0x99 {
            // no-op
        } else if b == 0xA0 {
            let Some(value) = at(p) else { break };
            p += 1;
            octave = value as i64;
        } else if b == 0xA1 {
            let Some(value) = at(p) else { break };
            p += 1;
            octave += value as i64;
        } else if b == 0xA4 || b == 0xA5 {
            let Some(value) = at(p) else { break };
            p += 1;
            out.push(Event::Tempo { tick: cur, bpm: value });
        } else if b == 0xAC {
            let Some(value) = at(p) else { break };
            p += 1;
            out.push(Event::Program { tick: cur, track: track_id, program: value });
        } else if b == 0xD7 {
            let (Some(hi), Some(lo)) = (at(p), at(p + 1)) else { break };
            p += 2;
            let value = (u16::from(hi) << 8 | u16::from(lo)) as i16;
            out.push(Event::Bend { tick: cur, track: track_id, value });
        } else if b == 0xDB {
            let Some(value) = at(p) else { break };
            p += 1;
            out.push(Event::BendRange { tick: cur, track: track_id, value });
        } else if b == 0xE0 {
            let Some(value) = at(p) else { break };
            p += 1;
            out.push(Event::Volume { tick: cur, track: track_id, value });
        } else if b == 0xE3 {
            let Some(value) = at(p) else { break };
            p += 1;
            out.push(Event::Expression { tick: cur, track: track_id, value });
        } else if b == 0xE8 {
            let Some(value) = at(p) else { break };
            p += 1;
            out.push(Event::Pan { tick: cur, track: track_id, value });
        } else {
            p += param_len(b);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smdl_with_tracks(blocks: &[&[u8]]) -> Vec<u8> {
        let mut data = vec![0u8; 0x90];
        data[0..4].copy_from_slice(b"smdl");
        data[0x40..0x44].copy_from_slice(b"song");
        data[0x52..0x54].copy_from_slice(&48u16.to_le_bytes());
        data[0x56] = blocks.len() as u8;
        for (index, events) in blocks.iter().enumerate() {
            let at = if index == 0 { 0x80 } else { (data.len() + 3) & !3 };
            while data.len() < at + 0x10 {
                data.push(0);
            }
            data[at..at + 4].copy_from_slice(b"trk ");
            let len = (4 + events.len()) as u32;
            data[at + 0x0C..at + 0x10].copy_from_slice(&len.to_le_bytes());
            data.extend_from_slice(&[0u8; 4]);
            data.extend_from_slice(events);
        }
        data
    }

    fn smdl_with(events: &[u8]) -> Vec<u8> {
        smdl_with_tracks(&[events])
    }

    #[test]
    fn parses_header_and_one_track() {
        let smdl = Smdl::parse(&smdl_with(&[0x98])).unwrap();
        assert_eq!(smdl.tpqn, 48);
        assert_eq!(smdl.tracks.len(), 1);
    }

    #[test]
    fn rejects_a_file_without_the_magic() {
        assert_eq!(Smdl::parse(b"nope").unwrap_err(), Error::NotSmdl);
    }

    #[test]
    fn rejects_a_missing_song_chunk() {
        let mut data = smdl_with(&[0x98]);
        data[0x40] = b'x';
        assert_eq!(Smdl::parse(&data).unwrap_err(), Error::NoSongChunk);
    }

    #[test]
    fn note_with_duration_gives_on_and_off() {
        let events = flatten_track(0, &[0x3C, 0x62, 0x60, 0x80, 0x98]);
        assert_eq!(events, vec![Event::On { tick: 0, track: 0, midi: 2, velocity: 0x3C }, Event::Off { tick: 96, track: 0, midi: 2 },]);
    }

    #[test]
    fn held_note_has_no_off_event() {
        let events = flatten_track(0, &[0x40, 0xE2, 0xFF, 0xFF, 0xFF, 0x98]);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], Event::On { .. }));
    }

    #[test]
    fn bend_is_read_big_endian_and_signed() {
        let events = flatten_track(3, &[0xD7, 0xFE, 0x00, 0x98]);
        assert_eq!(events, vec![Event::Bend { tick: 0, track: 3, value: -512 }]);
    }

    #[test]
    fn parameter_opcodes_advance_by_their_length() {
        let events = flatten_track(0, &[0xE4, 1, 2, 3, 4, 5, 0xE0, 100, 0x98]);
        assert_eq!(events, vec![Event::Volume { tick: 0, track: 0, value: 100 }]);
    }

    #[test]
    fn tracks_are_merged_in_stable_tick_order() {
        let smdl = Smdl::parse(&smdl_with_tracks(&[&[0x40, 0x22, 0x80, 0x98], &[0x41, 0x22, 0x80, 0x98]])).unwrap();
        assert_eq!(smdl.tracks.len(), 2);
        let merged = smdl.flatten();
        assert_eq!(merged.len(), 4);
        assert!(matches!(merged[0], Event::On { track: 0, .. }));
        assert!(matches!(merged[1], Event::Off { track: 0, .. }));
        assert!(matches!(merged[2], Event::On { track: 1, .. }));
        assert!(matches!(merged[3], Event::Off { track: 1, .. }));
    }
}
