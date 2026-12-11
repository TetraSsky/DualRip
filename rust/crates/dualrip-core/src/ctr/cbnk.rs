//! 3DS CBNK instrument banks: wave table, instrument trees and velocity regions.

use crate::dse::Error;

/// Reference type of a node with one child.
const REF_DIRECT: u16 = 0x6000;
/// Reference type of a node indexed by value bounds.
const REF_INDEX: u16 = 0x6001;
/// Reference type of a node covering a key range.
const REF_RANGE: u16 = 0x6002;

/// One velocity region: the wave and playback parameters of a note.
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub war_slot: u32,
    pub wav_index: u32,
    pub org_key: i8,
    pub volume: u8,
    pub pan: i8,
    pub pitch: f32,
    pub interp: u8,
    pub attack: u8,
    pub decay: u8,
    pub sustain: u8,
    pub hold: u8,
    pub release: u8,
}

/// One level of an instrument tree.
#[derive(Debug, Clone)]
pub enum Node {
    Direct(Option<Box<Node>>),
    Range { start: u8, end: u8, entries: Vec<Option<Node>> },
    Index { bounds: Vec<u8>, entries: Vec<Option<Node>> },
    Region(Region),
}

/// A parsed instrument bank.
pub struct Cbnk {
    data: Vec<u8>,
    pub waves: Vec<(u32, u32)>,
    pub instruments: Vec<Option<Node>>,
}

/// Reinterprets one byte as a signed value.
fn s8(value: u8) -> i8 {
    value as i8
}

impl Cbnk {
    /// Returns a bank with its wave table and instrument trees, from raw CBNK bytes.
    pub fn parse(raw: &[u8]) -> Result<Cbnk, Error> {
        let data: &[u8] = raw;
        if data.get(0..4) != Some(b"CBNK") {
            return Err(Error::NotCtr);
        }
        let sections = crate::ctr::csar::sections(data)?;
        let info = sections.iter().find(|(id, _, _)| *id == 0x5800).map(|(_, offset, _)| *offset).ok_or(Error::Truncated)?;
        let base = info + 8;
        let (_, wave_offset) = crate::ctr::csar::read_ref(data, base).ok_or(Error::Truncated)?;
        let (_, instrument_offset) = crate::ctr::csar::read_ref(data, base + 8).ok_or(Error::Truncated)?;
        let mut bank = Cbnk { data: data.to_vec(), waves: Vec::new(), instruments: Vec::new() };

        if wave_offset != -1 {
            let table = (base as i64 + i64::from(wave_offset)) as usize;
            let count = crate::ctr::csar::u32_at(data, table).ok_or(Error::Truncated)? as usize;
            for index in 0..count {
                let at = table + 4 + index * 8;
                let war_id = crate::ctr::csar::u32_at(data, at).ok_or(Error::Truncated)?;
                let wav_index = crate::ctr::csar::u32_at(data, at + 4).ok_or(Error::Truncated)?;
                bank.waves.push((war_id & 0x00FF_FFFF, wav_index));
            }
        }

        if instrument_offset != -1 {
            let table = (base as i64 + i64::from(instrument_offset)) as usize;
            let count = crate::ctr::csar::u32_at(data, table).ok_or(Error::Truncated)? as usize;
            for index in 0..count {
                let (_, offset) = crate::ctr::csar::read_ref(data, table + 4 + index * 8).ok_or(Error::Truncated)?;
                let node = if offset == -1 { None } else { bank.read_node((table as i64 + i64::from(offset)) as usize, 0)? };
                bank.instruments.push(node);
            }
        }
        Ok(bank)
    }

    /// Reads one node of an instrument tree, a region at depth two.
    fn read_node(&self, off: usize, depth: usize) -> Result<Option<Node>, Error> {
        if depth == 2 {
            return Ok(Some(Node::Region(self.read_region(off)?)));
        }
        let (id, offset) = crate::ctr::csar::read_ref(&self.data, off).ok_or(Error::Truncated)?;
        if offset == -1 {
            return Ok(None);
        }
        let table = (off as i64 + i64::from(offset)) as usize;
        let child = |offset: i32| -> Result<Option<Node>, Error> {
            if offset == -1 {
                Ok(None)
            } else {
                self.read_node((table as i64 + i64::from(offset)) as usize, depth + 1)
            }
        };
        match id {
            REF_DIRECT => {
                let (_, offset) = crate::ctr::csar::read_ref(&self.data, table).ok_or(Error::Truncated)?;
                Ok(Some(Node::Direct(child(offset)?.map(Box::new))))
            }
            REF_RANGE => {
                let bytes = self.data.get(table..table + 2).ok_or(Error::Truncated)?;
                let (start, end) = (bytes[0], bytes[1]);
                let mut entries = Vec::new();
                for index in 0..=(end as i32 - start as i32) {
                    let (_, offset) = crate::ctr::csar::read_ref(&self.data, table + 4 + index as usize * 8).ok_or(Error::Truncated)?;
                    entries.push(child(offset)?);
                }
                Ok(Some(Node::Range { start, end, entries }))
            }
            REF_INDEX => {
                let count = crate::ctr::csar::u32_at(&self.data, table).ok_or(Error::Truncated)? as usize;
                let bounds = self.data.get(table + 4..table + 4 + count).ok_or(Error::Truncated)?.to_vec();
                let position = table + 4 + ((count + 3) & !3);
                let mut entries = Vec::new();
                for index in 0..count {
                    let (_, offset) = crate::ctr::csar::read_ref(&self.data, position + index * 8).ok_or(Error::Truncated)?;
                    entries.push(child(offset)?);
                }
                Ok(Some(Node::Index { bounds, entries }))
            }
            _ => Err(Error::Truncated),
        }
    }

    /// Reads the region at offset off, with its envelope when the table is present.
    fn read_region(&self, off: usize) -> Result<Region, Error> {
        let wave_index = crate::ctr::csar::u32_at(&self.data, off).ok_or(Error::Truncated)? as usize;
        let flags = crate::ctr::csar::u32_at(&self.data, off + 4).ok_or(Error::Truncated)?;
        let (war_slot, wav_index) = self.waves.get(wave_index).copied().ok_or(Error::Truncated)?;
        let mut values: Vec<(usize, u32)> = Vec::new();
        let mut position = off + 8;
        for bit in 0..32 {
            if flags & (1 << bit) != 0 {
                let value = crate::ctr::csar::u32_at(&self.data, position).ok_or(Error::Truncated)?;
                values.push((bit, value));
                position += 4;
            }
        }
        let value = |bit: usize| values.iter().find(|(index, _)| *index == bit).map(|(_, v)| *v);
        let mut region = Region {
            war_slot,
            wav_index,
            org_key: s8((value(0).unwrap_or(60) & 0xFF) as u8),
            volume: (value(1).unwrap_or(127) & 0xFF) as u8,
            pan: s8((value(2).unwrap_or(64) & 0xFF) as u8),
            pitch: f32::from_bits(value(3).unwrap_or(0x3F80_0000)),
            interp: ((value(4).unwrap_or(0) >> 16) & 0xFF) as u8,
            attack: 127,
            decay: 127,
            sustain: 127,
            hold: 127,
            release: 127,
        };
        if let Some(envelope) = value(9) {
            if envelope != 0xFFFF_FFFF {
                let at = off + envelope as usize;
                let (_, offset) = crate::ctr::csar::read_ref(&self.data, at).ok_or(Error::Truncated)?;
                if offset != -1 {
                    let start = (at as i64 + i64::from(offset)) as usize;
                    let bytes = self.data.get(start..start + 5).ok_or(Error::Truncated)?;
                    region.attack = bytes[0];
                    region.decay = bytes[1];
                    region.sustain = bytes[2];
                    region.hold = bytes[3];
                    region.release = bytes[4];
                }
            }
        }
        Ok(region)
    }

    /// Returns the node one value selects, if the tree has it.
    fn select(node: &Node, value: i32) -> Option<&Node> {
        match node {
            Node::Direct(child) => child.as_deref(),
            Node::Range { start, end, entries } => {
                if i32::from(*start) <= value && value <= i32::from(*end) {
                    entries.get((value - i32::from(*start)) as usize)?.as_ref()
                } else {
                    None
                }
            }
            Node::Index { bounds, entries } => {
                for (index, bound) in bounds.iter().enumerate() {
                    if value <= i32::from(*bound) {
                        return entries.get(index)?.as_ref();
                    }
                }
                None
            }
            Node::Region(_) => None,
        }
    }

    /// Returns the region a program plays for one key and velocity.
    pub fn lookup(&self, program: usize, key: i32, velocity: i32) -> Option<&Region> {
        let instrument = self.instruments.get(program)?.as_ref()?;
        let key_region = Cbnk::select(instrument, key)?;
        if let Node::Region(region) = key_region {
            return Some(region);
        }
        match Cbnk::select(key_region, velocity)? {
            Node::Region(region) => Some(region),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_bank() -> Vec<u8> {
        let mut data = vec![0u8; 0x200];
        data[0..4].copy_from_slice(b"CBNK");
        data[0x10..0x12].copy_from_slice(&1u16.to_le_bytes());
        data[0x14..0x16].copy_from_slice(&0x5800u16.to_le_bytes());
        data[0x18..0x1C].copy_from_slice(&0x40u32.to_le_bytes());

        let base = 0x48i64;
        data[0x48..0x4A].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0x4C..0x50].copy_from_slice(&((0x60 - base) as i32).to_le_bytes());
        data[0x50..0x52].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0x54..0x58].copy_from_slice(&((0x80 - base) as i32).to_le_bytes());

        data[0x60..0x64].copy_from_slice(&1u32.to_le_bytes());
        data[0x64..0x68].copy_from_slice(&4u32.to_le_bytes());
        data[0x68..0x6C].copy_from_slice(&0u32.to_le_bytes());

        data[0x80..0x84].copy_from_slice(&1u32.to_le_bytes());
        data[0x84..0x86].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0x88..0x8C].copy_from_slice(&((0xA0i64 - 0x80) as i32).to_le_bytes());

        data[0xA0..0xA2].copy_from_slice(&0x6000u16.to_le_bytes());
        data[0xA4..0xA8].copy_from_slice(&((0xB0i64 - 0xA0) as i32).to_le_bytes());
        data[0xB0..0xB2].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0xB4..0xB8].copy_from_slice(&((0xC0i64 - 0xB0) as i32).to_le_bytes());

        data[0xC0..0xC2].copy_from_slice(&0x6000u16.to_le_bytes());
        data[0xC4..0xC8].copy_from_slice(&((0xD0i64 - 0xC0) as i32).to_le_bytes());
        data[0xD0..0xD2].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0xD4..0xD8].copy_from_slice(&((0xE0i64 - 0xD0) as i32).to_le_bytes());
        data
    }

    #[test]
    fn a_bank_resolves_a_program_to_its_wave() {
        let data = sample_bank();
        let bank = Cbnk::parse(&data).expect("parsed");
        assert_eq!(bank.waves, vec![(4, 0)]);
        assert_eq!(bank.instruments.len(), 1);
        let region = bank.lookup(0, 60, 100).expect("a region");
        assert_eq!(region.war_slot, 4);
        assert_eq!(region.wav_index, 0);
        assert_eq!(region.org_key, 60);
        assert_eq!(region.volume, 127);
        assert_eq!(region.pan, 64);
        assert_eq!(region.pitch, 1.0);
        assert_eq!(region.interp, 0);
        assert_eq!((region.attack, region.decay, region.sustain, region.hold, region.release), (127, 127, 127, 127, 127));
        assert!(bank.lookup(5, 60, 100).is_none());
    }

    #[test]
    fn a_file_that_is_not_a_bank_is_refused() {
        let mut data = sample_bank();
        data[1] = b'X';
        assert!(Cbnk::parse(&data).is_err());
    }
}
