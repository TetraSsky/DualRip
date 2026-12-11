//! Parses the SDAT sound archive and its info tables.

pub mod channel;
pub mod cprims;
pub mod info;
pub mod render;
pub mod sbnk;
pub mod sequencer;
pub mod strm;
pub mod swar;
pub mod tables;

use std::sync::Arc;

use crate::dse::Error;

/// File id that marks a null slot.
const NO_FILE: u32 = 0xFFFF_FFFF;

/// A standalone SSEQ entry of the info table.
#[derive(Debug, Clone, Default)]
pub struct Sequence {
    /// Name from the symbol block.
    pub name: Option<String>,
    /// File index in the archive, None for a null slot.
    pub file_id: Option<u32>,
    /// Bank slot the sequence plays with.
    pub bank_id: u16,
    /// Volume of the entry.
    pub volume: u8,
    /// Channel priority of the entry.
    pub channel_pressure: u8,
    /// Player index of the entry.
    pub player: u8,
}

/// One sequence of an SSAR archive.
#[derive(Debug, Clone, Default)]
pub struct ArchiveEntry {
    /// Name from the symbol block.
    pub name: Option<String>,
    /// Offset of the sequence in the event blob, -1 for a null slot.
    pub offset: i32,
    /// Bank slot the sequence plays with.
    pub bank_id: u16,
    /// Volume of the entry.
    pub volume: u8,
    /// Channel priority of the entry.
    pub channel_pressure: u8,
    /// Player index of the entry.
    pub player: u8,
}

/// A sequence archive (SSAR) entry of the info table.
#[derive(Debug, Clone, Default)]
pub struct SequenceArchive {
    /// Name from the symbol block.
    pub name: Option<String>,
    /// Sequences of the archive.
    pub entries: Vec<ArchiveEntry>,
    /// Event blob the entries point into.
    pub events: Vec<u8>,
    /// File index in the archive, None for a null slot.
    pub file_id: Option<u32>,
}

/// A bank (SBNK) entry of the info table.
#[derive(Debug, Clone, Default)]
pub struct BankSlot {
    /// Name from the symbol block.
    pub name: Option<String>,
    /// File index in the archive, None for a null slot.
    pub file_id: Option<u32>,
    /// Wave archive slot of each of the four wave positions, None when unused.
    pub wave_ids: [Option<u16>; 4],
}

/// A wave archive (SWAR) entry of the info table.
#[derive(Debug, Clone, Default)]
pub struct WaveArchive {
    /// Name from the symbol block.
    pub name: Option<String>,
    /// File index in the archive, None for a null slot.
    pub file_id: Option<u32>,
}

/// A stream (STRM) entry of the info table.
#[derive(Debug, Clone, Default)]
pub struct StreamSlot {
    /// Name from the symbol block.
    pub name: Option<String>,
    /// File index in the archive, None for a null slot.
    pub file_id: Option<u32>,
    /// Volume of the entry.
    pub volume: u8,
}

/// A parsed SDAT archive and its file table.
pub struct Sdat {
    data: Arc<[u8]>,
    fat: Vec<(usize, usize)>,
    /// Standalone sequences.
    pub sequences: Vec<Sequence>,
    /// Sequence archives.
    pub sequence_archives: Vec<SequenceArchive>,
    /// Bank slots.
    pub banks: Vec<BankSlot>,
    /// Wave archive slots.
    pub wave_archives: Vec<WaveArchive>,
    /// Stream slots.
    pub streams: Vec<StreamSlot>,
    /// Number of name lists read from the symbol block.
    pub symbol_names: usize,
    /// Sound driver of the ROM the archive is in, when attached.
    pub program: Option<std::sync::Arc<crate::lle::SoundProgram>>,
}

/// Returns the little-endian u32 at an offset, or None when it lies past the end.
fn read_u32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Returns the little-endian u16 at an offset, or None when it lies past the end.
fn read_u16(data: &[u8], at: usize) -> Option<u16> {
    let bytes = data.get(at..at + 2)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Returns the null-terminated string at offset at, or None when there is none.
fn read_string(data: &[u8], at: usize) -> Option<String> {
    let tail = data.get(at..)?;
    let end = tail.iter().position(|&b| b == 0)?;
    Some(tail[..end].iter().map(|&b| b as char).collect())
}

/// Slots, wave counts and archive ids of one bank.
#[derive(Debug, Clone)]
pub struct BankMeta {
    /// Patch entries of the bank.
    pub entries: Vec<sbnk::BankEntry>,
    /// Wave count per wave position.
    pub wave_counts: Vec<usize>,
    /// Wave archive id per wave position.
    pub wave_ids: [Option<u16>; 4],
}

impl Sdat {
    /// Returns the archive parsed from its header and tables, or an error when they are invalid.
    pub fn parse(bytes: impl AsRef<[u8]>) -> Result<Sdat, Error> {
        let owned: Arc<[u8]> = Arc::from(bytes.as_ref());
        let data: &[u8] = &owned;
        if data.get(0..4) != Some(b"SDAT") {
            return Err(Error::NotSdat);
        }
        let version = read_u16(data, 6).ok_or(Error::Truncated)?;
        if version != 0x100 {
            return Err(Error::UnsupportedVersion(u32::from(version)));
        }
        // header block table: symbols, info, fat and file blocks
        let block = |index: usize| read_u32(data, 0x10 + index * 4).unwrap_or(0) as usize;
        let (symbols, info, fat, file_block) = (block(0), block(2), block(4), block(6));
        let mut sdat = Sdat {
            data: owned.clone(),
            fat: Vec::new(),
            sequences: Vec::new(),
            sequence_archives: Vec::new(),
            banks: Vec::new(),
            wave_archives: Vec::new(),
            streams: Vec::new(),
            symbol_names: 0,
            program: None,
        };

        let fat_count = read_u32(data, fat + 8).ok_or(Error::Truncated)? as usize;
        let _ = file_block;
        for index in 0..fat_count {
            // 16-byte entries after a 12-byte header
            let at = fat + 0x0C + index * 0x10;
            let offset = read_u32(data, at).ok_or(Error::Truncated)? as usize;
            let size = read_u32(data, at + 4).ok_or(Error::Truncated)? as usize;
            sdat.fat.push((offset, size));
        }

        let mut names: Vec<Vec<Option<String>>> = Vec::new();
        let mut sub_offsets: Vec<Vec<u32>> = Vec::new();
        if symbols != 0 && data.get(symbols..symbols + 4) == Some(b"SYMB") {
            // eight name lists in the symbol block
            for part in 0..8 {
                let offset = read_u32(data, symbols + 8 + part * 4).unwrap_or(0) as usize;
                let (part_names, subs) = sdat.read_symbols(symbols, offset, part == 1);
                names.push(part_names);
                sub_offsets.push(subs);
            }
            sdat.symbol_names = names.len();
        }

        let info_offset = |part: usize| -> Vec<Option<usize>> {
            let off = read_u32(data, info + 8 + part * 4).unwrap_or(0) as usize;
            let mut entries = Vec::new();
            if off == 0 {
                return entries;
            }
            let count = read_u32(data, info + off).unwrap_or(0) as usize;
            for index in 0..count {
                let entry = read_u32(data, info + off + 4 + index * 4).unwrap_or(0) as usize;
                entries.push(if entry == 0 { None } else { Some(info + entry) });
            }
            entries
        };

        for (index, entry) in info_offset(0).into_iter().enumerate() {
            let mut sequence = Sequence { name: name_of(&names, 0, index), ..Sequence::default() };
            // record: file id, bank id, volume, channel priority at +7, player at +9
            if let Some(at) = entry {
                let file_id = u32::from(read_u16(data, at).ok_or(Error::Truncated)?);
                sequence.file_id = if file_id == NO_FILE { None } else { Some(file_id) };
                sequence.bank_id = read_u16(data, at + 4).ok_or(Error::Truncated)?;
                sequence.volume = *data.get(at + 6).ok_or(Error::Truncated)?;
                sequence.channel_pressure = *data.get(at + 7).ok_or(Error::Truncated)?;
                sequence.player = *data.get(at + 9).ok_or(Error::Truncated)?;
            }
            sdat.sequences.push(sequence);
        }

        for (index, entry) in info_offset(1).into_iter().enumerate() {
            let mut archive = SequenceArchive { name: name_of(&names, 1, index), ..SequenceArchive::default() };
            if let Some(at) = entry {
                let file_id = u32::from(read_u16(data, at).ok_or(Error::Truncated)?);
                archive.file_id = if file_id == NO_FILE { None } else { Some(file_id) };
                if let Some(file_id) = archive.file_id {
                    let file = sdat.file(file_id);
                    if file.starts_with(b"SSAR") {
                        // SSAR header: data offset at 0x18, size at 0x08, entry count at 0x1C
                        let data_offset = read_u32(file, 0x18).unwrap_or(0) as usize;
                        let file_size = read_u32(file, 0x08).unwrap_or(0) as usize;
                        archive.events = crate::slice(file, data_offset, file_size).to_vec();
                        let sub_names = sub_offsets
                            .get(1)
                            .and_then(|list| list.get(index))
                            .map(|offset| sdat.read_sub_symbols(symbols, *offset))
                            .unwrap_or_default();
                        let count = read_u32(file, 0x1C).unwrap_or(0) as usize;
                        for position in 0..count {
                            // 12-byte entries after the header
                            let entry_at = 0x20 + position * 0xC;
                            archive.entries.push(ArchiveEntry {
                                name: sub_names.get(position).cloned().flatten(),
                                offset: read_u32(file, entry_at).unwrap_or(0) as i32,
                                bank_id: read_u16(file, entry_at + 4).unwrap_or(0),
                                volume: *file.get(entry_at + 6).unwrap_or(&0),
                                channel_pressure: *file.get(entry_at + 7).unwrap_or(&0),
                                player: *file.get(entry_at + 9).unwrap_or(&0),
                            });
                        }
                    }
                }
            }
            sdat.sequence_archives.push(archive);
        }

        for (index, entry) in info_offset(2).into_iter().enumerate() {
            let mut bank = BankSlot { name: name_of(&names, 2, index), ..BankSlot::default() };
            if let Some(at) = entry {
                let file_id = u32::from(read_u16(data, at).ok_or(Error::Truncated)?);
                bank.file_id = if file_id == NO_FILE { None } else { Some(file_id) };
                for slot in 0..4 {
                    let raw = read_u16(data, at + 4 + slot * 2).ok_or(Error::Truncated)? as i16;
                    bank.wave_ids[slot] = if raw == -1 { None } else { Some(raw as u16) };
                }
            }
            sdat.banks.push(bank);
        }

        for (index, entry) in info_offset(3).into_iter().enumerate() {
            let mut archive = WaveArchive { name: name_of(&names, 3, index), ..WaveArchive::default() };
            if let Some(at) = entry {
                let file_id = u32::from(read_u16(data, at).ok_or(Error::Truncated)?);
                archive.file_id = if file_id == NO_FILE { None } else { Some(file_id) };
            }
            sdat.wave_archives.push(archive);
        }

        for (index, entry) in info_offset(7).into_iter().enumerate() {
            let mut stream = StreamSlot { name: name_of(&names, 7, index), ..StreamSlot::default() };
            if let Some(at) = entry {
                let file_id = u32::from(read_u16(data, at).ok_or(Error::Truncated)?);
                stream.file_id = if file_id == NO_FILE { None } else { Some(file_id) };
                stream.volume = *data.get(at + 4).ok_or(Error::Truncated)?;
            }
            sdat.streams.push(stream);
        }

        Ok(sdat)
    }

    /// Returns the name list at an offset of the symbol block, with its sub-list offsets when subgroups is set.
    fn read_symbols(&self, base: usize, offset: usize, subgroups: bool) -> (Vec<Option<String>>, Vec<u32>) {
        let mut names = Vec::new();
        let mut sub_offsets = Vec::new();
        if offset == 0 {
            return (names, sub_offsets);
        }
        let at = base + offset;
        let count = read_u32(&self.data, at).unwrap_or(0) as usize;
        let mut cursor = at + 4;
        for _ in 0..count {
            let symbol = read_u32(&self.data, cursor).unwrap_or(0) as usize;
            cursor += 4;
            names.push(if symbol == 0 { None } else { read_string(&self.data, base + symbol) });
            if subgroups {
                sub_offsets.push(read_u32(&self.data, cursor).unwrap_or(0));
                cursor += 4;
            }
        }
        (names, sub_offsets)
    }

    /// Returns the name list of a symbol block entry, or an empty list when the offset is zero.
    fn read_sub_symbols(&self, base: usize, offset: u32) -> Vec<Option<String>> {
        if offset == 0 {
            return Vec::new();
        }
        let (names, _subs) = self.read_symbols(base, offset as usize, false);
        names
    }

    /// Returns the bytes of one file of the archive, or an empty slice when the id is unknown.
    pub fn file(&self, file_id: u32) -> &[u8] {
        match self.fat.get(file_id as usize) {
            Some((offset, size)) => crate::slice(&self.data, *offset, offset + size),
            None => &[],
        }
    }

    /// Returns true when the bank slot holds no file or does not exist.
    pub fn bank_is_null(&self, bid: usize) -> bool {
        match self.banks.get(bid) {
            Some(bank) => bank.file_id.is_none(),
            None => true,
        }
    }

    /// Returns the slots, wave counts and archive ids of one bank, without its samples.
    pub fn bank_meta(&self, bid: usize) -> Option<BankMeta> {
        let bank = self.banks.get(bid)?;
        let file_id = bank.file_id?;
        let entries = sbnk::parse(self.file(file_id));
        let mut wave_counts = Vec::with_capacity(4);
        for slot in &bank.wave_ids {
            let count = match slot.and_then(|wid| self.wave_archives.get(wid as usize)) {
                Some(archive) => match archive.file_id {
                    Some(war_id) => swar::parse(self.file(war_id)).len(),
                    None => 0,
                },
                None => 0,
            };
            wave_counts.push(count);
        }
        Some(BankMeta { entries, wave_counts, wave_ids: bank.wave_ids })
    }

    /// Returns the bank slot count.
    pub fn num_banks(&self) -> usize {
        self.banks.len()
    }

    /// Returns the slots and decoded wave archives of one bank, ready to play.
    pub fn bank(&self, bid: usize) -> Option<(Vec<sbnk::BankEntry>, Vec<Option<Vec<swar::DecodedWave>>>)> {
        let bank = self.banks.get(bid)?;
        let file_id = bank.file_id?;
        let entries = sbnk::parse(self.file(file_id));
        let mut archives = Vec::with_capacity(4);
        for slot in &bank.wave_ids {
            let archive = slot
                .and_then(|wid| self.wave_archives.get(wid as usize))
                .and_then(|archive| archive.file_id)
                .map(|war_id| swar::parse_decoded(self.file(war_id)));
            archives.push(archive);
        }
        Some((entries, archives))
    }

    /// Returns the raw bytes of a bank file and its four wave archive files.
    pub fn raw_bank(&self, bid: usize) -> Option<(Vec<u8>, Vec<Option<Vec<u8>>>)> {
        let slot = self.banks.get(bid)?;
        let bank = self.file(slot.file_id?).to_vec();
        if bank.is_empty() {
            return None;
        }
        let swars = slot
            .wave_ids
            .iter()
            .map(|w| w.and_then(|w| self.wave_archives.get(w as usize)).and_then(|a| a.file_id).map(|f| self.file(f).to_vec()))
            .collect();
        Some((bank, swars))
    }

    /// Returns the event blob of one SSEQ, from its declared event offset.
    pub fn sequence_events(&self, file_id: u32) -> Option<Vec<u8>> {
        let data = self.file(file_id);
        let offset = read_u32(data, 0x18)? as usize;
        Some(data.get(offset..).unwrap_or(&[]).to_vec())
    }
}

/// Returns the name at an index of a name list, or None.
fn name_of(names: &[Vec<Option<String>>], part: usize, index: usize) -> Option<String> {
    names.get(part).and_then(|list| list.get(index)).cloned().flatten()
}
