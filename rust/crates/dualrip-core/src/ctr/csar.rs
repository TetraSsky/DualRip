//! 3DS CSAR sound archive: STRG strings, INFO tables and FILE data.

use std::sync::Arc;

use crate::dse::Error;

/// Section identifier of the string table.
const SEC_STRG: u16 = 0x2000;
/// Section identifier of the info tables.
const SEC_INFO: u16 = 0x2001;
/// Section identifier of the file data.
const SEC_FILE: u16 = 0x2002;

/// Info table reference to the sound list.
const REF_SOUNDS: u16 = 0x2100;
/// Info table reference to the sound group list.
const REF_SOUND_GROUPS: u16 = 0x2104;
/// Info table reference to the bank list.
const REF_BANKS: u16 = 0x2101;
/// Info table reference to the wave archive list.
const REF_WARS: u16 = 0x2103;
/// Info table reference to the group list.
const REF_GROUPS: u16 = 0x2105;
/// Info table reference to the file list.
const REF_FILES: u16 = 0x2106;

/// Sound detail reference of a stream.
const DETAIL_STREAM: u16 = 0x2201;
/// Sound detail reference of a wave-sound item.
const DETAIL_WAVE: u16 = 0x2202;
/// Sound detail reference of a sequence.
const DETAIL_SEQ: u16 = 0x2203;

/// File reference of data stored inside the archive.
const FILE_INTERNAL: u16 = 0x220C;
/// File reference of data stored in a separate file.
const FILE_EXTERNAL: u16 = 0x220D;

/// Section identifier of the group archive info table.
const CGRP_INFO: u16 = 0x7800;
/// Section identifier of the group archive file data.
const CGRP_FILE: u16 = 0x7801;

/// Reads a little-endian u16 at offset at, None when out of range.
pub(crate) fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    let bytes = data.get(at..at + 2)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Reads a little-endian u32 at offset at, None when out of range.
pub(crate) fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Reads a little-endian i32 at offset at, None when out of range.
fn i32_at(data: &[u8], at: usize) -> Option<i32> {
    Some(u32_at(data, at)? as i32)
}

pub(crate) use crate::slice;

/// Returns the identifier and signed offset of the reference at offset at.
pub(crate) fn read_ref(data: &[u8], at: usize) -> Option<(u16, i32)> {
    Some((u16_at(data, at)?, i32_at(data, at + 4)?))
}

/// Returns the identifier and two signed values of a sized reference at offset at.
fn read_sized_ref(data: &[u8], at: usize) -> Option<(u16, i32, i32)> {
    Some((u16_at(data, at)?, i32_at(data, at + 4)?, i32_at(data, at + 8)?))
}

/// Returns the sections of a CSAR file as (identifier, offset, size).
pub(crate) fn sections(data: &[u8]) -> Result<Vec<(u16, usize, usize)>, Error> {
    nw4c_sections(data, data.get(0..4).unwrap_or(&[0, 0, 0, 0]).try_into().unwrap_or(b"    "))
}

/// Returns the sections of a file with the given magic as (identifier, offset, size).
pub(crate) fn nw4c_sections(data: &[u8], magic: &[u8; 4]) -> Result<Vec<(u16, usize, usize)>, Error> {
    if data.get(0..4) != Some(magic) {
        return Err(Error::NotCtr);
    }
    let count = u16_at(data, 0x10).ok_or(Error::Truncated)? as usize;
    let mut sections = Vec::with_capacity(count);
    for index in 0..count {
        let at = 0x14 + index * 0x0C;
        let id = u16_at(data, at).ok_or(Error::Truncated)?;
        let offset = u32_at(data, at + 4).ok_or(Error::Truncated)? as usize;
        let size = u32_at(data, at + 8).ok_or(Error::Truncated)? as usize;
        sections.push((id, offset, size));
    }
    Ok(sections)
}

/// One named sound of the archive.
#[derive(Debug, Clone, Default)]
pub struct Sound {
    pub index: usize,
    pub name: String,
    pub file_id: u32,
    pub player_id: u32,
    pub volume: u8,
    pub kind: &'static str,
    pub bank_ids: Vec<u32>,
    pub alloc_track_flags: u32,
    pub start_offset: u32,
    pub channel_prio: Option<u8>,
    pub wsd_index: u32,
}

/// Where one file lives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileEntry {
    Internal { offset: usize, size: usize },
    External(String),
    Null,
}

/// A parsed CSAR archive.
pub struct Csar {
    data: Arc<[u8]>,
    file_off: usize,
    pub names: Vec<String>,
    pub sounds: Vec<Sound>,
    pub banks: Vec<(u32, String)>,
    pub wars: Vec<u32>,
    pub sound_groups: Vec<(u32, u32, String)>,
    pub groups: Vec<(u32, String)>,
    pub files: Vec<FileEntry>,
}

impl Csar {
    /// Returns an empty archive.
    pub fn empty() -> Csar {
        Csar {
            data: Arc::from(&[] as &[u8]),
            file_off: 0,
            names: Vec::new(),
            sounds: Vec::new(),
            banks: Vec::new(),
            wars: Vec::new(),
            sound_groups: Vec::new(),
            groups: Vec::new(),
            files: Vec::new(),
        }
    }

    /// Returns an archive parsed from raw CSAR bytes, copying them.
    pub fn parse(bytes: impl AsRef<[u8]>) -> Result<Csar, Error> {
        let owned: Arc<[u8]> = Arc::from(bytes.as_ref());
        let data: &[u8] = &owned;
        let sections = nw4c_sections(data, b"CSAR")?;
        let find = |id: u16| sections.iter().find(|(section, _, _)| *section == id).map(|(_, offset, _)| *offset);
        let strg_off = find(SEC_STRG).ok_or(Error::Truncated)?;
        let info_off = find(SEC_INFO).ok_or(Error::Truncated)?;
        let file_off = find(SEC_FILE).ok_or(Error::Truncated)?;
        let mut archive = Csar {
            data: owned,
            file_off,
            names: Vec::new(),
            sounds: Vec::new(),
            banks: Vec::new(),
            wars: Vec::new(),
            sound_groups: Vec::new(),
            groups: Vec::new(),
            files: Vec::new(),
        };
        archive.parse_strings(strg_off)?;
        archive.parse_info(info_off)?;
        archive.parse_files(info_off)?;
        Ok(archive)
    }

    /// Fills the names from the STRG table, one per entry.
    fn parse_strings(&mut self, strg_off: usize) -> Result<(), Error> {
        let base = strg_off + 8;
        let (_, table_offset) = read_ref(&self.data, base).ok_or(Error::Truncated)?;
        let table = (base as i64 + i64::from(table_offset)) as usize;
        let count = u32_at(&self.data, table).ok_or(Error::Truncated)? as usize;
        for index in 0..count {
            let (_, offset, size) = read_sized_ref(&self.data, table + 4 + index * 0x0C).ok_or(Error::Truncated)?;
            let start = (table as i64 + i64::from(offset)) as usize;
            let end = start + (size.max(0) as usize).saturating_sub(1);
            let text = slice(&self.data, start, end);
            self.names.push(text.iter().map(|&byte| if byte < 0x80 { byte as char } else { '\u{FFFD}' }).collect());
        }
        Ok(())
    }

    /// Returns the name of one string identifier, empty when the table does not hold it.
    pub fn name(&self, string_id: Option<u32>) -> String {
        let Some(id) = string_id else { return String::new() };
        let index = (id & 0x00FF_FFFF) as usize;
        self.names.get(index).cloned().unwrap_or_default()
    }

    /// Returns the offsets of one INFO table, None for entries the table marks absent.
    fn info_table(&self, info_off: usize, ref_id: u16) -> Result<Vec<Option<usize>>, Error> {
        let base = info_off + 8;
        for index in 0..8 {
            let (id, offset) = read_ref(&self.data, base + index * 8).ok_or(Error::Truncated)?;
            if id == ref_id {
                let table = (base as i64 + i64::from(offset)) as usize;
                let count = u32_at(&self.data, table).ok_or(Error::Truncated)? as usize;
                let mut out = Vec::with_capacity(count);
                for entry in 0..count {
                    let (_, entry_offset) = read_ref(&self.data, table + 4 + entry * 8).ok_or(Error::Truncated)?;
                    out.push(if entry_offset == -1 { None } else { Some((table as i64 + i64::from(entry_offset)) as usize) });
                }
                return Ok(out);
            }
        }
        Err(Error::Truncated)
    }

    /// Returns one value per set flag bit, in ascending bit order.
    fn flag_values(&self, off: usize, flags: u32) -> Vec<(usize, u32)> {
        let mut out = Vec::new();
        let mut position = off;
        for bit in 0..32 {
            if flags & (1 << bit) != 0 {
                if let Some(value) = u32_at(&self.data, position) {
                    out.push((bit, value));
                }
                position += 4;
            }
        }
        out
    }

    /// Fills sounds, banks, wave archives, sound groups and groups from the INFO tables.
    fn parse_info(&mut self, info_off: usize) -> Result<(), Error> {
        for offset in self.info_table(info_off, REF_SOUNDS)? {
            let mut sound = Sound { index: self.sounds.len(), ..Sound::default() };
            if let Some(off) = offset {
                sound.file_id = u32_at(&self.data, off).ok_or(Error::Truncated)?;
                sound.player_id = u32_at(&self.data, off + 4).ok_or(Error::Truncated)?;
                sound.volume = *self.data.get(off + 8).ok_or(Error::Truncated)?;
                let (detail_id, detail_offset) = read_ref(&self.data, off + 0x0C).ok_or(Error::Truncated)?;
                sound.kind = match detail_id {
                    DETAIL_STREAM => "stream",
                    DETAIL_WAVE => "wave",
                    DETAIL_SEQ => "sequence",
                    _ => "unknown",
                };
                let flags = u32_at(&self.data, off + 0x14).ok_or(Error::Truncated)?;
                let values = self.flag_values(off + 0x18, flags);
                sound.name = self.name(values.iter().find(|(bit, _)| *bit == 0).map(|(_, value)| *value));
                let detail = (off as i64 + i64::from(detail_offset)) as usize;
                if detail_id == DETAIL_SEQ {
                    let (_, bank_table_offset) = read_ref(&self.data, detail).ok_or(Error::Truncated)?;
                    sound.alloc_track_flags = u32_at(&self.data, detail + 8).ok_or(Error::Truncated)?;
                    let seq_flags = u32_at(&self.data, detail + 0x0C).ok_or(Error::Truncated)?;
                    let seq_values = self.flag_values(detail + 0x10, seq_flags);
                    sound.start_offset = seq_values.iter().find(|(bit, _)| *bit == 0).map(|(_, value)| *value).unwrap_or(0);
                    sound.channel_prio = Some(seq_values.iter().find(|(bit, _)| *bit == 1).map(|(_, value)| *value as u8).unwrap_or(64));
                    let table = (detail as i64 + i64::from(bank_table_offset)) as usize;
                    let count = u32_at(&self.data, table).ok_or(Error::Truncated)? as usize;
                    for entry in 0..count {
                        let id = u32_at(&self.data, table + 4 + entry * 4).ok_or(Error::Truncated)?;
                        sound.bank_ids.push(id & 0x00FF_FFFF);
                    }
                } else if detail_id == DETAIL_WAVE {
                    sound.wsd_index = u32_at(&self.data, detail).ok_or(Error::Truncated)?;
                }
            }
            self.sounds.push(sound);
        }

        for offset in self.info_table(info_off, REF_BANKS)? {
            let Some(off) = offset else { continue };
            let file_id = u32_at(&self.data, off).ok_or(Error::Truncated)?;
            let flags = u32_at(&self.data, off + 0x0C).ok_or(Error::Truncated)?;
            let values = self.flag_values(off + 0x10, flags);
            let name = self.name(values.iter().find(|(bit, _)| *bit == 0).map(|(_, value)| *value));
            self.banks.push((file_id, name));
        }

        for offset in self.info_table(info_off, REF_WARS)? {
            let Some(off) = offset else { continue };
            self.wars.push(u32_at(&self.data, off).ok_or(Error::Truncated)?);
        }

        for offset in self.info_table(info_off, REF_SOUND_GROUPS)? {
            let Some(off) = offset else { continue };
            let first = u32_at(&self.data, off).ok_or(Error::Truncated)? & 0x00FF_FFFF;
            let last = u32_at(&self.data, off + 4).ok_or(Error::Truncated)? & 0x00FF_FFFF;
            let flags = u32_at(&self.data, off + 0x18).ok_or(Error::Truncated)?;
            let values = self.flag_values(off + 0x1C, flags);
            let name = self.name(values.iter().find(|(bit, _)| *bit == 0).map(|(_, value)| *value));
            self.sound_groups.push((first, last, name));
        }

        for offset in self.info_table(info_off, REF_GROUPS)? {
            let Some(off) = offset else { continue };
            let file_id = u32_at(&self.data, off).ok_or(Error::Truncated)?;
            let flags = u32_at(&self.data, off + 4).ok_or(Error::Truncated)?;
            let values = self.flag_values(off + 8, flags);
            let name = self.name(values.iter().find(|(bit, _)| *bit == 0).map(|(_, value)| *value));
            self.groups.push((file_id, name));
        }
        Ok(())
    }

    /// Fills one entry per file identifier: internal, external or absent.
    fn parse_files(&mut self, info_off: usize) -> Result<(), Error> {
        for offset in self.info_table(info_off, REF_FILES)? {
            let Some(off) = offset else {
                self.files.push(FileEntry::Null);
                continue;
            };
            let (reference, table_offset) = read_ref(&self.data, off).ok_or(Error::Truncated)?;
            if reference == FILE_INTERNAL {
                let location = (off as i64 + i64::from(table_offset)) as usize;
                let (_, file_offset, file_size) = read_sized_ref(&self.data, location).ok_or(Error::Truncated)?;
                if file_offset != -1 {
                    self.files.push(FileEntry::Internal { offset: self.file_off + 8 + file_offset as usize, size: file_size.max(0) as usize });
                } else {
                    self.files.push(FileEntry::Null);
                }
            } else if reference == FILE_EXTERNAL {
                let start = (off as i64 + i64::from(table_offset)) as usize;
                let tail = self.data.get(start..).unwrap_or(&[]);
                let end = tail.iter().position(|&byte| byte == 0).unwrap_or(0);
                let text: String = tail[..end].iter().map(|&byte| byte as char).collect();
                self.files.push(FileEntry::External(text));
            } else {
                self.files.push(FileEntry::Null);
            }
        }
        Ok(())
    }

    /// Returns the archive's bytes.
    pub fn data(&self) -> &[u8] {
        &self.data
    }

    /// Returns the bytes of one file identifier, None when it is external or absent.
    pub fn file_data(&self, file_id: u32) -> Option<&[u8]> {
        match self.files.get(file_id as usize)? {
            FileEntry::Internal { offset, size } => self.data.get(*offset..offset + size),
            _ => None,
        }
    }
}

/// Returns the (file identifier, offset, size) of every file a CGRP group archive holds.
pub fn cgrp_entries(data: &[u8]) -> Result<Vec<(u32, usize, usize)>, Error> {
    let sections = nw4c_sections(data, b"CGRP")?;
    let find = |id: u16| sections.iter().find(|(section, _, _)| *section == id).map(|(_, offset, _)| *offset);
    let info_off = find(CGRP_INFO).ok_or(Error::Truncated)?;
    let file_off = find(CGRP_FILE).ok_or(Error::Truncated)?;
    let base = info_off + 8;
    let count = u32_at(data, base).ok_or(Error::Truncated)? as usize;
    let mut out = Vec::new();
    for index in 0..count {
        let (_, entry_offset) = read_ref(data, base + 4 + index * 8).ok_or(Error::Truncated)?;
        let entry = (base as i64 + i64::from(entry_offset)) as usize;
        let file_id = u32_at(data, entry).ok_or(Error::Truncated)?;
        let (_, file_offset, file_size) = read_sized_ref(data, entry + 4).ok_or(Error::Truncated)?;
        if file_offset == -1 {
            continue;
        }
        out.push((file_id, file_off + 8 + file_offset as usize, file_size.max(0) as usize));
    }
    Ok(out)
}

/// Returns the (file identifier, bytes) pairs of a CGRP group archive.
pub fn parse_cgrp(data: &[u8]) -> Result<Vec<(u32, Vec<u8>)>, Error> {
    Ok(cgrp_entries(data)?.into_iter().map(|(file_id, start, size)| (file_id, slice(data, start, start + size).to_vec())).collect())
}

/// Returns the name with every character outside letters, digits, '_' and '-' replaced by '_'.
pub fn safe(name: &str) -> String {
    name.chars().map(|c| if c.is_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}
