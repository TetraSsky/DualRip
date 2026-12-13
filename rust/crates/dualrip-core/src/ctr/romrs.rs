//! 3DS ROM containers: NCSD/NCCH, RomFS and CA content, read from disk.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use super::crypto::{scramble, Aes128, Boot9, FIXED_SYSTEM_KEY};
use crate::dse::Error;

/// Media unit size that NCSD and NCCH offsets count in, in bytes.
const MEDIA_UNIT: u64 = 0x200;

/// Rounds value up to a multiple of unit, unchanged when unit is 0.
fn align(value: u64, unit: u64) -> u64 {
    if unit == 0 {
        value
    } else {
        (value + unit - 1) / unit * unit
    }
}

/// One entry of a RomFS tree.
#[derive(Debug, Clone)]
pub enum Entry {
    Dir { name: String, children: Vec<String> },
    File { path: String, name: String, offset: u64, size: u64 },
}

/// A RomFS mounted over an image, addressed by lowercase path.
pub struct RomFs {
    source: Source,
    data_offset: u64,
    entries: HashMap<String, Entry>,
}

/// Reads up to size bytes at offset, fewer when the file ends first.
fn read_at(file: &mut File, offset: u64, size: usize) -> Result<Vec<u8>, Error> {
    file.seek(SeekFrom::Start(offset)).map_err(|_| Error::Truncated)?;
    let mut buffer = vec![0u8; size];
    let mut filled = 0usize;
    while filled < size {
        let read = file.read(&mut buffer[filled..]).map_err(|_| Error::Truncated)?;
        if read == 0 {
            break;
        }
        filled += read;
    }
    buffer.truncate(filled);
    Ok(buffer)
}

/// Reads a little-endian u32 at offset at, None when out of range.
fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at + 4)?;
    Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Reads a little-endian u64 at offset at, None when out of range.
fn u64_at(data: &[u8], at: usize) -> Option<u64> {
    let bytes = data.get(at..at + 8)?;
    let mut value = [0u8; 8];
    value.copy_from_slice(bytes);
    Some(u64::from_le_bytes(value))
}

/// Why an image could not be opened.
#[derive(Debug)]
pub enum OpenError {
    NeedsBoot9,
    Invalid(String),
}

impl From<Error> for OpenError {
    fn from(error: Error) -> OpenError {
        OpenError::Invalid(error.to_string())
    }
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenError::NeedsBoot9 => f.write_str("the image is encrypted"),
            OpenError::Invalid(text) => f.write_str(text),
        }
    }
}

/// CBC decryption state of a CIA content region.
struct Cbc {
    start: u64,
    aes: Aes128,
    iv: [u8; 16],
}

/// CTR decryption state of one NCCH region.
struct Ctr {
    start: u64,
    end: u64,
    aes: Aes128,
    iv: u128,
}

/// An image read as if it were decrypted.
pub struct Source {
    file: File,
    cbc: Option<Cbc>,
    ctr: Option<Ctr>,
}

impl Source {
    /// Returns the bytes at an offset of the image, decrypted.
    pub fn read_at(&mut self, offset: u64, size: usize) -> Result<Vec<u8>, Error> {
        let Source { file, cbc, ctr } = self;
        let mut data = match cbc {
            Some(cbc) if offset >= cbc.start => {
                let rel = offset - cbc.start;
                let first = rel & !15;
                let last = align(rel + size as u64, 16);
                let mut previous =
                    if first == 0 { cbc.iv } else { read_at(file, cbc.start + first - 16, 16)?.try_into().map_err(|_| Error::Truncated)? };
                let raw = read_at(file, cbc.start + first, (last - first) as usize)?;
                let mut plain = Vec::with_capacity(raw.len());
                for chunk in raw.chunks_exact(16) {
                    let mut block: [u8; 16] = chunk.try_into().map_err(|_| Error::Truncated)?;
                    cbc.aes.decrypt(&mut block);
                    for (b, p) in block.iter_mut().zip(previous) {
                        *b ^= p;
                    }
                    previous.copy_from_slice(chunk);
                    plain.extend_from_slice(&block);
                }
                let skip = ((rel - first) as usize).min(plain.len());
                plain.drain(..skip);
                plain.truncate(size);
                plain
            }
            _ => read_at(file, offset, size)?,
        };
        if let Some(ctr) = ctr {
            let lo = offset.max(ctr.start);
            let hi = (offset + data.len() as u64).min(ctr.end);
            let mut p = lo;
            while p < hi {
                let rel = p - ctr.start;
                let mut stream = ctr.iv.wrapping_add(u128::from(rel / 16)).to_be_bytes();
                ctr.aes.encrypt(&mut stream);
                let from = (rel % 16) as usize;
                let n = ((16 - from) as u64).min(hi - p) as usize;
                let at = (p - offset) as usize;
                for k in 0..n {
                    data[at + k] ^= stream[from + k];
                }
                p += n as u64;
            }
        }
        Ok(data)
    }
}

/// Returns the offset of the first CIA content, with its CBC state when the content is encrypted.
fn cia_content(file: &mut File, boot9: Option<&Boot9>) -> Result<(u64, Option<Cbc>), OpenError> {
    let header = read_at(file, 0, 0x20)?;
    let field = |at: usize| u32_at(&header, at).map(u64::from).ok_or(Error::Truncated);
    let (header_size, cert_size, ticket_size, tmd_size) = (field(0)?, field(8)?, field(0x0C)?, field(0x10)?);
    let ticket_offset = align(header_size, 0x40) + align(cert_size, 0x40);
    let tmd_offset = ticket_offset + align(ticket_size, 0x40);
    let tmd = read_at(file, tmd_offset, tmd_size as usize)?;
    let signature = tmd.get(0..4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]])).ok_or(Error::Truncated)?;
    let (signature_size, pad) = match signature {
        0x10000 | 0x10003 => (0x200u64, 0x3Cu64),
        0x10001 | 0x10004 => (0x100, 0x3C),
        0x10002 | 0x10005 => (0x3C, 0x40),
        _ => return Err(OpenError::Invalid("unknown TMD signature type".into())),
    };
    let record = (4 + signature_size + pad + 0xC4 + 0x24 * 64) as usize;
    let index = tmd.get(record + 4..record + 6).map(|b| [b[0], b[1]]).ok_or(Error::Truncated)?;
    let kind = u16::from_be_bytes(tmd.get(record + 6..record + 8).map(|b| [b[0], b[1]]).ok_or(Error::Truncated)?);
    let offset = align(tmd_offset + tmd_size, 0x40);
    if kind & 1 == 0 {
        return Ok((offset, None));
    }
    let boot9 = boot9.ok_or(OpenError::NeedsBoot9)?;
    let ticket = read_at(file, ticket_offset, ticket_size as usize)?;
    if ticket.len() < 0x2AC {
        return Err(OpenError::Invalid(format!("ticket too short ({} bytes)", ticket.len())));
    }
    let encrypted: [u8; 16] = ticket[0x1BF..0x1CF].try_into().map_err(|_| Error::Truncated)?;
    let title: [u8; 8] = ticket[0x1DC..0x1E4].try_into().map_err(|_| Error::Truncated)?;
    let key = boot9
        .title_key(&encrypted, usize::from(ticket[0x1F1]), &title)
        .ok_or_else(|| OpenError::Invalid(format!("unknown common key {}", ticket[0x1F1])))?;
    let mut iv = [0u8; 16];
    iv[..2].copy_from_slice(&index);
    Ok((offset, Some(Cbc { start: offset, aes: Aes128::new(&key), iv })))
}

/// Returns the decrypted source of a .cia or .3ds image and the offset of its first NCCH.
fn open_ncch(path: &Path, boot9: Option<&Boot9>) -> Result<(Source, u64), OpenError> {
    let invalid = |text: &str| OpenError::Invalid(text.to_string());
    let mut file = File::open(path).map_err(|error| OpenError::Invalid(error.to_string()))?;
    let is_cia = path.extension().map(|ext| ext.to_string_lossy().to_lowercase() == "cia").unwrap_or(false);
    let (ncch_offset, cbc) = if is_cia {
        cia_content(&mut file, boot9)?
    } else {
        let header = read_at(&mut file, 0, 0x200)?;
        if header.get(0x100..0x104) != Some(b"NCSD") {
            return Err(invalid("not a 3DS ROM"));
        }
        let partition = u64::from(u32_at(&header, 0x120).ok_or(Error::Truncated)?);
        if u32_at(&header, 0x124).ok_or(Error::Truncated)? == 0 {
            return Err(invalid("empty first partition"));
        }
        (partition * MEDIA_UNIT, None)
    };
    let mut source = Source { file, cbc, ctr: None };
    let ncch = source.read_at(ncch_offset, 0x200)?;
    if ncch.get(0x100..0x104) != Some(b"NCCH") {
        return Err(invalid("no NCCH container found"));
    }
    Ok((source, ncch_offset))
}

/// Returns the two NCCH keys, None when the image is plain, or an error when they cannot be derived.
fn ncch_keys(ncch: &[u8], boot9: Option<&Boot9>) -> Result<Option<([u8; 16], [u8; 16])>, OpenError> {
    let flags = ncch.get(0x188..0x190).ok_or(Error::Truncated)?;
    if flags[7] & 0x4 != 0 {
        return Ok(None);
    }
    let boot9 = boot9.ok_or(OpenError::NeedsBoot9)?;
    if flags[7] & 0x20 != 0 {
        return Err(OpenError::Invalid("the title uses seed crypto, which needs its seed".into()));
    }
    if flags[7] & 0x1 != 0 {
        let program = u64_at(ncch, 0x118).ok_or(Error::Truncated)?;
        let key = if program & (0x10 << 32) != 0 { FIXED_SYSTEM_KEY } else { [0u8; 16] };
        return Ok(Some((key, key)));
    }
    let key_y = u128::from_be_bytes(ncch[0..16].try_into().map_err(|_| Error::Truncated)?);
    let slot = match flags[3] {
        0x00 => 0x2C,
        0x01 => 0x25,
        0x0A => 0x18,
        0x0B => 0x1B,
        method => return Err(OpenError::Invalid(format!("unknown crypto method {method:#04x}"))),
    };
    let original = scramble(boot9.ncch_key_x(0x2C).ok_or(Error::Truncated)?, key_y);
    let method = scramble(boot9.ncch_key_x(slot).ok_or(Error::Truncated)?, key_y);
    Ok(Some((original, method)))
}

/// Applies AES-CTR over data that starts rel bytes into an NCCH section.
fn ctr_section(data: &mut [u8], key: &[u8; 16], iv: u128, rel: u64) {
    let aes = Aes128::new(key);
    let mut p = 0usize;
    while p < data.len() {
        let at = rel + p as u64;
        let mut stream = iv.wrapping_add(u128::from(at / 16)).to_be_bytes();
        aes.encrypt(&mut stream);
        let from = (at % 16) as usize;
        let n = (16 - from).min(data.len() - p);
        for k in 0..n {
            data[p + k] ^= stream[from + k];
        }
        p += n;
    }
}

/// Returns the decrypted ExeFS .code, compressed or not, and the ExHeader.
pub fn read_program(path: &Path, boot9: Option<&Boot9>) -> Result<(Vec<u8>, Vec<u8>), OpenError> {
    let (mut source, ncch_offset) = open_ncch(path, boot9)?;
    let ncch = source.read_at(ncch_offset, 0x200)?;
    let keys = ncch_keys(&ncch, boot9)?;
    let partition = u128::from(u64_at(&ncch, 0x108).ok_or(Error::Truncated)?) << 64;
    let mut exheader = source.read_at(ncch_offset + 0x200, 0x800)?;
    let exefs = ncch_offset + u64::from(u32_at(&ncch, 0x1A0).ok_or(Error::Truncated)?) * MEDIA_UNIT;
    let mut header = source.read_at(exefs, 0x200)?;
    if let Some((original, _)) = &keys {
        ctr_section(&mut exheader, original, partition | (1 << 56), 0);
        ctr_section(&mut header, original, partition | (2 << 56), 0);
    }
    for k in 0..10 {
        let entry = header.get(16 * k..16 * k + 16).ok_or(Error::Truncated)?;
        if entry[..8].iter().take_while(|&&b| b != 0).copied().collect::<Vec<u8>>() != b".code" {
            continue;
        }
        let (offset, size) = (u32_at(entry, 8).ok_or(Error::Truncated)?, u32_at(entry, 12).ok_or(Error::Truncated)?);
        let rel = 0x200 + u64::from(offset);
        let mut code = source.read_at(exefs + rel, size as usize)?;
        if let Some((_, method)) = &keys {
            ctr_section(&mut code, method, partition | (2 << 56), rel);
        }
        return Ok((code, exheader));
    }
    Err(OpenError::Invalid("no .code in the ExeFS".into()))
}

/// Returns the decrypted source of a .cia or .3ds image and the offset of its RomFS.
pub fn open_image(path: &Path, boot9: Option<&Boot9>) -> Result<(Source, u64), OpenError> {
    let invalid = |text: &str| OpenError::Invalid(text.to_string());
    let (mut source, ncch_offset) = open_ncch(path, boot9)?;
    let ncch = source.read_at(ncch_offset, 0x200)?;
    let units = u64::from(u32_at(&ncch, 0x1B0).ok_or(Error::Truncated)?);
    let size = u64::from(u32_at(&ncch, 0x1B4).ok_or(Error::Truncated)?);
    if units == 0 {
        return Err(invalid("no RomFS"));
    }
    let romfs = ncch_offset + units * MEDIA_UNIT;
    if let Some((_, key)) = ncch_keys(&ncch, boot9)? {
        let partition = u64_at(&ncch, 0x108).ok_or(Error::Truncated)?;
        source.ctr =
            Some(Ctr { start: romfs, end: romfs + size * MEDIA_UNIT, aes: Aes128::new(&key), iv: (u128::from(partition) << 64) | (3u128 << 56) });
    }
    Ok((source, romfs))
}

impl RomFs {
    /// Returns the RomFS of an image, read through its decrypting source.
    pub fn open(path: &Path, boot9: Option<&Boot9>) -> Result<RomFs, OpenError> {
        let (mut source, region) = open_image(path, boot9)?;
        let header = source.read_at(region, 0x60)?;
        let mut level3 = region;
        if header.get(0..4) == Some(b"IVFC") {
            let magic = u32_at(&header, 4).ok_or(Error::Truncated)?;
            if magic != 0x10000 {
                return Err(Error::Truncated.into());
            }
            let hash_size = u64::from(u32_at(&header, 8).ok_or(Error::Truncated)?);
            let block = 1u64 << u32_at(&header, 0x4C).ok_or(Error::Truncated)?;
            level3 = region + align(0x60 + hash_size, block);
        }
        let level3_header = source.read_at(level3, 0x28)?;
        let header_size = u32_at(&level3_header, 0).ok_or(Error::Truncated)?;
        if header_size != 0x28 {
            return Err(Error::Truncated.into());
        }
        let dir_meta_offset = u64::from(u32_at(&level3_header, 0x0C).ok_or(Error::Truncated)?);
        let dir_meta_size = u32_at(&level3_header, 0x10).ok_or(Error::Truncated)?;
        let file_meta_offset = u64::from(u32_at(&level3_header, 0x1C).ok_or(Error::Truncated)?);
        let file_meta_size = u32_at(&level3_header, 0x20).ok_or(Error::Truncated)?;
        let data_offset = u64::from(u32_at(&level3_header, 0x24).ok_or(Error::Truncated)?);
        let dirmeta = source.read_at(level3 + dir_meta_offset, dir_meta_size as usize)?;
        let filemeta = source.read_at(level3 + file_meta_offset, file_meta_size as usize)?;
        let mut romfs = RomFs { source, data_offset: level3 + data_offset, entries: HashMap::new() };
        romfs.walk(&dirmeta, &filemeta, 0, "", "ROOT")?;
        Ok(romfs)
    }

    /// Walks one directory level, recording every entry by lowercase path.
    fn walk(&mut self, dirmeta: &[u8], filemeta: &[u8], entry_offset: usize, path: &str, name: &str) -> Result<(), Error> {
        let first_dir = u32_at(dirmeta, entry_offset + 8).ok_or(Error::Truncated)?;
        let first_file = u32_at(dirmeta, entry_offset + 0x0C).ok_or(Error::Truncated)?;
        let key = if path.is_empty() { "/".to_string() } else { path.to_lowercase() };
        self.entries.insert(key.clone(), Entry::Dir { name: name.to_string(), children: Vec::new() });
        let mut children: Vec<String> = Vec::new();

        let mut offset = first_dir;
        while offset != 0xFFFF_FFFF {
            let at = offset as usize;
            let sibling = u32_at(dirmeta, at + 4).ok_or(Error::Truncated)?;
            let length = u32_at(dirmeta, at + 0x14).ok_or(Error::Truncated)? as usize;
            let child = utf16(&dirmeta[at + 0x18..at + 0x18 + length]);
            self.walk(dirmeta, filemeta, at, &format!("{path}/{child}"), &child)?;
            children.push(child);
            offset = sibling;
        }

        let mut offset = first_file;
        while offset != 0xFFFF_FFFF {
            let at = offset as usize;
            let sibling = u32_at(filemeta, at + 4).ok_or(Error::Truncated)?;
            let data_offset = u64_at(filemeta, at + 8).ok_or(Error::Truncated)?;
            let size = u64_at(filemeta, at + 0x10).ok_or(Error::Truncated)?;
            let length = u32_at(filemeta, at + 0x1C).ok_or(Error::Truncated)? as usize;
            let child = utf16(&filemeta[at + 0x20..at + 0x20 + length]);
            let child_path = format!("{path}/{child}");
            children.push(child.clone());
            self.entries.insert(
                child_path.to_lowercase(),
                Entry::File { path: child_path.clone(), name: child, offset: self.data_offset + data_offset, size },
            );
            offset = sibling;
        }
        if let Some(Entry::Dir { children: slot, .. }) = self.entries.get_mut(&key) {
            *slot = children;
        }
        Ok(())
    }

    /// Returns every file path in directory walk order, the subfolders of a folder before its files.
    pub fn walk_order(&self) -> Vec<String> {
        let mut out = Vec::new();
        self.collect_order("", &mut out);
        out
    }

    /// Appends the files below one folder in directory walk order.
    fn collect_order(&self, path: &str, out: &mut Vec<String>) {
        let key = if path.is_empty() { "/".to_string() } else { path.to_lowercase() };
        let Some(Entry::Dir { children, .. }) = self.entries.get(&key) else { return };
        for child in children {
            let child_path = format!("{path}/{child}");
            match self.entries.get(&child_path.to_lowercase()) {
                Some(Entry::Dir { .. }) => self.collect_order(&child_path, out),
                Some(Entry::File { path, .. }) => out.push(path.clone()),
                None => {}
            }
        }
    }

    /// Returns every file path of the tree, sorted case-insensitively.
    pub fn walk_files(&self) -> Vec<String> {
        let mut files: Vec<String> = self
            .entries
            .iter()
            .filter_map(|(_, entry)| match entry {
                Entry::File { path, .. } => Some(path.clone()),
                _ => None,
            })
            .collect();
        files.sort_by_key(|path| path.to_lowercase());
        files
    }

    /// Returns the bytes of one file of the tree.
    pub fn read_file(&mut self, path: &str) -> Result<Vec<u8>, Error> {
        let entry = self.entries.get(&path.to_lowercase()).cloned().ok_or(Error::Truncated)?;
        match entry {
            Entry::File { offset, size, .. } => self.source.read_at(offset, size as usize),
            Entry::Dir { .. } => Err(Error::Truncated),
        }
    }

    /// Returns size bytes at an offset of one file of the tree, or Truncated when the range leaves the file.
    pub fn read_range(&mut self, path: &str, offset: u64, size: usize) -> Result<Vec<u8>, Error> {
        let entry = self.entries.get(&path.to_lowercase()).cloned().ok_or(Error::Truncated)?;
        match entry {
            Entry::File { offset: start, size: length, .. } if offset + size as u64 <= length => self.source.read_at(start + offset, size),
            _ => Err(Error::Truncated),
        }
    }

    /// Returns the size of one file of the tree.
    pub fn file_size(&self, path: &str) -> Option<u64> {
        match self.entries.get(&path.to_lowercase()) {
            Some(Entry::File { size, .. }) => Some(*size),
            _ => None,
        }
    }
}

/// Decodes one UTF-16LE name.
fn utf16(bytes: &[u8]) -> String {
    let units: Vec<u16> = bytes.chunks_exact(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect();
    String::from_utf16_lossy(&units)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_decoded_from_utf16() {
        let bytes: Vec<u8> = "sound".encode_utf16().flat_map(|unit| unit.to_le_bytes()).collect();
        assert_eq!(utf16(&bytes), "sound");
    }

    #[test]
    fn a_file_that_is_not_a_rom_is_refused() {
        let path = std::env::temp_dir().join("dualrip_not_a_rom.bin");
        std::fs::write(&path, vec![0u8; 0x200]).ok();
        let result = RomFs::open(&path, None);
        assert!(result.is_err());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn alignment_rounds_up() {
        assert_eq!(align(0x61, 0x20), 0x80);
        assert_eq!(align(0x80, 0x20), 0x80);
    }
}
