//! Nintendo DS ROM: header, file allocation table and the folder name tree.

use crate::dse::Error;

/// A ROM's files by byte range, with the path each one carries.
pub struct Rom<'a> {
    data: &'a [u8],
    ranges: Vec<(usize, usize)>,
    names: Vec<Option<String>>,
}

/// Returns the little-endian u32 at an offset, or 0 when it lies past the end.
fn read_u32(data: &[u8], at: usize) -> usize {
    match data.get(at..at + 4) {
        Some(bytes) => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize,
        None => 0,
    }
}

/// Returns the little-endian u16 at an offset, or 0 when it lies past the end.
fn read_u16(data: &[u8], at: usize) -> usize {
    match data.get(at..at + 2) {
        Some(bytes) => u16::from_le_bytes([bytes[0], bytes[1]]) as usize,
        None => 0,
    }
}

impl<'a> Rom<'a> {
    /// Returns the files of a ROM image, or an error when the image or its tables are truncated.
    pub fn parse(data: &'a [u8]) -> Result<Rom<'a>, Error> {
        if data.len() < 0x200 {
            return Err(Error::NotNds);
        }
        // header fields: FNT offset and length, FAT offset and length
        let fnt_offset = read_u32(data, 0x40);
        let fnt_len = read_u32(data, 0x44);
        let fat_offset = read_u32(data, 0x48);
        let fat_len = read_u32(data, 0x4C);
        let fnt = data.get(fnt_offset..fnt_offset + fnt_len).ok_or(Error::Truncated)?;
        let mut rom = Rom { data, ranges: Vec::new(), names: Vec::new() };
        // 0xF000 is the root directory id
        let mut folders: Vec<(String, usize)> = vec![(String::new(), 0xF000)];
        let mut files: Vec<Option<String>> = Vec::new();
        while let Some((prefix, folder_id)) = folders.pop() {
            // 8-byte directory records, indexed by the low 12 bits of the id
            let header = 8 * (folder_id & 0x0FFF);
            let entries = read_u32(fnt, header);
            let first_id = read_u16(fnt, header + 4);
            let mut at = entries;
            let mut file_index = 0usize;
            loop {
                let Some(&control) = fnt.get(at) else { break };
                at += 1;
                if control == 0 {
                    break;
                }
                let length = usize::from(control & 0x7F);
                let name: String = fnt.get(at..at + length).ok_or(Error::Truncated)?.iter().map(|&byte| byte as char).collect();
                at += length;
                // high bit of the control byte marks a subdirectory
                if control & 0x80 != 0 {
                    let sub = read_u16(fnt, at);
                    at += 2;
                    let path = if prefix.is_empty() { name } else { format!("{prefix}/{name}") };
                    folders.push((path, sub));
                } else {
                    let id = first_id + file_index;
                    file_index += 1;
                    if files.len() <= id {
                        files.resize(id + 1, None);
                    }
                    files[id] = Some(if prefix.is_empty() { name } else { format!("{prefix}/{name}") });
                }
            }
        }
        rom.names = files;
        let count = fat_len / 8;
        for index in 0..count {
            let at = fat_offset + index * 8;
            let start = read_u32(data, at);
            let end = read_u32(data, at + 4);
            let end = end.min(data.len());
            if start <= end {
                rom.ranges.push((start, end));
            } else {
                rom.ranges.push((0, 0));
            }
        }
        Ok(rom)
    }

    /// Returns the number of files in the table.
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Returns true when the table holds no file.
    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Returns the bytes of one file, or an empty slice when the index is out of range.
    pub fn file(&self, index: usize) -> &'a [u8] {
        match self.ranges.get(index) {
            Some((start, end)) => crate::slice(self.data, *start, *end),
            None => &[],
        }
    }

    /// Returns the path of one file, without its leading separator, or None when it has no name.
    pub fn name(&self, index: usize) -> Option<&str> {
        self.names.get(index).and_then(|name| name.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a synthetic ROM image with a root file and a file in a subfolder.
    fn rom_bytes() -> Vec<u8> {
        let mut data = vec![0u8; 0x600];
        data[0x40..0x44].copy_from_slice(&0x200u32.to_le_bytes());
        data[0x44..0x48].copy_from_slice(&0x60u32.to_le_bytes());
        data[0x48..0x4C].copy_from_slice(&0x400u32.to_le_bytes());
        data[0x4C..0x50].copy_from_slice(&16u32.to_le_bytes());

        data[0x200..0x204].copy_from_slice(&0x10u32.to_le_bytes());
        data[0x204..0x206].copy_from_slice(&0u16.to_le_bytes());
        data[0x208..0x20C].copy_from_slice(&0x30u32.to_le_bytes());
        data[0x20C..0x20E].copy_from_slice(&1u16.to_le_bytes());

        let mut at = 0x210;
        data[at] = 5;
        at += 1;
        data[at..at + 5].copy_from_slice(b"f.bin");
        at += 5;
        data[at] = 0x80 | 3;
        at += 1;
        data[at..at + 3].copy_from_slice(b"sub");
        at += 3;
        data[at..at + 2].copy_from_slice(&1u16.to_le_bytes());
        at += 2;
        data[at] = 0;

        let mut at = 0x230;
        data[at] = 5;
        at += 1;
        data[at..at + 5].copy_from_slice(b"g.bin");
        at += 5;
        data[at] = 0;

        data[0x400..0x404].copy_from_slice(&0x500u32.to_le_bytes());
        data[0x404..0x408].copy_from_slice(&0x504u32.to_le_bytes());
        data[0x408..0x40C].copy_from_slice(&0x504u32.to_le_bytes());
        data[0x40C..0x410].copy_from_slice(&0x506u32.to_le_bytes());
        data[0x500..0x504].copy_from_slice(b"AAAA");
        data[0x504..0x506].copy_from_slice(b"BB");
        data
    }

    #[test]
    fn a_short_file_is_not_a_rom() {
        assert!(matches!(Rom::parse(b"nope"), Err(Error::NotNds)));
    }

    #[test]
    fn files_are_cut_from_their_table_entries() {
        let data = rom_bytes();
        let rom = Rom::parse(&data).unwrap();
        assert_eq!(rom.len(), 2);
        assert_eq!(rom.file(0), b"AAAA");
        assert_eq!(rom.file(1), b"BB");
    }

    #[test]
    fn names_follow_the_folder_tree() {
        let data = rom_bytes();
        let rom = Rom::parse(&data).unwrap();
        assert_eq!(rom.name(0), Some("f.bin"));
        assert_eq!(rom.name(1), Some("sub/g.bin"));
    }
}
