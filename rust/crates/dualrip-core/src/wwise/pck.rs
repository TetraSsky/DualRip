//! Wwise file packages (AKPK): the language map and the table of streamed files.

use crate::dse::Error;

/// One file of a package.
#[derive(Debug, Clone, Copy)]
pub struct PackedFile {
    /// Media or bank id.
    pub id: u32,
    /// Offset of the file in the package.
    pub offset: u64,
    /// Size of the file.
    pub size: u32,
    /// Language id, 0 for files that do not depend on the language.
    pub language: u32,
}

/// The tables of a package.
#[derive(Debug, Clone, Default)]
pub struct Package {
    /// Banks the package holds.
    pub banks: Vec<PackedFile>,
    /// Streamed media the package holds.
    pub streams: Vec<PackedFile>,
}

/// Returns the little-endian u32 at offset.
fn u32_at(data: &[u8], offset: usize) -> Result<u32, Error> {
    let bytes = data.get(offset..offset + 4).ok_or(Error::Truncated)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Bytes of one entry of a file table.
const ENTRY_SIZE: usize = 20;

/// Returns the entries of the file table at offset, block counts turned to byte offsets.
fn table(header: &[u8], at: usize, size: usize) -> Result<Vec<PackedFile>, Error> {
    let count = u32_at(header, at)? as usize;
    if 4 + count * ENTRY_SIZE > size {
        return Err(Error::Truncated);
    }
    (0..count)
        .map(|index| {
            let entry = at + 4 + index * ENTRY_SIZE;
            let block = u64::from(u32_at(header, entry + 4)?);
            Ok(PackedFile {
                id: u32_at(header, entry)?,
                offset: u64::from(u32_at(header, entry + 12)?) * block,
                size: u32_at(header, entry + 8)?,
                language: u32_at(header, entry + 16)?,
            })
        })
        .collect()
}

impl Package {
    /// Returns the size of the header a package starts with, from its first eight bytes.
    pub fn header_size(head: &[u8]) -> Result<usize, Error> {
        if head.get(0..4) != Some(b"AKPK") {
            return Err(Error::Text("not a Wwise package".into()));
        }
        Ok(8 + u32_at(head, 4)? as usize)
    }

    /// Parses the header of a package.
    pub fn parse(header: &[u8]) -> Result<Package, Error> {
        let total = Package::header_size(header)?;
        if u32_at(header, 8)? != 1 {
            return Err(Error::Text(format!("unsupported Wwise package version {}", u32_at(header, 8)?)));
        }
        let languages = u32_at(header, 12)? as usize;
        let banks_size = u32_at(header, 16)? as usize;
        let streams_size = u32_at(header, 20)? as usize;
        let externals_size = u32_at(header, 24)? as usize;
        let start = 28;
        if start + languages + banks_size + streams_size + externals_size != total {
            return Err(Error::Text("Wwise package tables do not fill its header".into()));
        }
        let banks = table(header, start + languages, banks_size)?;
        let streams = table(header, start + languages + banks_size, streams_size)?;
        Ok(Package { banks, streams })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_package_lists_its_streams_at_their_byte_offsets() {
        let mut header = b"AKPK".to_vec();
        let languages = [1u32, 12, 0, u32::from_le_bytes(*b"sfx\0")];
        let streams = [1u32, 77, 0x20, 100, 3, 0];
        let size = 20 + 16 + 4 + 24 + 4;
        for value in [size as u32, 1, 16, 4, 24, 4] {
            header.extend_from_slice(&value.to_le_bytes());
        }
        for value in languages.iter().chain([0u32].iter()).chain(streams.iter()).chain([0u32].iter()) {
            header.extend_from_slice(&value.to_le_bytes());
        }
        assert_eq!(Package::header_size(&header).unwrap(), header.len());
        let package = Package::parse(&header).unwrap();
        assert!(package.banks.is_empty());
        assert_eq!(package.streams.len(), 1);
        let file = package.streams[0];
        assert_eq!((file.id, file.offset, file.size, file.language), (77, 0x60, 100, 0));
    }
}
