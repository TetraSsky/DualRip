//! Capcom ARC containers: the entry table and zlib-packed members.

use crate::dse::Error;

/// Bytes before the entry table.
pub const HEADER_SIZE: usize = 0x0C;
/// Bytes of one entry of the table.
pub const ENTRY_SIZE: usize = 0x50;
/// Type hash of the members holding a MADP wave.
pub const TYPE_MADP_WAVE: u32 = 0x6719_5A2E;
/// Type hash of the members holding a SNDB sound bank.
pub const TYPE_SOUND_BANK: u32 = 0x14B5_C8E6;
/// Type hash of the members holding a SREQ request table.
pub const TYPE_SOUND_REQUESTS: u32 = 0x2618_DE3F;
/// Type hash of the members holding a STRQ stream table.
pub const TYPE_STREAM_REQUESTS: u32 = 0x3A6A_5A4D;
/// Type hash of a SCST distance curve set.
pub const TYPE_CURVE_SET: u32 = 0x0ECD_7DF4;
/// Type hash of a SDST direction curve set.
pub const TYPE_DIRECTION_SET: u32 = 0x0315_E81F;
/// Archive version whose layout is known.
const VERSION: u16 = 0x13;
/// Bytes of the zero-padded member name.
const NAME_SIZE: usize = 0x40;

/// One member of an ARC container.
#[derive(Debug, Clone, PartialEq)]
pub struct Member {
    /// Path inside the container, with backslashes.
    pub name: String,
    /// Hash naming the member's type.
    pub type_hash: u32,
    /// Offset of the packed bytes in the container.
    pub offset: u32,
    /// Size of the packed bytes.
    pub packed_size: u32,
    /// Size once unpacked.
    pub size: u32,
}

/// Returns the number of members the header announces, or an error when it is not a known ARC.
pub fn member_count(header: &[u8]) -> Result<usize, Error> {
    let bytes = header.get(0..HEADER_SIZE).ok_or(Error::Truncated)?;
    if &bytes[0..4] != b"ARC\0" {
        return Err(Error::Text("not an ARC container".to_string()));
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != VERSION {
        return Err(Error::Text(format!("unsupported ARC version {version:#x}")));
    }
    Ok(usize::from(u16::from_le_bytes([bytes[6], bytes[7]])))
}

/// Returns the members of the table that follows the header.
pub fn members(table: &[u8]) -> Result<Vec<Member>, Error> {
    let count = member_count(table)?;
    let mut out = Vec::with_capacity(count);
    for index in 0..count {
        let at = HEADER_SIZE + index * ENTRY_SIZE;
        let entry = table.get(at..at + ENTRY_SIZE).ok_or(Error::Truncated)?;
        let name_end = entry[..NAME_SIZE].iter().position(|&b| b == 0).unwrap_or(NAME_SIZE);
        let word = |offset: usize| u32::from_le_bytes([entry[offset], entry[offset + 1], entry[offset + 2], entry[offset + 3]]);
        out.push(Member {
            name: entry[..name_end].iter().map(|&b| char::from(b)).collect(),
            type_hash: word(NAME_SIZE),
            packed_size: word(NAME_SIZE + 4),
            // the top three bits are flags
            size: word(NAME_SIZE + 8) & 0x1FFF_FFFF,
            offset: word(NAME_SIZE + 12),
        });
    }
    Ok(out)
}

/// Returns the bytes of a member from its zlib-packed bytes, checked against the unpacked size.
pub fn unpack(member: &Member, packed: &[u8]) -> Result<Vec<u8>, Error> {
    let data = crate::inflate::zlib(packed)?;
    if data.len() != member.size as usize {
        return Err(Error::Text(format!("{}: unpacked {} bytes, expected {}", member.name, data.len(), member.size)));
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns an ARC with two zlib-packed members.
    fn sample() -> Vec<u8> {
        let wave = [0x78, 0xDA, 0x2B, 0x4F, 0x2C, 0x4B, 0x05, 0x00, 0x04, 0x54, 0x01, 0xB4];
        let packed = [0x78, 0xDA, 0x4B, 0x4C, 0x4A, 0x4E, 0x84, 0x21, 0x00, 0x1D, 0xE0, 0x04, 0x99];
        let mut data = vec![0u8; HEADER_SIZE + 2 * ENTRY_SIZE];
        data[0..4].copy_from_slice(b"ARC\0");
        data[4..6].copy_from_slice(&VERSION.to_le_bytes());
        data[6..8].copy_from_slice(&2u16.to_le_bytes());
        let first = data.len() as u32;
        data.extend_from_slice(&wave);
        let second = data.len() as u32;
        data.extend_from_slice(&packed);
        for (index, (name, hash, offset, packed_size, size)) in
            [("a\\b", TYPE_MADP_WAVE, first, wave.len() as u32, 4u32 | 0x2000_0000), ("c", 7, second, packed.len() as u32, 12)]
                .into_iter()
                .enumerate()
        {
            let at = HEADER_SIZE + index * ENTRY_SIZE;
            data[at..at + name.len()].copy_from_slice(name.as_bytes());
            for (k, value) in [hash, packed_size, size, offset].into_iter().enumerate() {
                data[at + NAME_SIZE + 4 * k..at + NAME_SIZE + 4 * k + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        data
    }

    #[test]
    fn the_table_lists_every_member() {
        let list = members(&sample()).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!((list[0].name.as_str(), list[0].type_hash, list[0].size), ("a\\b", TYPE_MADP_WAVE, 4));
        assert_eq!((list[1].name.as_str(), list[1].packed_size, list[1].size), ("c", 13, 12));
    }

    #[test]
    fn members_unpack_to_their_size() {
        let data = sample();
        let list = members(&data).unwrap();
        let bytes = |m: &Member| &data[m.offset as usize..(m.offset + m.packed_size) as usize];
        assert_eq!(unpack(&list[0], bytes(&list[0])).unwrap(), b"wave");
        assert_eq!(unpack(&list[1], bytes(&list[1])).unwrap(), b"abcabcabcabc");
    }

    #[test]
    fn an_unknown_version_is_refused() {
        let mut data = sample();
        data[4] = 0x07;
        assert!(members(&data).is_err());
    }
}
