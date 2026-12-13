//! GFSA archive reader: parses the file table and carves the embedded DSE chunks.

use super::Error;

/// Magic numbers of the DSE chunks carved from a GFSA blob.
const DSE_MAGICS: [&[u8; 4]; 3] = [b"swdl", b"smdl", b"sedl"];

/// Byte cursor over a slice, reading little-endian values.
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    /// Starts a reader at the start of a slice.
    fn new(data: &'a [u8]) -> Reader<'a> {
        Reader { data, at: 0 }
    }

    /// Reads one byte and advances the cursor.
    fn u8(&mut self) -> Result<u8, Error> {
        let value = *self.data.get(self.at).ok_or(Error::Truncated)?;
        self.at += 1;
        Ok(value)
    }

    /// Reads a little-endian 24-bit value and advances the cursor.
    fn u24(&mut self) -> Result<usize, Error> {
        let bytes = self.data.get(self.at..self.at + 3).ok_or(Error::Truncated)?;
        self.at += 3;
        Ok(bytes[0] as usize | (bytes[1] as usize) << 8 | (bytes[2] as usize) << 16)
    }

    /// Reads a little-endian u32 and advances the cursor.
    fn u32(&mut self) -> Result<u32, Error> {
        let bytes = self.data.get(self.at..self.at + 4).ok_or(Error::Truncated)?;
        self.at += 4;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    /// Reads count bytes and advances the cursor.
    fn take(&mut self, count: usize) -> Result<&'a [u8], Error> {
        let bytes = self.data.get(self.at..self.at + count).ok_or(Error::Truncated)?;
        self.at += count;
        Ok(bytes)
    }
}

/// One node of a Huffman tree, holding a symbol at a leaf.
struct Node {
    symbol: Option<u8>,
    child0: Option<Box<Node>>,
    child1: Option<Box<Node>>,
}

/// Walks the tree stored at `relative`, returning None when it runs past `limit`.
fn huffman_tree(reader: &mut Reader, is_data: bool, relative: usize, limit: usize) -> Option<Box<Node>> {
    if reader.at >= limit {
        return None;
    }
    let value = reader.u8().ok()?;
    let mut node = Box::new(Node { symbol: None, child0: None, child1: None });
    if is_data {
        node.symbol = Some(value);
        return Some(node);
    }
    let offset = usize::from(value & 0x3F);
    let zero_is_data = value & 0x80 != 0;
    let one_is_data = value & 0x40 != 0;
    let zero_relative = (relative ^ (relative & 1)) + offset * 2 + 2;
    let saved = reader.at;
    let skip = (zero_relative as isize - relative as isize) - 1;
    if skip < 0 {
        return None;
    }
    reader.at += skip as usize;
    node.child0 = huffman_tree(reader, zero_is_data, zero_relative, limit);
    node.child1 = huffman_tree(reader, one_is_data, zero_relative + 1, limit);
    reader.at = saved;
    Some(node)
}

/// Decodes a Huffman block, eight or four bits per output byte.
fn huffman_decompress(data: &[u8]) -> Result<Vec<u8>, Error> {
    let mut reader = Reader::new(data);
    let blocksize = if reader.u8()? == 0x24 { 4 } else { 8 };
    let mut size = reader.u24()?;
    if size == 0 {
        size = reader.u32()? as usize;
    }
    let tree_size = (usize::from(reader.u8()?) + 1) * 2;
    let limit = (reader.at - 1) + tree_size;
    let root = huffman_tree(&mut reader, false, 5, limit).ok_or(Error::Truncated)?;
    reader.at = limit;
    let mut out = Vec::with_capacity(size);
    let mut bits_left = 0u32;
    let mut word = 0u32;
    let mut cached: i32 = -1;
    while out.len() < size {
        let mut node = &root;
        while node.symbol.is_none() {
            if bits_left == 0 {
                word = reader.u32()?;
                bits_left = 32;
            }
            bits_left -= 1;
            let bit = (word >> bits_left) & 1 == 1;
            node = if bit { node.child1.as_ref().ok_or(Error::Truncated)? } else { node.child0.as_ref().ok_or(Error::Truncated)? };
        }
        let symbol = node.symbol.ok_or(Error::Truncated)?;
        if blocksize == 8 {
            out.push(symbol);
        } else if cached < 0 {
            cached = i32::from(symbol);
        } else {
            out.push((cached as u8) | (symbol << 4));
            cached = -1;
        }
    }
    Ok(out)
}

/// Decodes a run-length block: a flag byte gives a run length and whether the byte repeats.
fn rle_decompress(data: &[u8], size: usize) -> Result<Vec<u8>, Error> {
    let mut reader = Reader::new(data);
    reader.u8()?;
    reader.u24()?;
    let mut out = Vec::with_capacity(size);
    while out.len() < size {
        let flag = match reader.data.get(reader.at) {
            Some(value) => *value,
            None => break,
        };
        reader.at += 1;
        let compressed = flag & 0x80 != 0;
        let length = usize::from(flag & 0x7F) + if compressed { 3 } else { 1 };
        if compressed {
            let value = reader.u8()?;
            for _ in 0..length {
                out.push(value);
            }
        } else {
            out.extend_from_slice(reader.take(length)?);
        }
    }
    Ok(out)
}

/// Returns the compression header with its type byte and decompressed size, 32-bit above 24 bits.
fn standard_header(kind: u8, size: usize) -> Vec<u8> {
    let mut header = Vec::with_capacity(8);
    if size < 0x0100_0000 {
        header.push(kind);
        header.extend_from_slice(&(size as u32).to_le_bytes()[..3]);
    } else {
        header.push(kind);
        header.extend_from_slice(&[0, 0, 0]);
        header.extend_from_slice(&(size as u32).to_le_bytes());
    }
    header
}

/// Decodes an LZ10 block: a flag byte per eight items, a back reference or a literal byte each.
fn lz10_decompress(header: &[u8], payload: &[u8]) -> Result<Vec<u8>, Error> {
    let mut reader = Reader::new(header);
    reader.u8()?; // compression type byte
    let mut size = reader.u24()?;
    if size == 0 {
        size = reader.u32()? as usize;
    }
    let mut out: Vec<u8> = Vec::with_capacity(size);
    let mut at = 0usize;
    while out.len() < size {
        let flags = *payload.get(at).ok_or(Error::Truncated)?;
        at += 1;
        for bit in 0..8 {
            if out.len() >= size {
                break;
            }
            if flags & (0x80 >> bit) == 0 {
                out.push(*payload.get(at).ok_or(Error::Truncated)?);
                at += 1;
                continue;
            }
            let first = *payload.get(at).ok_or(Error::Truncated)?;
            let second = *payload.get(at + 1).ok_or(Error::Truncated)?;
            at += 2;
            let length = usize::from(first >> 4) + 3;
            let distance = ((usize::from(first & 0x0F) << 8) | usize::from(second)) + 1;
            if distance > out.len() {
                return Err(Error::Truncated);
            }
            for _ in 0..length {
                let value = out[out.len() - distance];
                out.push(value);
            }
        }
    }
    Ok(out)
}

/// Decompresses a GFSA block prefixed with its control word.
pub fn decompress(raw: &[u8]) -> Result<Vec<u8>, Error> {
    let control = raw.get(0..4).ok_or(Error::Truncated)?;
    let word = u32::from_le_bytes([control[0], control[1], control[2], control[3]]);
    let algo = word & 7;
    let size = (word >> 3) as usize;
    let payload = raw.get(4..).unwrap_or(&[]);
    match algo {
        0 => Ok(payload.iter().copied().take(size).collect()),
        1 => lz10_decompress(&standard_header(0x10, size), payload),
        2 | 3 => {
            let mut data = standard_header(if algo == 2 { 0x24 } else { 0x28 }, size);
            data.extend_from_slice(payload);
            huffman_decompress(&data)
        }
        4 => {
            let mut data = standard_header(0x30, size);
            data.extend_from_slice(payload);
            rle_decompress(&data, size)
        }
        other => Err(Error::UnknownCompression(other as u8)),
    }
}

/// A parsed GFSA archive: its file table plus the payload it points into.
pub struct Gfsa<'a> {
    data: &'a [u8],
    pub folders: u32,
    pub file_count: u32,
    data_pointer: u32,
    pub fat: Vec<u8>,
}

impl<'a> Gfsa<'a> {
    /// Reads the header and decompresses the file allocation table.
    pub fn parse(data: &'a [u8]) -> Result<Gfsa<'a>, Error> {
        if data.get(0..4) != Some(b"GFSA") {
            return Err(Error::NotGfsa);
        }
        let header = data.get(0x04..0x20).ok_or(Error::Truncated)?;
        let word = |at: usize| u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]]);
        let block2 = word(4) as usize;
        let block3 = word(8) as usize;
        let data_pointer = word(16);
        let folders = word(20);
        let file_count = word(24);
        let fat = decompress(data.get(block2..block3).ok_or(Error::Truncated)?)?;
        Ok(Gfsa { data, folders, file_count, data_pointer, fat })
    }

    /// Returns the offset and size of one entry, from its split 16-bit fields and packed high bits.
    pub fn entry(&self, index: u32) -> Option<(usize, usize)> {
        let at = index as usize * 8 + 2;
        let bytes = self.fat.get(at..at + 6)?;
        let off_low = u16::from_le_bytes([bytes[0], bytes[1]]) as u32;
        let size_low = u16::from_le_bytes([bytes[2], bytes[3]]) as u32;
        let packed = u16::from_le_bytes([bytes[4], bytes[5]]) as u32;
        let offset = ((off_low | ((packed & 0x0FFF) << 16)) * 4 + self.data_pointer) as usize;
        let size = (size_low | (((packed >> 12) & 0x7) << 16)) as usize;
        Some((offset, size))
    }

    /// Returns the raw bytes of one entry.
    pub fn raw(&self, offset: usize, size: usize) -> &'a [u8] {
        crate::slice(self.data, offset, offset + size)
    }
}

/// Returns the chunks carved out of one blob: their magic and their bytes.
pub fn carve_dse(blob: &[u8]) -> Vec<(&'static str, Vec<u8>)> {
    let mut out = Vec::new();
    for magic in DSE_MAGICS {
        let mut start = 0usize;
        while start + 4 <= blob.len() {
            let Some(found) = blob[start..].windows(4).position(|w| w == magic) else {
                break;
            };
            let at = start + found;
            start = at + 4;
            if at + 0x10 > blob.len() {
                continue;
            }
            let len = u32::from_le_bytes([blob[at + 8], blob[at + 9], blob[at + 10], blob[at + 11]]) as usize;
            let version = u16::from_le_bytes([blob[at + 0x0C], blob[at + 0x0D]]);
            if version == 0x0415 && len > 0x40 && len <= blob.len() - at {
                let name = match magic {
                    b"swdl" => "swdl",
                    b"smdl" => "smdl",
                    _ => "sedl",
                };
                out.push((name, blob[at..at + len].to_vec()));
            }
        }
    }
    out
}

/// Returns the internal name of a chunk, from the bytes at 0x20, falling back to its magic.
fn chunk_name(magic: &str, content: &[u8]) -> String {
    let raw = content.get(0x20..0x30).unwrap_or(&[]);
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    let text: String =
        raw[..end].iter().map(|&b| if b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-' { b as char } else { '_' }).collect();
    let trimmed = text.trim().to_string();
    if trimmed.is_empty() {
        magic.to_string()
    } else {
        trimmed
    }
}

/// Returns every DSE chunk of a GFSA archive, keyed by entry index, chunk position and name.
pub fn extract_dse_files(archive: &[u8]) -> Result<Vec<(String, Vec<u8>)>, Error> {
    let gfsa = Gfsa::parse(archive)?;
    let mut out = Vec::new();
    for index in 0..gfsa.file_count {
        let Some((offset, size)) = gfsa.entry(index) else { continue };
        let raw = gfsa.raw(offset, size);
        if raw.len() < 4 {
            continue;
        }
        let mut blob: Option<Vec<u8>> = None;
        if DSE_MAGICS.iter().any(|magic| raw.starts_with(&magic[..])) || raw.starts_with(b"GFSP") {
            blob = Some(raw.to_vec());
        } else if let Ok(decoded) = decompress(raw) {
            if DSE_MAGICS.iter().any(|magic| decoded.starts_with(&magic[..])) || decoded.starts_with(b"GFSP") {
                blob = Some(decoded);
            }
        }
        let Some(blob) = blob else { continue };
        for (position, (magic, content)) in carve_dse(&blob).into_iter().enumerate() {
            let key = format!("{index:04}_{position}_{}", chunk_name(magic, &content));
            out.push((key, content));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_raw_block_is_cut_to_its_declared_size() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&(3u32 << 3).to_le_bytes());
        raw.extend_from_slice(&[1, 2, 3, 4, 5]);
        assert_eq!(decompress(&raw).unwrap(), vec![1, 2, 3]);
    }

    #[test]
    fn an_lz10_block_expands_a_back_reference() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&(((8u32) << 3) | 1).to_le_bytes());
        raw.extend_from_slice(&[0b0000_1000, b'A', b'B', b'C', b'D', 0x10, 0x03]);
        assert_eq!(decompress(&raw).unwrap(), b"ABCDABCD".to_vec());
    }

    #[test]
    fn an_rle_block_repeats_and_copies() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&(((5u32) << 3) | 4).to_le_bytes());
        raw.extend_from_slice(&[0x80, b'x']);
        raw.extend_from_slice(&[1, b'y', b'z']);
        assert_eq!(decompress(&raw).unwrap(), b"xxxyz".to_vec());
    }

    #[test]
    fn an_unknown_algorithm_is_reported() {
        let mut raw = Vec::new();
        raw.extend_from_slice(&7u32.to_le_bytes());
        assert_eq!(decompress(&raw).unwrap_err(), Error::UnknownCompression(7));
    }

    fn blob_with_smdl(name: &str) -> Vec<u8> {
        let mut blob = vec![0u8; 0x60];
        blob[0..4].copy_from_slice(b"smdl");
        blob[8..12].copy_from_slice(&0x60u32.to_le_bytes());
        blob[0x0C..0x0E].copy_from_slice(&0x0415u16.to_le_bytes());
        blob[0x20..0x20 + name.len()].copy_from_slice(name.as_bytes());
        blob
    }

    #[test]
    fn carving_keeps_chunks_with_the_right_version_and_length() {
        let blob = blob_with_smdl("BG_004");
        let carved = carve_dse(&blob);
        assert_eq!(carved.len(), 1);
        assert_eq!(carved[0].0, "smdl");
        assert_eq!(carved[0].1.len(), 0x60);
        assert_eq!(chunk_name(carved[0].0, &carved[0].1), "BG_004");
    }

    #[test]
    fn carving_ignores_a_wrong_version() {
        let mut blob = blob_with_smdl("BG_004");
        blob[0x0C..0x0E].copy_from_slice(&0x0414u16.to_le_bytes());
        assert!(carve_dse(&blob).is_empty());
    }
}
