//! zlib and raw DEFLATE decompression: stored, fixed Huffman and dynamic Huffman blocks.

use crate::dse::Error;

/// Base lengths of the length codes 257 to 285.
const LENGTH_BASE: [u16; 29] = [3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258];
/// Extra bits of the length codes 257 to 285.
const LENGTH_EXTRA: [u8; 29] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0];
/// Base distances of the distance codes 0 to 29.
const DIST_BASE: [u16; 30] =
    [1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577];
/// Extra bits of the distance codes 0 to 29.
const DIST_EXTRA: [u8; 30] = [0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13];
/// Order in which the code length code lengths are stored.
const CLEN_ORDER: [usize; 19] = [16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15];

/// Reads bits least significant first from a byte slice.
struct Bits<'a> {
    data: &'a [u8],
    position: usize,
    buffer: u32,
    count: u32,
}

impl<'a> Bits<'a> {
    /// Returns a reader at the start of data.
    fn new(data: &'a [u8]) -> Bits<'a> {
        Bits { data, position: 0, buffer: 0, count: 0 }
    }

    /// Returns the next n bits, n at most 16, or Truncated past the end.
    fn take(&mut self, n: u32) -> Result<u32, Error> {
        while self.count < n {
            let byte = *self.data.get(self.position).ok_or(Error::Truncated)?;
            self.position += 1;
            self.buffer |= u32::from(byte) << self.count;
            self.count += 8;
        }
        let value = self.buffer & ((1u32 << n) - 1);
        self.buffer >>= n;
        self.count -= n;
        Ok(value)
    }

    /// Drops the bits left in the current byte.
    fn align(&mut self) {
        self.buffer = 0;
        self.count = 0;
    }
}

/// A canonical Huffman code, as symbol counts per length and symbols sorted by code.
struct Huffman {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl Huffman {
    /// Returns the code built from one bit length per symbol, or an error when the lengths oversubscribe it.
    fn new(lengths: &[u8]) -> Result<Huffman, Error> {
        let mut counts = [0u16; 16];
        for &length in lengths {
            counts[usize::from(length)] += 1;
        }
        counts[0] = 0;
        let mut left = 1i32;
        for &count in &counts[1..] {
            left = (left << 1) - i32::from(count);
            if left < 0 {
                return Err(Error::Text("invalid Huffman code".to_string()));
            }
        }
        let mut offsets = [0u16; 16];
        for length in 1..15 {
            offsets[length + 1] = offsets[length] + counts[length];
        }
        let mut symbols = vec![0u16; lengths.len()];
        for (symbol, &length) in lengths.iter().enumerate() {
            if length != 0 {
                symbols[usize::from(offsets[usize::from(length)])] = symbol as u16;
                offsets[usize::from(length)] += 1;
            }
        }
        Ok(Huffman { counts, symbols })
    }

    /// Returns the next symbol read bit by bit, or an error on a code the table lacks.
    fn decode(&self, bits: &mut Bits<'_>) -> Result<u16, Error> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for length in 1..16 {
            code |= bits.take(1)? as i32;
            let count = i32::from(self.counts[length]);
            if code - count < first {
                return self.symbols.get((index + code - first) as usize).copied().ok_or(Error::Truncated);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(Error::Text("invalid Huffman code".to_string()))
    }
}

/// Returns the literal and distance codes of a fixed Huffman block.
fn fixed_codes() -> Result<(Huffman, Huffman), Error> {
    let mut lengths = [0u8; 288];
    lengths[..144].fill(8);
    lengths[144..256].fill(9);
    lengths[256..280].fill(7);
    lengths[280..].fill(8);
    Ok((Huffman::new(&lengths)?, Huffman::new(&[5u8; 30])?))
}

/// Returns the literal and distance codes a dynamic Huffman block header describes.
fn dynamic_codes(bits: &mut Bits<'_>) -> Result<(Huffman, Huffman), Error> {
    let literals = bits.take(5)? as usize + 257;
    let distances = bits.take(5)? as usize + 1;
    let clens = bits.take(4)? as usize + 4;
    let mut clen_lengths = [0u8; 19];
    for &slot in &CLEN_ORDER[..clens] {
        clen_lengths[slot] = bits.take(3)? as u8;
    }
    let clen = Huffman::new(&clen_lengths)?;
    let mut lengths = vec![0u8; literals + distances];
    let mut at = 0usize;
    while at < lengths.len() {
        let symbol = clen.decode(bits)?;
        let (value, repeat) = match symbol {
            0..=15 => (symbol as u8, 1),
            16 => (*lengths.get(at.wrapping_sub(1)).ok_or(Error::Truncated)?, 3 + bits.take(2)? as usize),
            17 => (0, 3 + bits.take(3)? as usize),
            _ => (0, 11 + bits.take(7)? as usize),
        };
        let end = at + repeat;
        lengths.get_mut(at..end).ok_or(Error::Truncated)?.fill(value);
        at = end;
    }
    Ok((Huffman::new(&lengths[..literals])?, Huffman::new(&lengths[literals..])?))
}

/// Appends the symbols of one Huffman block to out, until its end code.
fn inflate_block(bits: &mut Bits<'_>, out: &mut Vec<u8>, literal: &Huffman, distance: &Huffman) -> Result<(), Error> {
    loop {
        let symbol = literal.decode(bits)?;
        match symbol {
            0..=255 => out.push(symbol as u8),
            256 => return Ok(()),
            _ => {
                let code = usize::from(symbol - 257);
                let length = usize::from(*LENGTH_BASE.get(code).ok_or(Error::Truncated)?) + bits.take(u32::from(LENGTH_EXTRA[code]))? as usize;
                let code = usize::from(distance.decode(bits)?);
                let back = usize::from(*DIST_BASE.get(code).ok_or(Error::Truncated)?) + bits.take(u32::from(DIST_EXTRA[code]))? as usize;
                let start = out.len().checked_sub(back).ok_or(Error::Truncated)?;
                // a match may overlap the bytes it produces
                for index in 0..length {
                    out.push(out[start + index]);
                }
            }
        }
    }
}

/// Returns the bytes of a raw DEFLATE stream.
pub fn inflate(data: &[u8]) -> Result<Vec<u8>, Error> {
    let mut bits = Bits::new(data);
    let mut out = Vec::new();
    loop {
        let last = bits.take(1)? == 1;
        match bits.take(2)? {
            0 => {
                bits.align();
                let header = data.get(bits.position..bits.position + 4).ok_or(Error::Truncated)?;
                let length = usize::from(u16::from_le_bytes([header[0], header[1]]));
                let start = bits.position + 4;
                out.extend_from_slice(data.get(start..start + length).ok_or(Error::Truncated)?);
                bits.position = start + length;
            }
            1 => {
                let (literal, distance) = fixed_codes()?;
                inflate_block(&mut bits, &mut out, &literal, &distance)?;
            }
            2 => {
                let (literal, distance) = dynamic_codes(&mut bits)?;
                inflate_block(&mut bits, &mut out, &literal, &distance)?;
            }
            _ => return Err(Error::Text("invalid DEFLATE block type".to_string())),
        }
        if last {
            return Ok(out);
        }
    }
}

/// Returns the bytes of a zlib stream, its two-byte header checked and its checksum ignored.
pub fn zlib(data: &[u8]) -> Result<Vec<u8>, Error> {
    let header = data.get(0..2).ok_or(Error::Truncated)?;
    if header[0] & 0x0F != 8 || (u16::from(header[0]) << 8 | u16::from(header[1])) % 31 != 0 || header[1] & 0x20 != 0 {
        return Err(Error::Text("not a zlib stream".to_string()));
    }
    inflate(&data[2..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_stored_block_is_copied() {
        let data = [0x78, 0x01, 0x01, 0x03, 0x00, 0xFC, 0xFF, b'a', b'b', b'c', 0x02, 0x4D, 0x01, 0x27];
        assert_eq!(zlib(&data).unwrap(), b"abc");
    }

    #[test]
    fn a_fixed_block_with_a_back_reference_decodes() {
        let data = [0x78, 0xDA, 0x4B, 0x4C, 0x4A, 0x4E, 0x84, 0x21, 0x00, 0x1D, 0xE0, 0x04, 0x99];
        assert_eq!(zlib(&data).unwrap(), b"abcabcabcabc");
    }

    #[test]
    fn a_dynamic_block_decodes() {
        let data = [
            0x78, 0xDA, 0x0D, 0xC7, 0xC1, 0x09, 0x00, 0x31, 0x0C, 0x03, 0xC1, 0x56, 0xAE, 0x35, 0x43, 0x04, 0x7E, 0x1C, 0x12, 0xD8, 0xDB, 0x3F, 0xC9,
            0x6F, 0x66, 0x48, 0xCB, 0xFC, 0x89, 0x29, 0xE6, 0x01, 0x95, 0x47, 0xDA, 0x46, 0xA7, 0xBA, 0x9D, 0x37, 0xD8, 0xB8, 0x56, 0xE1, 0x7C, 0x17,
            0x1F, 0x43, 0x14, 0xEE,
        ];
        assert_eq!(data[2] >> 1 & 3, 2);
        assert_eq!(zlib(&data).unwrap(), b"rtohentloontatrtloteanreeshtedahhnonrettsonaseotd ");
    }

    #[test]
    fn a_stream_that_is_not_zlib_is_refused() {
        assert!(zlib(&[0x12, 0x34, 0x00]).is_err());
    }
}
