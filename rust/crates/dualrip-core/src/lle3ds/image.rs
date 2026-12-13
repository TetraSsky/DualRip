//! The ARM11 program image of a 3DS game: its code, memory layout and ExHeader.

use std::path::Path;

use crate::ctr::crypto::Boot9;
use crate::ctr::romrs::read_program;

/// Program image with its code and the layout from its ExHeader.
#[derive(Clone, Debug)]
pub struct Image {
    /// Code bytes, decompressed when the ROM is compressed.
    pub code: Vec<u8>,
    /// ExHeader bytes.
    pub exheader: Vec<u8>,
    /// Text address and size, read-only address and size, data address and size, bss size.
    pub layout: (u32, u32, u32, u32, u32, u32, u32),
    /// Text section size, the second layout value.
    pub text_size: u32,
}

/// Returns the little-endian word at offset o of b.
fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

impl Image {
    /// Returns the image of code and exheader, or None when the ExHeader is too short.
    pub fn new(code: Vec<u8>, exheader: Vec<u8>) -> Option<Image> {
        if exheader.len() < 0x400 {
            return None;
        }
        let layout = (
            u32_at(&exheader, 0x10),
            u32_at(&exheader, 0x18),
            u32_at(&exheader, 0x20),
            u32_at(&exheader, 0x28),
            u32_at(&exheader, 0x30),
            u32_at(&exheader, 0x38),
            u32_at(&exheader, 0x3C),
        );
        Some(Image { code, exheader, text_size: layout.1, layout })
    }
}

/// Decompresses a bottom-up LZ buffer, or None when it is malformed.
pub fn blz_decompress(src: &[u8]) -> Option<Vec<u8>> {
    if src.len() < 8 {
        return None;
    }
    let top_bottom = u32_at(src, src.len() - 8);
    let grow = u32_at(src, src.len() - 4) as usize;
    let mut out = vec![0u8; src.len() + grow];
    out[..src.len()].copy_from_slice(src);
    let mut i = src.len().checked_sub((top_bottom >> 24) as usize)?;
    let stop = src.len().checked_sub((top_bottom & 0xFF_FFFF) as usize)?;
    let mut o = out.len();
    while i > stop {
        i -= 1;
        let mut control = src[i];
        for _ in 0..8 {
            if i <= stop || o == 0 {
                break;
            }
            if control & 0x80 != 0 {
                i = i.checked_sub(2)?;
                let seg = usize::from(src[i]) | (usize::from(src[i + 1]) << 8);
                let (size, seg) = (((seg >> 12) & 15) + 3, (seg & 0x0FFF) + 2);
                for _ in 0..size {
                    let data = *out.get(o + seg)?;
                    o = o.checked_sub(1)?;
                    out[o] = data;
                }
            } else {
                i -= 1;
                o = o.checked_sub(1)?;
                out[o] = src[i];
            }
            control <<= 1;
        }
    }
    Some(out)
}

/// Returns the program image of a .3ds or .cia ROM, or None when it cannot be read.
pub fn rom_image(path: &Path, boot9: Option<&Boot9>) -> Option<Image> {
    let (code, exheader) = read_program(path, boot9).ok()?;
    let compressed = exheader.get(0x0D)? & 1 != 0;
    let code = if compressed { blz_decompress(&code)? } else { code };
    Image::new(code, exheader)
}
