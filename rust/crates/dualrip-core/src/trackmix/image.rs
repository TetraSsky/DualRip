//! The ARM9 program of a .nds ROM as the console loads it: its main part, the sections it copies at boot and its overlays.

use crate::lle::image::program_sections;
use crate::lle3ds::image::blz_decompress;
use crate::nds::Rom;

/// Marker that follows the ARM9 program in the ROM, before the offset of its module settings.
const FOOTER: u32 = 0xDEC0_0621;
/// Bytes of one overlay table entry.
const OVERLAY_ENTRY: usize = 32;

/// One piece of code loaded at a fixed address.
#[derive(Debug, Clone)]
pub struct Section {
    /// Name of the piece, "arm9" or "ov" and the overlay number.
    pub name: String,
    /// RAM address of the first byte.
    pub base: u32,
    /// Bytes as loaded.
    pub data: Vec<u8>,
}

impl Section {
    /// Returns true when the address lies in the section.
    pub fn holds(&self, addr: u32) -> bool {
        addr >= self.base && ((addr - self.base) as usize) < self.data.len()
    }

    /// Returns true for the code that stays loaded, as opposed to an overlay.
    pub fn resident(&self) -> bool {
        !self.name.starts_with("ov")
    }

    /// Returns true when code in this section can call code in other: both can be loaded at once.
    ///
    /// Overlays sharing addresses replace one another, so only those apart can be loaded together.
    pub fn reaches(&self, other: &Section) -> bool {
        let apart = self.base.saturating_add(self.data.len() as u32) <= other.base || other.base.saturating_add(other.data.len() as u32) <= self.base;
        self.name == other.name || self.resident() || other.resident() || apart
    }
}

/// Returns the little-endian word at offset at, or None when it is out of range.
fn word(data: &[u8], at: usize) -> Option<u32> {
    data.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Returns the ARM9 program and its overlays, or an empty list when the header is invalid.
pub fn arm9_sections(rom: &[u8]) -> Vec<Section> {
    let (Some(off), Some(ram), Some(size)) = (word(rom, 0x20), word(rom, 0x28), word(rom, 0x2C)) else {
        return Vec::new();
    };
    let (off, size) = (off as usize, size as usize);
    let Some(raw) = rom.get(off..off.saturating_add(size)) else {
        return Vec::new();
    };
    let mut code = raw.to_vec();
    // the footer after the program gives the offset of its module settings, whose sixth word ends the compressed part
    if word(rom, off + size) == Some(FOOTER) {
        if let Some(params) = word(rom, off + size + 4) {
            let params = params as usize;
            if let Some(end) = word(&code, params + 0x14).filter(|&end| end > ram) {
                let packed = (end - ram) as usize;
                if packed <= code.len() {
                    if let Some(mut plain) = blz_decompress(&code[..packed]) {
                        plain.extend_from_slice(&code[packed..]);
                        code = plain;
                        // the settings now describe a program that is no longer compressed
                        if let Some(b) = code.get_mut(params + 0x14..params + 0x18) {
                            b.copy_from_slice(&[0; 4]);
                        }
                    }
                }
            }
        }
    }
    let mut out: Vec<Section> = program_sections(&code, ram, 0)
        .into_iter()
        .enumerate()
        .map(|(k, (base, data))| Section { name: if k == 0 { "arm9".to_string() } else { format!("arm9.{k}") }, base, data })
        .collect();
    out.extend(overlays(rom));
    out
}

/// Returns the ARM9 overlays of a ROM, decompressed.
fn overlays(rom: &[u8]) -> Vec<Section> {
    let (Some(table), Some(len)) = (word(rom, 0x50), word(rom, 0x54)) else {
        return Vec::new();
    };
    let Ok(files) = Rom::parse(rom) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for k in 0..len as usize / OVERLAY_ENTRY {
        let at = table as usize + k * OVERLAY_ENTRY;
        let (Some(id), Some(base), Some(file), Some(flags)) = (word(rom, at), word(rom, at + 4), word(rom, at + 0x18), word(rom, at + 0x1C)) else {
            break;
        };
        let bytes = files.file(file as usize);
        // bit 0 of the top byte marks a compressed overlay, the low 24 bits give its packed size
        let data = if flags >> 24 & 1 != 0 {
            let packed = ((flags & 0xFF_FFFF) as usize).min(bytes.len());
            blz_decompress(&bytes[..packed]).unwrap_or_else(|| bytes.to_vec())
        } else {
            bytes.to_vec()
        };
        out.push(Section { name: format!("ov{id}"), base, data });
    }
    out
}
