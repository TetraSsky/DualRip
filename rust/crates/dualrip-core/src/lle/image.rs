//! The ARM7 program of a .nds ROM as the console loads it: its main part and the sections it copies at boot.

/// Marker found 0x1C bytes after the start of the copy table settings.
const MAGIC: [u8; 8] = [0x21, 0x06, 0xC0, 0xDE, 0xDE, 0xC0, 0x06, 0x21];

/// Returns the little-endian word at offset at, or None when it is out of range.
fn word(code: &[u8], at: usize) -> Option<u32> {
    code.get(at..at + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

/// Returns the offset of the first match of needle at or after from, or None when there is none.
fn find(hay: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from >= hay.len() {
        return None;
    }
    hay[from..].windows(needle.len()).position(|w| w == needle).map(|p| p + from)
}

/// Returns the copy table begin, end and data offsets and the entry size, or None when no table is found.
fn settings(code: &[u8], ram: u32, pointer: u32) -> Option<(usize, usize, usize, usize)> {
    let end = ram as u64 + code.len() as u64;
    let mut found = Vec::new();
    if let Some(m) = find(code, &MAGIC, 0) {
        if m >= 0x1C {
            found.push(m - 0x1C);
        }
    }
    if u64::from(pointer) > u64::from(ram) && u64::from(pointer) <= end && pointer - ram >= 4 {
        if let Some(at) = word(code, (pointer - ram - 4) as usize) {
            if at >= ram && ((at - ram) as usize) + 12 <= code.len() {
                found.push((at - ram) as usize);
            }
        }
    }
    let tail = (end as u32).to_le_bytes();
    let mut i = find(code, &tail, 0);
    while let Some(p) = i {
        if p >= 4 {
            found.push(p - 4);
        }
        i = find(code, &tail, p + 4);
    }
    for at in found {
        let (Some(begin), Some(stop), Some(data)) = (word(code, at), word(code, at + 4), word(code, at + 8)) else {
            continue;
        };
        let (begin, stop, data) = (u64::from(begin), u64::from(stop), u64::from(data));
        if !(u64::from(ram) <= data && data <= begin && begin < stop && stop <= end) {
            continue;
        }
        for size in [12u64, 16] {
            if (stop - begin) % size != 0 {
                continue;
            }
            let mut total = 0u64;
            let mut k = begin;
            while k < stop {
                total += u64::from(word(code, (k - u64::from(ram)) as usize + 4).unwrap_or(0));
                k += size;
            }
            if data + total == begin {
                let ram = u64::from(ram);
                return Some(((begin - ram) as usize, (stop - ram) as usize, (data - ram) as usize, size as usize));
            }
        }
    }
    None
}

/// Returns the (RAM address, bytes) of each part of the ARM7 program in a ROM image, or an empty list when the header is invalid.
pub fn arm7_sections(rom: &[u8]) -> Vec<(u32, Vec<u8>)> {
    let (Some(off), Some(ram), Some(size), Some(pointer)) = (word(rom, 0x30), word(rom, 0x38), word(rom, 0x3C), word(rom, 0x6C)) else {
        return Vec::new();
    };
    let (off, size) = (off as usize, size as usize);
    let Some(code) = rom.get(off..off.saturating_add(size)) else {
        return Vec::new();
    };
    program_sections(code, ram, pointer)
}

/// Returns the (RAM address, bytes) of the main part of a loaded program and of each section it copies at boot.
pub(crate) fn program_sections(code: &[u8], ram: u32, pointer: u32) -> Vec<(u32, Vec<u8>)> {
    let Some((begin, stop, mut data, entry)) = settings(code, ram, pointer) else {
        return vec![(ram, code.to_vec())];
    };
    let mut out = vec![(ram, code[..data].to_vec())];
    let mut k = begin;
    while k < stop {
        let addr = word(code, k).unwrap_or(0);
        let length = word(code, k + 4).unwrap_or(0) as usize;
        let end = (data + length).min(code.len());
        out.push((addr, code[data.min(end)..end].to_vec()));
        data += length;
        k += entry;
    }
    out
}
