//! SDFD sound data: blocks of sounds, instrument banks and samples, as the game's own ARM7 driver plays them.

/// The SDFD archive of a ROM: its sounds by kind and block, their variants and rendering.
pub mod archive;

use crate::dse::Error;
use std::collections::BTreeSet;

/// Signature at the start of SDFD sound data.
pub const MAGIC: &[u8; 6] = b"SDFDAT";
/// Offset of the block table in the header.
const BLOCK_TABLE: usize = 0x14;
/// Offset of the number of block slots in the header.
const BLOCK_SLOTS: usize = 0x08;
/// Bytes of an instrument record.
pub const INSTRUMENT_SIZE: usize = 12;
/// Bytes of a sample header.
const SAMPLE_HEADER: usize = 10;
/// First bank number of the level block.
pub const LEVEL_BANKS: u8 = 0x40;
/// First command code of a track.
const FIRST_COMMAND: u16 = 0xF0;
/// Command that selects a program of the current bank.
const COMMAND_PROGRAM: u16 = 0xF1;
/// Command that selects a bank.
const COMMAND_BANK: u16 = 0xF2;
/// Offset of the program map of a block: one instrument index per program, 128 programs per bank.
const PROGRAM_MAP: usize = 0x14;
/// Programs of a bank in the program map.
const PROGRAMS: usize = 0x80;
/// Offset of the drum kit maps of a block: one instrument index per note.
const KIT_MAP: usize = 0x814;
/// Notes of a drum kit map.
const KIT_NOTES: usize = 0x48;
/// Instrument index of an absent program.
const ABSENT: u8 = 0xFF;
/// Instrument type of a sample.
pub const KIND_SAMPLE: u32 = 3;
/// Instrument type of a drum kit.
pub const KIND_KIT: u32 = 7;
/// Commands that jump to another sound when the music branch variable is set or clear.
const COMMAND_BRANCHES: [u16; 2] = [0xFC, 0xFD];
/// Command that ends a track.
const COMMAND_END: u16 = 0xFF;
/// Lowest code of a wait.
const FIRST_WAIT: u16 = 0x80;

/// Returns the little-endian u32 at offset.
fn u32_at(data: &[u8], offset: usize) -> Result<u32, Error> {
    let bytes = data.get(offset..offset + 4).ok_or(Error::Truncated)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Returns the little-endian u16 at offset.
fn u16_at(data: &[u8], offset: usize) -> Option<u16> {
    let bytes = data.get(offset..offset + 2)?;
    Some(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// One sound of a block.
#[derive(Debug, Clone)]
pub struct Sound {
    /// Sound id, from 1.
    pub id: u32,
    /// Player the driver plays it on: 0 music, 1 jingles, effects above.
    pub player: u32,
    /// Volume from 0 to 127.
    pub volume: u32,
    /// Priority against the sound playing on the same player.
    pub priority: u32,
    /// Offset of its record in the block: the track count, then the track offsets.
    pub start: usize,
    /// Offsets of its tracks in the block.
    pub tracks: Vec<usize>,
}

/// One instrument record of a bank.
#[derive(Debug, Clone, Copy)]
pub struct Instrument {
    /// Offset of the record in the block.
    pub offset: usize,
    /// Offset of the sample header, 0 for none.
    pub sample: usize,
    /// Instrument type: 1 square wave, 3 sample, 7 drum kit.
    pub kind: u32,
    /// Root note.
    pub root: u32,
}

/// One sample: its header and data.
#[derive(Debug, Clone, Copy)]
pub struct Sample {
    /// Offset of the header in the block.
    pub offset: usize,
    /// Format: 0 PCM8, 1 PCM16, 2 IMA-ADPCM.
    pub format: u32,
    /// Whether it loops.
    pub looping: bool,
    /// Sample rate in Hz.
    pub rate: u32,
    /// Bytes of data after the header.
    pub size: usize,
}

/// One block: the common block or a level block.
#[derive(Debug, Clone)]
pub struct Block {
    /// Block number, 0 for the common block.
    pub index: usize,
    /// Offset of the block in the data.
    pub offset: usize,
    /// Size of the block.
    pub size: usize,
    /// Sounds, by id order.
    pub sounds: Vec<Sound>,
    /// Instruments of each bank.
    pub banks: Vec<Vec<Instrument>>,
}

impl Block {
    /// Returns the bytes of the block in the data.
    pub fn bytes<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        &data[self.offset..self.offset + self.size]
    }
}

/// Returns the sample an instrument plays, read from its header.
pub fn sample(block: &[u8], offset: usize) -> Option<Sample> {
    let header = block.get(offset..offset + SAMPLE_HEADER)?;
    let control = header[1];
    let timer = u16::from_le_bytes([header[4], header[5]]);
    let loop_start = usize::from(u16::from_le_bytes([header[6], header[7]]));
    let loop_length = usize::from(u16::from_le_bytes([header[8], header[9]]));
    (timer != 0).then(|| Sample {
        offset,
        format: u32::from(control >> 5) & 3,
        looping: (control >> 3) & 3 == 1,
        rate: (crate::sdat::cprims::ARM7_CLOCK / 2.0 / f64::from(timer)).round() as u32,
        size: (loop_start + loop_length) * 4,
    })
}

/// Returns the sample whose header lies at offset when the hardware can play it: a format and a repeat mode the sound channel has.
fn playable(block: &[u8], offset: usize) -> Option<Sample> {
    let found = sample(block, offset)?;
    // repeat mode 1 loops and 2 plays once, 0 and 3 are not sample modes
    let repeat = (block[offset + 1] >> 3) & 3;
    (found.format <= 2 && (repeat == 1 || repeat == 2) && offset + SAMPLE_HEADER + found.size <= block.len()).then_some(found)
}

/// Returns the offset of the header that follows a sample, the data padded to four bytes.
fn next_sample(found: &Sample) -> usize {
    (found.offset + SAMPLE_HEADER + found.size + 3) & !3
}

/// Returns the offset a chain of playable samples reaches from start, stopping at limit or at the first header the hardware cannot play.
fn chain_end(block: &[u8], start: usize, limit: usize) -> usize {
    let mut at = start;
    while at < limit {
        match playable(block, at) {
            Some(found) => at = next_sample(&found),
            None => break,
        }
    }
    at
}

/// Returns every sample stored in a block, those no instrument plays included, in storage order.
///
/// The samples lie back to back, each padded to four bytes, from the first one an instrument plays up to the first sound record.
/// Samples stored before that first one are those whose chain of headers lands on it exactly.
pub fn sample_pool(block: &Block, bytes: &[u8]) -> Vec<Sample> {
    let played: BTreeSet<usize> = block
        .banks
        .iter()
        .flatten()
        .filter(|instrument| instrument.kind == KIND_SAMPLE && instrument.sample != 0)
        .map(|instrument| instrument.sample)
        .collect();
    let played: BTreeSet<usize> = played.into_iter().filter(|&offset| playable(bytes, offset).is_some()).collect();
    let Some(&first) = played.first() else { return Vec::new() };
    let records: BTreeSet<usize> = block.sounds.iter().map(|sound| sound.start).collect();
    let limit = records.range(first + 1..).next().copied().unwrap_or(bytes.len());
    // the instrument records end before any sample
    let floor = block.banks.iter().flatten().map(|instrument| instrument.offset + INSTRUMENT_SIZE).filter(|&end| end <= first).max().unwrap_or(0);
    let start = ((floor + 3) & !3..first).step_by(4).find(|&at| chain_end(bytes, at, first) == first).unwrap_or(first);
    let mut out = Vec::new();
    let mut at = start;
    while at < limit {
        let Some(found) = playable(bytes, at) else { break };
        out.push(found);
        at = next_sample(&found);
    }
    // a played sample off the chain still belongs to the block
    let chained: BTreeSet<usize> = out.iter().map(|found| found.offset).collect();
    out.extend(played.iter().filter(|offset| !chained.contains(offset)).filter_map(|&offset| playable(bytes, offset)));
    out
}

/// Returns the blocks of SDFD sound data.
pub fn blocks(data: &[u8]) -> Result<Vec<Block>, Error> {
    if data.get(..MAGIC.len()) != Some(&MAGIC[..]) {
        return Err(Error::Text("not SDFD sound data".into()));
    }
    let slots = usize::from(u16_at(data, BLOCK_SLOTS).ok_or(Error::Truncated)?);
    let mut out = Vec::new();
    for index in 0..slots {
        let offset = u32_at(data, BLOCK_TABLE + 8 * index)? as usize;
        let size = u32_at(data, BLOCK_TABLE + 8 * index + 4)? as usize;
        if size == 0 || offset + size > data.len() {
            continue;
        }
        out.push(block(&data[offset..offset + size], index, offset)?);
    }
    Ok(out)
}

/// Reads one block's sounds and banks.
fn block(bytes: &[u8], index: usize, offset: usize) -> Result<Block, Error> {
    let banks_at = u32_at(bytes, 0x04)? as usize;
    let kits_at = u32_at(bytes, 0x08)? as usize;
    let sounds_at = u32_at(bytes, 0x0C)? as usize;
    let count = u32_at(bytes, 0x10)? as usize;
    let mut sounds = Vec::new();
    for slot in 0..count {
        let start = u32_at(bytes, sounds_at + 8 * slot)? as usize;
        let info = u32_at(bytes, sounds_at + 8 * slot + 4)?;
        if start == 0 {
            continue;
        }
        let tracks = u32_at(bytes, start)? as usize;
        let tracks = (0..tracks).map(|k| u32_at(bytes, start + 4 + 4 * k).map(|at| at as usize)).collect::<Result<Vec<_>, _>>()?;
        sounds.push(Sound { id: slot as u32 + 1, player: info & 0xF, volume: (info >> 4) & 0x7F, priority: (info >> 11) & 7, start, tracks });
    }
    // the bank table runs up to the kit table, each bank up to the next known structure
    let bank_starts: Vec<usize> =
        (0..kits_at.saturating_sub(banks_at) / 4).map(|k| u32_at(bytes, banks_at + 4 * k).map(|at| at as usize)).collect::<Result<_, _>>()?;
    let first_bank = bank_starts.iter().copied().filter(|&at| at != 0).min().unwrap_or(sounds_at);
    let kit_starts: Vec<usize> =
        (0..first_bank.saturating_sub(kits_at) / 4).filter_map(|k| u32_at(bytes, kits_at + 4 * k).ok()).map(|at| at as usize).collect();
    let mut bounds: BTreeSet<usize> = bank_starts.iter().chain(&kit_starts).copied().collect();
    bounds.insert(sounds_at);
    let banks = bank_starts
        .iter()
        .map(|&start| {
            let end = bounds.range(start + 1..).next().copied().unwrap_or(start);
            (start..end)
                .step_by(INSTRUMENT_SIZE)
                .filter(|at| at + INSTRUMENT_SIZE <= end)
                .filter_map(|at| {
                    let sample = u32_at(bytes, at).ok()? as usize;
                    let kind = u32_at(bytes, at + 8).ok()?;
                    Some(Instrument { offset: at, sample, kind: kind & 7, root: kind >> 25 })
                })
                .collect()
        })
        .collect();
    Ok(Block { index, offset, size: bytes.len(), sounds, banks })
}

/// What the tracks of a sound reach: the programs they select in each bank and whether they branch on the music variable.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reach {
    /// Programs selected as (bank, program), level banks from LEVEL_BANKS.
    pub programs: BTreeSet<(u8, u8)>,
    /// Whether a track jumps on the music branch variable.
    pub branches: bool,
}

/// Returns what a sound's tracks reach, following their jumps to other sounds of the block.
pub fn reach(block: &Block, bytes: &[u8], sound: &Sound) -> Reach {
    let mut out = Reach::default();
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    let mut pending = vec![sound.id];
    while let Some(id) = pending.pop() {
        if !seen.insert(id) {
            continue;
        }
        let Some(current) = block.sounds.iter().find(|candidate| candidate.id == id) else { continue };
        for &start in &current.tracks {
            let mut at = start;
            let mut bank = 0u8;
            while let Some(word) = u16_at(bytes, at) {
                let (code, value) = (word & 0xFF, word >> 8);
                if code >= FIRST_COMMAND {
                    if code == COMMAND_BANK {
                        bank = value as u8;
                    } else if code == COMMAND_PROGRAM {
                        out.programs.insert((bank, value as u8));
                    } else if COMMAND_BRANCHES.contains(&code) {
                        out.branches = true;
                        pending.push(u32::from(value));
                    } else if code == COMMAND_END {
                        break;
                    }
                    at += 2;
                } else if code < FIRST_WAIT {
                    // a note and its duration
                    at += 4;
                } else {
                    at += 2;
                }
            }
        }
    }
    out
}

/// Returns the instrument a program of a bank plays, None when the block lacks it.
pub fn program_instrument(block: &Block, bytes: &[u8], bank: usize, program: usize) -> Option<Instrument> {
    let index = *bytes.get(PROGRAM_MAP + bank * PROGRAMS + program)?;
    if index == ABSENT {
        return None;
    }
    block.banks.get(bank)?.get(usize::from(index)).copied()
}

/// Bits of an instrument's settings word only a drum kit reads: the kit number.
const KIT_NUMBER_BITS: u32 = 0x3F8;

/// Appends an instrument record and the sample it plays to a signature, without the fields the driver does not read for its type.
fn sign(bytes: &[u8], instrument: &Instrument, content: &mut Vec<u8>) {
    content.extend_from_slice(bytes.get(instrument.offset + 4..instrument.offset + 8).unwrap_or(&[]));
    let settings = u32_at(bytes, instrument.offset + 8).unwrap_or(0);
    let read = if instrument.kind == KIND_KIT { settings } else { settings & !KIT_NUMBER_BITS };
    content.extend_from_slice(&read.to_le_bytes());
    if instrument.kind == KIND_SAMPLE {
        if let Some(found) = sample(bytes, instrument.sample) {
            content.extend_from_slice(bytes.get(found.offset..found.offset + SAMPLE_HEADER + found.size).unwrap_or(&[]));
        }
    }
}

/// Returns a digest of what a program of a bank plays, drum kit notes included, None when the block lacks it.
pub fn program_signature(block: &Block, bytes: &[u8], bank: usize, program: usize) -> Option<u128> {
    let instrument = program_instrument(block, bytes, bank, program)?;
    let mut content = Vec::new();
    sign(bytes, &instrument, &mut content);
    if instrument.kind == KIND_KIT {
        let raw = u32_at(bytes, instrument.offset + 8).ok()?;
        let kit = ((raw & 0x3FF) >> 3) as usize;
        for note in 0..KIT_NOTES {
            let Some(&index) = bytes.get(KIT_MAP + kit * KIT_NOTES + note) else { break };
            if index == ABSENT {
                continue;
            }
            if let Some(member) = block.banks.get(bank).and_then(|instruments| instruments.get(usize::from(index))) {
                sign(bytes, member, &mut content);
            }
        }
    }
    Some(crate::period::digest(&content))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns a block of one sound whose single track selects a level bank and a program, then branches and ends.
    fn one_sound() -> (Block, Vec<u8>) {
        let mut bytes = vec![0u8; 0x40];
        for (at, word) in [
            (0x00usize, 0xF2u16 | 0x41 << 8),
            (0x02, 0xF1 | 0x05 << 8),
            (0x04, 0x3C | 0x7F << 8),
            (0x06, 0x10),
            (0x08, 0x80 | 0x10 << 8),
            (0x0A, 0xFC | 0x02 << 8),
            (0x0C, 0xFF),
        ] {
            bytes[at..at + 2].copy_from_slice(&word.to_le_bytes());
        }
        let sound = Sound { id: 1, player: 0, volume: 127, priority: 0, start: 0, tracks: vec![0] };
        (Block { index: 0, offset: 0, size: bytes.len(), sounds: vec![sound], banks: Vec::new() }, bytes)
    }

    #[test]
    fn a_sound_reaches_the_programs_of_the_banks_it_selects() {
        let (block, bytes) = one_sound();
        let reached = reach(&block, &bytes, &block.sounds[0]);
        assert_eq!(reached.programs.into_iter().collect::<Vec<_>>(), vec![(0x41, 5)]);
        assert!(reached.branches);
    }

    /// Writes a sample header at offset: format, repeat mode, timer and the words before and in the loop.
    fn put_sample(bytes: &mut [u8], at: usize, format: u8, repeat: u8, before: u16, inside: u16) {
        bytes[at + 1] = format << 5 | repeat << 3;
        bytes[at + 4..at + 6].copy_from_slice(&761u16.to_le_bytes());
        bytes[at + 6..at + 8].copy_from_slice(&before.to_le_bytes());
        bytes[at + 8..at + 10].copy_from_slice(&inside.to_le_bytes());
    }

    #[test]
    fn the_pool_holds_every_stored_sample_up_to_the_sounds() {
        // a sample no instrument plays before the played one, one after it, then the first sound record
        let mut bytes = vec![0u8; 0x60];
        put_sample(&mut bytes, 0x20, 2, 2, 0, 1);
        put_sample(&mut bytes, 0x30, 1, 1, 1, 1);
        put_sample(&mut bytes, 0x44, 0, 2, 0, 1);
        put_sample(&mut bytes, 0x54, 0, 2, 0, 1);
        let instrument = Instrument { offset: 0x10, sample: 0x30, kind: KIND_SAMPLE, root: 60 };
        let sound = Sound { id: 1, player: 0, volume: 127, priority: 0, start: 0x54, tracks: vec![0x5C] };
        let block = Block { index: 0, offset: 0, size: bytes.len(), sounds: vec![sound], banks: vec![vec![instrument]] };
        let offsets: Vec<usize> = sample_pool(&block, &bytes).iter().map(|found| found.offset).collect();
        assert_eq!(offsets, vec![0x20, 0x30, 0x44]);
    }

    #[test]
    fn a_header_the_hardware_cannot_play_ends_the_pool() {
        let mut bytes = vec![0u8; 0x60];
        put_sample(&mut bytes, 0x30, 1, 1, 1, 1);
        // repeat mode 3 is not a sample mode
        put_sample(&mut bytes, 0x44, 0, 3, 0, 1);
        let instrument = Instrument { offset: 0x10, sample: 0x30, kind: KIND_SAMPLE, root: 60 };
        let block = Block { index: 0, offset: 0, size: bytes.len(), sounds: Vec::new(), banks: vec![vec![instrument]] };
        let offsets: Vec<usize> = sample_pool(&block, &bytes).iter().map(|found| found.offset).collect();
        assert_eq!(offsets, vec![0x30]);
    }

    #[test]
    fn a_sample_header_gives_its_format_rate_and_size() {
        let mut bytes = vec![0u8; 0x20];
        // looping IMA-ADPCM at timer 761, 2 words before the loop and 3 in it
        bytes[1] = 2 << 5 | 1 << 3;
        bytes[4..6].copy_from_slice(&761u16.to_le_bytes());
        bytes[6..8].copy_from_slice(&2u16.to_le_bytes());
        bytes[8..10].copy_from_slice(&3u16.to_le_bytes());
        let found = sample(&bytes, 0).unwrap();
        assert_eq!((found.format, found.looping, found.size), (2, true, 20));
        assert_eq!(found.rate, 22020);
    }
}
