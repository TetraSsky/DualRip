//! The sample banks of a ROM, with the loop decisions of the game's engine.

use super::engine::{locate, Decisions};
use super::{decode, parse, Entry};
use std::collections::BTreeSet;

/// Samples of an entry, its rate and its loop points in samples.
pub type Decoded = (Vec<i16>, u32, Option<(usize, usize)>);

/// One bank file of the ROM.
#[derive(Debug, Clone)]
pub struct SbinFile {
    /// Path of the file in the ROM.
    pub path: String,
    /// File name without its folder and extension.
    pub name: String,
    /// Bytes of the file.
    pub data: Vec<u8>,
    /// Samples of the file.
    pub entries: Vec<Entry>,
    /// True when the engine streams the file rather than loading it.
    pub streamed: bool,
    /// Entries the engine plays looping.
    pub loops: BTreeSet<usize>,
}

impl SbinFile {
    /// Returns the samples of an entry, its rate and its loop points in samples.
    pub fn pcm(&self, entry: usize) -> Option<Decoded> {
        let header = self.entries.get(entry)?;
        let (samples, marks) = decode(&self.data, header, self.streamed, self.loops.contains(&entry));
        Some((samples, header.rate, marks))
    }

    /// Returns the name shown for an entry.
    pub fn entry_name(&self, entry: usize) -> String {
        format!("{}_{entry:03}", self.name)
    }
}

/// The bank files of a ROM.
#[derive(Debug, Clone)]
pub struct SbinArchive {
    /// Name of the ROM file.
    pub label: String,
    /// Bank files in ROM order.
    pub files: Vec<SbinFile>,
    /// True when the engine's loop decisions were found in the program.
    pub engine_found: bool,
}

impl SbinArchive {
    /// Returns the archive of the bank files among the ROM files, with the decisions read from the ARM9 program at its base.
    pub fn new(label: String, files: Vec<(String, Vec<u8>)>, arm9_base: u32, arm9: &[u8]) -> Option<SbinArchive> {
        let parsed: Vec<(String, Vec<u8>, Vec<Entry>)> = files.into_iter().filter_map(|(path, data)| parse(&data).map(|e| (path, data, e))).collect();
        if parsed.is_empty() {
            return None;
        }
        let counts: Vec<(String, usize)> = parsed.iter().map(|(p, _, e)| (p.clone(), e.len())).collect();
        let Decisions { found, streamed, mut loops } = locate(arm9_base, arm9, &counts);
        if !found {
            return None;
        }
        let files = parsed
            .into_iter()
            .map(|(path, data, entries)| {
                let file = path.rsplit('/').next().unwrap_or(&path);
                let name = file.rsplit_once('.').map_or(file, |(stem, _)| stem).to_string();
                SbinFile { streamed: streamed.contains(&path), loops: loops.remove(&path).unwrap_or_default(), name, data, entries, path }
            })
            .collect();
        Some(SbinArchive { label, files, engine_found: found })
    }
}
