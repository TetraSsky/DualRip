//! Navigation metadata of an SDAT archive.

use super::sbnk;
use super::strm::Strm;
use super::{read_u32, Sdat};

/// Identifies a sequence archive view, by SSAR archive or standalone SSEQ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArcId {
    /// An SSAR archive by its index.
    Archive(usize),
    /// A standalone SSEQ by its index.
    Sequence(usize),
}

/// One entry of a sequence archive, with None fields for a null slot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqEntry {
    /// Entry index.
    pub index: usize,
    /// Entry name.
    pub name: String,
    /// Bank id, None for a null slot.
    pub bank_id: Option<u16>,
    /// Volume, None for a null slot.
    pub volume: Option<u8>,
    /// Channel pressure, None for a null slot.
    pub cpr: Option<u8>,
    /// Offset in the event blob, None for a null slot.
    pub offset: Option<i32>,
}

/// A sequence archive with its event blob and entry table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeqArcView {
    /// Identifier of the archive.
    pub arc_id: ArcId,
    /// Archive name.
    pub name: String,
    /// Event blob the entries point into.
    pub blob: Vec<u8>,
    /// Entries of the archive.
    pub entries: Vec<SeqEntry>,
}

/// Patch entries, per-slot wave counts and wave archive ids of a bank.
#[derive(Debug, Clone)]
pub struct BankView {
    /// Patch entries of the bank.
    pub entries: Vec<sbnk::BankEntry>,
    /// Wave count per slot.
    pub counts: Vec<usize>,
    /// Wave archive id per slot, None when unusable.
    pub wave_ids: Vec<Option<u16>>,
}

/// Returns the wave count of a wave archive, read from its header without decoding samples.
fn wave_count(file: &[u8]) -> usize {
    // wave count field of the SWAR header
    read_u32(file, 0x38).unwrap_or(0) as usize
}

impl Sdat {
    /// Returns (index, name, entry count) of every non-null sequence archive.
    pub fn seqarc_list(&self) -> Vec<(usize, String, usize)> {
        self.sequence_archives
            .iter()
            .enumerate()
            .filter(|(_, arc)| arc.file_id.is_some())
            .map(|(index, arc)| (index, or_default(&arc.name, "SEQARC_", index), arc.entries.len()))
            .collect()
    }

    /// Returns one sequence archive with its entries, None when the archive is null.
    pub fn seqarc(&self, id: usize) -> Option<SeqArcView> {
        let arc = self.sequence_archives.get(id)?;
        arc.file_id?;
        let entries = arc
            .entries
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let name = or_default(&entry.name, "SEQ_", index);
                // -1 marks a null entry
                if entry.offset == -1 {
                    SeqEntry { index, name, bank_id: None, volume: None, cpr: None, offset: None }
                } else {
                    SeqEntry {
                        index,
                        name,
                        bank_id: Some(entry.bank_id),
                        volume: Some(entry.volume),
                        cpr: Some(entry.channel_pressure),
                        offset: Some(entry.offset),
                    }
                }
            })
            .collect();
        Some(SeqArcView { arc_id: ArcId::Archive(id), name: or_default(&arc.name, "SEQARC_", id), blob: arc.events.clone(), entries })
    }

    /// Returns one standalone SSEQ wrapped as a one-entry archive, None when it is null.
    pub fn sequence(&self, id: usize) -> Option<SeqArcView> {
        let seq = self.sequences.get(id)?;
        let file_id = seq.file_id?;
        let name = or_default(&seq.name, "SSEQ_", id);
        let entry = SeqEntry {
            index: id,
            name: name.clone(),
            bank_id: Some(seq.bank_id),
            volume: Some(seq.volume),
            cpr: Some(seq.channel_pressure),
            offset: Some(0),
        };
        Some(SeqArcView { arc_id: ArcId::Sequence(id), name, blob: self.sequence_events(file_id).unwrap_or_default(), entries: vec![entry] })
    }

    /// Returns (index, name, bank id) of every non-null standalone sequence.
    pub fn sequence_list(&self) -> Vec<(usize, String, u16)> {
        self.sequences
            .iter()
            .enumerate()
            .filter(|(_, seq)| seq.file_id.is_some())
            .map(|(index, seq)| (index, or_default(&seq.name, "SSEQ_", index), seq.bank_id))
            .collect()
    }

    /// Returns (index, name, volume) of every non-null stream.
    pub fn stream_list(&self) -> Vec<(usize, String, u8)> {
        self.streams
            .iter()
            .enumerate()
            .filter(|(_, slot)| slot.file_id.is_some())
            .map(|(index, slot)| (index, or_default(&slot.name, "STRM_", index), slot.volume))
            .collect()
    }

    /// Returns the parsed stream, None when it is null or its header does not parse.
    pub fn stream(&self, id: usize) -> Option<Strm> {
        let file_id = self.streams.get(id)?.file_id?;
        Strm::parse(self.file(file_id)).ok()
    }

    /// Returns (index, name, wave ids) of every bank, unused trailing slots dropped and None for null banks.
    pub fn bank_list(&self) -> Vec<(usize, Option<String>, Option<Vec<Option<u16>>>)> {
        self.banks
            .iter()
            .enumerate()
            .map(|(index, bank)| {
                if bank.file_id.is_none() {
                    (index, bank.name.clone(), None)
                } else {
                    let mut ids = bank.wave_ids.to_vec();
                    while ids.last() == Some(&None) {
                        ids.pop();
                    }
                    (index, Some(or_default(&bank.name, "BANK_", index)), Some(ids))
                }
            })
            .collect()
    }

    /// Returns (index, name, wave count) of every non-null wave archive.
    pub fn wave_archive_list(&self) -> Vec<(usize, String, usize)> {
        self.wave_archives
            .iter()
            .enumerate()
            .filter(|(_, archive)| archive.file_id.is_some())
            .map(|(index, archive)| {
                let count = archive.file_id.map(|id| wave_count(self.file(id))).unwrap_or(0);
                (index, or_default(&archive.name, "SWAR_", index), count)
            })
            .collect()
    }

    /// Returns the name of a bank slot, None when it has none or the slot is out of range.
    pub fn bank_name(&self, bid: usize) -> Option<String> {
        self.banks.get(bid).and_then(|bank| bank.name.clone())
    }

    /// Returns the patch entries, wave counts and usable wave archive ids of a bank.
    pub fn bank_view(&self, bid: usize) -> Option<BankView> {
        let bank = self.banks.get(bid)?;
        let file_id = bank.file_id?;
        let entries = sbnk::parse(self.file(file_id));
        let mut wave_ids = Vec::with_capacity(4);
        let mut counts = Vec::with_capacity(4);
        for slot in &bank.wave_ids {
            let archive = slot.and_then(|wid| self.wave_archives.get(wid as usize)).and_then(|a| a.file_id);
            wave_ids.push(slot.filter(|_| archive.is_some()));
            counts.push(archive.map(|id| wave_count(self.file(id))).unwrap_or(0));
        }
        Some(BankView { entries, counts, wave_ids })
    }
}

/// Returns the name, or the prefix and index when the name is missing or empty.
fn or_default(name: &Option<String>, prefix: &str, index: usize) -> String {
    match name {
        Some(name) if !name.is_empty() => name.clone(),
        _ => format!("{prefix}{index}"),
    }
}
