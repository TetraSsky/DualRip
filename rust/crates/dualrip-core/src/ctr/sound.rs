//! 3DS sound resolution: file lookup through the CSAR, group variants and banks.

use std::collections::HashMap;
use std::sync::Arc;

use crate::ctr::cbnk::{Cbnk, Region};
use crate::ctr::csar::{parse_cgrp, Csar};
use crate::ctr::cwave::{parse_cwar, Wave};
use crate::dse::Error;

/// One per-group variant of a file: its label and its bytes.
pub type Variant = (String, Vec<u8>);

/// Distinct contents of one file across the group archives.
pub type Contents = Vec<(Vec<u8>, Vec<String>)>;

/// Files of a CSAR that live in several per-group archives.
#[derive(Clone)]
pub struct SoundContext {
    csar: Arc<Csar>,
    variants: Arc<HashMap<u32, Contents>>,
    pub prefer_group: Option<String>,
}

impl SoundContext {
    /// Builds the context from an archive and its group archives.
    pub fn new(csar: Arc<Csar>, variants: HashMap<u32, Contents>) -> SoundContext {
        SoundContext { csar, variants: Arc::new(variants), prefer_group: None }
    }

    /// Returns the bytes of one file, resolved through the group variants when needed.
    pub fn file_bytes(&self, file_id: u32, what: &str) -> Result<&[u8], Error> {
        if let Some(blob) = self.csar.file_data(file_id) {
            return Ok(blob);
        }
        let Some(variants) = self.variants.get(&file_id) else {
            return Err(Error::MissingFile { file: file_id, what: what.to_string() });
        };
        if variants.len() == 1 {
            return Ok(&variants[0].0);
        }
        if let Some(preferred) = &self.prefer_group {
            for (blob, labels) in variants {
                if labels.iter().any(|label| label.contains(preferred.as_str())) {
                    return Ok(blob);
                }
            }
        }
        let mut labels: Vec<String> = variants.iter().flat_map(|(_, labels)| labels.iter().cloned()).collect();
        labels.sort();
        labels.dedup();
        Err(Error::Ambiguous { file: file_id, what: what.to_string(), count: variants.len(), labels })
    }

    /// Returns every copy of one file: the archive's own, else the copy of each group archive that holds a different one.
    pub fn file_copies(&self, file_id: u32) -> Vec<&[u8]> {
        if let Some(blob) = self.csar.file_data(file_id) {
            return vec![blob];
        }
        self.variants.get(&file_id).map_or_else(Vec::new, |variants| variants.iter().map(|(blob, _)| blob.as_slice()).collect())
    }

    /// Returns one instrument bank of the archive.
    pub fn bank(&self, bank_item: u32) -> Result<Cbnk, Error> {
        let file_id = self.csar.banks.get(bank_item as usize).ok_or(Error::Truncated)?.0;
        Cbnk::parse(self.file_bytes(file_id, &format!("bank {bank_item}"))?)
    }

    /// Returns one wave of one wave archive.
    pub fn cwav(&self, war_item: u32, wav_index: u32) -> Result<Wave, Error> {
        let file_id = *self.csar.wars.get(war_item as usize).ok_or(Error::Truncated)?;
        let blobs = parse_cwar(self.file_bytes(file_id, &format!("war {war_item}"))?)?;
        let blob = blobs.get(wav_index as usize).ok_or(Error::Truncated)?;
        Wave::parse(blob)
    }

    /// Returns the region and the wave one note of one bank plays.
    pub fn lookup(&self, bank_items: &[u32], bank_no: usize, program: usize, key: i32, velocity: i32) -> Result<Option<(Region, Wave)>, Error> {
        let Some(&item) = bank_items.get(bank_no) else { return Ok(None) };
        if item == 0x00FF_FFFF {
            return Ok(None);
        }
        let bank = self.bank(item)?;
        let Some(region) = bank.lookup(program, key, velocity) else { return Ok(None) };
        let wave = self.cwav(region.war_slot, region.wav_index)?;
        Ok(Some((region.clone(), wave)))
    }
}

/// Indexes every file of every group archive by file identifier.
pub fn build_group_variants(csar: &Csar, external: &[Variant]) -> HashMap<u32, Contents> {
    let mut all: Vec<Variant> = Vec::new();
    for (file_id, name) in &csar.groups {
        if let Some(blob) = csar.file_data(*file_id) {
            let label = if name.is_empty() { format!("group_{file_id}") } else { name.clone() };
            all.push((label, blob.to_vec()));
        }
    }
    all.extend(external.iter().cloned());

    let mut variants: HashMap<u32, Contents> = HashMap::new();
    for (label, blob) in all {
        let Ok(files) = parse_cgrp(&blob) else { continue };
        let mut seen: Vec<(u32, Vec<u8>)> = Vec::new();
        for (file_id, bytes) in files {
            match seen.iter_mut().find(|(id, _)| *id == file_id) {
                Some(entry) => entry.1 = bytes,
                None => seen.push((file_id, bytes)),
            }
        }
        for (file_id, bytes) in seen {
            let contents = variants.entry(file_id).or_default();
            match contents.iter_mut().find(|(data, _)| *data == bytes) {
                Some((_, labels)) => labels.push(label.clone()),
                None => contents.push((bytes, vec![label.clone()])),
            }
        }
    }
    variants
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_cgrp() -> Vec<u8> {
        let mut data = vec![0u8; 0x100];
        data[0..4].copy_from_slice(b"CGRP");
        data[0x10..0x12].copy_from_slice(&2u16.to_le_bytes());
        for (index, (id, offset)) in [(0x7800u16, 0x40u32), (0x7801, 0x80)].iter().enumerate() {
            let at = 0x14 + index * 0x0C;
            data[at..at + 2].copy_from_slice(&id.to_le_bytes());
            data[at + 4..at + 8].copy_from_slice(&offset.to_le_bytes());
            data[at + 8..at + 12].copy_from_slice(&0x40u32.to_le_bytes());
        }
        data[0x40..0x44].copy_from_slice(b"INFO");
        data[0x48..0x4C].copy_from_slice(&1u32.to_le_bytes());
        data[0x4C..0x4E].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0x50..0x54].copy_from_slice(&0x18u32.to_le_bytes());
        data[0x54..0x58].copy_from_slice(&4i32.to_le_bytes());
        data[0x60..0x64].copy_from_slice(&9u32.to_le_bytes());
        data[0x64..0x66].copy_from_slice(&0x1F00u16.to_le_bytes());
        data[0x68..0x6C].copy_from_slice(&0x10u32.to_le_bytes());
        data[0x6C..0x70].copy_from_slice(&4i32.to_le_bytes());
        data[0x98..0x9C].copy_from_slice(b"DATA");
        data
    }

    #[test]
    fn an_ambiguous_file_lists_its_group_candidates() {
        let csar = Arc::new(crate::ctr::csar::Csar::empty());
        let mut variants: HashMap<u32, Contents> = HashMap::new();
        variants.insert(7, vec![(vec![1u8], vec!["GROUP_B".to_string()]), (vec![2u8], vec!["GROUP_A".to_string(), "GROUP_C".to_string()])]);
        let mut ctx = SoundContext::new(csar, variants);
        match ctx.file_bytes(7, "bank 3") {
            Err(error @ Error::Ambiguous { .. }) => {
                assert_eq!(error.to_string(), "file 7 (bank 3) exists in 2 per-group variants, pass --group with one of: GROUP_A, GROUP_B, GROUP_C")
            }
            other => panic!("expected ambiguity, got {other:?}", other = other.is_ok()),
        }
        ctx.prefer_group = Some("GROUP_B".to_string());
        assert_eq!(ctx.file_bytes(7, "bank").ok(), Some(&[1u8][..]));
    }

    #[test]
    fn the_same_file_in_several_groups_is_one_file() {
        let csar = Arc::new(crate::ctr::csar::Csar::empty());
        let group = sample_cgrp();
        let external = vec![("GROUP_A".to_string(), group.clone()), ("GROUP_B".to_string(), group)];
        let ctx = SoundContext::new(csar.clone(), build_group_variants(&csar, &external));
        assert_eq!(ctx.file_bytes(9, "bank 0").ok(), Some(&b"DATA"[..]));
    }

    #[test]
    fn a_missing_file_is_an_error() {
        let csar = Arc::new(crate::ctr::csar::Csar::empty());
        let ctx = SoundContext::new(csar, HashMap::new());
        assert!(ctx.file_bytes(3, "bank").is_err());
    }

    #[test]
    fn a_group_archive_indexes_its_files() {
        let blob = sample_cgrp();
        let entries = parse_cgrp(&blob).expect("parsed");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0, 9);
        assert_eq!(entries[0].1, b"DATA");
    }
}
