//! Bank resolution: bytecode scanning and auto-mapping for null bank slots.

use crate::pytext::parse_int;
use crate::sdat::sbnk::BankEntry;
use crate::sdat::sequencer::{command_byte_count, read_vl};
use crate::sdat::sequencer::{EXTRA_BYTE, VARIABLE_BYTE_COUNT};
use crate::sdat::Sdat;

/// Commands read from one track before the scan gives up.
const MAX_SCAN_STEPS: usize = 2000;

/// Command bytes below this value are notes.
const SSEQ_NOTE_LIMIT: u8 = 0x80;
/// Sets the instrument of the track.
const SSEQ_CMD_PATCH: u8 = 0x81;
/// Opens a track at a 24-bit offset.
const SSEQ_CMD_OPEN_TRACK: u8 = 0x93;
/// Jumps to a 24-bit offset.
const SSEQ_CMD_GOTO: u8 = 0x94;
/// Calls a subroutine at a 24-bit offset.
const SSEQ_CMD_CALL: u8 = 0x95;
/// Picks one of several branches at random.
const SSEQ_CMD_RANDOM: u8 = 0xA0;
/// Takes its parameter from a variable.
const SSEQ_CMD_FROM_VAR: u8 = 0xA1;
/// First variable command byte.
const SSEQ_VAR_CMD_FIRST: u8 = 0xB0;
/// Last variable command byte.
const SSEQ_VAR_CMD_LAST: u8 = 0xBD;
/// Ends the track.
const SSEQ_CMD_FIN: u8 = 0xFF;

/// Returns the 24-bit little-endian value at an offset, reading missing bytes as 0.
fn read24(blob: &[u8], at: usize) -> usize {
    (blob.get(at).copied().unwrap_or(0) as usize)
        | ((blob.get(at + 1).copied().unwrap_or(0) as usize) << 8)
        | ((blob.get(at + 2).copied().unwrap_or(0) as usize) << 16)
}

/// Returns the sorted instrument numbers a sequence entry uses, or [0] when it uses none.
pub fn scan_patches(blob: &[u8], off: usize) -> Vec<i64> {
    let mut out: Vec<i64> = Vec::new();
    let mut todo = vec![off];
    let mut seen: Vec<usize> = Vec::new();
    while let Some(mut pc) = todo.pop() {
        for _ in 0..MAX_SCAN_STEPS {
            if seen.contains(&pc) || pc >= blob.len() {
                break;
            }
            seen.push(pc);
            let cmd = blob[pc];
            pc += 1;
            if cmd == SSEQ_CMD_FIN {
                break;
            } else if cmd == SSEQ_CMD_PATCH {
                let (value, next) = read_vl(blob, pc);
                pc = next;
                if !out.contains(&value) {
                    out.push(value);
                }
            } else if cmd < SSEQ_NOTE_LIMIT {
                pc += 1;
                let (_value, next) = read_vl(blob, pc);
                pc = next;
            } else if cmd == SSEQ_CMD_OPEN_TRACK {
                todo.push(read24(blob, pc + 1));
                pc += 4;
            } else if cmd == SSEQ_CMD_GOTO || cmd == SSEQ_CMD_CALL {
                todo.push(read24(blob, pc));
                pc += 3;
                if cmd == SSEQ_CMD_GOTO {
                    break;
                }
            } else if cmd == SSEQ_CMD_RANDOM || cmd == SSEQ_CMD_FROM_VAR {
                let sub = blob.get(pc).copied().unwrap_or(0);
                pc += 1;
                if (SSEQ_VAR_CMD_FIRST..=SSEQ_VAR_CMD_LAST).contains(&sub) || sub < SSEQ_NOTE_LIMIT {
                    pc += 1;
                }
                pc += if cmd == SSEQ_CMD_RANDOM { 4 } else { 1 };
            } else {
                let bytes = command_byte_count(cmd);
                pc += (bytes & !(VARIABLE_BYTE_COUNT | EXTRA_BYTE)) as usize;
                if bytes & VARIABLE_BYTE_COUNT != 0 {
                    let (_value, next) = read_vl(blob, pc);
                    pc = next;
                }
            }
        }
    }
    out.sort_unstable();
    if out.is_empty() {
        out.push(0);
    }
    out
}

/// Last variable command byte that writes a variable.
const VAR_WRITE_LAST: u8 = 0xB7;

/// Returns the one variable the entry reads its program from and never writes, or None when there is not exactly one.
pub fn game_program_variable(blob: &[u8], off: usize) -> Option<u8> {
    let mut read: Vec<u8> = Vec::new();
    let mut written: Vec<u8> = Vec::new();
    let mut todo = vec![off];
    let mut seen: Vec<usize> = Vec::new();
    let at = |pc: usize| blob.get(pc).copied().unwrap_or(0);
    while let Some(mut pc) = todo.pop() {
        for _ in 0..MAX_SCAN_STEPS {
            if seen.contains(&pc) || pc >= blob.len() {
                break;
            }
            seen.push(pc);
            let cmd = blob[pc];
            pc += 1;
            if cmd == SSEQ_CMD_FIN {
                break;
            } else if cmd < SSEQ_NOTE_LIMIT {
                let (_value, next) = read_vl(blob, pc + 1);
                pc = next;
            } else if cmd == SSEQ_CMD_OPEN_TRACK {
                todo.push(read24(blob, pc + 1));
                pc += 4;
            } else if cmd == SSEQ_CMD_GOTO || cmd == SSEQ_CMD_CALL {
                todo.push(read24(blob, pc));
                pc += 3;
                if cmd == SSEQ_CMD_GOTO {
                    break;
                }
            } else if cmd == SSEQ_CMD_RANDOM || cmd == SSEQ_CMD_FROM_VAR {
                let sub = at(pc);
                pc += 1;
                if (SSEQ_VAR_CMD_FIRST..=VAR_WRITE_LAST).contains(&sub) {
                    written.push(at(pc));
                } else if cmd == SSEQ_CMD_FROM_VAR && sub == SSEQ_CMD_PATCH {
                    read.push(at(pc));
                }
                if (SSEQ_VAR_CMD_FIRST..=SSEQ_VAR_CMD_LAST).contains(&sub) || sub < SSEQ_NOTE_LIMIT {
                    pc += 1;
                }
                pc += if cmd == SSEQ_CMD_RANDOM { 4 } else { 1 };
            } else {
                if (SSEQ_VAR_CMD_FIRST..=VAR_WRITE_LAST).contains(&cmd) {
                    written.push(at(pc));
                }
                let bytes = command_byte_count(cmd);
                pc += (bytes & !(VARIABLE_BYTE_COUNT | EXTRA_BYTE)) as usize;
                if bytes & VARIABLE_BYTE_COUNT != 0 {
                    let (_value, next) = read_vl(blob, pc);
                    pc = next;
                }
            }
        }
    }
    read.sort_unstable();
    read.dedup();
    read.retain(|v| !written.contains(v));
    (read.len() == 1).then(|| read[0])
}

/// Returns true when the sequence at offset contains a note-on.
pub fn sequence_has_notes(blob: &[u8], off: usize) -> bool {
    let mut todo = vec![off];
    let mut seen: Vec<usize> = Vec::new();
    let at = |pc: usize| blob.get(pc).copied().unwrap_or(0);
    while let Some(mut pc) = todo.pop() {
        for _ in 0..MAX_SCAN_STEPS {
            if seen.contains(&pc) || pc >= blob.len() {
                break;
            }
            seen.push(pc);
            let cmd = blob[pc];
            pc += 1;
            if cmd == SSEQ_CMD_FIN {
                break;
            } else if cmd < SSEQ_NOTE_LIMIT {
                return true;
            } else if cmd == SSEQ_CMD_OPEN_TRACK {
                todo.push(read24(blob, pc + 1));
                pc += 4;
            } else if cmd == SSEQ_CMD_GOTO || cmd == SSEQ_CMD_CALL {
                todo.push(read24(blob, pc));
                pc += 3;
                if cmd == SSEQ_CMD_GOTO {
                    break;
                }
            } else if cmd == SSEQ_CMD_RANDOM || cmd == SSEQ_CMD_FROM_VAR {
                let sub = at(pc);
                pc += 1;
                if (SSEQ_VAR_CMD_FIRST..=SSEQ_VAR_CMD_LAST).contains(&sub) || sub < SSEQ_NOTE_LIMIT {
                    pc += 1;
                }
                pc += if cmd == SSEQ_CMD_RANDOM { 4 } else { 1 };
            } else {
                let bytes = command_byte_count(cmd);
                pc += (bytes & !(VARIABLE_BYTE_COUNT | EXTRA_BYTE)) as usize;
                if bytes & VARIABLE_BYTE_COUNT != 0 {
                    let (_value, next) = read_vl(blob, pc);
                    pc = next;
                }
            }
        }
    }
    false
}

/// Returns why a sequence entry rendered empty, or an empty string when the reason is unknown.
pub fn empty_reason(blob: &[u8], offset: usize, volume: i32, refusals: &[(&'static str, i32)]) -> &'static str {
    if blob.get(offset) == Some(&SSEQ_CMD_FIN) {
        return "unused slot";
    }
    if let Some(&(first, _)) = refusals.first() {
        // the first reason met wins a tie
        let mut best = (first, 0);
        for &(reason, count) in refusals {
            if count > best.1 {
                best = (reason, count);
            }
        }
        return best.0;
    }
    if !sequence_has_notes(blob, offset) {
        return "no notes";
    }
    if volume == 0 {
        return "entry volume zero";
    }
    ""
}

/// Returns true when patch `p` resolves every instrument to a valid sample.
pub fn patch_playable(entries: &[BankEntry], slot_sizes: &[usize], p: usize) -> bool {
    let Some(entry) = entries.get(p) else { return false };
    if entry.record == 0 {
        return false;
    }
    for note in &entry.notes {
        if note.record == 1 {
            let archive = note.wave_archive as usize;
            let size = slot_sizes.get(archive).copied().unwrap_or(0);
            if archive >= slot_sizes.len() || note.wave as usize >= size {
                return false;
            }
        }
    }
    true
}

/// One entry the resolver has to place.
pub struct Target {
    /// Index of the entry.
    pub index: usize,
    /// Bank id the entry names.
    pub bank_id: usize,
    /// Offset of its sequence data in the blob, or None when it has none.
    pub offset: Option<usize>,
}

/// Chooses the real bank for entries that point at null or dynamic slots.
pub struct BankResolver {
    override_map: Vec<(usize, Vec<usize>)>,
    auto_bids: Vec<usize>,
    auto_candidates: Vec<usize>,
    entry_patches: Vec<(usize, Vec<i64>)>,
    blob: Vec<u8>,
}

impl BankResolver {
    /// Returns a resolver for the given entries and overrides.
    pub fn new(sdat: &Sdat, sequence_entries: &[Target], blob: &[u8], override_map: &[(usize, Vec<usize>)]) -> BankResolver {
        let mut resolver = BankResolver {
            override_map: override_map.to_vec(),
            auto_bids: Vec::new(),
            auto_candidates: Vec::new(),
            entry_patches: Vec::new(),
            blob: blob.to_vec(),
        };
        resolver.prepare(sdat, sequence_entries);
        resolver
    }

    /// Computes the candidate banks for the entries that point at null slots.
    pub fn prepare(&mut self, sdat: &Sdat, entries: &[Target]) {
        let overridden = |bid: usize| self.override_map.iter().any(|(src, _)| *src == bid);
        for entry in entries {
            if entry.offset.is_some() && !overridden(entry.bank_id) && sdat.bank_is_null(entry.bank_id) {
                if !self.auto_bids.contains(&entry.bank_id) {
                    self.auto_bids.push(entry.bank_id);
                }
            }
        }
        if self.auto_bids.is_empty() {
            return;
        }
        for entry in entries {
            if let Some(offset) = entry.offset {
                if self.auto_bids.contains(&entry.bank_id) {
                    let patches = scan_patches(&self.blob, offset);
                    self.entry_patches.push((entry.index, patches));
                }
            }
        }
        let mut coverers: Vec<Vec<usize>> = Vec::new();
        for (_, patches) in &self.entry_patches {
            let mut covering = Vec::new();
            for bid in 0..sdat.num_banks() {
                let Some(meta) = sdat.bank_meta(bid) else { continue };
                if patches.iter().all(|p| patch_playable(&meta.entries, &meta.wave_counts, *p as usize)) {
                    covering.push(bid);
                }
            }
            coverers.push(covering);
        }
        let mut scores: Vec<(usize, f64)> = Vec::new();
        for bids in &coverers {
            if bids.is_empty() {
                continue;
            }
            let weight = 1.0 / bids.len() as f64;
            for &bid in bids {
                match scores.iter_mut().find(|(b, _)| *b == bid) {
                    Some(entry) => entry.1 += weight,
                    None => scores.push((bid, weight)),
                }
            }
        }
        let mut pairs: Vec<((usize, Option<u16>), f64)> = Vec::new();
        for &(bid, score) in &scores {
            let Some(meta) = sdat.bank_meta(bid) else { continue };
            for (slot, wid) in meta.wave_ids.iter().enumerate() {
                if let Some(wid) = wid {
                    let key = (slot, Some(*wid));
                    match pairs.iter_mut().find(|(k, _)| *k == key) {
                        Some(entry) => entry.1 += score,
                        None => pairs.push((key, score)),
                    }
                }
            }
        }
        let affinity = |bid: usize, sdat: &Sdat| -> f64 {
            let Some(meta) = sdat.bank_meta(bid) else { return 0.0 };
            let mut total = 0.0;
            for (slot, wid) in meta.wave_ids.iter().enumerate() {
                if let Some(wid) = wid {
                    if let Some(entry) = pairs.iter().find(|(k, _)| *k == (slot, Some(*wid))) {
                        total += entry.1;
                    }
                }
            }
            total
        };
        let mut candidates: Vec<usize> = scores.iter().map(|(bid, _)| *bid).collect();
        candidates.sort_by(|&a, &b| {
            affinity(b, sdat)
                .partial_cmp(&affinity(a, sdat))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    let sa = score_of(&scores, b);
                    let sb = score_of(&scores, a);
                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                })
                .then(a.cmp(&b))
        });
        self.auto_candidates = candidates;
    }

    /// Returns the bank id for this entry, from the override, the auto candidates or the original.
    pub fn resolve(&self, sdat: &Sdat, index: usize, bank_id: usize, offset: usize) -> usize {
        let mut candidates: Vec<usize> = self.override_map.iter().find(|(src, _)| *src == bank_id).map(|(_, list)| list.clone()).unwrap_or_default();
        if candidates.is_empty() && self.auto_bids.contains(&bank_id) {
            candidates = self.auto_candidates.clone();
        }
        if candidates.is_empty() {
            return bank_id;
        }
        if candidates.len() == 1 {
            return candidates[0];
        }
        let patches = self
            .entry_patches
            .iter()
            .find(|(i, _)| *i == index)
            .map(|(_, patches)| patches.clone())
            .unwrap_or_else(|| scan_patches(&self.blob, offset));
        let mut best = candidates[0];
        let mut best_coverage: i64 = -1;
        for &candidate in &candidates {
            let Some(meta) = sdat.bank_meta(candidate) else { continue };
            let coverage = patches.iter().filter(|p| patch_playable(&meta.entries, &meta.wave_counts, **p as usize)).count() as i64;
            if !patches.is_empty() && coverage == patches.len() as i64 {
                return candidate;
            }
            if coverage > best_coverage {
                best = candidate;
                best_coverage = coverage;
            }
        }
        best
    }
}

impl BankResolver {
    /// Returns the note the CLI prints about auto-resolved slots, or None when there are none.
    pub fn note(&self) -> Option<String> {
        if self.auto_bids.is_empty() {
            return None;
        }
        let mut bids = self.auto_bids.clone();
        bids.sort_unstable();
        Some(format!(
            "bank slot(s) {:?} are NULL in the SDAT, filled at runtime by the game. Auto-resolving each entry across {} real banks",
            bids,
            self.auto_candidates.len()
        ))
    }
}

/// Returns the candidate banks per source slot of a map such as "4=32,30=6" or "4=32+33+43", the last pair of a slot winning.
pub fn parse_bank_map(text: &str) -> Result<Vec<(usize, Vec<usize>)>, String> {
    let mut out: Vec<(usize, Vec<usize>)> = Vec::new();
    if text.is_empty() {
        return Ok(out);
    }
    // a negative id cannot name a bank, so it maps past the slot count
    let as_id = |value: i64| usize::try_from(value).unwrap_or(usize::MAX);
    for pair in text.split(',') {
        let sides: Vec<&str> = pair.split('=').collect();
        let [source, target] = sides[..] else {
            let got = sides.len();
            return Err(if got < 2 {
                format!("not enough values to unpack (expected 2, got {got})")
            } else {
                format!("too many values to unpack (expected 2, got {got})")
            });
        };
        let source = as_id(parse_int(source)?);
        let mut candidates = Vec::new();
        for value in target.split('+') {
            candidates.push(as_id(parse_int(value)?));
        }
        match out.iter_mut().find(|(slot, _)| *slot == source) {
            Some(entry) => entry.1 = candidates,
            None => out.push((source, candidates)),
        }
    }
    Ok(out)
}

/// Returns the score of bank bid, or 0.0 when it has none.
fn score_of(scores: &[(usize, f64)], bid: usize) -> f64 {
    scores.iter().find(|(b, _)| *b == bid).map(|(_, s)| *s).unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_program_set_by_the_game() {
        let tail = [0x3C, 0x7F, 0x01, 0xFF];
        let with = |head: &[u8]| [head, &tail[..]].concat();
        assert_eq!(game_program_variable(&with(&[0xA1, 0x81, 0x00]), 0), Some(0));
        assert_eq!(game_program_variable(&with(&[0xB0, 0x00, 0x05, 0x00, 0xA1, 0x81, 0x00]), 0), None);
        assert_eq!(game_program_variable(&with(&[0xA1, 0x81, 0x00, 0xA1, 0x81, 0x01]), 0), None);
        assert_eq!(game_program_variable(&with(&[0x81, 0x05]), 0), None);
    }

    #[test]
    fn an_entry_scans_its_own_offset() {
        let blob = [0x81, 0x05, 0xFF, 0x81, 0x07, 0xFF];
        assert_eq!(scan_patches(&blob, 0), vec![5]);
        assert_eq!(scan_patches(&blob, 3), vec![7]);
    }

    #[test]
    fn bank_maps_parse() {
        assert_eq!(parse_bank_map("").unwrap(), vec![]);
        assert_eq!(parse_bank_map("4=32+33+43").unwrap(), vec![(4, vec![32, 33, 43])]);
        assert_eq!(parse_bank_map("4=32,30=6").unwrap(), vec![(4, vec![32]), (30, vec![6])]);
        assert_eq!(parse_bank_map("4=1,4=2").unwrap(), vec![(4, vec![2])]);
        assert_eq!(parse_bank_map("4=x"), Err("invalid literal for int() with base 10: 'x'".to_string()));
        assert_eq!(parse_bank_map("4=3+"), Err("invalid literal for int() with base 10: ''".to_string()));
        assert_eq!(parse_bank_map("4"), Err("not enough values to unpack (expected 2, got 1)".to_string()));
        assert_eq!(parse_bank_map("4=3,"), Err("not enough values to unpack (expected 2, got 1)".to_string()));
        assert_eq!(parse_bank_map("4=1=2"), Err("too many values to unpack (expected 2, got 3)".to_string()));
    }

    #[test]
    fn an_empty_reason_is_the_first_most_frequent_refusal() {
        let blob = [0x80, 0x00, 0xFF];
        assert_eq!(empty_reason(&blob, 0, 127, &[("patch out of table", 1), ("no free channel", 3), ("key out of range", 3)]), "no free channel");
        assert_eq!(empty_reason(&blob, 0, 127, &[("a", 2), ("b", 2)]), "a");
    }

    #[test]
    fn an_empty_slot_is_reported_before_anything_else() {
        assert_eq!(empty_reason(&[0xFF], 0, 0, &[("a", 1)]), "unused slot");
        // a sequence that only jumps to itself has no note
        assert_eq!(empty_reason(&[0x94, 0x00, 0x00, 0x00], 0, 127, &[]), "no notes");
    }

    #[test]
    fn a_sequence_with_notes_and_no_volume_is_volume_zero() {
        // 0x40 is a note-on
        assert_eq!(empty_reason(&[0x40, 0x00, 0xFF], 0, 0, &[]), "entry volume zero");
        assert_eq!(empty_reason(&[0x40, 0x00, 0xFF], 0, 127, &[]), "");
    }

    #[test]
    fn notes_are_found_past_a_jump() {
        // goto to offset 4, which holds a note
        assert!(sequence_has_notes(&[0x94, 0x04, 0x00, 0x00, 0x40, 0xFF], 0));
        assert!(!sequence_has_notes(&[0x94, 0x00, 0x00, 0x00], 0));
    }
}
