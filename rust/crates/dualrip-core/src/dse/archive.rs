//! Member set to playable entries: which preset and sample bank each sequence uses.

use std::collections::BTreeSet;
use std::sync::Arc;

use super::sedl::parse_sedl;
use super::smdl::{Event, Smdl};
use super::swdl::{Sample, Swdl};

/// One extracted DSE member.
pub struct Member {
    pub key: String,
    pub display: Option<String>,
    pub data: Vec<u8>,
}

/// One playable sound entry of any kind.
pub struct Entry {
    pub index: usize,
    pub source: usize,
    pub bank_name: String,
    pub name: String,
    pub kind: &'static str,
    pub tpqn: u16,
    pub ntrk: usize,
    pub events: Arc<[Event]>,
    pub preset: usize,
    pub bank: usize,
    pub stream: Option<usize>,
}

/// Number of entries of each kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KindCounts {
    pub seq: usize,
    pub sfx: usize,
    pub stream: usize,
}

/// Every entry of a member set, plus the banks and streams they point at.
pub struct Archive {
    pub label: String,
    pub entries: Vec<Entry>,
    /// Every SWDL bank in member order, presets and sample banks alike.
    pub banks: Vec<Arc<Swdl>>,
    /// Member key of each bank.
    pub bank_keys: Vec<String>,
    /// Display name of each bank.
    pub bank_display: Vec<String>,
    pub streams: Vec<Vec<u8>>,
    pub unresolved: usize,
    /// Display name of every member, by member key.
    pub display: Vec<(String, String)>,
}

/// Returns a member's human name: its stem minus a file extension and a numeric container prefix.
fn display_name(stem: &str) -> String {
    let stem = match stem.rfind('.') {
        Some(at) if at > 0 => &stem[..at],
        _ => stem,
    };
    let parts: Vec<&str> = stem.splitn(3, '_').collect();
    if parts.len() == 3 && parts[0].chars().all(|c| c.is_ascii_digit()) && !parts[0].is_empty() {
        parts[2].to_string()
    } else {
        stem.to_string()
    }
}

/// Returns the name to show for a member: the one it carries, else its key without the container prefix.
pub fn member_display(member: &Member) -> String {
    member.display.clone().unwrap_or_else(|| display_name(&member.key))
}

/// Returns the programs referenced by a list of events.
fn programs_used(events: &[Event]) -> BTreeSet<u16> {
    events
        .iter()
        .filter_map(|event| match event {
            Event::Program { program, .. } => Some(*program as u16),
            _ => None,
        })
        .collect()
}

/// Returns the sample identifiers a preset's splits need.
fn sample_ids(preset: &Swdl) -> BTreeSet<u16> {
    preset.programs.iter().flat_map(|program| program.splits.iter().map(|split| split.sample_id)).collect()
}

/// Returns every DSE member a ROM carries, from its GFSA archives and as loose files.
pub fn files_in_rom(rom: &crate::nds::Rom) -> Result<Vec<Member>, super::Error> {
    let mut out = Vec::new();
    for index in 0..rom.len() {
        let data = rom.file(index);
        if data.starts_with(b"GFSA") {
            for (key, blob) in super::gfsa::extract_dse_files(data)? {
                out.push(Member { key, display: None, data: blob });
            }
            continue;
        }
        let loose = data.starts_with(b"swdl") || data.starts_with(b"smdl") || data.starts_with(b"sadl");
        if !loose {
            continue;
        }
        let path = rom.name(index).unwrap_or("");
        let stem = match path.rfind('.') {
            Some(at) if at > 0 => &path[..at],
            _ => path,
        };
        let key = if stem.is_empty() { format!("member_{index:04}") } else { stem.replace('/', "_") };
        let base = stem.rsplit('/').next().unwrap_or(stem).to_string();
        out.push(Member { key, display: Some(base), data: data.to_vec() });
    }
    Ok(out)
}

impl Archive {
    /// Builds the entries of a member set, resolving each sequence's preset and sample bank.
    pub fn load(members: &[Member]) -> Archive {
        let mut banks: Vec<Swdl> = Vec::new();
        let mut bank_names: Vec<String> = Vec::new();
        let mut bank_display: Vec<String> = Vec::new();
        for member in members {
            if member.data.get(0..4) == Some(b"swdl") {
                if let Ok(bank) = Swdl::parse(&member.data) {
                    banks.push(bank);
                    bank_names.push(member.key.clone());
                    bank_display.push(member_display(member));
                }
            }
        }
        let display: Vec<(String, String)> = members.iter().map(|member| (member.key.clone(), member_display(member))).collect();
        let presets: Vec<usize> = (0..banks.len()).filter(|&i| !banks[i].is_sample_bank).collect();
        let sample_banks: Vec<usize> = (0..banks.len()).filter(|&i| banks[i].is_sample_bank).collect();

        let mut entries = Vec::new();
        let mut unresolved = 0usize;
        let mut streams: Vec<Vec<u8>> = Vec::new();
        for (source, member) in members.iter().enumerate() {
            match member.data.get(0..4) {
                Some(b"sadl") => {
                    if super::sadl::Stream::parse(&member.data).is_err() {
                        unresolved += 1;
                        continue;
                    }
                    streams.push(member.data.clone());
                    entries.push(Entry {
                        index: 0,
                        source,
                        bank_name: String::new(),
                        name: member_display(member),
                        kind: "stream",
                        tpqn: 0,
                        ntrk: 0,
                        events: Arc::from([]),
                        preset: 0,
                        bank: 0,
                        stream: Some(streams.len() - 1),
                    });
                }
                Some(b"smdl") => {
                    let Ok(smdl) = Smdl::parse(&member.data) else {
                        unresolved += 1;
                        continue;
                    };
                    let events = smdl.flatten();
                    let used = programs_used(&events);
                    let Some(preset) = pair_preset(&presets, &banks, &bank_names, &member.key, &used) else {
                        unresolved += 1;
                        continue;
                    };
                    let Some(bank) = pair_bank(&sample_banks, &banks, preset) else {
                        unresolved += 1;
                        continue;
                    };
                    entries.push(Entry {
                        index: 0,
                        source,
                        bank_name: bank_display.get(bank).cloned().unwrap_or_default(),
                        name: member_display(member),
                        kind: "seq",
                        tpqn: smdl.tpqn,
                        ntrk: smdl.tracks.len(),
                        events: events.into(),
                        preset,
                        bank,
                        stream: None,
                    });
                }
                Some(b"sedl") => {
                    let Ok(sequences) = parse_sedl(&member.data) else {
                        unresolved += 1;
                        continue;
                    };
                    if sequences.is_empty() {
                        unresolved += 1;
                        continue;
                    }
                    let mut used = BTreeSet::new();
                    for sequence in &sequences {
                        used.extend(programs_used(&sequence.flatten()));
                    }
                    let Some(preset) = pair_preset(&presets, &banks, &bank_names, &member.key, &used) else {
                        unresolved += 1;
                        continue;
                    };
                    let Some(bank) = pair_bank(&sample_banks, &banks, preset) else {
                        unresolved += 1;
                        continue;
                    };
                    let base = member_display(member);
                    let multi = sequences.len() > 1;
                    for (index, sequence) in sequences.into_iter().enumerate() {
                        entries.push(Entry {
                            index: 0,
                            source,
                            bank_name: bank_display.get(bank).cloned().unwrap_or_default(),
                            name: if multi { format!("{base}_{index:02}") } else { base.clone() },
                            kind: "sfx",
                            tpqn: sequence.tpqn,
                            ntrk: sequence.tracks.len(),
                            events: sequence.flatten().into(),
                            preset,
                            bank,
                            stream: None,
                        });
                    }
                }
                _ => {}
            }
        }
        let rank = |kind: &str| match kind {
            "seq" => 0,
            "sfx" => 1,
            _ => 2,
        };
        let mut order: Vec<usize> = (0..entries.len()).collect();
        order.sort_by(|&a, &b| {
            let key = |i: usize| (rank(entries[i].kind), members[entries[i].source].key.as_str());
            key(a).cmp(&key(b))
        });
        for (position, &i) in order.iter().enumerate() {
            entries[i].index = position;
        }
        Archive {
            label: String::new(),
            entries,
            banks: banks.into_iter().map(Arc::new).collect(),
            bank_keys: bank_names,
            bank_display,
            streams,
            unresolved,
            display,
        }
    }

    /// Returns the number of entries of each kind.
    pub fn counts(&self) -> KindCounts {
        let mut counts = KindCounts::default();
        for entry in &self.entries {
            match entry.kind {
                "seq" => counts.seq += 1,
                "sfx" => counts.sfx += 1,
                _ => counts.stream += 1,
            }
        }
        counts
    }

    /// Returns the entry with this index.
    pub fn sound(&self, index: usize) -> Option<&Entry> {
        self.entries.iter().find(|entry| entry.index == index)
    }

    /// Returns the non-empty folders as (name, entry indices sorted by name), in SEQ, SFX, STRM order.
    pub fn folders(&self) -> Vec<(&'static str, Vec<usize>)> {
        [("SEQ", "seq"), ("SFX", "sfx"), ("STRM", "stream")]
            .into_iter()
            .filter_map(|(name, kind)| {
                let mut members: Vec<&Entry> = self.entries.iter().filter(|entry| entry.kind == kind).collect();
                if members.is_empty() {
                    return None;
                }
                members.sort_by(|a, b| a.name.cmp(&b.name));
                Some((name, members.iter().map(|entry| entry.index).collect()))
            })
            .collect()
    }

    /// Returns (key, display name, bank) of every sample bank, in member order.
    pub fn sample_banks(&self) -> Vec<(&str, &str, &Swdl)> {
        self.named_banks(true)
    }

    /// Returns (key, display name, bank) of every preset bank, in member order.
    pub fn presets(&self) -> Vec<(&str, &str, &Swdl)> {
        self.named_banks(false)
    }

    /// Returns the samples one sample bank stores, each with the preset banks whose programs play it from that bank.
    pub fn stored_samples(&self, bank: usize) -> Vec<(&Sample, Vec<usize>)> {
        let Some(stored) = self.banks.get(bank).filter(|stored| stored.is_sample_bank) else { return Vec::new() };
        let sample_banks: Vec<usize> = (0..self.banks.len()).filter(|&i| self.banks[i].is_sample_bank).collect();
        // a preset plays from the sample bank it pairs with, as its sounds do
        let players: Vec<(usize, BTreeSet<u16>)> = (0..self.banks.len())
            .filter(|&i| !self.banks[i].is_sample_bank && pair_bank(&sample_banks, &self.banks, i) == Some(bank))
            .map(|i| (i, sample_ids(&self.banks[i])))
            .collect();
        stored.samples.iter().map(|sample| (sample, players.iter().filter(|(_, ids)| ids.contains(&sample.id)).map(|(i, _)| *i).collect())).collect()
    }

    /// Returns the stream header of a stream entry, None for other kinds.
    pub fn stream_info(&self, entry: &Entry) -> Option<super::sadl::Stream> {
        let data = self.streams.get(entry.stream?)?;
        super::sadl::Stream::parse(data).ok()
    }

    /// Returns the banks of one kind with their keys and display names.
    fn named_banks(&self, samples: bool) -> Vec<(&str, &str, &Swdl)> {
        self.banks
            .iter()
            .enumerate()
            .filter(|(_, bank)| bank.is_sample_bank == samples)
            .map(|(index, bank)| (self.bank_keys[index].as_str(), self.bank_display[index].as_str(), bank.as_ref()))
            .collect()
    }
}

/// Returns the preset paired with a sequence, by name first, then by program coverage, or None when none fits.
fn pair_preset(presets: &[usize], banks: &[Swdl], bank_names: &[String], seq_name: &str, used: &BTreeSet<u16>) -> Option<usize> {
    let stem = seq_name;
    let display = display_name(stem);
    let key = stem.split('_').next().unwrap_or(stem);
    for &index in presets {
        let preset_stem = &bank_names[index];
        let preset_display = display_name(preset_stem);
        let preset_key = preset_stem.split('_').next().unwrap_or(preset_stem);
        if preset_display == display || preset_key == key || preset_stem == stem {
            return Some(index);
        }
    }
    if !used.is_empty() {
        for &index in presets {
            let available: BTreeSet<u16> = banks[index].programs.iter().map(|p| p.id).collect();
            if used.is_subset(&available) {
                return Some(index);
            }
        }
    }
    None
}

/// Returns the sample bank holding every sample a preset needs, else the one covering the most of them, or None when none overlaps.
fn pair_bank<B: std::borrow::Borrow<Swdl>>(sample_banks: &[usize], banks: &[B], preset: usize) -> Option<usize> {
    let need = sample_ids(banks[preset].borrow());
    if need.is_empty() {
        return sample_banks.first().copied();
    }
    for &index in sample_banks {
        let available: BTreeSet<u16> = banks[index].borrow().samples.iter().map(|s| s.id).collect();
        if need.is_subset(&available) {
            return Some(index);
        }
    }
    let mut best: Option<(usize, usize, usize)> = None;
    for &index in sample_banks {
        let available: BTreeSet<u16> = banks[index].borrow().samples.iter().map(|s| s.id).collect();
        let overlap = need.intersection(&available).count();
        if overlap == 0 {
            continue;
        }
        let size = available.len();
        match best {
            Some((_, best_overlap, best_size)) if (overlap, size) <= (best_overlap, best_size) => {}
            _ => best = Some((index, overlap, size)),
        }
    }
    best.map(|(index, _, _)| index)
}
