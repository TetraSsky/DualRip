//! The SDFD archive of a ROM: sounds by kind and block, the variants the game's state gives them, and their rendering by the game's driver.

use super::{blocks, program_signature, reach, sample, Block, Sample, Sound, KIND_SAMPLE, LEVEL_BANKS};
use crate::channels::Channels;
use crate::dse::Error;
use crate::lle::sdfd::{DriverMap, Rendered, SdfdDriver};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Kinds of sound by the player that plays them.
pub const KINDS: [(&str, &str); 3] = [("music", "MUSIC"), ("jingle", "JINGLE"), ("sfx", "SFX")];

/// Returns the kind of a sound played on a player.
fn kind_of(player: u32) -> &'static str {
    match player {
        0 => KINDS[0].0,
        1 => KINDS[1].0,
        _ => KINDS[2].0,
    }
}

/// One way the game can play a sound: the level block loaded and the music branch variable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Variant {
    /// Level block loaded, 0 for none.
    pub level: usize,
    /// Value of the music branch variable.
    pub branch: u32,
    /// Level blocks giving the same sound, empty when the sound does not depend on the level.
    pub levels: Vec<usize>,
}

/// One sound of the archive.
#[derive(Debug, Clone)]
pub struct SdfdSound {
    /// Index in the archive.
    pub index: usize,
    /// Block holding the sound.
    pub block: usize,
    /// Sound id in its block.
    pub id: u32,
    /// Player it plays on.
    pub player: u32,
    /// Kind: music, jingle or sfx.
    pub kind: &'static str,
    /// Volume from 0 to 127.
    pub volume: u32,
    /// Ways the game can play it, empty when no level holds the programs it plays.
    pub variants: Vec<Variant>,
    /// Bank numbers its tracks select, level banks from LEVEL_BANKS.
    pub banks: Vec<u8>,
}

impl SdfdSound {
    /// Returns the name shown for the sound.
    pub fn name(&self) -> String {
        format!("sound {:03}", self.id)
    }

    /// Returns what tells a variant apart: the level blocks giving it and the branch value, empty for a sound with one way of playing.
    pub fn variant_label(&self, variant: usize) -> String {
        let Some(chosen) = self.variants.get(variant) else { return String::new() };
        let mut parts = Vec::new();
        if !chosen.levels.is_empty() {
            parts.push(format!("level{} {}", if chosen.levels.len() > 1 { "s" } else { "" }, ranges(&chosen.levels)));
        }
        if self.variants.iter().any(|other| other.branch != 0) {
            parts.push(format!("branch {}", chosen.branch));
        }
        parts.join(", ")
    }
}

/// Returns numbers as runs: 1-8, 10, 21.
fn ranges(numbers: &[usize]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut at = 0;
    while at < numbers.len() {
        let mut end = at;
        while end + 1 < numbers.len() && numbers[end + 1] == numbers[end] + 1 {
            end += 1;
        }
        parts.push(if end > at { format!("{}-{}", numbers[at], numbers[end]) } else { numbers[at].to_string() });
        at = end + 1;
    }
    parts.join(", ")
}

/// The sound data of a ROM with the driver that plays it.
pub struct SdfdArchive {
    /// Label of the source.
    pub label: String,
    /// The sound data.
    pub data: Arc<Vec<u8>>,
    /// Blocks of the data.
    pub blocks: Vec<Block>,
    /// Sounds by kind, then block and id.
    pub sounds: Vec<SdfdSound>,
    /// ARM7 program sections.
    sections: Arc<Vec<(u32, Vec<u8>)>>,
    /// Entry points of the driver in the program.
    map: DriverMap,
}

/// Returns the variants of a sound: one per distinct content of the level programs it plays, times the branch values it reads.
fn variants(blocks: &[Block], data: &[u8], block: &Block, sound: &Sound) -> Vec<Variant> {
    let reached = reach(block, block.bytes(data), sound);
    let level_programs: Vec<(usize, usize)> = reached
        .programs
        .iter()
        .filter(|(bank, _)| *bank >= LEVEL_BANKS)
        .map(|&(bank, program)| (usize::from(bank - LEVEL_BANKS), usize::from(program)))
        .collect();
    let mut levels: Vec<(usize, Vec<usize>)> = Vec::new();
    if block.index == 0 && !level_programs.is_empty() {
        let mut groups: BTreeMap<Vec<Option<u128>>, Vec<usize>> = BTreeMap::new();
        for level in blocks.iter().filter(|candidate| candidate.index > 0) {
            let signature: Vec<Option<u128>> =
                level_programs.iter().map(|&(bank, program)| program_signature(level, level.bytes(data), bank, program)).collect();
            // the driver reports a missing program to the game as an error, so a level lacking one does not play the sound
            if signature.iter().all(Option::is_some) {
                groups.entry(signature).or_default().push(level.index);
            }
        }
        levels = groups.into_values().map(|members| (members[0], members)).collect();
        levels.sort();
        if levels.is_empty() {
            // no level holds every program the sound plays, so the game never plays it
            return Vec::new();
        }
    }
    if levels.is_empty() {
        levels.push((if block.index == 0 { 0 } else { block.index }, Vec::new()));
    }
    let branches: &[u32] = if reached.branches { &[0, 1] } else { &[0] };
    levels
        .iter()
        .flat_map(|(level, members)| branches.iter().map(move |&branch| Variant { level: *level, branch, levels: members.clone() }))
        .collect()
}

impl SdfdArchive {
    /// Returns the archive of sound data with the program that plays it, its driver located in the program.
    pub fn new(label: String, data: Vec<u8>, sections: Vec<(u32, Vec<u8>)>) -> Result<SdfdArchive, Error> {
        let blocks = blocks(&data)?;
        let map = SdfdDriver::locate(&sections, &data).map_err(|error| Error::Text(error.0))?;
        let mut sounds = Vec::new();
        for (kind, _) in KINDS {
            for block in &blocks {
                for sound in block.sounds.iter().filter(|sound| kind_of(sound.player) == kind) {
                    sounds.push(SdfdSound {
                        index: sounds.len(),
                        block: block.index,
                        id: sound.id,
                        player: sound.player,
                        kind,
                        volume: sound.volume,
                        variants: variants(&blocks, &data, block, sound),
                        banks: reach(block, block.bytes(&data), sound)
                            .programs
                            .iter()
                            .map(|(bank, _)| *bank)
                            .collect::<std::collections::BTreeSet<u8>>()
                            .into_iter()
                            .collect(),
                    });
                }
            }
        }
        Ok(SdfdArchive { label, data: Arc::new(data), blocks, sounds, sections: Arc::new(sections), map })
    }

    /// Returns the sound with an index.
    pub fn sound(&self, index: usize) -> Option<&SdfdSound> {
        self.sounds.get(index)
    }

    /// Returns the folder key of a sound: its kind's key and its block.
    pub fn folder_of(sound: &SdfdSound) -> String {
        let key = KINDS.iter().find(|(kind, _)| *kind == sound.kind).map_or("SFX", |(_, key)| *key);
        format!("{key}/{:03}", sound.block)
    }

    /// Returns the folders in order, each with the indices of its sounds.
    pub fn folders(&self) -> Vec<(String, Vec<usize>)> {
        let mut out: Vec<(String, Vec<usize>)> = Vec::new();
        for sound in &self.sounds {
            let key = Self::folder_of(sound);
            match out.last_mut() {
                Some((last, members)) if *last == key => members.push(sound.index),
                _ => out.push((key, vec![sound.index])),
            }
        }
        out
    }

    /// Returns the banks one variant of a sound plays from, as (bank number, block holding it, bank in that block).
    pub fn sound_banks(&self, index: usize, variant: usize) -> Vec<(u8, usize, usize)> {
        let Some(sound) = self.sound(index) else { return Vec::new() };
        // a level bank is the loaded level's, the sound's own block when it is a level block
        let level = sound.variants.get(variant).map_or(sound.block, |chosen| if chosen.level > 0 { chosen.level } else { sound.block });
        sound
            .banks
            .iter()
            .map(|&bank| if bank >= LEVEL_BANKS { (bank, level, usize::from(bank - LEVEL_BANKS)) } else { (bank, 0, usize::from(bank)) })
            .collect()
    }

    /// Renders one variant of a sound at a rate with the game's driver, tapped and muted by the view when given.
    pub fn render(
        &self,
        index: usize,
        variant: usize,
        rate: f64,
        view: Option<Channels>,
        cancel: Option<&crate::cancel::Cancel>,
    ) -> Result<Rendered, Error> {
        let sound = self.sound(index).ok_or(Error::Truncated)?;
        let chosen = sound
            .variants
            .get(variant)
            .or(sound.variants.first())
            .ok_or_else(|| Error::Text("no level block holds the programs this sound plays".into()))?;
        let text = |error: crate::lle::cpu::CpuError| Error::Text(error.0);
        let mut driver = SdfdDriver::new(&self.sections, self.map, &self.data, chosen.level).map_err(text)?;
        if chosen.branch != 0 {
            driver.set_branch(chosen.branch).map_err(text)?;
        }
        driver.play(sound.block, sound.id).map_err(text)?;
        driver.render(rate, view, cancel).map_err(text)?.ok_or(Error::Cancelled)
    }

    /// Returns every sample a block stores, in storage order, each with the banks of the block whose instruments play it.
    pub fn samples(&self, block: usize) -> Vec<(Sample, Vec<usize>)> {
        let Some(found) = self.blocks.iter().find(|candidate| candidate.index == block) else { return Vec::new() };
        crate::sdfd::sample_pool(found, found.bytes(&self.data))
            .into_iter()
            .map(|stored| {
                let banks = found
                    .banks
                    .iter()
                    .enumerate()
                    .filter(|(_, instruments)| {
                        instruments.iter().any(|instrument| instrument.kind == KIND_SAMPLE && instrument.sample == stored.offset)
                    })
                    .map(|(bank, _)| bank)
                    .collect();
                (stored, banks)
            })
            .collect()
    }

    /// Returns the samples of one sample of a block as 16-bit values, with its rate and loop start, None when it cannot be read.
    pub fn sample_pcm(&self, block: usize, offset: usize) -> Option<(Vec<i16>, u32, Option<usize>)> {
        let found = self.blocks.iter().find(|candidate| candidate.index == block)?;
        let bytes = found.bytes(&self.data);
        let header = sample(bytes, offset)?;
        let raw = bytes.get(offset + 10..offset + 10 + header.size)?;
        let loop_start = usize::from(u16::from_le_bytes([bytes[offset + 6], bytes[offset + 7]])) * 4;
        let (pcm, start): (Vec<i16>, usize) = match header.format {
            0 => (raw.iter().map(|&value| i16::from(value as i8) << 8).collect(), loop_start),
            1 => (raw.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]])).collect(), loop_start / 2),
            _ => (
                crate::sdat::swar::decode_adpcm(raw).into_iter().map(|value| value.clamp(-32768, 32767) as i16).collect(),
                (loop_start.saturating_sub(4)) * 2,
            ),
        };
        Some((pcm, header.rate, header.looping.then_some(start)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_are_shown_as_runs() {
        assert_eq!(ranges(&[1, 2, 3, 5, 9, 10]), "1-3, 5, 9-10");
        assert_eq!(ranges(&[4]), "4");
    }

    #[test]
    fn each_player_has_its_kind() {
        assert_eq!((kind_of(0), kind_of(1), kind_of(2), kind_of(11)), ("music", "jingle", "sfx", "sfx"));
    }
}
