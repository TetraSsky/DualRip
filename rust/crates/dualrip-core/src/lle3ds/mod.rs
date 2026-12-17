//! The sound library of a 3DS game (nw::snd) and the DSP renderer.

/// DSP audio frames computed from the shared memory protocol.
pub mod dsp;
/// ARM11 program image of a 3DS game.
pub mod image;
/// Cooperative kernel that runs the ARM11 code of a game.
pub mod kernel;
/// Locates the sound library entry points in the code of a game.
pub mod locate;
/// Booted game with its sound archive player.
pub mod player;
/// Renders a sequence sound through the sound library of a game.
pub mod render;
/// Resampling kernels and output limiter tables of the DSP firmware.
pub mod tables;
/// Instruction shapes of the sound library functions, matched by likeness.
pub mod templates;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::path::Path;

use crate::ctr::cbnk::Cbnk;
use crate::ctr::crypto::Boot9;
use crate::ctr::csar::{cgrp_entries, Csar, FileEntry};
use crate::ctr::sound::Contents;
use crate::lle::cpu::CpuError;

pub use render::{CtrLleRenderer, Learn, Learned, RATE};

impl From<CpuError> for String {
    fn from(e: CpuError) -> String {
        e.0
    }
}

/// Interleaved stereo samples, loop marks and whether the driver looped.
pub type Rendered = (Vec<i16>, Option<(u64, u64)>, bool);

/// Program of a game with its sound library entry points and the learned driver state.
pub struct CtrProgram {
    /// Program image of the game.
    pub image: image::Image,
    /// Sound library entry points, or None when the game has no drivable sound library.
    pub addresses: Option<locate::Addresses>,
    /// Driver state learned from the rendered sequences.
    pub learned: Learned,
}

impl CtrProgram {
    /// Returns the ROM's program with its entry points located, or None when it cannot be read.
    pub fn from_rom(path: &Path, boot9: Option<&Boot9>) -> Option<CtrProgram> {
        Some(CtrProgram::from_image(image::rom_image(path, boot9)?))
    }

    /// Returns the program of an image with its entry points located.
    pub fn from_image(image: image::Image) -> CtrProgram {
        let addresses = locate::locate(&image).ok();
        CtrProgram { image, addresses, learned: Learned::default() }
    }

    /// Returns true when the driver's tick, note length and LFO fields are known.
    pub fn knows_driver(&self) -> bool {
        self.learned.tick_field.is_some() && self.learned.release_field.is_some() && self.learned.lfo_fields.is_some()
    }

    /// Returns one sequence rendered to its end as interleaved stereo at RATE, with its loop marks, or None when cancelled.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        sound_index: u32,
        archive: &[u8],
        groups: &HashMap<usize, Vec<u8>>,
        files: &[player::SoundFile],
        hold_seconds: f64,
        learn: Learn,
        forced: Vec<crate::choices::Forced>,
        view: Option<crate::channels::Channels>,
        cancel: Option<&crate::cancel::Cancel>,
    ) -> Result<Option<(Rendered, Option<crate::channels::Recorded>)>, String> {
        let mut r = CtrLleRenderer::new(self, sound_index, archive, groups, files, hold_seconds, learn, forced, view)?;
        let mut pcm = Vec::new();
        while !r.finished {
            if cancel.is_some_and(crate::cancel::Cancel::is_set) {
                return Ok(None);
            }
            if let Some(block) = r.step(true)? {
                pcm.extend_from_slice(&block);
            }
        }
        self.learned = r.learned();
        let recorded = r.recorded();
        Ok(Some(((pcm, r.loop_marks(), r.loop_detected()), recorded)))
    }
}

/// The bytes and group placements of each file, by file id.
type Places = HashMap<u32, Vec<(Vec<u8>, (usize, usize, usize))>>;

/// The groups a sound needs, by index, and its files.
pub type Plan = (HashMap<usize, Vec<u8>>, Vec<player::SoundFile>);

/// Groups of an archive and the placements of its files.
pub struct SoundFiles {
    groups: Vec<Vec<u8>>,
    places: Places,
}

impl SoundFiles {
    /// Returns the placements of the files in the groups, keeping each distinct copy of a file.
    pub fn new(groups: &[(String, Vec<u8>)]) -> SoundFiles {
        let mut places = Places::new();
        for (gi, (_label, blob)) in groups.iter().enumerate() {
            let Ok(entries) = cgrp_entries(blob) else { continue };
            // a group lists a file once: its last entry
            let mut last: Vec<(u32, usize, usize)> = Vec::new();
            for (fid, off, size) in entries {
                match last.iter_mut().find(|e| e.0 == fid) {
                    Some(e) => *e = (fid, off, size),
                    None => last.push((fid, off, size)),
                }
            }
            for (fid, off, size) in last {
                let Some(bytes) = blob.get(off..off + size) else { continue };
                let known = places.entry(fid).or_default();
                if !known.iter().any(|(b, _)| b == bytes) {
                    known.push((bytes.to_vec(), (gi, off, size)));
                }
            }
        }
        SoundFiles { groups: groups.iter().map(|g| g.1.clone()).collect(), places }
    }

    /// Returns the bytes of a file, from the archive or from the group variant that matches label, or None when there is none.
    fn data_of<'b>(csar: &'b Csar, variants: &'b HashMap<u32, Contents>, fid: u32, label: Option<&str>) -> Option<&'b [u8]> {
        if let Some(internal) = csar.file_data(fid).filter(|d| !d.is_empty()) {
            return Some(internal);
        }
        let contents = variants.get(&fid)?;
        if contents.len() == 1 {
            return Some(&contents[0].0);
        }
        let label = label?;
        contents.iter().find(|(_, labels)| labels.iter().any(|l| l.contains(label))).map(|(b, _)| &b[..])
    }

    /// Returns the groups and files a sequence needs, or None when a file is missing or ambiguous.
    pub fn plan(&self, csar: &Csar, variants: &HashMap<u32, Contents>, label: Option<&str>, file_id: u32, bank_ids: &[u32]) -> Option<Plan> {
        let mut fids = vec![file_id];
        for &b in bank_ids {
            if b == 0xFF_FFFF {
                continue;
            }
            let bfid = csar.banks.get(b as usize)?.0;
            fids.push(bfid);
            let bank = Cbnk::parse(Self::data_of(csar, variants, bfid, label)?).ok()?;
            for &(war, _w) in &bank.waves {
                fids.push(*csar.wars.get(war as usize)?);
            }
        }
        fids.sort_unstable();
        fids.dedup();
        if fids.iter().any(|&f| Self::data_of(csar, variants, f, label).is_none()) {
            return None;
        }
        let mut groups = HashMap::new();
        let mut files = Vec::new();
        for fid in fids {
            if csar.file_data(fid).is_some_and(|d| !d.is_empty()) {
                continue;
            }
            let data = Self::data_of(csar, variants, fid, label)?;
            let &(_, (gi, off, size)) = self.places.get(&fid)?.iter().find(|(b, _)| b == data)?;
            groups.insert(gi, self.groups[gi].clone());
            // offset the archive declares, which takes precedence over the group place
            let at = match csar.files.get(fid as usize) {
                Some(FileEntry::Internal { offset, .. }) => Some(*offset as u32),
                _ => None,
            };
            files.push((fid, gi, off, size, at));
        }
        Some((groups, files))
    }
}
