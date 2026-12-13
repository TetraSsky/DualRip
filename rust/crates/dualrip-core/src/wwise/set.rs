//! A game's Wwise sound data as one set: the merged project and where its banks and package lie in the image.

use crate::dse::Error;
use crate::wwise::bank::Bank;
use crate::wwise::engine::{MediaInfo, MediaRef, Project};
use crate::wwise::mix::{mix, Decoded, Mixed};
use crate::wwise::pck::Package;
use crate::wwise::wem::Wem;
use std::collections::HashMap;

/// Reads a byte range of an image file: path, offset and size.
pub type ReadRange<'a> = dyn FnMut(&str, u64, usize) -> Result<Vec<u8>, Error> + 'a;

/// Every bank and the package of an image, merged.
#[derive(Debug, Default)]
pub struct WwiseSet {
    /// The merged project, its banks in the order of bank_paths.
    pub project: Project,
    /// Image path of each bank.
    pub bank_paths: Vec<String>,
    /// Image path of the package.
    pub package_path: Option<String>,
    /// Streamed files of the package by id.
    pub streams: HashMap<u32, (u64, u32)>,
}

impl WwiseSet {
    /// Builds a set from parsed banks with their paths and the package.
    pub fn new(banks: Vec<(String, Bank)>, package: Option<(String, Package)>) -> WwiseSet {
        let (bank_paths, banks): (Vec<String>, Vec<Bank>) = banks.into_iter().unzip();
        let files = package.as_ref().map(|(_, package)| package.streams.clone()).unwrap_or_default();
        let streams = files.iter().map(|file| (file.id, (file.offset, file.size))).collect();
        WwiseSet { project: Project::new(banks, &files), bank_paths, package_path: package.map(|(path, _)| path), streams }
    }

    /// Returns where a media file a bank lists lies, its whole stream when the bank holds only its start.
    pub fn bank_media(&self, bank: usize, position: usize) -> Option<MediaRef> {
        let media = self.project.banks.get(bank)?.media.get(position)?;
        Some(match self.streams.get(&media.id) {
            Some(&(offset, size)) => MediaRef::Stream { offset, size },
            None => MediaRef::Bank { bank, offset: media.offset, size: media.size },
        })
    }

    /// Returns the image path and byte range of a media file.
    pub fn locate(&self, media: &MediaRef) -> Option<(&str, u64, usize)> {
        match *media {
            MediaRef::Bank { bank, offset, size } => Some((self.bank_paths.get(bank)?.as_str(), offset as u64, size)),
            MediaRef::Stream { offset, size } => Some((self.package_path.as_deref()?, offset, size as usize)),
            MediaRef::Tone { .. } => None,
        }
    }

    /// Renders one variant of an event at the engine's output rate, reading media through read, every voice tapped and the muted ones left out when muted flags are given.
    pub fn render_event(&self, event: u32, variant: usize, read: &mut ReadRange, muted: Option<&[bool]>) -> Result<Mixed, Error> {
        let mut bytes: HashMap<MediaRef, Vec<u8>> = HashMap::new();
        let mut fetch = |media: &MediaRef, bytes: &mut HashMap<MediaRef, Vec<u8>>| -> Result<(), Error> {
            if !bytes.contains_key(media) {
                let (path, offset, size) = self.locate(media).ok_or_else(|| Error::Text("media outside the image".into()))?;
                bytes.insert(*media, read(path, offset, size)?);
            }
            Ok(())
        };
        let tone_rate = crate::wwise::tone::RATE as u32;
        let mut info = |media: &MediaRef| -> Result<MediaInfo, Error> {
            if let MediaRef::Tone { settings, plays } = *media {
                return Ok(MediaInfo { samples: self.project.tone(settings, plays).len(), rate: tone_rate });
            }
            fetch(media, &mut bytes)?;
            let wem = Wem::parse(&bytes[media])?;
            Ok(MediaInfo { samples: wem.samples, rate: wem.rate })
        };
        let plan = self.project.plan(event, variant, &mut info)?;
        let mut decode = |media: &MediaRef| -> Result<Decoded, Error> {
            if let MediaRef::Tone { settings, plays } = *media {
                return Ok(Decoded { channels: vec![self.project.tone(settings, plays)], rate: tone_rate });
            }
            fetch(media, &mut bytes)?;
            let data = &bytes[media];
            let wem = Wem::parse(data)?;
            Ok(Decoded { channels: wem.decode(data, media.layout()), rate: wem.rate })
        };
        mix(&plan, &mut decode, muted)
    }
}
