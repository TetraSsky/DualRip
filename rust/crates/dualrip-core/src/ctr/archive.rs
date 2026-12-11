//! 3DS sound sets: folders, rendering and export.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::ctr::cbnk::Region;
use crate::ctr::crypto::Boot9;
use crate::ctr::csar::{safe, Csar, FileEntry};
use crate::ctr::cseq::parse_cseq;
use crate::ctr::cstm::{self, StreamInfo};
use crate::ctr::cwave::parse_cwar;
use crate::ctr::cwsd::{render_wsd, Cwsd};
use crate::ctr::render::render_entry;
use crate::ctr::sequencer::{BankSource, SampleRef};
use crate::ctr::sound::{build_group_variants, SoundContext, Variant};
use crate::dse::Error;
use crate::export::Pcm;

/// Terminator byte of a sequence body.
const CSEQ_FIN: u8 = 0xFF;

/// One named sound of the archive.
#[derive(Debug, Clone)]
pub struct Sound {
    pub index: usize,
    pub name: String,
    pub kind: &'static str,
    pub file_id: u32,
    pub player_id: u32,
    pub volume: Option<u8>,
    pub bank_ids: Vec<u32>,
    pub start_offset: u32,
    pub channel_prio: u8,
    pub wsd_index: u32,
    pub stream_path: Option<String>,
}

impl Sound {
    /// Returns the short label the manifest and file names use.
    pub fn kind_label(&self) -> &'static str {
        match self.kind {
            "sequence" => "seq",
            "stream" => "strm",
            _ => "wsd",
        }
    }

    /// Returns the bank identifiers the manifest lists, absent ones dropped.
    pub fn bank_cell(&self) -> String {
        self.bank_ids.iter().filter(|&&id| id != 0x00FF_FFFF).map(|id| id.to_string()).collect::<Vec<String>>().join(", ")
    }
}

/// One folder of the archive, with its key, the group it holds and its sounds sorted by name.
#[derive(Debug, Clone)]
pub struct Folder {
    pub key: String,
    pub folder_id: Option<usize>,
    pub sounds: Vec<Sound>,
}

/// The game's own sound library of a 3DS image, located on first use.
pub struct DriverSource {
    path: PathBuf,
    keys: Option<Boot9>,
    program: OnceLock<Option<Mutex<crate::lle3ds::CtrProgram>>>,
}

impl DriverSource {
    /// Prepares the lookup of the program of an image, with its keys when it is encrypted.
    pub fn new(path: PathBuf, keys: Option<Boot9>) -> DriverSource {
        DriverSource { path, keys, program: OnceLock::new() }
    }

    /// Returns the located program, locating it on the first call.
    pub fn get(&self) -> Option<&Mutex<crate::lle3ds::CtrProgram>> {
        self.program.get_or_init(|| crate::lle3ds::CtrProgram::from_rom(&self.path, self.keys.as_ref()).map(Mutex::new)).as_ref()
    }
}

/// Number of named sounds of each kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KindCounts {
    pub seq: usize,
    pub wsd: usize,
    pub strm: usize,
}

/// Codec, channel count and native rate of a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamFormat {
    pub codec: String,
    pub channels: u8,
    pub sample_rate: u32,
}

/// What one render produced.
pub struct Rendered {
    pub native_rate: u32,
    pub channels: Vec<Vec<i16>>,
    pub loop_points: Option<(u32, u32)>,
}

/// Bank lookup of one sequenced sound, keeping the first error the lookups hit and counting the note requests.
pub struct SoundBank {
    ctx: SoundContext,
    items: Vec<u32>,
    error: Mutex<Option<Error>>,
    notes: AtomicUsize,
    rejected: AtomicUsize,
}

impl SoundBank {
    /// Builds the bank lookup of one sequence from its items.
    fn new(ctx: SoundContext, items: Vec<u32>) -> SoundBank {
        SoundBank { ctx, items, error: Mutex::default(), notes: AtomicUsize::new(0), rejected: AtomicUsize::new(0) }
    }
}

impl BankSource for SoundBank {
    fn lookup(&self, bank_no: usize, program: usize, key: i32, vel: i32) -> Option<(Region, SampleRef)> {
        self.notes.fetch_add(1, Ordering::Relaxed);
        let found = match self.ctx.lookup(&self.items, bank_no, program, key, vel) {
            Ok(found) => found,
            Err(error) => {
                self.error.lock().unwrap().get_or_insert(error);
                None
            }
        };
        let Some((region, wave)) = found else {
            self.rejected.fetch_add(1, Ordering::Relaxed);
            return None;
        };
        Some((
            region,
            SampleRef { samples: Arc::new(wave.samples), rate: f64::from(wave.rate), looping: wave.looping, loop_start: f64::from(wave.loop_start) },
        ))
    }

    fn failure(&self) -> Option<String> {
        self.error.lock().unwrap().as_ref().map(|error| error.to_string())
    }
}

/// One CSAR archive with its sounds and folders.
pub struct CtrArchive {
    pub label: String,
    pub csar: Option<Arc<Csar>>,
    pub ctx: Option<SoundContext>,
    pub folders: Vec<Folder>,
    /// Every named sound, in index order.
    pub sounds: Vec<Sound>,
    /// Bank entries of the CSAR as (file id, name).
    pub banks: Vec<(u32, String)>,
    /// Wave archive file ids of the CSAR.
    pub wars: Vec<u32>,
    /// RomFS path of the archive, empty when it is not from a ROM.
    pub source: String,
    pub unapplied: HashMap<&'static str, usize>,
    pub romfs: Option<Arc<Mutex<crate::ctr::romrs::RomFs>>>,
    pub csar_dir: String,
    /// The game's own sound driver, shared by the archives of one ROM and located on first use.
    pub driver: Option<Arc<DriverSource>>,
    /// Every group, from the archive then loose.
    groups: Vec<Variant>,
    files: Option<crate::lle3ds::SoundFiles>,
    variants: HashMap<u32, crate::ctr::sound::Contents>,
    /// Whether the driver has learnt from the archive's sequences.
    learnt: bool,
}

impl CtrArchive {
    /// Builds the archive view from the CSAR and its group variants.
    pub fn new(label: String, csar: Arc<Csar>, external: &[Variant]) -> CtrArchive {
        let variants = build_group_variants(&csar, external);
        let ctx = SoundContext::new(csar.clone(), variants.clone());
        let folders = folders(&csar);
        let sounds = sounds(&csar);
        let banks = csar.banks.clone();
        let wars = csar.wars.clone();
        let mut groups: Vec<Variant> = Vec::new();
        for (file_id, name) in &csar.groups {
            if let Some(blob) = csar.file_data(*file_id).filter(|b| !b.is_empty()) {
                groups.push((if name.is_empty() { format!("group_{file_id}") } else { name.clone() }, blob.to_vec()));
            }
        }
        groups.extend(external.iter().cloned());
        CtrArchive {
            label,
            csar: Some(csar),
            ctx: Some(ctx),
            folders,
            sounds,
            banks,
            wars,
            source: String::new(),
            unapplied: HashMap::new(),
            romfs: None,
            csar_dir: String::new(),
            driver: None,
            groups,
            files: None,
            variants,
            learnt: false,
        }
    }

    /// Returns an archive made of loose streams, for a ROM without a CSAR.
    pub fn from_streams(label: String, paths: Vec<String>, romfs: Arc<Mutex<crate::ctr::romrs::RomFs>>) -> CtrArchive {
        let mut ordered: Vec<String> = paths;
        ordered.sort_by_key(|path| {
            let name = path.rsplit('/').next().unwrap_or(path).to_lowercase();
            (name, path.to_lowercase())
        });
        let mut sounds = Vec::new();
        for (index, path) in ordered.into_iter().enumerate() {
            let name = path.rsplit('/').next().unwrap_or(&path).rsplit_once('.').map(|(stem, _)| stem.to_string()).unwrap_or_else(|| path.clone());
            sounds.push(Sound {
                index,
                name,
                kind: "stream",
                file_id: index as u32,
                player_id: 0,
                volume: None,
                bank_ids: Vec::new(),
                start_offset: 0,
                channel_prio: 0,
                wsd_index: 0,
                stream_path: Some(path),
            });
        }
        let folders = if sounds.is_empty() { Vec::new() } else { vec![Folder { key: "STRM".to_string(), folder_id: None, sounds: sounds.clone() }] };
        CtrArchive {
            label,
            csar: None,
            ctx: None,
            folders,
            sounds,
            banks: Vec::new(),
            wars: Vec::new(),
            source: String::new(),
            unapplied: HashMap::new(),
            romfs: Some(romfs),
            csar_dir: String::new(),
            driver: None,
            groups: Vec::new(),
            files: None,
            variants: HashMap::new(),
            learnt: false,
        }
    }

    /// Returns a copy that reads metadata and streams while this one renders, without the driver.
    pub fn reader(&self) -> CtrArchive {
        CtrArchive {
            label: self.label.clone(),
            csar: self.csar.clone(),
            ctx: self.ctx.clone(),
            folders: self.folders.clone(),
            sounds: self.sounds.clone(),
            banks: self.banks.clone(),
            wars: self.wars.clone(),
            source: self.source.clone(),
            unapplied: HashMap::new(),
            romfs: self.romfs.clone(),
            csar_dir: self.csar_dir.clone(),
            driver: self.driver.clone(),
            groups: Vec::new(),
            files: None,
            variants: self.variants.clone(),
            learnt: true,
        }
    }

    /// Prefers the per-group variant with this name, empty to clear.
    pub fn set_prefer_group(&mut self, name: &str) {
        if let Some(ctx) = self.ctx.as_mut() {
            ctx.prefer_group = if name.is_empty() { None } else { Some(name.to_string()) };
        }
    }

    /// Returns the bytes of one streamed sound, read from the RomFS that holds it.
    fn stream_bytes(&self, sound: &Sound) -> Result<Vec<u8>, Error> {
        if let Some(path) = &sound.stream_path {
            let Some(romfs) = &self.romfs else { return Err(Error::Truncated) };
            return romfs.lock().unwrap().read_file(path);
        }
        let Some(csar) = &self.csar else { return Err(Error::Truncated) };
        let Some(entry) = csar.files.get(sound.file_id as usize) else {
            return Err(Error::Truncated);
        };
        let FileEntry::External(path) = entry else {
            return Err(Error::Text(format!("stream file {} not external", sound.file_id)));
        };
        let Some(romfs) = &self.romfs else {
            let full = Path::new(&self.csar_dir).join(path.replace('/', std::path::MAIN_SEPARATOR_STR));
            return read_loose(&full);
        };
        let full = if self.csar_dir.is_empty() { path.clone() } else { format!("{}/{path}", self.csar_dir) };
        romfs.lock().unwrap().read_file(&full)
    }

    /// Returns the stereo layers of one streamed sound.
    pub fn stream_layers(&self, sound: &Sound) -> Result<usize, Error> {
        let data = self.stream_bytes(sound)?;
        let info = crate::ctr::cstm::parse_info(&data)?;
        Ok((usize::from(info.num_channels) / 2).max(1))
    }

    /// Returns the named sound with this index.
    pub fn sound(&self, index: usize) -> Option<&Sound> {
        self.sounds.iter().find(|sound| sound.index == index)
    }

    /// Returns the number of named sounds of each kind.
    pub fn counts(&self) -> KindCounts {
        let mut counts = KindCounts::default();
        for sound in &self.sounds {
            match sound.kind_label() {
                "seq" => counts.seq += 1,
                "strm" => counts.strm += 1,
                _ => counts.wsd += 1,
            }
        }
        counts
    }

    /// Returns the RomFS folder of a loose stream, empty for archive-backed sounds.
    pub fn stream_dir(&self, index: usize) -> String {
        match self.sound(index).and_then(|sound| sound.stream_path.as_deref()) {
            Some(path) => match path.rfind('/') {
                Some(0) => "/".to_string(),
                Some(at) => path[..at].to_string(),
                None => String::new(),
            },
            None => String::new(),
        }
    }

    /// Returns the codec, channel count and native rate of a stream, None when it cannot be read.
    pub fn stream_format(&self, sound: &Sound) -> Option<StreamFormat> {
        let info = cstm::parse_info(&self.stream_bytes(sound).ok()?).ok()?;
        let codec = match info.codec {
            0 => "PCM8".to_string(),
            1 => "PCM16".to_string(),
            2 => "DSP-ADPCM".to_string(),
            3 => "IMA-ADPCM".to_string(),
            other => other.to_string(),
        };
        Some(StreamFormat { codec, channels: info.num_channels, sample_rate: info.sample_rate })
    }

    /// Returns the parsed header of a streamed sound.
    pub fn stream_info(&self, sound: &Sound) -> Result<StreamInfo, Error> {
        cstm::parse_info(&self.stream_bytes(sound)?)
    }

    /// Returns the number of waves of one wave archive, read without decoding samples.
    pub fn war_wave_count(&self, index: usize) -> Result<usize, Error> {
        let csar = self.csar.as_ref().ok_or(Error::Truncated)?;
        let file_id = *csar.wars.get(index).ok_or(Error::Truncated)?;
        let ctx = self.ctx.as_ref().ok_or(Error::Truncated)?;
        Ok(parse_cwar(ctx.file_bytes(file_id, "war")?)?.len())
    }

    /// Returns the sorted unique wave archive indices a bank's wave table uses.
    pub fn bank_wave_archives(&self, index: usize) -> Result<Vec<u32>, Error> {
        let ctx = self.ctx.as_ref().ok_or(Error::Truncated)?;
        let mut wars: Vec<u32> = ctx.bank(index as u32)?.waves.iter().map(|(war, _)| *war).collect();
        wars.sort_unstable();
        wars.dedup();
        Ok(wars)
    }

    /// Returns the CSAR name of a bank, None when the id is out of range.
    pub fn bank_name(&self, id: usize) -> Option<&str> {
        self.banks.get(id).map(|(_, name)| name.as_str())
    }

    /// Returns the number of sequence sounds whose body holds only the terminator.
    pub fn count_unused(&self, members: &[Sound]) -> usize {
        let Some(ctx) = self.ctx.as_ref() else { return 0 };
        let mut blobs: HashMap<u32, Vec<u8>> = HashMap::new();
        let mut unused = 0;
        for sound in members.iter().filter(|sound| sound.kind_label() == "seq") {
            if !blobs.contains_key(&sound.file_id) {
                let Ok(data) = ctx.file_bytes(sound.file_id, "seq") else { continue };
                let Ok(sequence) = parse_cseq(data) else { continue };
                blobs.insert(sound.file_id, sequence.blob);
            }
            if blobs[&sound.file_id].get(sound.start_offset as usize) == Some(&CSEQ_FIN) {
                unused += 1;
            }
        }
        unused
    }

    /// Returns whether the game's own driver may render this archive, true until the lookup ran.
    pub fn may_use_driver(&self) -> bool {
        let Some(driver) = &self.driver else { return false };
        match driver.program.get() {
            None => true,
            Some(None) => false,
            Some(Some(program)) => program.lock().unwrap().addresses.is_some(),
        }
    }

    /// Runs the driver lookup and returns whether a program was found.
    pub fn locate_driver(&self) -> bool {
        self.driver.as_ref().is_some_and(|driver| driver.get().is_some())
    }

    /// Returns the event blob of one sequenced sound.
    pub fn sequence_blob(&self, sound: &Sound) -> Result<Vec<u8>, Error> {
        let ctx = self.ctx.as_ref().ok_or(Error::Truncated)?;
        Ok(parse_cseq(ctx.file_bytes(sound.file_id, "seq")?)?.blob)
    }

    /// Returns the bank lookup of one sequenced sound.
    pub fn sequence_lookup(&self, sound: &Sound) -> Option<SoundBank> {
        Some(SoundBank::new(self.ctx.clone()?, sound.bank_ids.clone()))
    }

    /// Returns the preferred group name, None when no group is preferred.
    pub fn prefer_group(&self) -> Option<String> {
        self.ctx.as_ref().and_then(|ctx| ctx.prefer_group.clone())
    }

    /// Returns the sequence rendered by the game's own driver, or None to let the engine render it.
    fn render_lle(&mut self, sound: &Sound) -> Option<Rendered> {
        self.driver.as_ref()?.get()?.lock().unwrap().addresses.as_ref()?;
        self.learn_driver();
        self.render_lle_for(sound, false)
    }

    /// Plays the archive's sequences in index order to learn the driver's timing.
    fn learn_driver(&mut self) {
        if self.learnt {
            return;
        }
        self.learnt = true;
        let mut seqs: Vec<Sound> = self.folders.iter().flat_map(|f| f.sounds.iter()).filter(|s| s.kind_label() == "seq").cloned().collect();
        seqs.sort_by_key(|s| s.index);
        seqs.dedup_by_key(|s| s.index);
        for sound in &seqs {
            match self.driver.as_ref().and_then(|driver| driver.get()) {
                None => return,
                Some(program) if program.lock().unwrap().knows_driver() => return,
                Some(_) => {}
            }
            let _ = self.render_lle_for(sound, true);
        }
    }

    /// Renders one sequence with the game's own driver, or None when the driver cannot render it.
    fn render_lle_for(&mut self, sound: &Sound, learn: bool) -> Option<Rendered> {
        let csar = self.csar.clone()?;
        if self.files.is_none() {
            self.files = Some(crate::lle3ds::SoundFiles::new(&self.groups));
        }
        let label = self.ctx.as_ref().and_then(|ctx| ctx.prefer_group.clone());
        // ambiguous or missing file, the engine decides which
        let (groups, files) = self.files.as_ref()?.plan(&csar, &self.variants, label.as_deref(), sound.file_id, &sound.bank_ids)?;
        let driver = self.driver.clone()?;
        let program = driver.get()?;
        let mut program = program.lock().unwrap();
        let (pcm, marks, _looped) = program.render(sound.index as u32, csar.data(), &groups, &files, 2.0, learn).ok()?;
        let left: Vec<i16> = pcm.iter().step_by(2).copied().collect();
        let right: Vec<i16> = pcm.iter().skip(1).step_by(2).copied().collect();
        let loop_points = marks.map(|(start, end)| (start as u32, end as u32));
        Some(Rendered { native_rate: crate::lle3ds::RATE, channels: vec![left, right], loop_points })
    }

    /// Renders one sequence with the engine, recording its empty body and note counts in stats.
    fn render_engine(&mut self, sound: &Sound, rate: f64, stats: &mut RenderStats, count_unapplied: bool) -> Result<Rendered, Error> {
        let ctx = self.ctx.as_ref().ok_or(Error::Truncated)?;
        let blob = parse_cseq(ctx.file_bytes(sound.file_id, "seq")?)?.blob;
        stats.body_empty = blob.get(sound.start_offset as usize) == Some(&CSEQ_FIN);
        let bank = Arc::new(SoundBank::new(ctx.clone(), sound.bank_ids.clone()));
        let priority = if sound.channel_prio == 0 { 64 } else { sound.channel_prio };
        let rendered =
            render_entry(blob, bank.clone(), sound.start_offset as usize, rate, i32::from(priority), 2.0, 2, i32::from(sound.volume.unwrap_or(127)));
        if let Some(error) = bank.error.lock().unwrap().take() {
            return Err(error);
        }
        stats.notes = bank.notes.load(Ordering::Relaxed);
        stats.rejected = bank.rejected.load(Ordering::Relaxed);
        if count_unapplied {
            for (name, count) in rendered.unapplied {
                *self.unapplied.entry(name).or_insert(0) += count;
            }
        }
        let loop_points = rendered.loop_marks.map(|(start, end)| (start.max(0) as u32, end.max(0) as u32));
        Ok(Rendered { native_rate: rate as u32, channels: vec![rendered.left, rendered.right], loop_points })
    }

    /// Returns the channels, native rate and loop points of one sound rendered at rate, with the render's counts in stats.
    pub fn render(&mut self, sound: &Sound, rate: f64, layer: Option<usize>, stats: &mut RenderStats) -> Result<Rendered, Error> {
        match sound.kind_label() {
            "strm" => {
                let data = self.stream_bytes(sound)?;
                let (info, channels) = crate::ctr::cstm::decode(&data)?;
                let loop_points = if info.loop_flag != 0 { Some((info.loop_start, info.sample_count)) } else { None };
                let channels = match layer {
                    Some(index) => channels.iter().skip(index * 2).take(2).cloned().collect(),
                    None => channels,
                };
                Ok(Rendered { native_rate: info.sample_rate, channels, loop_points })
            }
            "seq" => {
                if let Some(rendered) = self.render_lle(sound) {
                    // a silent driver render takes its note counts from the engine
                    if rendered.channels.iter().all(|channel| channel.iter().all(|&value| value == 0)) {
                        self.render_engine(sound, rate, stats, false)?;
                    }
                    return Ok(rendered);
                }
                self.render_engine(sound, rate, stats, true)
            }
            _ => {
                let ctx = self.ctx.as_ref().ok_or(Error::Truncated)?;
                let data = ctx.file_bytes(sound.file_id, "wsd")?;
                let cwsd = Cwsd::parse(data)?;
                let item = cwsd.items.get(sound.wsd_index as usize).and_then(|item| item.as_ref()).ok_or(Error::Truncated)?;
                let mut waves: Vec<(u32, u32)> = cwsd.waves.clone();
                let mut failed: Option<Error> = None;
                let mut wave_of = |index: u32| -> Option<(Vec<i16>, f64, bool, f64)> {
                    let (war, wav) = *waves.get_mut(index as usize)?;
                    let wave = match ctx.cwav(war, wav) {
                        Ok(wave) => wave,
                        Err(error) => {
                            failed.get_or_insert(error);
                            return None;
                        }
                    };
                    Some((wave.samples, f64::from(wave.rate), wave.looping, f64::from(wave.loop_start)))
                };
                let rendered = render_wsd(item, rate, i32::from(sound.volume.unwrap_or(127)), &mut wave_of);
                if let Some(error) = failed {
                    return Err(error);
                }
                let (left, right) = rendered?;
                Ok(Rendered { native_rate: rate as u32, channels: vec![left, right], loop_points: None })
            }
        }
    }
}

/// Reads one external file of a loose archive, with its error as a text on failure.
fn read_loose(path: &Path) -> Result<Vec<u8>, Error> {
    std::fs::read(path).map_err(|error| match error.kind() {
        std::io::ErrorKind::NotFound => Error::Text(format!("[Errno 2] No such file or directory: {}", crate::open::py_repr(path))),
        _ => Error::Text(error.to_string()),
    })
}

/// Returns every named sound of the archive.
pub fn sounds(csar: &Csar) -> Vec<Sound> {
    csar.sounds
        .iter()
        .filter(|sound| !sound.name.is_empty())
        .map(|sound| Sound {
            index: sound.index,
            name: sound.name.clone(),
            kind: sound.kind,
            file_id: sound.file_id,
            player_id: sound.player_id,
            volume: Some(sound.volume),
            bank_ids: sound.bank_ids.clone(),
            start_offset: sound.start_offset,
            channel_prio: sound.channel_prio.unwrap_or(0),
            wsd_index: sound.wsd_index,
            stream_path: None,
        })
        .collect()
}

/// Returns the folders of the archive, one per sound group, then streams and the rest.
pub fn folders(csar: &Csar) -> Vec<Folder> {
    let all = sounds(csar);
    let mut group_of: Vec<Option<(usize, String)>> = vec![None; csar.sounds.len()];
    for (index, (first, last, name)) in csar.sound_groups.iter().enumerate() {
        let label = if name.is_empty() { format!("group_{index}") } else { name.clone() };
        let mut current = *first as usize;
        while current <= *last as usize {
            if current < group_of.len() {
                group_of[current] = Some((index, label.clone()));
            }
            current += 1;
        }
    }

    let mut grouped: Vec<(usize, String, Vec<Sound>)> = Vec::new();
    let mut streams: Vec<Sound> = Vec::new();
    let mut ungrouped: Vec<Sound> = Vec::new();
    for sound in all {
        if sound.kind_label() == "strm" {
            streams.push(sound);
        } else if let Some((group_index, label)) = group_of.get(sound.index).cloned().flatten() {
            match grouped.iter_mut().find(|(index, _, _)| *index == group_index) {
                Some(entry) => entry.2.push(sound),
                None => grouped.push((group_index, label, vec![sound])),
            }
        } else {
            ungrouped.push(sound);
        }
    }
    grouped.sort_by_key(|(index, _, _)| *index);

    let mut out = Vec::new();
    for (group_index, label, mut members) in grouped {
        members.sort_by(|a, b| a.name.cmp(&b.name));
        out.push(Folder { key: format!("{group_index:03}_{}", safe(&label)), folder_id: Some(group_index), sounds: members });
    }
    if !streams.is_empty() {
        streams.sort_by(|a, b| a.name.cmp(&b.name));
        out.push(Folder { key: "STRM".to_string(), folder_id: None, sounds: streams });
    }
    if !ungrouped.is_empty() {
        ungrouped.sort_by(|a, b| a.name.cmp(&b.name));
        out.push(Folder { key: "_ungrouped".to_string(), folder_id: None, sounds: ungrouped });
    }
    out
}

/// How a multi-channel stream is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamMode {
    Multiple,
    Single,
    Both,
}

/// Note counts of one sequence render, used to explain an empty sound.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct RenderStats {
    /// The sequence starts at a bare terminator.
    pub body_empty: bool,
    /// Note requests made to the bank.
    pub notes: usize,
    /// Note requests the bank refused.
    pub rejected: usize,
}

/// Returns the interleaved WAV bytes of one rendered 3DS sound, with the smpl chunk before the data chunk.
pub fn encode(pcm: &Pcm) -> Vec<u8> {
    let channels = pcm.channels.len().max(1) as u16;
    let interleaved = pcm.interleaved();

    let block_align = channels * 2;
    let byte_rate = pcm.rate * u32::from(block_align);
    let mut format = Vec::with_capacity(16);
    format.extend_from_slice(&1u16.to_le_bytes());
    format.extend_from_slice(&channels.to_le_bytes());
    format.extend_from_slice(&pcm.rate.to_le_bytes());
    format.extend_from_slice(&byte_rate.to_le_bytes());
    format.extend_from_slice(&block_align.to_le_bytes());
    format.extend_from_slice(&16u16.to_le_bytes());

    let mut chunks = Vec::new();
    push_chunk(&mut chunks, b"fmt ", &format);
    if let Some((start, end)) = pcm.loop_marks {
        let period = if pcm.rate == 0 { 0 } else { 1_000_000_000 / pcm.rate };
        let mut smpl = Vec::with_capacity(60);
        let (start, end) = (start.max(0) as u32, end.max(0) as u32);
        for value in [0u32, 0, period, 60, 0, 0, 0, 1, 0, 0, 0, start, end, 0, 0] {
            smpl.extend_from_slice(&value.to_le_bytes());
        }
        push_chunk(&mut chunks, b"smpl", &smpl);
    }
    let data: Vec<u8> = interleaved.iter().flat_map(|value| value.to_le_bytes()).collect();
    push_chunk(&mut chunks, b"data", &data);

    let mut body = b"WAVE".to_vec();
    body.extend_from_slice(&chunks);
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// Writes one RIFF chunk.
fn push_chunk(out: &mut Vec<u8>, id: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(id);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctr::csar::Sound as CsarSound;

    fn archive() -> Csar {
        let mut csar = Csar::empty();
        csar.sounds = vec![
            CsarSound { index: 0, name: "B_SND".to_string(), kind: "sequence", ..CsarSound::default() },
            CsarSound { index: 1, name: "A_SND".to_string(), kind: "sequence", ..CsarSound::default() },
            CsarSound { index: 2, name: "SONG".to_string(), kind: "stream", ..CsarSound::default() },
            CsarSound { index: 3, name: "LONE".to_string(), kind: "sequence", ..CsarSound::default() },
            CsarSound { index: 4, name: String::new(), kind: "sequence", ..CsarSound::default() },
        ];
        csar.sound_groups = vec![(0, 0, "GROUP_A".to_string()), (1, 1, String::new())];
        csar
    }

    #[test]
    fn folders_follow_the_sound_groups_then_streams() {
        let csar = archive();
        let folders = folders(&csar);
        let keys: Vec<&str> = folders.iter().map(|folder| folder.key.as_str()).collect();
        assert_eq!(keys, vec!["000_GROUP_A", "001_group_1", "STRM", "_ungrouped"]);
        assert_eq!(folders[0].sounds[0].name, "B_SND");
        assert_eq!(folders[1].sounds[0].name, "A_SND");
        assert_eq!(folders[2].sounds[0].name, "SONG");
        assert_eq!(folders[3].sounds[0].name, "LONE");
    }

    #[test]
    fn a_nameless_sound_is_not_exported() {
        let csar = archive();
        let all = sounds(&csar);
        assert_eq!(all.len(), 4);
        assert!(all.iter().all(|sound| !sound.name.is_empty()));
    }

    #[test]
    fn a_bank_cell_lists_the_identifiers_it_uses() {
        let sound = Sound {
            index: 0,
            name: "X".to_string(),
            kind: "sequence",
            file_id: 0,
            player_id: 0,
            volume: Some(127),
            bank_ids: vec![4, 0x00FF_FFFF, 9],
            start_offset: 0,
            channel_prio: 64,
            wsd_index: 0,
            stream_path: None,
        };
        assert_eq!(sound.bank_cell(), "4, 9");
        assert_eq!(sound.kind_label(), "seq");
    }
}
