//! 3DS sound sets: folders, rendering and export.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::cancel::Cancel;
use crate::channels::{file_channels, is_muted, recording_step, Channels, Recorded, Unit};
use crate::choices::{choices, Choices, Forced, Format};
use crate::ctr::arcfile::{self, Member};
use crate::ctr::cbnk::Region;
use crate::ctr::crypto::Boot9;
use crate::ctr::csar::{safe, Csar, FileEntry};
use crate::ctr::cseq::parse_cseq;
use crate::ctr::cstm::{self, StreamInfo};
use crate::ctr::cwave::parse_cwar;
use crate::ctr::cwsd::{render_wsd, Cwsd};
use crate::ctr::render::render_entry;
use crate::ctr::request::{self, GainSets, Wave};
use crate::ctr::sequencer::{BankSource, SampleRef};
use crate::ctr::sndtable::{CurveSet, DirectionSet, Request, RequestTable, WaveBank, REQUEST_SOUND};
use crate::ctr::sound::{build_group_variants, SoundContext, Variant};
use crate::dse::Error;
use crate::export::Pcm;
use crate::lle3ds::Learn;
use crate::wwise::engine::MediaRef;
use crate::wwise::set::WwiseSet;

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
    pub member: Option<Member>,
    /// Table and position of a SREQ request.
    pub request: Option<RequestRef>,
    /// The Wwise event or media file a Wwise sound plays.
    pub wwise: Option<WwiseItem>,
}

/// What a Wwise sound plays: an event of the project or one media file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WwiseItem {
    /// An event, by id.
    Event(u32),
    /// A media file, by id and location.
    Media(u32, MediaRef),
}

/// Where a request sound lives: its SREQ table and its position in that table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RequestRef {
    /// Index of the table in the archive's request tables.
    pub table: usize,
    /// Position of the request in its table.
    pub position: usize,
}

impl Sound {
    /// Returns the short label the manifest and file names use.
    pub fn kind_label(&self) -> &'static str {
        match self.kind {
            "sequence" => "seq",
            "stream" => "strm",
            "request" => "req",
            "event" => "evt",
            "wem" => "wem",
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

/// Located program of a game and whether its sound library can be driven.
pub struct Driver {
    /// Whether the sound library entry points were found.
    pub addresses: bool,
    pub program: Mutex<crate::lle3ds::CtrProgram>,
}

/// The game's own sound library of a 3DS image, located on first use.
pub struct DriverSource {
    path: PathBuf,
    keys: Option<Boot9>,
    program: OnceLock<Option<Driver>>,
}

impl DriverSource {
    /// Prepares the lookup of the program of an image, with its keys when it is encrypted.
    pub fn new(path: PathBuf, keys: Option<Boot9>) -> DriverSource {
        DriverSource { path, keys, program: OnceLock::new() }
    }

    /// Returns the located program, locating it on the first call.
    pub fn get(&self) -> Option<&Driver> {
        self.program
            .get_or_init(|| {
                crate::lle3ds::CtrProgram::from_rom(&self.path, self.keys.as_ref())
                    .map(|program| Driver { addresses: program.addresses.is_some(), program: Mutex::new(program) })
            })
            .as_ref()
    }
}

/// Number of named sounds of each kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KindCounts {
    pub seq: usize,
    pub wsd: usize,
    pub strm: usize,
    pub req: usize,
    pub evt: usize,
    pub wem: usize,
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
    /// Taps of each voice or file channel over the render, when the archive has a channel view.
    pub taps: Option<Recorded>,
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
    /// Path of each table folder of a loose archive, by folder key.
    pub folder_paths: HashMap<String, String>,
    /// The SREQ tables of a loose archive sorted by name, as (path, table).
    pub request_tables: Vec<(String, RequestTable)>,
    /// The SNDB banks of a loose archive sorted by name, as (path, bank), their index the bank number.
    pub sound_banks: Vec<(String, WaveBank)>,
    /// Bank number of each entry of each request table's bank list, None when the bank is not in the image.
    pub request_banks: Vec<Vec<Option<usize>>>,
    /// Sound index of each packed wave, by the table key of its path.
    wave_sounds: HashMap<String, usize>,
    /// The SCST distance curves of a loose archive.
    pub curves: Option<CurveSet>,
    /// The SDST direction curves of a loose archive.
    pub directions: Option<DirectionSet>,
    /// The Wwise banks and package of an image whose sound is Wwise.
    pub wwise: Option<Arc<WwiseSet>>,
    /// Every group, from the archive then loose.
    groups: Vec<Variant>,
    files: Option<crate::lle3ds::SoundFiles>,
    variants: HashMap<u32, crate::ctr::sound::Contents>,
    /// Whether the driver has learnt from the archive's sequences.
    learnt: bool,
    /// Random choices of each sequence read so far, by sound index, shared with the readers.
    choices: Arc<Mutex<HashMap<usize, Arc<Choices>>>>,
    /// Unit and muted channels the next renders tap and leave out, None for the plain mix.
    pub view: Option<Channels>,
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
            folder_paths: HashMap::new(),
            request_tables: Vec::new(),
            sound_banks: Vec::new(),
            request_banks: Vec::new(),
            wave_sounds: HashMap::new(),
            curves: None,
            directions: None,
            wwise: None,
            groups,
            files: None,
            variants,
            learnt: false,
            choices: Arc::default(),
            view: None,
        }
    }

    /// Returns an archive of the loose sound files of a ROM without a CSAR, grouped by the tables that list them.
    pub fn from_loose(label: String, content: LooseContent, romfs: Arc<Mutex<crate::ctr::romrs::RomFs>>) -> CtrArchive {
        let streams: Vec<(String, Option<Member>)> = content.streams.into_iter().map(|path| (path, None)).collect();
        let waves: Vec<(String, Option<Member>)> = content.waves.into_iter().map(|(path, member)| (path, Some(member))).collect();
        let mut sounds = Vec::new();
        // sound index of each stream or wave, by its lowercase path without extension
        let mut by_key: HashMap<String, usize> = HashMap::new();
        let mut ranges = Vec::new();
        for mut items in [streams, waves] {
            items.sort_by_key(|item| {
                let (name, key) = loose_name(item);
                (name.to_lowercase(), key)
            });
            let first = sounds.len();
            let mut seen: HashSet<String> = HashSet::new();
            for item in items {
                let index = sounds.len();
                let (mut name, key) = loose_name(&item);
                // sounds of different folders may share a file name
                if !seen.insert(name.to_lowercase()) {
                    name = format!("{name}_{index}");
                }
                by_key.entry(key).or_insert(index);
                let (path, member) = item;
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
                    member,
                    request: None,
                    wwise: None,
                });
            }
            ranges.push(first..sounds.len());
        }
        let mut folders = Vec::new();
        let mut folder_paths = HashMap::new();
        let mut banks = content.banks;
        banks.sort_by_key(|(path, _)| (table_name(path).to_lowercase(), path.to_lowercase()));
        let bank_lists: Vec<(String, Vec<String>)> = banks.iter().map(|(path, bank)| (path.clone(), bank.waves())).collect();
        for (prefix, tables, loose_key, range) in
            [("STRQ", content.stream_tables, "STRM", ranges[0].clone()), ("SNDB", bank_lists, "SE", ranges[1].clone())]
        {
            let mut grouped: HashSet<usize> = HashSet::new();
            let mut tables = tables;
            tables.sort_by_key(|(path, _)| (table_name(path).to_lowercase(), path.to_lowercase()));
            for (ordinal, (key, path, members)) in table_keys(prefix, tables).into_iter().enumerate() {
                let mut indexes: Vec<usize> = members.iter().filter_map(|member| by_key.get(&table_key(member)).copied()).collect();
                indexes.sort_unstable();
                indexes.dedup();
                grouped.extend(&indexes);
                let mut members: Vec<Sound> = indexes.iter().map(|&index| sounds[index].clone()).collect();
                members.sort_by_key(|sound| sound.name.to_lowercase());
                if prefix == "SNDB" {
                    for sound in &mut members {
                        sound.bank_ids = vec![ordinal as u32];
                    }
                }
                folder_paths.insert(key.clone(), path.replace('\\', "/"));
                folders.push(Folder { key, folder_id: Some(ordinal), sounds: members });
            }
            let rest: Vec<Sound> = range.filter(|index| !grouped.contains(index)).map(|index| sounds[index].clone()).collect();
            if !rest.is_empty() {
                folders.push(Folder { key: loose_key.to_string(), folder_id: None, sounds: rest });
            }
        }
        // requests play from the banks their table lists
        let bank_numbers: HashMap<String, usize> = banks.iter().enumerate().map(|(number, (path, _))| (table_key(path), number)).collect();
        let mut request_tables = content.request_tables;
        request_tables.sort_by_key(|(path, _)| (table_name(path).to_lowercase(), path.to_lowercase()));
        let request_banks: Vec<Vec<Option<usize>>> =
            request_tables.iter().map(|(_, table)| table.banks.iter().map(|path| bank_numbers.get(&table_key(path)).copied()).collect()).collect();
        let named: Vec<(String, String, usize)> =
            table_keys("SREQ", request_tables.iter().enumerate().map(|(index, (path, _))| (path.clone(), index)).collect());
        for (ordinal, (key, path, table_index)) in named.into_iter().enumerate() {
            let table = &request_tables[table_index].1;
            let mut members = Vec::new();
            let mut seen: HashSet<String> = HashSet::new();
            for (position, request) in table.requests.iter().enumerate().filter(|(_, request)| request.kind == REQUEST_SOUND) {
                let bank = request_banks[table_index].get(request.bank as usize).copied().flatten();
                let wave = bank
                    .and_then(|number| {
                        let bank = &banks[number].1;
                        let draw = request::draws(bank, request)[0];
                        request::select(bank, request, draw).first().map(|&region| table_name(&bank.regions[region].wave))
                    })
                    .unwrap_or_else(|| format!("REQ_{}", request.id));
                // requests of one table may play the same wave
                let name = if seen.insert(wave.to_lowercase()) { wave } else { format!("{wave}_{}", request.id) };
                let index = sounds.len();
                let sound = Sound {
                    index,
                    name,
                    kind: "request",
                    file_id: index as u32,
                    player_id: 0,
                    volume: None,
                    bank_ids: bank.map(|number| vec![number as u32]).unwrap_or_default(),
                    start_offset: 0,
                    channel_prio: 0,
                    wsd_index: 0,
                    stream_path: None,
                    member: None,
                    request: Some(RequestRef { table: table_index, position }),
                    wwise: None,
                };
                sounds.push(sound.clone());
                members.push(sound);
            }
            folder_paths.insert(key.clone(), path.replace('\\', "/"));
            folders.push(Folder { key, folder_id: Some(ordinal), sounds: members });
        }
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
            folder_paths,
            request_tables,
            sound_banks: banks,
            request_banks,
            wave_sounds: by_key,
            curves: content.curves,
            directions: content.directions,
            wwise: None,
            groups: Vec::new(),
            files: None,
            variants: HashMap::new(),
            learnt: false,
            choices: Arc::default(),
            view: None,
        }
    }

    /// Returns an archive of a Wwise image: the events of each bank, the media each bank holds and the package's streams.
    pub fn from_wwise(label: String, set: WwiseSet, romfs: Arc<Mutex<crate::ctr::romrs::RomFs>>) -> CtrArchive {
        let mut sounds = Vec::new();
        let mut folders = Vec::new();
        let mut folder_paths = HashMap::new();
        let sound = |index: usize, name: String, kind: &'static str, bank: Option<usize>, item: WwiseItem| Sound {
            index,
            name,
            kind,
            file_id: index as u32,
            player_id: 0,
            volume: None,
            bank_ids: bank.map(|bank| vec![bank as u32]).unwrap_or_default(),
            start_offset: 0,
            channel_prio: 0,
            wsd_index: 0,
            stream_path: None,
            member: None,
            request: None,
            wwise: Some(item),
        };
        let project = &set.project;
        // banks in id order, their index the bank number shown
        let mut order: Vec<usize> = (0..project.banks.len()).collect();
        order.sort_by_key(|&bank| project.banks[bank].id);
        for (number, &bank) in order.iter().enumerate() {
            let id = project.banks[bank].id;
            let events: Vec<u32> = project.events_of(bank).into_iter().filter(|event| project.plays_anything(*event)).collect();
            if !events.is_empty() {
                let key = format!("WEVT/{id}");
                let mut members = Vec::new();
                for event in events {
                    let entry = sound(sounds.len(), event.to_string(), "event", Some(number), WwiseItem::Event(event));
                    sounds.push(entry.clone());
                    members.push(entry);
                }
                folder_paths.insert(key.clone(), set.bank_paths[bank].clone());
                folders.push(Folder { key, folder_id: Some(number), sounds: members });
            }
        }
        for (number, &bank) in order.iter().enumerate() {
            let id = project.banks[bank].id;
            if project.banks[bank].media.is_empty() {
                continue;
            }
            let key = format!("WBNK/{id}");
            let mut members = Vec::new();
            for position in 0..project.banks[bank].media.len() {
                let Some(media) = set.bank_media(bank, position) else { continue };
                let media_id = project.banks[bank].media[position].id;
                let entry = sound(sounds.len(), media_id.to_string(), "wem", Some(number), WwiseItem::Media(media_id, media));
                sounds.push(entry.clone());
                members.push(entry);
            }
            folder_paths.insert(key.clone(), set.bank_paths[bank].clone());
            folders.push(Folder { key, folder_id: Some(number), sounds: members });
        }
        if let Some(path) = &set.package_path {
            let mut streams: Vec<(u32, u64, u32)> = set.streams.iter().map(|(id, (offset, size))| (*id, *offset, *size)).collect();
            streams.sort_unstable();
            let name = path.rsplit('/').next().unwrap_or(path).rsplit_once('.').map_or(path.as_str(), |(stem, _)| stem).to_string();
            let key = format!("WPCK/{name}");
            let mut members = Vec::new();
            for (id, offset, size) in streams {
                let entry = sound(sounds.len(), id.to_string(), "wem", None, WwiseItem::Media(id, MediaRef::Stream { offset, size }));
                sounds.push(entry.clone());
                members.push(entry);
            }
            folder_paths.insert(key.clone(), path.clone());
            folders.push(Folder { key, folder_id: Some(0), sounds: members });
        }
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
            folder_paths,
            request_tables: Vec::new(),
            sound_banks: Vec::new(),
            request_banks: Vec::new(),
            wave_sounds: HashMap::new(),
            curves: None,
            directions: None,
            wwise: Some(Arc::new(set)),
            groups: Vec::new(),
            files: None,
            variants: HashMap::new(),
            learnt: false,
            choices: Arc::default(),
            view: None,
        }
    }

    /// Returns the bytes of a range of an image file.
    fn read_range(&self, path: &str, offset: u64, size: usize) -> Result<Vec<u8>, Error> {
        let romfs = self.romfs.as_ref().ok_or(Error::Truncated)?;
        romfs.lock().unwrap().read_range(path, offset, size)
    }

    /// Returns the bytes of a Wwise media sound.
    fn wwise_media(&self, sound: &Sound) -> Result<Vec<u8>, Error> {
        let (Some(set), Some(WwiseItem::Media(_, media))) = (&self.wwise, sound.wwise) else { return Err(Error::Truncated) };
        let (path, offset, size) = set.locate(&media).ok_or(Error::Truncated)?;
        self.read_range(path, offset, size)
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
            folder_paths: self.folder_paths.clone(),
            request_tables: self.request_tables.clone(),
            sound_banks: self.sound_banks.clone(),
            request_banks: self.request_banks.clone(),
            wave_sounds: self.wave_sounds.clone(),
            curves: self.curves.clone(),
            directions: self.directions.clone(),
            wwise: self.wwise.clone(),
            groups: Vec::new(),
            files: None,
            variants: self.variants.clone(),
            learnt: true,
            choices: self.choices.clone(),
            view: None,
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
            let Some(member) = &sound.member else { return romfs.lock().unwrap().read_file(path) };
            let packed = romfs.lock().unwrap().read_range(path, u64::from(member.offset), member.packed_size as usize)?;
            return arcfile::unpack(member, &packed);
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

    /// Returns the request a request sound plays, with the number of the bank it plays from.
    pub fn request_of(&self, sound: &Sound) -> Option<(&Request, Option<usize>)> {
        let place = sound.request?;
        let request = self.request_tables.get(place.table)?.1.requests.get(place.position)?;
        let bank = self.request_banks.get(place.table)?.get(request.bank as usize).copied().flatten();
        Some((request, bank))
    }

    /// Returns the bank number and, for each variant, the region indices a request sound plays, empty when its bank lacks the key.
    pub fn request_regions(&self, sound: &Sound) -> Option<(usize, Vec<Vec<usize>>)> {
        let (request, bank) = self.request_of(sound)?;
        let bank = bank?;
        let wave_bank = &self.sound_banks[bank].1;
        let variants = request::draws(wave_bank, request).into_iter().map(|draw| request::select(wave_bank, request, draw)).collect();
        Some((bank, variants))
    }

    /// Returns the random choices of a sequence, none for another sound or an unreadable sequence.
    pub fn sequence_choices(&self, sound: &Sound) -> Arc<Choices> {
        if sound.kind_label() != "seq" {
            return Arc::default();
        }
        if let Some(found) = self.choices.lock().unwrap().get(&sound.index) {
            return found.clone();
        }
        let found = Arc::new(self.sequence_blob(sound).map(|blob| choices(Format::Cseq, &blob, sound.start_offset as usize)).unwrap_or_default());
        self.choices.lock().unwrap().insert(sound.index, found.clone());
        found
    }

    /// Returns what layer k of a sound picks: the regions of a request's draw and their weight, or what a variant of an event or a sequence chooses.
    pub fn layer_label(&self, sound: &Sound, k: usize) -> String {
        match sound.kind_label() {
            "seq" => self.sequence_choices(sound).label(k),
            "evt" => match (&self.wwise, sound.wwise) {
                (Some(set), Some(WwiseItem::Event(event))) => set.project.variant_label(event, k),
                _ => String::new(),
            },
            "req" => {
                let (Some((request, _)), Some((number, draws))) = (self.request_of(sound), self.request_regions(sound)) else { return String::new() };
                let bank = &self.sound_banks[number].1;
                let Some(regions) = draws.get(k) else { return String::new() };
                // a draw plays the weighted region it picks, along the regions that always play
                let name = |index: &usize| bank.regions[*index].wave.rsplit(['/', '\\']).next().unwrap_or_default().to_string();
                let weighted: Vec<String> = regions.iter().filter(|&&i| bank.regions[i].weight > 0).map(name).collect();
                let picked = if weighted.is_empty() { regions.iter().map(name).collect() } else { weighted };
                let weight: u32 = regions.iter().map(|&i| u32::from(bank.regions[i].weight)).sum();
                let total = bank.program(request.program).map_or(0, |program| program.draw_total);
                format!("{}, weight {weight} of {total}", picked.join(", "))
            }
            _ => String::new(),
        }
    }

    /// Returns the number of draws of a request, of variants of an event or of random choices of a sequence, one when it has none.
    pub fn request_variants(&self, sound: &Sound) -> usize {
        if sound.kind_label() == "seq" {
            return self.sequence_choices(sound).count();
        }
        if let (Some(set), Some(WwiseItem::Event(event))) = (&self.wwise, sound.wwise) {
            return set.project.variants(event);
        }
        self.request_regions(sound).map_or(1, |(_, variants)| variants.len().max(1))
    }

    /// Returns the sound of the packed wave a bank region plays.
    pub fn region_wave(&self, bank: usize, region: usize) -> Option<&Sound> {
        let wave = &self.sound_banks.get(bank)?.1.regions.get(region)?.wave;
        self.sound(*self.wave_sounds.get(&table_key(wave))?)
    }

    /// Returns the stereo layers of one streamed sound.
    pub fn stream_layers(&self, sound: &Sound) -> Result<usize, Error> {
        let data = self.stream_bytes(sound)?;
        let info = cstm::parse_stream(&data)?;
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
                "req" => counts.req += 1,
                "evt" => counts.evt += 1,
                "wem" => counts.wem += 1,
                _ => counts.wsd += 1,
            }
        }
        counts
    }

    /// Returns the folder of a loose stream, or of a wave inside its ARC container, empty for archive-backed sounds.
    pub fn stream_dir(&self, index: usize) -> String {
        let sound = self.sound(index);
        if let Some(member) = sound.and_then(|sound| sound.member.as_ref()) {
            let path = member.name.replace('\\', "/");
            return path.rsplit_once('/').map(|(dir, _)| format!("/{dir}")).unwrap_or_default();
        }
        match sound.and_then(|sound| sound.stream_path.as_deref()) {
            Some(path) => match path.rfind('/') {
                Some(0) => "/".to_string(),
                Some(at) => path[..at].to_string(),
                None => String::new(),
            },
            None => String::new(),
        }
    }

    /// Returns the file formats of a folder's streams, BCSTM or MCA, joined in order.
    pub fn folder_format(&self, key: &str) -> String {
        let Some(folder) = self.folders.iter().find(|folder| folder.key == key) else { return String::new() };
        let mut formats: Vec<String> = folder
            .sounds
            .iter()
            .map(|sound| match (&sound.member, &sound.stream_path) {
                _ if sound.wwise.is_some() => "WEM".to_string(),
                (Some(_), _) => "MCA".to_string(),
                (None, None) if sound.request.is_some() => "MCA".to_string(),
                (None, Some(path)) => path.rsplit_once('.').map(|(_, ext)| ext.to_uppercase()).unwrap_or_default(),
                (None, None) => "BCSTM".to_string(),
            })
            .collect();
        formats.sort();
        formats.dedup();
        formats.join(", ")
    }

    /// Returns the codec, channel count and native rate of a stream, None when it cannot be read.
    pub fn stream_format(&self, sound: &Sound) -> Option<StreamFormat> {
        if sound.kind == "wem" {
            let wem = crate::wwise::wem::Wem::parse(&self.wwise_media(sound).ok()?).ok()?;
            return Some(StreamFormat { codec: "DSP-ADPCM".to_string(), channels: wem.channels.len() as u8, sample_rate: wem.rate });
        }
        let info = cstm::parse_stream(&self.stream_bytes(sound).ok()?).ok()?;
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
        cstm::parse_stream(&self.stream_bytes(sound)?)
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
            Some(Some(driver)) => driver.addresses,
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
    fn render_lle(&mut self, sound: &Sound, forced: &[Forced], cancel: Option<&Cancel>) -> Result<Option<Rendered>, Error> {
        let addresses = self.driver.as_ref().and_then(|driver| driver.get()).is_some_and(|driver| driver.addresses);
        if !addresses {
            return Ok(None);
        }
        self.learn_driver(sound, cancel)?;
        // the driver's voices take no known track, so its view is by voice
        let view = self.view.as_ref().map(|v| Channels::recording(Unit::Voices, v.muted.clone(), recording_step(crate::lle3ds::RATE)));
        self.render_lle_for(sound, Learn::Play, forced, view, cancel)
    }

    /// Plays the sound asked for, then the archive's other sequences in index order, to learn the driver's timing.
    fn learn_driver(&mut self, first: &Sound, cancel: Option<&Cancel>) -> Result<(), Error> {
        if self.learnt {
            return Ok(());
        }
        self.learnt = true;
        let mut seqs: Vec<Sound> = self.folders.iter().flat_map(|f| f.sounds.iter()).filter(|s| s.kind_label() == "seq").cloned().collect();
        seqs.sort_by_key(|s| s.index);
        seqs.dedup_by_key(|s| s.index);
        // the same driver fields show in any sequence
        seqs.retain(|s| s.index != first.index);
        seqs.insert(0, first.clone());
        // a first round leaves each sequence at its first note that gets no voice, a second plays them to their end
        for learn in [Learn::Glance, Learn::Full] {
            for sound in &seqs {
                if cancel.is_some_and(Cancel::is_set) {
                    // the next render learns again from the first sequence
                    self.learnt = false;
                    return Err(Error::Cancelled);
                }
                match self.driver.as_ref().and_then(|driver| driver.get()) {
                    None => return Ok(()),
                    Some(driver) if driver.program.lock().unwrap().knows_driver() => return Ok(()),
                    Some(_) => {}
                }
                if let Err(error) = self.render_lle_for(sound, learn, &[], None, cancel) {
                    self.learnt = false;
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Renders one sequence with the game's own driver, or None when the driver cannot render it.
    fn render_lle_for(
        &mut self,
        sound: &Sound,
        learn: Learn,
        forced: &[Forced],
        view: Option<Channels>,
        cancel: Option<&Cancel>,
    ) -> Result<Option<Rendered>, Error> {
        let Some(csar) = self.csar.clone() else { return Ok(None) };
        if self.files.is_none() {
            self.files = Some(crate::lle3ds::SoundFiles::new(&self.groups));
        }
        let label = self.ctx.as_ref().and_then(|ctx| ctx.prefer_group.clone());
        // ambiguous or missing file, the engine decides which
        let plan = self.files.as_ref().and_then(|files| files.plan(&csar, &self.variants, label.as_deref(), sound.file_id, &sound.bank_ids));
        let Some((groups, files)) = plan else { return Ok(None) };
        let Some(driver) = self.driver.clone() else { return Ok(None) };
        let Some(program) = driver.get() else { return Ok(None) };
        let mut program = program.program.lock().unwrap();
        let rendered = match program.render(sound.index as u32, csar.data(), &groups, &files, 2.0, learn, forced.to_vec(), view, cancel) {
            Ok(Some(rendered)) => rendered,
            Ok(None) => return Err(Error::Cancelled),
            Err(_) => return Ok(None),
        };
        let ((pcm, marks, _looped), taps) = rendered;
        let left: Vec<i16> = pcm.iter().step_by(2).copied().collect();
        let right: Vec<i16> = pcm.iter().skip(1).step_by(2).copied().collect();
        let loop_points = marks.map(|(start, end)| (start as u32, end as u32));
        Ok(Some(Rendered { native_rate: crate::lle3ds::RATE, channels: vec![left, right], loop_points, taps }))
    }

    /// Renders one sequence with the engine, recording its empty body and note counts in stats.
    fn render_engine(
        &mut self,
        sound: &Sound,
        rate: f64,
        stats: &mut RenderStats,
        count_unapplied: bool,
        forced: &[Forced],
        cancel: Option<&Cancel>,
    ) -> Result<Rendered, Error> {
        let ctx = self.ctx.as_ref().ok_or(Error::Truncated)?;
        let blob = parse_cseq(ctx.file_bytes(sound.file_id, "seq")?)?.blob;
        stats.body_empty = blob.get(sound.start_offset as usize) == Some(&CSEQ_FIN);
        let bank = Arc::new(SoundBank::new(ctx.clone(), sound.bank_ids.clone()));
        let priority = if sound.channel_prio == 0 { 64 } else { sound.channel_prio };
        let rendered = render_entry(
            blob,
            bank.clone(),
            sound.start_offset as usize,
            rate,
            i32::from(priority),
            2.0,
            2,
            i32::from(sound.volume.unwrap_or(127)),
            forced.to_vec(),
            self.view.as_ref().map(|v| Channels::recording(v.unit, v.muted.clone(), recording_step(rate as u32))),
            cancel,
        );
        let Some(rendered) = rendered else { return Err(Error::Cancelled) };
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
        Ok(Rendered { native_rate: rate as u32, channels: vec![rendered.left, rendered.right], loop_points, taps: rendered.taps })
    }

    /// Returns the channels, native rate and loop points of one sound rendered at rate, with the render's counts in stats.
    pub fn render(
        &mut self,
        sound: &Sound,
        rate: f64,
        layer: Option<usize>,
        stats: &mut RenderStats,
        cancel: Option<&Cancel>,
    ) -> Result<Rendered, Error> {
        if cancel.is_some_and(Cancel::is_set) {
            return Err(Error::Cancelled);
        }
        match sound.kind_label() {
            "strm" => {
                let data = self.stream_bytes(sound)?;
                let (info, channels) = cstm::decode_stream(&data)?;
                let loop_points = if info.loop_flag != 0 { Some((info.loop_start, info.sample_count)) } else { None };
                let mut channels: Vec<Vec<i16>> = match layer {
                    Some(index) => channels.iter().skip(index * 2).take(2).cloned().collect(),
                    None => channels,
                };
                let taps = self.view.as_ref().map(|v| file_channels(&mut channels, &v.muted, recording_step(info.sample_rate)));
                Ok(Rendered { native_rate: info.sample_rate, channels, loop_points, taps })
            }
            "evt" => {
                let (Some(set), Some(WwiseItem::Event(event))) = (self.wwise.clone(), sound.wwise) else { return Err(Error::Truncated) };
                let mut read = |path: &str, offset: u64, size: usize| self.read_range(path, offset, size);
                let muted = self.view.as_ref().map(|v| v.muted.clone());
                let mixed = set.render_event(event, layer.unwrap_or(0), &mut read, muted.as_deref())?;
                Ok(Rendered {
                    native_rate: crate::wwise::mix::OUTPUT_RATE,
                    channels: vec![mixed.left, mixed.right],
                    loop_points: mixed.loop_points,
                    taps: mixed.taps,
                })
            }
            "wem" => {
                let data = self.wwise_media(sound)?;
                let wem = crate::wwise::wem::Wem::parse(&data)?;
                let Some(WwiseItem::Media(_, media)) = sound.wwise else { return Err(Error::Truncated) };
                let mut channels = wem.decode(&data, media.layout());
                let taps = self.view.as_ref().map(|v| file_channels(&mut channels, &v.muted, recording_step(wem.rate)));
                Ok(Rendered { native_rate: wem.rate, channels, loop_points: None, taps })
            }
            "req" => {
                let place = sound.request.ok_or(Error::Truncated)?;
                let table = &self.request_tables.get(place.table).ok_or(Error::Truncated)?.1;
                let banks: Vec<Option<&WaveBank>> = self.request_banks[place.table]
                    .iter()
                    .map(|number| number.and_then(|number| self.sound_banks.get(number)).map(|(_, bank)| bank))
                    .collect();
                let sets = GainSets { curves: self.curves.as_ref(), directions: self.directions.as_ref() };
                let mut wave_of = |path: &str| -> Result<Wave, Error> {
                    let index = *self.wave_sounds.get(&table_key(path)).ok_or_else(|| Error::Text(format!("wave {path} not in the image")))?;
                    let wave = self.sound(index).ok_or(Error::Truncated)?;
                    let (info, channels) = cstm::decode_stream(&self.stream_bytes(wave)?)?;
                    Ok(Wave { channels, rate: info.sample_rate, looping: info.loop_flag != 0 })
                };
                let muted = self.view.as_ref().map(|v| v.muted.clone());
                let (left, right, taps) =
                    request::render(table, place.position, &banks, sets, layer.unwrap_or(0), rate, &mut wave_of, muted.as_deref())?;
                Ok(Rendered { native_rate: rate as u32, channels: vec![left, right], loop_points: None, taps })
            }
            "seq" => {
                // a variant forces the values of the sequence's random choices
                let forced = layer.map(|k| self.sequence_choices(sound).forced(k)).unwrap_or_default();
                if let Some(rendered) = self.render_lle(sound, &forced, cancel)? {
                    // a silent driver render takes its note counts from the engine
                    if rendered.channels.iter().all(|channel| channel.iter().all(|&value| value == 0)) {
                        self.render_engine(sound, rate, stats, false, &forced, cancel)?;
                    }
                    return Ok(rendered);
                }
                self.render_engine(sound, rate, stats, true, &forced, cancel)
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
                // a wave sound plays one wave, its only channel
                let mut channels = vec![left, right];
                let taps = self.view.as_ref().map(|v| {
                    let mut mono = vec![channels[0].iter().zip(&channels[1]).map(|(&l, &r)| ((i32::from(l) + i32::from(r)) / 2) as i16).collect()];
                    let taps = file_channels(&mut mono, &[], recording_step(rate as u32));
                    if is_muted(&v.muted, 0) {
                        channels.iter_mut().for_each(|c| c.iter_mut().for_each(|value| *value = 0));
                    }
                    taps
                });
                Ok(Rendered { native_rate: rate as u32, channels, loop_points: None, taps })
            }
        }
    }
}

/// The loose sound files of a ROM without a CSAR, gathered by the opener.
#[derive(Default)]
pub struct LooseContent {
    /// RomFS paths of the loose .bcstm and .mca streams.
    pub streams: Vec<String>,
    /// Waves packed in ARC containers, as (container path, member).
    pub waves: Vec<(String, Member)>,
    /// SNDB banks, as (path, bank).
    pub banks: Vec<(String, WaveBank)>,
    /// STRQ tables, as (path, stream names).
    pub stream_tables: Vec<(String, Vec<String>)>,
    /// SREQ tables, as (path, table).
    pub request_tables: Vec<(String, RequestTable)>,
    /// The SCST distance curves.
    pub curves: Option<CurveSet>,
    /// The SDST direction curves.
    pub directions: Option<DirectionSet>,
}

/// Returns the lowercase slash path without extension a table uses to name a sound file.
pub fn table_key(path: &str) -> String {
    let path = path.replace('\\', "/").to_lowercase();
    let path = path.trim_start_matches('/');
    let file_start = path.rfind('/').map_or(0, |at| at + 1);
    match path[file_start..].rfind('.') {
        Some(dot) => path[..file_start + dot].to_string(),
        None => path.to_string(),
    }
}

/// Returns the folder key, path and payload of each table, the key made of the prefix and the table's file name, kept unique.
fn table_keys<T>(prefix: &str, tables: Vec<(String, T)>) -> Vec<(String, String, T)> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::with_capacity(tables.len());
    for (ordinal, (path, payload)) in tables.into_iter().enumerate() {
        let mut name = table_name(&path);
        // tables of different folders may share a file name
        if !seen.insert(name.to_lowercase()) {
            name = format!("{name}_{ordinal}");
        }
        out.push((format!("{prefix}/{name}"), path, payload));
    }
    out
}

/// Returns the last component of a table path.
fn table_name(path: &str) -> String {
    path.rsplit(['/', '\\']).next().unwrap_or(path).to_string()
}

/// Returns the display name and table key of a loose stream or of a wave in its container.
fn loose_name((path, member): &(String, Option<Member>)) -> (String, String) {
    let key = table_key(member.as_ref().map_or(path.as_str(), |member| member.name.as_str()));
    let name = match member {
        Some(member) => table_name(&member.name),
        None => {
            let file = table_name(path);
            file.rsplit_once('.').map(|(stem, _)| stem.to_string()).unwrap_or(file)
        }
    };
    (name, key)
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
            member: None,
            request: None,
            wwise: None,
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
            member: None,
            request: None,
            wwise: None,
        };
        assert_eq!(sound.bank_cell(), "4, 9");
        assert_eq!(sound.kind_label(), "seq");
    }
}
