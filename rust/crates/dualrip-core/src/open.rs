//! Opening of sound files and ROM containers, shared by the command line and the module bindings.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::ctr::arcfile;
use crate::ctr::archive::{table_key, CtrArchive, DriverSource, LooseContent};
use crate::ctr::crypto::Boot9;
use crate::ctr::csar::Csar;
use crate::ctr::romrs::{OpenError as ImageError, RomFs};
use crate::ctr::sndtable::{self, CurveSet, DirectionSet, RequestTable, WaveBank};
use crate::dse::archive::{files_in_rom, Archive};
use crate::dse::Error;
use crate::lle::SoundProgram;
use crate::nds::Rom;
use crate::pytext::repr_str;
use crate::sdat::Sdat;

/// Why a file or ROM could not be opened.
#[derive(Debug)]
pub enum OpenError {
    /// The file could not be read.
    Io { path: PathBuf, error: std::io::Error },
    /// The 3DS ROM is encrypted and no boot ROM file was given.
    NeedsBoot9 { name: String },
    /// The boot ROM file could not be loaded.
    Boot9 { path: PathBuf, message: String },
    /// The 3DS image or its file system could not be opened.
    Image(String),
    /// The archive or ROM data is malformed.
    Format(Error),
    /// The NDS ROM holds no SDAT file.
    NoSdat { path: PathBuf },
    /// The 3DS ROM holds neither a CSAR archive nor a .bcstm or .mca stream.
    NoCtrSound { path: PathBuf },
}

impl std::fmt::Display for OpenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OpenError::Io { path, error } => write!(f, "{}: {error}", path.display()),
            OpenError::NeedsBoot9 { name } => write!(f, "{name} is encrypted and no boot ROM (boot9.bin) is set in Settings."),
            OpenError::Boot9 { path, message } => write!(f, "Cannot load boot ROM file {}: {message}", py_repr(path)),
            OpenError::Image(text) => f.write_str(text),
            OpenError::Format(error) => write!(f, "{error}"),
            OpenError::NoSdat { path } => write!(f, "No SDAT file found in {}", py_repr(path)),
            OpenError::NoCtrSound { path } => write!(f, "No .bcsar archive or .bcstm/.mca stream found in {}", py_repr(path)),
        }
    }
}

impl std::error::Error for OpenError {}

/// One SDAT file of a ROM with its header counts.
pub struct RomSdat {
    /// File index in the ROM.
    pub index: usize,
    /// Size of the SDAT in bytes.
    pub size: usize,
    /// Raw SDAT bytes.
    pub data: Vec<u8>,
    /// The ROM's own sound driver, shared by every SDAT of the ROM.
    pub program: Option<Arc<SoundProgram>>,
    /// Sequence archives with a file.
    pub seqarcs: usize,
    /// Sequences with a file.
    pub sseqs: usize,
    /// Streams with a file.
    pub strms: usize,
    /// Banks with a file.
    pub banks: usize,
    /// Wave archives with a file.
    pub swars: usize,
}

impl RomSdat {
    /// Returns the parsed archive with the ROM's sound driver attached.
    pub fn sdat(&self) -> Result<Sdat, OpenError> {
        let mut sdat = Sdat::parse(&self.data).map_err(OpenError::Format)?;
        sdat.program = self.program.clone();
        Ok(sdat)
    }
}

/// Returns the Python repr of a path, for messages that quote it.
pub(crate) fn py_repr(path: &Path) -> String {
    repr_str(&path.to_string_lossy())
}

/// Returns the last component of a path given as text.
fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Returns the final component of a path, empty when there is none.
fn file_name(path: &Path) -> String {
    path.file_name().map(|name| name.to_string_lossy().to_string()).unwrap_or_default()
}

/// Returns the bytes of a whole file, or an Io error.
fn read(path: &Path) -> Result<Vec<u8>, OpenError> {
    std::fs::read(path).map_err(|error| OpenError::Io { path: path.to_path_buf(), error })
}

/// Returns the NDS ROM view of an image, or a format error.
fn parse_rom(image: &[u8]) -> Result<Rom<'_>, OpenError> {
    Rom::parse(image).map_err(OpenError::Format)
}

/// Returns the keys of a boot ROM dump, or an error when it cannot be read or parsed.
fn load_boot9(path: &Path) -> Result<Boot9, OpenError> {
    let dump = std::fs::read(path).map_err(|error| OpenError::Boot9 { path: path.to_path_buf(), message: error.to_string() })?;
    Boot9::parse(&dump).map_err(|message| OpenError::Boot9 { path: path.to_path_buf(), message })
}

/// Returns the sound driver of a NDS ROM, with the track mixes of the sequences only one of its SDAT files holds.
fn rom_program(image: &[u8], rom: &Rom<'_>) -> Option<Arc<SoundProgram>> {
    let mut program = SoundProgram::from_rom(image)?;
    if !program.mixes.sequences.is_empty() {
        let archives: Vec<Sdat> =
            (0..rom.len()).map(|k| rom.file(k)).filter(|data| data.starts_with(b"SDAT")).filter_map(|data| Sdat::parse(data).ok()).collect();
        let holders = |q: u32| archives.iter().filter(|a| a.sequences.get(q as usize).is_some_and(|s| s.file_id.is_some())).count();
        // the code names a sequence by its number in the archive it plays from, certain only when one archive has it
        program.mixes.sequences.retain(|&q, _| holders(q) == 1);
    }
    Some(Arc::new(program))
}

/// Returns the SDAT files of a NDS ROM with their header counts, the first one carrying the ROM's sound driver.
pub fn find_sdats_in_rom(path: &Path) -> Result<Vec<RomSdat>, OpenError> {
    let image = read(path)?;
    let rom = parse_rom(&image)?;
    let mut found: Vec<RomSdat> = Vec::new();
    let mut program = None;
    for index in 0..rom.len() {
        let data = rom.file(index);
        if !data.starts_with(b"SDAT") {
            continue;
        }
        let sdat = Sdat::parse(data).map_err(OpenError::Format)?;
        if found.is_empty() {
            program = rom_program(&image, &rom);
        }
        found.push(RomSdat {
            index,
            size: data.len(),
            data: data.to_vec(),
            program: program.clone(),
            seqarcs: sdat.sequence_archives.iter().filter(|a| a.file_id.is_some()).count(),
            sseqs: sdat.sequences.iter().filter(|s| s.file_id.is_some()).count(),
            strms: sdat.streams.iter().filter(|s| s.file_id.is_some()).count(),
            banks: sdat.banks.iter().filter(|b| b.file_id.is_some()).count(),
            swars: sdat.wave_archives.iter().filter(|w| w.file_id.is_some()).count(),
        });
    }
    if found.is_empty() {
        return Err(OpenError::NoSdat { path: path.to_path_buf() });
    }
    Ok(found)
}

/// Returns the parsed SDAT of a loose .sdat file.
pub fn open_sdat(path: &Path) -> Result<Sdat, OpenError> {
    Sdat::parse(read(path)?).map_err(OpenError::Format)
}

/// Returns the SDAT at a file index of a NDS ROM, with the ROM's sound driver attached.
pub fn open_rom_sdat(path: &Path, index: usize) -> Result<Sdat, OpenError> {
    let image = read(path)?;
    let rom = parse_rom(&image)?;
    let data = rom.file(index);
    if !data.starts_with(b"SDAT") {
        return Err(OpenError::Format(Error::NotSdat));
    }
    let mut sdat = Sdat::parse(data).map_err(OpenError::Format)?;
    sdat.program = rom_program(&image, &rom);
    Ok(sdat)
}

/// Returns the RomFS of a 3DS image, or an error when it is encrypted and no boot ROM was given.
fn open_romfs(path: &Path, boot9: Option<&Path>) -> Result<RomFs, OpenError> {
    let needs_boot9 = || OpenError::NeedsBoot9 { name: file_name(path) };
    let opened = match RomFs::open(path, None) {
        Err(ImageError::NeedsBoot9) => match boot9 {
            Some(boot9) => {
                let keys = load_boot9(boot9)?;
                RomFs::open(path, Some(&keys))
            }
            None => return Err(needs_boot9()),
        },
        other => other,
    };
    opened.map_err(|error| match error {
        ImageError::NeedsBoot9 => needs_boot9(),
        ImageError::Invalid(text) => OpenError::Image(text),
    })
}

/// Returns the sound groups of a folder of loose .bcgrp files, sorted by name.
fn loose_groups(extdata: &Path) -> Vec<(String, Vec<u8>)> {
    let Ok(entries) = std::fs::read_dir(extdata) else { return Vec::new() };
    let mut files: Vec<PathBuf> = entries.filter_map(|entry| entry.ok()).map(|entry| entry.path()).collect();
    files.sort();
    files
        .into_iter()
        .filter(|file| file.extension().is_some_and(|ext| ext.to_string_lossy().to_lowercase() == "bcgrp"))
        .filter_map(|file| {
            let bytes = std::fs::read(&file).ok()?;
            let label = file.file_stem()?.to_string_lossy().to_string();
            Some((label, bytes))
        })
        .collect()
}

/// One sound table read from an ARC container or a loose file.
enum Table {
    Bank(WaveBank),
    Streams(Vec<String>),
    Requests(RequestTable),
    Curves(CurveSet),
    Directions(DirectionSet),
}

/// Returns the table a member or loose file holds, None for other types or when it cannot be parsed.
fn parse_table(type_hash: u32, data: &[u8]) -> Option<Table> {
    match type_hash {
        arcfile::TYPE_SOUND_BANK => sndtable::wave_bank(data).ok().map(Table::Bank),
        arcfile::TYPE_STREAM_REQUESTS => sndtable::stream_table(data).ok().map(Table::Streams),
        arcfile::TYPE_SOUND_REQUESTS => sndtable::request_table(data).ok().map(Table::Requests),
        arcfile::TYPE_CURVE_SET => sndtable::curve_set(data).ok().map(Table::Curves),
        arcfile::TYPE_DIRECTION_SET => sndtable::direction_set(data).ok().map(Table::Directions),
        _ => None,
    }
}

/// Returns the type hash of a loose sound table file, by its extension.
fn loose_table_type(path: &str) -> Option<u32> {
    match path.rsplit_once('.').map(|(_, ext)| ext.to_lowercase()).as_deref() {
        Some("sbk") => Some(arcfile::TYPE_SOUND_BANK),
        Some("stq") => Some(arcfile::TYPE_STREAM_REQUESTS),
        Some("srq") => Some(arcfile::TYPE_SOUND_REQUESTS),
        _ => None,
    }
}

/// Adds a parsed sound table to the content, once per type and path.
fn add_table(content: &mut LooseContent, seen: &mut HashSet<(u32, String)>, type_hash: u32, path: &str, data: &[u8]) {
    if !seen.insert((type_hash, table_key(path))) {
        return;
    }
    match parse_table(type_hash, data) {
        Some(Table::Bank(bank)) => content.banks.push((path.to_string(), bank)),
        Some(Table::Streams(names)) => content.stream_tables.push((path.to_string(), names)),
        Some(Table::Requests(table)) => content.request_tables.push((path.to_string(), table)),
        // the game reads one global set of each
        Some(Table::Curves(set)) => {
            content.curves.get_or_insert(set);
        }
        Some(Table::Directions(set)) => {
            content.directions.get_or_insert(set);
        }
        None => {}
    }
}

/// Returns the loose streams, ARC-packed waves and sound tables of a RomFS, each path kept once from its first copy.
fn loose_content(romfs: &mut RomFs, files: &[String]) -> LooseContent {
    let mut content = LooseContent::default();
    let mut wave_keys: HashSet<String> = HashSet::new();
    let mut table_keys: HashSet<(u32, String)> = HashSet::new();
    for container in files.iter().filter(|file| file.to_lowercase().ends_with(".arc")) {
        let Ok(header) = romfs.read_range(container, 0, arcfile::HEADER_SIZE) else { continue };
        let Ok(count) = arcfile::member_count(&header) else { continue };
        let Ok(table) = romfs.read_range(container, 0, arcfile::HEADER_SIZE + count * arcfile::ENTRY_SIZE) else { continue };
        let Ok(members) = arcfile::members(&table) else { continue };
        for member in members {
            match member.type_hash {
                arcfile::TYPE_MADP_WAVE => {
                    if wave_keys.insert(table_key(&member.name)) {
                        content.waves.push((container.clone(), member));
                    }
                }
                arcfile::TYPE_SOUND_BANK
                | arcfile::TYPE_STREAM_REQUESTS
                | arcfile::TYPE_SOUND_REQUESTS
                | arcfile::TYPE_CURVE_SET
                | arcfile::TYPE_DIRECTION_SET => {
                    if table_keys.contains(&(member.type_hash, table_key(&member.name))) {
                        continue;
                    }
                    let Ok(packed) = romfs.read_range(container, u64::from(member.offset), member.packed_size as usize) else { continue };
                    let Ok(data) = arcfile::unpack(&member, &packed) else { continue };
                    add_table(&mut content, &mut table_keys, member.type_hash, &member.name, &data);
                }
                _ => {}
            }
        }
    }
    for file in files {
        if let Some(type_hash) = loose_table_type(file) {
            if let Ok(data) = romfs.read_file(file) {
                let path = file.trim_start_matches('/').rsplit_once('.').map_or(file.as_str(), |(stem, _)| stem).to_string();
                add_table(&mut content, &mut table_keys, type_hash, &path, &data);
            }
        }
    }
    // a loose .mca with the path of a packed wave is a copy of that wave
    content.streams = files
        .iter()
        .filter(|file| {
            let lower = file.to_lowercase();
            lower.ends_with(".bcstm") || (lower.ends_with(".mca") && !wave_keys.contains(&table_key(file)))
        })
        .cloned()
        .collect();
    content
}

/// Returns the Wwise banks and package of an image, None when it holds no Wwise bank.
fn wwise_set(romfs: &mut RomFs, files: &[String]) -> Option<crate::wwise::set::WwiseSet> {
    let mut banks = Vec::new();
    for file in files.iter().filter(|file| file.to_lowercase().ends_with(".bnk")) {
        let Ok(data) = romfs.read_file(file) else { continue };
        if let Ok(bank) = crate::wwise::bank::Bank::parse(&data) {
            banks.push((file.clone(), bank));
        }
    }
    if banks.is_empty() {
        return None;
    }
    let package = files.iter().filter(|file| file.to_lowercase().ends_with(".pck")).find_map(|file| {
        let head = romfs.read_range(file, 0, 8).ok()?;
        let size = crate::wwise::pck::Package::header_size(&head).ok()?;
        let header = romfs.read_range(file, 0, size).ok()?;
        Some((file.clone(), crate::wwise::pck::Package::parse(&header).ok()?))
    });
    Some(crate::wwise::set::WwiseSet::new(banks, package))
}

/// Returns every CSAR archive of a 3DS image, or one archive of its loose streams, ARC-packed waves and sound tables when it has none.
pub fn open_ctr_rom(path: &Path, boot9: Option<&Path>) -> Result<Vec<CtrArchive>, OpenError> {
    let name = file_name(path);
    let romfs = open_romfs(path, boot9)?;
    let files = romfs.walk_order();
    let with_extension = |ext: &str| -> Vec<String> { files.iter().filter(|file| file.to_lowercase().ends_with(ext)).cloned().collect() };
    let csars = with_extension(".bcsar");
    let romfs = Arc::new(Mutex::new(romfs));
    if csars.is_empty() {
        let set = wwise_set(&mut romfs.lock().unwrap(), &files);
        if let Some(set) = set {
            return Ok(vec![CtrArchive::from_wwise(name, set, romfs)]);
        }
        let content = loose_content(&mut romfs.lock().unwrap(), &files);
        if content.streams.is_empty() && content.waves.is_empty() {
            return Err(OpenError::NoCtrSound { path: path.to_path_buf() });
        }
        return Ok(vec![CtrArchive::from_loose(name, content, romfs)]);
    }
    let groups: Vec<(String, Vec<u8>)> = with_extension(".bcgrp")
        .iter()
        .filter_map(|group| {
            let bytes = romfs.lock().unwrap().read_file(group).ok()?;
            let label = Path::new(group).file_stem()?.to_string_lossy().to_string();
            Some((label, bytes))
        })
        .collect();
    let keys = boot9.and_then(|file| load_boot9(file).ok());
    let driver = Arc::new(DriverSource::new(path.to_path_buf(), keys));
    let mut archives = Vec::with_capacity(csars.len());
    for csar_path in &csars {
        let data = romfs.lock().unwrap().read_file(csar_path).map_err(OpenError::Format)?;
        let csar = Csar::parse(&data).map_err(OpenError::Format)?;
        let label = if csars.len() == 1 { name.clone() } else { format!("{name} [{}]", base_name(csar_path)) };
        let csar_dir = Path::new(csar_path).parent().map(|parent| parent.to_string_lossy().replace('\\', "/")).unwrap_or_default();
        let mut archive = CtrArchive::new(label, Arc::new(csar), &groups);
        archive.romfs = Some(romfs.clone());
        archive.csar_dir = csar_dir;
        archive.driver = Some(driver.clone());
        archive.source = csar_path.clone();
        archives.push(archive);
    }
    Ok(archives)
}

/// Returns the CSAR archive of a loose .bcsar file, with the groups of its extData folder.
pub fn open_bcsar(path: &Path) -> Result<CtrArchive, OpenError> {
    let data = read(path)?;
    let csar = Csar::parse(&data).map_err(OpenError::Format)?;
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    let dir = absolute.parent().map(Path::to_path_buf).unwrap_or_default();
    let groups = loose_groups(&dir.join("extData"));
    let mut archive = CtrArchive::new(file_name(path), Arc::new(csar), &groups);
    archive.csar_dir = dir.to_string_lossy().to_string();
    Ok(archive)
}

/// Returns the DSE archive embedded in a NDS ROM.
pub fn open_dse_rom(path: &Path) -> Result<Archive, OpenError> {
    let image = read(path)?;
    let rom = parse_rom(&image)?;
    let members = files_in_rom(&rom).map_err(OpenError::Format)?;
    let mut archive = Archive::load(&members);
    archive.label = file_name(path);
    Ok(archive)
}

/// Returns the SDFD archive of a NDS ROM: the first file holding SDFD sound data, played by the ROM's own ARM7 driver.
pub fn open_sdfd_rom(path: &Path) -> Result<crate::sdfd::archive::SdfdArchive, OpenError> {
    let image = read(path)?;
    let rom = parse_rom(&image)?;
    let data = (0..rom.len())
        .map(|index| rom.file(index))
        .find(|data| data.starts_with(crate::sdfd::MAGIC))
        .ok_or_else(|| OpenError::Format(Error::Text("no SDFD sound data".into())))?;
    let sections = crate::lle::image::arm7_sections(&image);
    crate::sdfd::archive::SdfdArchive::new(file_name(path), data.to_vec(), sections).map_err(OpenError::Format)
}

/// Returns the sample banks of a DS ROM with the loop decisions of the game's engine.
pub fn open_sbin_rom(path: &Path) -> Result<crate::sbin::archive::SbinArchive, OpenError> {
    let image = read(path)?;
    let rom = parse_rom(&image)?;
    let files = (0..rom.len()).filter_map(|index| Some((rom.name(index)?.to_string(), rom.file(index).to_vec()))).collect();
    let word = |at: usize| image.get(at..at + 4).map_or(0, |b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let (offset, base, size) = (word(0x20), word(0x28), word(0x2C));
    let arm9 = crate::slice(&image, offset, offset + size);
    crate::sbin::archive::SbinArchive::new(file_name(path), files, base as u32, arm9)
        .ok_or_else(|| OpenError::Format(Error::Text("no sample banks with their engine".into())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_are_quoted_like_python_reprs() {
        assert_eq!(py_repr(Path::new("C:\\roms\\a.nds")), "'C:\\\\roms\\\\a.nds'");
        assert_eq!(py_repr(Path::new("it's.3ds")), "\"it's.3ds\"");
        assert_eq!(py_repr(Path::new("plain.nds")), "'plain.nds'");
    }

    #[test]
    fn open_errors_name_the_failure() {
        let error = OpenError::NoSdat { path: PathBuf::from("a.nds") };
        assert_eq!(error.to_string(), "No SDAT file found in 'a.nds'");
        let error = OpenError::NeedsBoot9 { name: "game.3ds".to_string() };
        assert_eq!(error.to_string(), "game.3ds is encrypted and no boot ROM (boot9.bin) is set in Settings.");
        let error = OpenError::Format(Error::NotSdat);
        assert_eq!(error.to_string(), "not an SDAT");
    }

    #[test]
    fn a_missing_file_is_an_io_error_naming_it() {
        let Err(error) = open_sdat(Path::new("no_such_dir_for_dualrip/x.sdat")) else { panic!("opened a missing file") };
        assert!(matches!(error, OpenError::Io { .. }));
        assert!(error.to_string().starts_with("no_such_dir_for_dualrip/x.sdat: "));
    }
}

/// Dumps the metadata of a ROM or archive, one line per field.
#[cfg(test)]
mod dump {
    use super::*;
    use crate::ctr::archive::Sound;
    use std::fmt::Write;

    fn dash<T: std::fmt::Display>(value: Option<T>) -> String {
        value.map(|v| v.to_string()).unwrap_or_else(|| "-".to_string())
    }

    fn checksum(data: &[u8]) -> u32 {
        data.iter().fold(0u32, |sum, &b| sum.wrapping_add(u32::from(b)))
    }

    /// Appends the sequence archives, sequences, streams and banks of one SDAT.
    fn sdat_lines(out: &mut String, sdat: &Sdat) {
        for (id, name, count) in sdat.seqarc_list() {
            let _ = writeln!(out, "seqarc_list {id} {name} {count}");
        }
        for (id, _, _) in sdat.seqarc_list() {
            let view = sdat.seqarc(id).unwrap();
            let _ = writeln!(out, "seqarc {id} {} blob={}:{}", view.name, view.blob.len(), checksum(&view.blob));
            for e in &view.entries {
                let _ = writeln!(out, "entry {} {} {} {} {} {}", e.index, e.name, dash(e.bank_id), dash(e.volume), dash(e.cpr), dash(e.offset));
            }
        }
        for (id, name, bank) in sdat.sequence_list() {
            let _ = writeln!(out, "sseq_list {id} {name} {bank}");
        }
        for (id, _, _) in sdat.sequence_list() {
            let view = sdat.sequence(id).unwrap();
            let _ = writeln!(out, "sequence {id} {} blob={}:{}", view.name, view.blob.len(), checksum(&view.blob));
            for e in &view.entries {
                let _ = writeln!(out, "entry {} {} {} {} {} {}", e.index, e.name, dash(e.bank_id), dash(e.volume), dash(e.cpr), dash(e.offset));
            }
        }
        for (id, name, volume) in sdat.stream_list() {
            let _ = writeln!(out, "stream_list {id} {name} {volume}");
            let strm = sdat.stream(id).unwrap();
            let _ = writeln!(
                out,
                "stream {id} {} {} {} {} {}",
                strm.codec_name(),
                strm.channels,
                strm.sample_rate,
                u8::from(strm.looping),
                strm.num_samples
            );
        }
        for (id, name, waves) in sdat.bank_list() {
            let waves = waves.map(|w| w.iter().map(|x| dash(*x)).collect::<Vec<_>>().join(",")).unwrap_or_else(|| "-".to_string());
            let _ = writeln!(out, "bank_list {id} {} {waves}", dash(name));
            let _ = writeln!(out, "bank_name {id} {}", dash(sdat.bank_name(id)));
            let _ = writeln!(out, "bank_null {id} {}", u8::from(sdat.bank_is_null(id)));
            match sdat.bank_view(id) {
                Some(view) => {
                    let counts: Vec<String> = view.counts.iter().map(|c| c.to_string()).collect();
                    let wids: Vec<String> = view.wave_ids.iter().map(|w| dash(*w)).collect();
                    let _ = writeln!(out, "bank_meta {id} entries={} counts={} wids={}", view.entries.len(), counts.join(","), wids.join(","));
                }
                None => {
                    let _ = writeln!(out, "bank_meta {id} -");
                }
            }
        }
        for (id, name, count) in sdat.wave_archive_list() {
            let _ = writeln!(out, "swar_list {id} {name} {count}");
        }
        let _ = writeln!(out, "num_banks {}", sdat.num_banks());
    }

    /// Appends the folders, sounds, streams, sequences and banks of one 3DS archive.
    fn ctr_lines(out: &mut String, archive: &CtrArchive) {
        archive.locate_driver();
        let counts = archive.counts();
        let _ = writeln!(
            out,
            "ctr label={} counts={},{},{} may_use_driver={}",
            archive.label,
            counts.seq,
            counts.wsd,
            counts.strm,
            u8::from(archive.may_use_driver())
        );
        for folder in &archive.folders {
            let _ = writeln!(out, "folder key={} id={}", folder.key, dash(folder.folder_id));
            for s in &folder.sounds {
                sound_line(out, s);
            }
            let _ = writeln!(out, "unused key={} n={}", folder.key, archive.count_unused(&folder.sounds));
        }
        for s in &archive.sounds {
            let _ = writeln!(out, "stream_dir {} {}", s.index, archive.stream_dir(s.index));
            if s.kind_label() == "strm" {
                match archive.stream_format(s) {
                    Some(f) => {
                        let _ = writeln!(out, "stream_format {} {},{},{}", s.index, f.codec, f.channels, f.sample_rate);
                    }
                    None => {
                        let _ = writeln!(out, "stream_format {} -", s.index);
                    }
                }
                match archive.stream_info(s) {
                    Ok(info) => {
                        let _ = writeln!(
                            out,
                            "stream_info {} rate={} samples={} loop_start={} loop_flag={}",
                            s.index, info.sample_rate, info.sample_count, info.loop_start, info.loop_flag
                        );
                    }
                    Err(_) => {
                        let _ = writeln!(out, "stream_info {} -", s.index);
                    }
                }
            } else if s.kind_label() == "seq" {
                match archive.sequence_blob(s) {
                    Ok(blob) => {
                        let _ = writeln!(out, "seq_blob {} {}:{}", s.index, blob.len(), checksum(&blob));
                    }
                    Err(_) => {
                        let _ = writeln!(out, "seq_blob {} -", s.index);
                    }
                }
            }
        }
        for war in 0..archive.wars.len() {
            match archive.war_wave_count(war) {
                Ok(n) => {
                    let _ = writeln!(out, "war {war} {n}");
                }
                Err(_) => {
                    let _ = writeln!(out, "war {war} -");
                }
            }
        }
        for bank in 0..archive.banks.len() {
            let wars = match archive.bank_wave_archives(bank) {
                Ok(list) => list.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(","),
                Err(_) => "-".to_string(),
            };
            let _ = writeln!(out, "bank {bank} {} waves={wars}", dash(archive.bank_name(bank)));
        }
    }

    /// Appends the fields of one sound.
    fn sound_line(out: &mut String, s: &Sound) {
        let bank_ids: Vec<String> = s.bank_ids.iter().map(|b| b.to_string()).collect();
        let prio = if s.channel_prio == 0 { "-".to_string() } else { s.channel_prio.to_string() };
        let _ = writeln!(
            out,
            "sound {} {} {} banks={} volume={} start={} prio={} wsd={}",
            s.index,
            s.name,
            s.kind,
            bank_ids.join(","),
            dash(s.volume),
            s.start_offset,
            prio,
            s.wsd_index
        );
    }

    /// Appends the fields, entries and sample and preset banks of one DSE archive.
    fn dse_lines(out: &mut String, archive: &crate::dse::archive::Archive) {
        let counts = archive.counts();
        let _ = writeln!(out, "dse label={} counts={},{},{} unresolved={}", archive.label, counts.seq, counts.sfx, counts.stream, archive.unresolved);
        for (name, ids) in archive.folders() {
            let ids: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
            let _ = writeln!(out, "folder {name} {}", ids.join(","));
        }
        let mut entries: Vec<&crate::dse::archive::Entry> = archive.entries.iter().collect();
        entries.sort_by_key(|e| e.index);
        for e in entries {
            let bank = if e.kind == "stream" { "-".to_string() } else { e.bank_name.clone() };
            let (tpqn, ntrk, events) = if e.kind == "stream" {
                ("-".to_string(), "-".to_string(), "-".to_string())
            } else {
                (e.tpqn.to_string(), e.ntrk.to_string(), e.events.len().to_string())
            };
            let _ = writeln!(out, "entry {} {} {} {bank} {tpqn} {ntrk} {events}", e.index, e.name, e.kind);
            if let Some(info) = archive.stream_info(e) {
                let _ = writeln!(out, "stream_info {} {} {} {} {}", e.index, info.codec_name(), info.channels, info.sample_rate, info.loop_flag);
            }
        }
        let mut banks = archive.sample_banks();
        banks.sort_by_key(|(key, _, _)| *key);
        for (key, display, bank) in banks {
            let mut ids: Vec<u16> = bank.samples.iter().map(|s| s.id).collect();
            ids.sort_unstable();
            let ids: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
            let _ = writeln!(out, "sample_bank {key} {display} samples={}", ids.join(","));
        }
        let mut presets = archive.presets();
        presets.sort_by_key(|(key, _, _)| *key);
        for (key, display, bank) in presets {
            let mut ids: Vec<u16> = bank.programs.iter().map(|p| p.id).collect();
            ids.sort_unstable();
            let ids: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
            let _ = writeln!(out, "preset {key} {display} programs={}", ids.join(","));
        }
        let mut display = archive.display.clone();
        display.sort();
        for (key, display) in &display {
            let _ = writeln!(out, "display {key} {display}");
        }
    }

    /// Writes the metadata of the ROM named in the environment to the output file named in the environment.
    #[test]
    #[ignore]
    fn metadata_dump() {
        let (Ok(rom), Ok(out_path)) = (std::env::var("DUALRIP_META_ROM"), std::env::var("DUALRIP_META_OUT")) else { return };
        let path = Path::new(&rom);
        let mut out = String::new();
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        if ext == "nds" {
            match find_sdats_in_rom(path) {
                Ok(sdats) => {
                    for found in &sdats {
                        let _ = writeln!(
                            out,
                            "sdat index={} size={} seqarcs={} sseqs={} strms={} banks={} swars={} program={}",
                            found.index,
                            found.size,
                            found.seqarcs,
                            found.sseqs,
                            found.strms,
                            found.banks,
                            found.swars,
                            u8::from(found.program.is_some())
                        );
                        sdat_lines(&mut out, &found.sdat().unwrap());
                    }
                }
                Err(_) => {
                    let archive = open_dse_rom(path).unwrap();
                    dse_lines(&mut out, &archive);
                }
            }
        } else {
            for archive in open_ctr_rom(path, None).unwrap() {
                ctr_lines(&mut out, &archive);
            }
        }
        std::fs::write(out_path, out).unwrap();
    }
}
