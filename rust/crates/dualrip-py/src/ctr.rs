//! 3DS sound archives and their sounds.

use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Duration;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use dualrip_core::ctr::archive::{CtrArchive as CoreArchive, Sound};
use dualrip_core::ctr::sndtable::REQUEST_SOUND;
use dualrip_core::open;

use crate::{bytes, open_error, value_error};

/// One named sound of a 3DS archive.
#[pyclass(module = "dualrip._core", frozen)]
pub struct CtrSound {
    pub inner: Sound,
}

#[pymethods]
impl CtrSound {
    #[getter]
    fn index(&self) -> usize {
        self.inner.index
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    /// Returns sequence, wave or stream.
    #[getter]
    fn kind(&self) -> &str {
        self.inner.kind
    }

    #[getter]
    fn bank_ids(&self) -> Vec<u32> {
        self.inner.bank_ids.clone()
    }

    #[getter]
    fn volume(&self) -> Option<u8> {
        self.inner.volume
    }

    #[getter]
    fn start_offset(&self) -> u32 {
        self.inner.start_offset
    }

    #[getter]
    fn channel_prio(&self) -> u8 {
        self.inner.channel_prio
    }
}

/// A 3DS sound archive, or the loose streams of a ROM without one.
#[pyclass(module = "dualrip._core", frozen)]
pub struct CtrArchive {
    /// Renders and exports, which may run the game's driver for a long time.
    inner: Mutex<CoreArchive>,
    /// Metadata and stream reads, kept free while the other copy renders.
    reader: Mutex<CoreArchive>,
    sounds: Py<PyList>,
    folders: Py<PyDict>,
    folder_ids: Py<PyDict>,
}

impl CtrArchive {
    /// Wraps a core archive, building its sound lists once.
    fn wrap(py: Python<'_>, archive: CoreArchive) -> PyResult<CtrArchive> {
        let sounds = PyList::empty(py);
        for sound in &archive.sounds {
            sounds.append(CtrSound { inner: sound.clone() })?;
        }
        let folders = PyDict::new(py);
        let folder_ids = PyDict::new(py);
        for folder in &archive.folders {
            let members = PyList::empty(py);
            for sound in &folder.sounds {
                members.append(CtrSound { inner: sound.clone() })?;
            }
            folders.set_item(&folder.key, members)?;
            if let Some(id) = folder.folder_id {
                folder_ids.set_item(&folder.key, id)?;
            }
        }
        let reader = archive.reader();
        Ok(CtrArchive {
            inner: Mutex::new(archive),
            reader: Mutex::new(reader),
            sounds: sounds.unbind(),
            folders: folders.unbind(),
            folder_ids: folder_ids.unbind(),
        })
    }

    /// Locks the rendering copy, waiting without the GIL.
    pub fn render_lock(&self, py: Python<'_>) -> MutexGuard<'_, CoreArchive> {
        lock_released(py, &self.inner)
    }

    /// Locks the reading copy, waiting without the GIL.
    pub fn read_lock(&self, py: Python<'_>) -> MutexGuard<'_, CoreArchive> {
        lock_released(py, &self.reader)
    }

    /// Runs a render on the rendering copy without the GIL.
    pub fn with_render<R: Send>(&self, py: Python<'_>, f: impl FnOnce(&mut CoreArchive) -> R + Send) -> R {
        py.detach(|| f(&mut self.inner.lock().unwrap_or_else(|e| e.into_inner())))
    }
}

/// Locks a mutex, letting other threads take the GIL while it waits.
fn lock_released<'a, T>(py: Python<'_>, mutex: &'a Mutex<T>) -> MutexGuard<'a, T> {
    loop {
        match mutex.try_lock() {
            Ok(guard) => return guard,
            Err(TryLockError::Poisoned(e)) => return e.into_inner(),
            Err(TryLockError::WouldBlock) => py.detach(|| std::thread::sleep(Duration::from_millis(1))),
        }
    }
}

#[pymethods]
impl CtrArchive {
    #[getter]
    fn label(&self, py: Python<'_>) -> String {
        self.read_lock(py).label.clone()
    }

    /// Returns every named sound, in index order.
    #[getter]
    fn sounds(&self, py: Python<'_>) -> Py<PyList> {
        self.sounds.clone_ref(py)
    }

    /// Returns the folder key to its sounds, sorted by name in archive order.
    #[getter]
    fn folders(&self, py: Python<'_>) -> Py<PyDict> {
        self.folders.clone_ref(py)
    }

    /// Returns the folder key to the sound set it holds, for grouped folders.
    #[getter]
    fn folder_ids(&self, py: Python<'_>) -> Py<PyDict> {
        self.folder_ids.clone_ref(py)
    }

    /// Returns the bank entries as (file id, name).
    #[getter]
    fn banks(&self, py: Python<'_>) -> Vec<(u32, String)> {
        self.read_lock(py).banks.clone()
    }

    /// Returns the wave archive file ids.
    #[getter]
    fn wars(&self, py: Python<'_>) -> Vec<u32> {
        self.read_lock(py).wars.clone()
    }

    /// Returns whether the sounds come from a CSAR, false for loose streams.
    #[getter]
    fn has_csar(&self, py: Python<'_>) -> bool {
        self.read_lock(py).csar.is_some()
    }

    /// Returns the number of sounds of each kind label.
    fn counts(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let counts = self.read_lock(py).counts();
        let dict = PyDict::new(py);
        dict.set_item("seq", counts.seq)?;
        dict.set_item("wsd", counts.wsd)?;
        dict.set_item("strm", counts.strm)?;
        dict.set_item("req", counts.req)?;
        dict.set_item("evt", counts.evt)?;
        dict.set_item("wem", counts.wem)?;
        Ok(dict.unbind())
    }

    /// Returns the sound with this index.
    fn sound(&self, py: Python<'_>, index: usize) -> PyResult<CtrSound> {
        let reader = self.read_lock(py);
        reader.sound(index).map(|sound| CtrSound { inner: sound.clone() }).ok_or_else(|| PyValueError::new_err(format!("no sound {index}")))
    }

    /// Returns seq, wsd, strm or req.
    fn kind_label(&self, sound: &CtrSound) -> &'static str {
        sound.inner.kind_label()
    }

    /// Returns the number of stereo layers of a stream.
    fn stream_layers(&self, py: Python<'_>, sound: &CtrSound) -> PyResult<usize> {
        let reader = self.read_lock(py);
        py.detach(|| reader.stream_layers(&sound.inner)).map_err(value_error)
    }

    /// Returns the file formats of a folder's streams, BCSTM or MCA.
    fn folder_format(&self, py: Python<'_>, key: &str) -> String {
        self.read_lock(py).folder_format(key)
    }

    /// Returns the game path of a table folder, empty for other folders.
    fn folder_path(&self, py: Python<'_>, key: &str) -> String {
        self.read_lock(py).folder_paths.get(key).cloned().unwrap_or_default()
    }

    /// Returns the SREQ tables as (path, sound request count, [(bank path, bank number or None)]).
    #[getter]
    #[allow(clippy::type_complexity)]
    fn request_tables(&self, py: Python<'_>) -> Vec<(String, usize, Vec<(String, Option<usize>)>)> {
        let reader = self.read_lock(py);
        reader
            .request_tables
            .iter()
            .zip(&reader.request_banks)
            .map(|((path, table), numbers)| {
                let sounds = table.requests.iter().filter(|request| request.kind == REQUEST_SOUND).count();
                let banks = table.banks.iter().zip(numbers).map(|(bank, number)| (bank.replace('\\', "/"), *number)).collect();
                (path.replace('\\', "/"), sounds, banks)
            })
            .collect()
    }

    /// Returns the SNDB banks by number as (path, programs, regions, distinct waves).
    #[getter]
    fn sound_banks(&self, py: Python<'_>) -> Vec<(String, usize, usize, usize)> {
        self.read_lock(py)
            .sound_banks
            .iter()
            .map(|(path, bank)| {
                let mut waves = bank.waves();
                waves.sort();
                waves.dedup();
                (path.replace('\\', "/"), bank.programs.len(), bank.regions.len(), waves.len())
            })
            .collect()
    }

    /// Returns (request id, program, key, bank number or None, draw total, draws) of a request, each draw its [(wave sound index or None, wave name, weight)].
    #[allow(clippy::type_complexity)]
    fn request_info(&self, py: Python<'_>, sound: &CtrSound) -> Option<(u16, u16, u8, Option<usize>, u32, Vec<Vec<(Option<usize>, String, u8)>>)> {
        let reader = self.read_lock(py);
        let (request, bank) = reader.request_of(&sound.inner)?;
        let (draws, total) = match reader.request_regions(&sound.inner) {
            Some((number, variants)) => {
                let wave_bank = &reader.sound_banks[number].1;
                let total = wave_bank.program(request.program).map_or(0, |program| program.draw_total);
                let draws = variants
                    .iter()
                    .map(|regions| {
                        regions
                            .iter()
                            .map(|&index| {
                                let region = &wave_bank.regions[index];
                                let wave = reader.region_wave(number, index).map(|wave| wave.index);
                                let name = region.wave.rsplit(['/', '\\']).next().unwrap_or_default().to_string();
                                (wave, name, region.weight)
                            })
                            .collect()
                    })
                    .collect();
                (draws, total)
            }
            None => (Vec::new(), 0),
        };
        Some((request.id, request.program, request.key, bank, total, draws))
    }

    /// Returns (event id, actions, variant labels) of a Wwise event, each action (name, target id, target kind, delay in ms), each label what its variant chooses.
    #[allow(clippy::type_complexity)]
    fn event_info(&self, py: Python<'_>, sound: &CtrSound) -> Option<(u32, Vec<(String, u32, String, f64)>, Vec<String>)> {
        let reader = self.read_lock(py);
        let set = reader.wwise.as_ref()?;
        let Some(dualrip_core::ctr::archive::WwiseItem::Event(event)) = sound.inner.wwise else { return None };
        let actions =
            set.project.describe(event).into_iter().map(|(name, target, kind, delay)| (name.to_string(), target, kind.to_string(), delay)).collect();
        let labels = (0..set.project.variants(event)).map(|variant| set.project.variant_label(event, variant)).collect();
        Some((event, actions, labels))
    }

    /// Returns the number of draws of a request or variants of an event, one when it has none.
    fn request_variants(&self, py: Python<'_>, sound: &CtrSound) -> usize {
        self.read_lock(py).request_variants(&sound.inner)
    }

    /// Returns the folder of a loose stream, or of a wave inside its ARC container.
    fn stream_dir(&self, py: Python<'_>, index: usize) -> String {
        self.read_lock(py).stream_dir(index)
    }

    /// Returns (codec, channels, rate) of a stream, None when it cannot be read.
    fn stream_format(&self, py: Python<'_>, sound: &CtrSound) -> Option<(String, u8, u32)> {
        let reader = self.read_lock(py);
        py.detach(|| reader.stream_format(&sound.inner)).map(|format| (format.codec, format.channels, format.sample_rate))
    }

    /// Returns the header of a stream.
    fn stream_info(&self, py: Python<'_>, sound: &CtrSound) -> PyResult<CtrStreamInfo> {
        let reader = self.read_lock(py);
        let info = py.detach(|| reader.stream_info(&sound.inner)).map_err(value_error)?;
        Ok(CtrStreamInfo {
            sample_rate: info.sample_rate,
            sample_count: info.sample_count,
            loop_start: info.loop_start,
            loop_flag: info.loop_flag != 0,
        })
    }

    /// Returns the wave count of a wave archive.
    fn war_wave_count(&self, py: Python<'_>, index: usize) -> PyResult<usize> {
        self.read_lock(py).war_wave_count(index).map_err(value_error)
    }

    /// Returns the wave archive indices a bank uses.
    fn bank_wave_archives(&self, py: Python<'_>, index: usize) -> PyResult<Vec<u32>> {
        self.read_lock(py).bank_wave_archives(index).map_err(value_error)
    }

    /// Returns the CSAR name of a bank.
    fn bank_name(&self, py: Python<'_>, id: usize) -> Option<String> {
        self.read_lock(py).bank_name(id).map(String::from)
    }

    /// Returns how many of the sequences hold only the terminator.
    fn count_unused(&self, py: Python<'_>, members: Vec<PyRef<'_, CtrSound>>) -> usize {
        let sounds: Vec<Sound> = members.iter().map(|sound| sound.inner.clone()).collect();
        let reader = self.read_lock(py);
        py.detach(|| reader.count_unused(&sounds))
    }

    /// Sets the per-group variant to prefer by name, an empty name clears it.
    fn set_prefer_group(&self, py: Python<'_>, name: &str) {
        self.render_lock(py).set_prefer_group(name);
        self.read_lock(py).set_prefer_group(name);
    }

    /// Returns whether the game's own driver may render the sequences.
    fn may_use_driver(&self, py: Python<'_>) -> bool {
        self.read_lock(py).may_use_driver()
    }

    /// Returns the event blob of a sequence.
    fn sequence_blob(&self, py: Python<'_>, sound: &CtrSound) -> PyResult<Py<PyAny>> {
        let blob = self.read_lock(py).sequence_blob(&sound.inner).map_err(value_error)?;
        Ok(bytes(py, &blob))
    }
}

impl CtrArchive {
    /// Returns what a live renderer of one sequence needs from the archive.
    pub fn live_inputs(&self, py: Python<'_>, sound: &Sound) -> PyResult<(Vec<u8>, Option<dualrip_core::ctr::archive::SoundBank>)> {
        let reader = self.read_lock(py);
        let blob = reader.sequence_blob(sound).map_err(value_error)?;
        Ok((blob, reader.sequence_lookup(sound)))
    }
}

/// Rate, length and loop of a 3DS stream.
#[pyclass(module = "dualrip._core", frozen, get_all)]
pub struct CtrStreamInfo {
    pub sample_rate: u32,
    pub sample_count: u32,
    pub loop_start: u32,
    pub loop_flag: bool,
}

/// Opens every sound archive of a 3DS ROM.
#[pyfunction]
#[pyo3(signature = (path, boot9=None))]
fn open_ctr_rom(py: Python<'_>, path: PathBuf, boot9: Option<PathBuf>) -> PyResult<Vec<Py<CtrArchive>>> {
    let archives = py.detach(|| open::open_ctr_rom(&path, boot9.as_deref())).map_err(open_error)?;
    archives.into_iter().map(|archive| Py::new(py, CtrArchive::wrap(py, archive)?)).collect()
}

/// Opens a loose .bcsar file.
#[pyfunction]
fn open_bcsar(py: Python<'_>, path: PathBuf) -> PyResult<CtrArchive> {
    let archive = py.detach(|| open::open_bcsar(&path)).map_err(open_error)?;
    CtrArchive::wrap(py, archive)
}

/// Registers the 3DS classes and functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CtrSound>()?;
    m.add_class::<CtrArchive>()?;
    m.add_class::<CtrStreamInfo>()?;
    m.add_function(wrap_pyfunction!(open_ctr_rom, m)?)?;
    m.add_function(wrap_pyfunction!(open_bcsar, m)?)?;
    Ok(())
}
