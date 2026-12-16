//! DSE sound sets found in NDS ROMs.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use dualrip_core::dse::archive::Archive;
use dualrip_core::open;

use crate::open_error;

/// One playable DSE sound.
#[pyclass(module = "dualrip._core", frozen)]
pub struct DseEntry {
    pub archive: Arc<Archive>,
    pub position: usize,
}

impl DseEntry {
    /// Returns the core entry.
    pub fn entry(&self) -> &dualrip_core::dse::archive::Entry {
        &self.archive.entries[self.position]
    }
}

#[pymethods]
impl DseEntry {
    #[getter]
    fn index(&self) -> usize {
        self.entry().index
    }

    #[getter]
    fn name(&self) -> &str {
        &self.entry().name
    }

    /// Returns seq, sfx or stream.
    #[getter]
    fn kind(&self) -> &str {
        self.entry().kind
    }

    #[getter]
    fn bank_name(&self) -> &str {
        &self.entry().bank_name
    }

    /// Whether the sequence holds no event at all.
    #[getter]
    fn unused(&self) -> bool {
        let entry = self.entry();
        entry.stream.is_none() && entry.events.is_empty()
    }

    /// Returns the numbers of the tracks that play a note, in order.
    #[getter]
    fn tracks(&self) -> Vec<u16> {
        let mut found: Vec<u16> = self
            .entry()
            .events
            .iter()
            .filter_map(|event| match event {
                dualrip_core::dse::smdl::Event::On { track, .. } => Some(u16::from(*track)),
                _ => None,
            })
            .collect();
        found.sort_unstable();
        found.dedup();
        found
    }

    /// Returns the header of a stream, None for other kinds.
    #[getter]
    fn info(&self) -> Option<DseStreamInfo> {
        self.archive.stream_info(self.entry()).map(|info| DseStreamInfo {
            codec_name: info.codec_name(),
            channels: info.channels,
            sample_rate: info.sample_rate,
        })
    }
}

/// Codec, channel count and rate of a DSE stream.
#[pyclass(module = "dualrip._core", frozen, get_all)]
pub struct DseStreamInfo {
    pub codec_name: String,
    pub channels: u8,
    pub sample_rate: u32,
}

/// Every DSE sound of a ROM with the banks they use.
#[pyclass(module = "dualrip._core", frozen)]
pub struct DseArchive {
    pub inner: Arc<Archive>,
    sounds: Py<PyList>,
    folders: Py<PyDict>,
}

#[pymethods]
impl DseArchive {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    /// Returns the number of sequences whose banks were not found.
    #[getter]
    fn unresolved(&self) -> usize {
        self.inner.unresolved
    }

    /// Returns every sound in index order.
    #[getter]
    fn sounds(&self, py: Python<'_>) -> Py<PyList> {
        self.sounds.clone_ref(py)
    }

    /// Returns the folder name to its sounds, sorted by name, for SEQ, SFX and STRM.
    #[getter]
    fn folders(&self, py: Python<'_>) -> Py<PyDict> {
        self.folders.clone_ref(py)
    }

    /// Returns the sample count of every sample bank, by member key.
    #[getter]
    fn sample_banks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (key, _display, bank) in self.inner.sample_banks() {
            dict.set_item(key, bank.samples.len())?;
        }
        Ok(dict)
    }

    /// Returns the program count of every preset bank, by member key.
    #[getter]
    fn presets<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (key, _display, bank) in self.inner.presets() {
            dict.set_item(key, bank.programs.len())?;
        }
        Ok(dict)
    }

    /// Returns the member key of every bank, presets and sample banks alike, by bank index.
    #[getter]
    fn bank_keys(&self) -> Vec<String> {
        self.inner.bank_keys.clone()
    }

    /// Returns the display name of every member, by member key.
    #[getter]
    fn display<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (key, name) in &self.inner.display {
            dict.set_item(key, name)?;
        }
        Ok(dict)
    }

    /// Returns the number of sounds of each kind.
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let counts = self.inner.counts();
        let dict = PyDict::new(py);
        dict.set_item("seq", counts.seq)?;
        dict.set_item("sfx", counts.sfx)?;
        dict.set_item("stream", counts.stream)?;
        Ok(dict)
    }

    /// Returns the sound with this index.
    fn sound(&self, index: usize) -> PyResult<DseEntry> {
        let position =
            self.inner.entries.iter().position(|entry| entry.index == index).ok_or_else(|| PyValueError::new_err(format!("no sound {index}")))?;
        Ok(DseEntry { archive: self.inner.clone(), position })
    }
}

/// Opens the DSE audio embedded in an NDS ROM.
#[pyfunction]
fn open_dse_rom(py: Python<'_>, path: PathBuf) -> PyResult<DseArchive> {
    let archive = Arc::new(py.detach(|| open::open_dse_rom(&path)).map_err(open_error)?);
    let entry = |position: usize| DseEntry { archive: archive.clone(), position };
    let sounds = PyList::empty(py);
    for position in 0..archive.entries.len() {
        sounds.append(entry(position))?;
    }
    let folders = PyDict::new(py);
    for (name, indices) in archive.folders() {
        let members = PyList::empty(py);
        for index in indices {
            if let Some(position) = archive.entries.iter().position(|e| e.index == index) {
                members.append(entry(position))?;
            }
        }
        folders.set_item(name, members)?;
    }
    Ok(DseArchive { inner: archive.clone(), sounds: sounds.unbind(), folders: folders.unbind() })
}

/// Registers the DSE classes and functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DseEntry>()?;
    m.add_class::<DseStreamInfo>()?;
    m.add_class::<DseArchive>()?;
    m.add_function(wrap_pyfunction!(open_dse_rom, m)?)?;
    Ok(())
}
