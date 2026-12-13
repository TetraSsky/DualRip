//! Sample bank files found in NDS ROMs, looped where the game's engine loops them.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use dualrip_core::open;
use dualrip_core::sbin::archive::{SbinArchive as Archive, SbinFile};
use dualrip_core::sbin::Entry;

use crate::open_error;

/// One sample of a bank file.
#[pyclass(module = "dualrip._core", frozen)]
pub struct SbinEntry {
    pub archive: Arc<Archive>,
    pub file: usize,
    pub position: usize,
}

impl SbinEntry {
    /// Returns the core file holding the sample.
    fn bank(&self) -> &SbinFile {
        &self.archive.files[self.file]
    }

    /// Returns the core header of the sample.
    fn header(&self) -> &Entry {
        &self.bank().entries[self.position]
    }
}

#[pymethods]
impl SbinEntry {
    /// Returns the index of the sample in its file.
    #[getter]
    fn index(&self) -> usize {
        self.position
    }

    /// Returns the position of its file in the archive.
    #[getter]
    fn file(&self) -> usize {
        self.file
    }

    /// Returns the name of its file.
    #[getter]
    fn file_name(&self) -> String {
        self.bank().name.clone()
    }

    #[getter]
    fn name(&self) -> String {
        self.bank().entry_name(self.position)
    }

    #[getter]
    fn codec(&self) -> &'static str {
        self.header().codec.name()
    }

    #[getter]
    fn rate(&self) -> u32 {
        self.header().rate
    }

    /// Returns the volume, clamped to 127 like the engine does.
    #[getter]
    fn volume(&self) -> u16 {
        self.header().volume.min(127)
    }

    #[getter]
    fn priority(&self) -> u8 {
        self.header().priority
    }

    /// Returns the bytes of sample data.
    #[getter]
    fn size(&self) -> usize {
        self.header().size
    }

    /// Returns true when the game's engine plays the sample looping.
    #[getter]
    fn looping(&self) -> bool {
        self.bank().loops.contains(&self.position)
    }

    /// Returns true when the engine streams its file rather than loading it.
    #[getter]
    fn streamed(&self) -> bool {
        self.bank().streamed
    }
}

/// The sample bank files of a ROM.
#[pyclass(module = "dualrip._core", frozen)]
pub struct SbinArchive {
    pub inner: Arc<Archive>,
    sounds: Py<PyList>,
    folders: Py<PyDict>,
}

#[pymethods]
impl SbinArchive {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    /// Returns (name, ROM path, streamed, sample count) of every bank file.
    #[getter]
    fn files(&self) -> Vec<(String, String, bool, usize)> {
        self.inner.files.iter().map(|file| (file.name.clone(), file.path.clone(), file.streamed, file.entries.len())).collect()
    }

    /// Returns every sample, file by file.
    #[getter]
    fn sounds(&self, py: Python<'_>) -> Py<PyList> {
        self.sounds.clone_ref(py)
    }

    /// Returns each file name to its samples.
    #[getter]
    fn folders(&self, py: Python<'_>) -> Py<PyDict> {
        self.folders.clone_ref(py)
    }

    /// Returns the position of the file with this name.
    fn file_index(&self, name: &str) -> PyResult<usize> {
        self.inner.files.iter().position(|file| file.name == name).ok_or_else(|| PyValueError::new_err(format!("no file {name}")))
    }
}

/// Opens the sample bank files of an NDS ROM.
#[pyfunction]
fn open_sbin_rom(py: Python<'_>, path: PathBuf) -> PyResult<SbinArchive> {
    let archive = Arc::new(py.detach(|| open::open_sbin_rom(&path)).map_err(open_error)?);
    let sounds = PyList::empty(py);
    let folders = PyDict::new(py);
    for (file, bank) in archive.files.iter().enumerate() {
        let members = PyList::empty(py);
        for position in 0..bank.entries.len() {
            sounds.append(SbinEntry { archive: archive.clone(), file, position })?;
            members.append(SbinEntry { archive: archive.clone(), file, position })?;
        }
        folders.set_item(&bank.name, members)?;
    }
    Ok(SbinArchive { inner: archive, sounds: sounds.unbind(), folders: folders.unbind() })
}

/// Registers the sample bank classes and functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SbinEntry>()?;
    m.add_class::<SbinArchive>()?;
    m.add_function(wrap_pyfunction!(open_sbin_rom, m)?)?;
    Ok(())
}
