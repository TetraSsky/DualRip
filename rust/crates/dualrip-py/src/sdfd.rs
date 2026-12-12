//! SDFD sound data found in NDS ROMs, played by the ROM's own driver.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use dualrip_core::open;
use dualrip_core::sdfd::archive::SdfdArchive as Archive;

use crate::open_error;

/// One SDFD sound.
#[pyclass(module = "dualrip._core", frozen)]
pub struct SdfdSound {
    pub archive: Arc<Archive>,
    pub position: usize,
}

impl SdfdSound {
    /// Returns the core sound.
    pub fn sound(&self) -> &dualrip_core::sdfd::archive::SdfdSound {
        &self.archive.sounds[self.position]
    }
}

#[pymethods]
impl SdfdSound {
    #[getter]
    fn index(&self) -> usize {
        self.sound().index
    }

    #[getter]
    fn name(&self) -> String {
        self.sound().name()
    }

    /// Returns music, jingle or sfx.
    #[getter]
    fn kind(&self) -> &str {
        self.sound().kind
    }

    #[getter]
    fn block(&self) -> usize {
        self.sound().block
    }

    #[getter]
    fn id(&self) -> u32 {
        self.sound().id
    }

    #[getter]
    fn player(&self) -> u32 {
        self.sound().player
    }

    #[getter]
    fn volume(&self) -> u32 {
        self.sound().volume
    }

    /// Returns the banks a variant plays from, each (bank number, block holding it, bank in that block).
    fn banks(&self, variant: usize) -> Vec<(u8, usize, usize)> {
        self.archive.sound_banks(self.position, variant)
    }

    /// Returns what tells each variant apart, one label per variant.
    #[getter]
    fn variants(&self) -> Vec<String> {
        let sound = self.sound();
        (0..sound.variants.len()).map(|k| sound.variant_label(k)).collect()
    }
}

/// The SDFD sound data of a ROM.
#[pyclass(module = "dualrip._core", frozen)]
pub struct SdfdArchive {
    pub inner: Arc<Archive>,
    sounds: Py<PyList>,
    folders: Py<PyDict>,
}

#[pymethods]
impl SdfdArchive {
    #[getter]
    fn label(&self) -> &str {
        &self.inner.label
    }

    /// Returns every sound in index order.
    #[getter]
    fn sounds(&self, py: Python<'_>) -> Py<PyList> {
        self.sounds.clone_ref(py)
    }

    /// Returns each folder key, kind then block, to its sounds.
    #[getter]
    fn folders(&self, py: Python<'_>) -> Py<PyDict> {
        self.folders.clone_ref(py)
    }

    /// Returns (block number, sound count, bank count, instrument count) of every block.
    #[getter]
    fn blocks(&self) -> Vec<(usize, usize, usize, usize)> {
        self.inner.blocks.iter().map(|block| (block.index, block.sounds.len(), block.banks.len(), block.banks.iter().map(Vec::len).sum())).collect()
    }

    /// Returns the instruments of each bank of a block, each (kind, root note, sample offset or None, format, rate, looping).
    #[allow(clippy::type_complexity)]
    fn banks(&self, block: usize) -> Vec<Vec<(u32, u32, Option<usize>, Option<u32>, Option<u32>, bool)>> {
        let Some(found) = self.inner.blocks.iter().find(|candidate| candidate.index == block) else { return Vec::new() };
        let bytes = found.bytes(&self.inner.data);
        found
            .banks
            .iter()
            .map(|instruments| {
                instruments
                    .iter()
                    .map(|instrument| {
                        let sample = (instrument.kind == dualrip_core::sdfd::KIND_SAMPLE)
                            .then(|| dualrip_core::sdfd::sample(bytes, instrument.sample))
                            .flatten();
                        (
                            instrument.kind,
                            instrument.root,
                            sample.map(|found| found.offset),
                            sample.map(|found| found.format),
                            sample.map(|found| found.rate),
                            sample.is_some_and(|found| found.looping),
                        )
                    })
                    .collect()
            })
            .collect()
    }

    /// Returns the number of sounds of each kind.
    fn counts<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let dict = PyDict::new(py);
        for (kind, _) in dualrip_core::sdfd::archive::KINDS {
            dict.set_item(kind, self.inner.sounds.iter().filter(|sound| sound.kind == kind).count())?;
        }
        Ok(dict)
    }

    /// Returns the sound with this index.
    fn sound(&self, index: usize) -> PyResult<SdfdSound> {
        if index >= self.inner.sounds.len() {
            return Err(PyValueError::new_err(format!("no sound {index}")));
        }
        Ok(SdfdSound { archive: self.inner.clone(), position: index })
    }
}

/// Opens the SDFD sound data of an NDS ROM.
#[pyfunction]
fn open_sdfd_rom(py: Python<'_>, path: PathBuf) -> PyResult<SdfdArchive> {
    let archive = Arc::new(py.detach(|| open::open_sdfd_rom(&path)).map_err(open_error)?);
    let sounds = PyList::empty(py);
    for position in 0..archive.sounds.len() {
        sounds.append(SdfdSound { archive: archive.clone(), position })?;
    }
    let folders = PyDict::new(py);
    for (name, indices) in archive.folders() {
        let members = PyList::empty(py);
        for position in indices {
            members.append(SdfdSound { archive: archive.clone(), position })?;
        }
        folders.set_item(name, members)?;
    }
    Ok(SdfdArchive { inner: archive.clone(), sounds: sounds.unbind(), folders: folders.unbind() })
}

/// Registers the SDFD classes and functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SdfdSound>()?;
    m.add_class::<SdfdArchive>()?;
    m.add_function(wrap_pyfunction!(open_sdfd_rom, m)?)?;
    Ok(())
}
