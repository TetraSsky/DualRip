//! Live renderers for the preview: step, fast forward and snapshots taken by copy.

use std::sync::{Arc, Mutex, MutexGuard};

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyByteArray;

use dualrip_core::channels::{Channels, Unit};
use dualrip_core::ctr::render::LiveRenderer as CtrLive;
use dualrip_core::dse::synth::LiveRenderer as DseLive;
use dualrip_core::export::{self, SequenceRenderer};

use crate::ctr::{CtrArchive, CtrSound};
use crate::dse::DseEntry;
use crate::sdat::{SdatFile, SeqEntry};
use crate::stereo_array;

/// Locks a renderer, a poisoned lock keeping its state.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

/// Returns a step result as an int16 (frames, 2) array, or None.
fn block(py: Python<'_>, out: Option<Vec<i16>>) -> PyResult<Option<Py<PyAny>>> {
    out.map(|samples| stereo_array(py, &samples)).transpose()
}

/// Returns the channel view of a unit name and the muted flags, None for no unit.
pub fn view(unit: Option<&str>, muted: Vec<bool>) -> Option<Channels> {
    unit.map(|name| Channels::new(Unit::parse(name), muted))
}

/// Taps of the last block of a channel view: an int16 (channels, frames) array and each channel's (track, program), -1 when unknown.
type Taps = (Py<PyAny>, Vec<(i32, i32)>);

/// Returns the taps of a channel view, None without a view.
pub fn taps(py: Python<'_>, view: Option<&Channels>) -> PyResult<Option<Taps>> {
    let Some(view) = view else { return Ok(None) };
    Ok(Some((channels_array(py, &view.taps)?, view.owners.iter().map(|o| (o.track, o.program)).collect())))
}

/// Returns per channel samples of equal length as an int16 (channels, samples) array.
pub fn channels_array(py: Python<'_>, taps: &[Vec<i16>]) -> PyResult<Py<PyAny>> {
    let frames = taps.first().map_or(0, Vec::len);
    let bytes: Vec<u8> = taps.iter().flat_map(|tap| tap.iter().flat_map(|v| v.to_le_bytes())).collect();
    let numpy = py.import("numpy")?;
    let flat = numpy.call_method1("frombuffer", (PyByteArray::new(py, &bytes), numpy.getattr("int16")?))?;
    Ok(flat.call_method1("reshape", (taps.len(), frames))?.unbind())
}

/// Renderer of one SDAT sequence, by the ROM's driver or by the engine.
#[pyclass(module = "dualrip._core", frozen)]
pub struct SdatRenderer {
    inner: Mutex<SequenceRenderer>,
}

#[pymethods]
impl SdatRenderer {
    /// Advances one block, returning its frames when produce is set and the block has any.
    #[pyo3(signature = (produce=false))]
    fn step(&self, py: Python<'_>, produce: bool) -> PyResult<Option<Py<PyAny>>> {
        let out = py.detach(|| lock(&self.inner).step(produce)).map_err(PyRuntimeError::new_err)?;
        block(py, out)
    }

    /// Returns the frame reached after rendering without output up to the target.
    fn fast_forward_to(&self, py: Python<'_>, target: i64) -> PyResult<i64> {
        py.detach(|| lock(&self.inner).fast_forward_to(target)).map_err(PyRuntimeError::new_err)
    }

    /// Sets the channel view of the mix: "voices" or "tracks" with the muted channels by number, None for the plain mix.
    #[pyo3(signature = (unit=None, muted=Vec::new()))]
    fn set_channels(&self, unit: Option<&str>, muted: Vec<bool>) {
        lock(&self.inner).set_channels(view(unit, muted));
    }

    /// Returns the taps of the last produced block, None without a channel view.
    #[getter]
    fn taps(&self, py: Python<'_>) -> PyResult<Option<Taps>> {
        taps(py, lock(&self.inner).channels())
    }

    /// Returns an independent copy at the same position.
    fn snapshot(&self) -> SdatRenderer {
        SdatRenderer { inner: Mutex::new(lock(&self.inner).clone()) }
    }

    #[getter]
    fn emitted(&self) -> i64 {
        lock(&self.inner).emitted()
    }

    #[getter]
    fn finished(&self) -> bool {
        lock(&self.inner).finished()
    }

    #[getter]
    fn cut(&self) -> Option<i64> {
        lock(&self.inner).cut()
    }

    #[getter]
    fn audible(&self) -> bool {
        lock(&self.inner).audible()
    }

    #[getter]
    fn loop_marks(&self) -> Option<(i64, i64)> {
        lock(&self.inner).loop_marks()
    }

    #[getter]
    fn loop_detected(&self) -> bool {
        lock(&self.inner).loop_detected()
    }

    /// Whether the ROM's own driver renders the sequence.
    #[getter]
    fn uses_driver(&self) -> bool {
        lock(&self.inner).uses_driver()
    }
}

/// Returns the single program choice of an entry, None when the program is fixed.
#[pyfunction]
fn preview_variables(sdat: &SdatFile, blob: &[u8], entry: &SeqEntry, bank_id: usize) -> Option<(u8, i16)> {
    export::preview_variables(&sdat.inner, blob, &entry.core(), bank_id)
}

/// Returns the live renderer of one SDAT entry with its bank and variables chosen.
#[pyfunction]
#[pyo3(signature = (sdat, blob, entry, bank_id, rate, variables=None, variant=None))]
#[allow(clippy::too_many_arguments)]
fn sequence_renderer(
    py: Python<'_>,
    sdat: &SdatFile,
    blob: &[u8],
    entry: &SeqEntry,
    bank_id: usize,
    rate: f64,
    variables: Option<(u8, i16)>,
    variant: Option<usize>,
) -> PyResult<SdatRenderer> {
    let core = entry.core();
    let vars: Vec<(u8, i16)> = variables.into_iter().collect();
    let forced = crate::sdat::forced_draws(blob, &core, variant);
    let renderer = py.detach(|| export::sequence_renderer(&sdat.inner, blob, &core, bank_id, rate, &vars, &forced)).map_err(PyValueError::new_err)?;
    Ok(SdatRenderer { inner: Mutex::new(renderer) })
}

/// Renderer of one 3DS sequence by the engine.
#[pyclass(module = "dualrip._core", frozen)]
pub struct CtrRenderer {
    inner: Mutex<CtrLive>,
}

#[pymethods]
impl CtrRenderer {
    /// Starts the engine on one sequence of an archive.
    #[new]
    fn new(py: Python<'_>, archive: &CtrArchive, sound: &CtrSound, rate: f64) -> PyResult<CtrRenderer> {
        let (blob, lookup) = archive.live_inputs(py, &sound.inner)?;
        let bank = lookup.ok_or_else(|| PyValueError::new_err("archive has no sound context"))?;
        let priority = if sound.inner.channel_prio == 0 { 64 } else { sound.inner.channel_prio };
        let volume = i32::from(sound.inner.volume.unwrap_or(127));
        let renderer = CtrLive::new(blob, Arc::new(bank), sound.inner.start_offset as usize, rate, i32::from(priority), 2.0, 2, volume);
        Ok(CtrRenderer { inner: Mutex::new(renderer) })
    }

    /// Advances one block, returning its frames when produce is set and the block has any.
    #[pyo3(signature = (produce=false))]
    fn step(&self, py: Python<'_>, produce: bool) -> PyResult<Option<Py<PyAny>>> {
        let out = py.detach(|| lock(&self.inner).step(produce));
        block(py, out)
    }

    /// Returns the frame reached after rendering without output up to the target.
    fn fast_forward_to(&self, py: Python<'_>, target: i64) -> i64 {
        py.detach(|| lock(&self.inner).fast_forward_to(target))
    }

    /// Sets the channel view of the mix: "voices" or "tracks" with the muted channels by number, None for the plain mix.
    #[pyo3(signature = (unit=None, muted=Vec::new()))]
    fn set_channels(&self, unit: Option<&str>, muted: Vec<bool>) {
        lock(&self.inner).ply.channels = view(unit, muted);
    }

    /// Returns the taps of the last produced block, None without a channel view.
    #[getter]
    fn taps(&self, py: Python<'_>) -> PyResult<Option<Taps>> {
        taps(py, lock(&self.inner).ply.channels.as_ref())
    }

    /// Returns an independent copy at the same position.
    fn snapshot(&self) -> CtrRenderer {
        CtrRenderer { inner: Mutex::new(lock(&self.inner).clone()) }
    }

    #[getter]
    fn emitted(&self) -> i64 {
        lock(&self.inner).emitted
    }

    #[getter]
    fn finished(&self) -> bool {
        lock(&self.inner).finished
    }

    #[getter]
    fn audible(&self) -> bool {
        lock(&self.inner).audible
    }

    #[getter]
    fn loop_marks(&self) -> Option<(i64, i64)> {
        lock(&self.inner).loop_marks()
    }

    #[getter]
    fn loop_detected(&self) -> bool {
        lock(&self.inner).loop_detected()
    }
}

/// Renderer of one DSE sequence.
#[pyclass(module = "dualrip._core", frozen)]
pub struct DseRenderer {
    inner: Mutex<DseLive>,
}

#[pymethods]
impl DseRenderer {
    /// Starts the synth on one sequence at the output rate.
    #[new]
    fn new(entry: &DseEntry, rate: u32) -> DseRenderer {
        let archive = &entry.archive;
        let e = entry.entry();
        let renderer = DseLive::new(e.events.clone(), e.tpqn, e.ntrk, archive.banks[e.preset].clone(), archive.banks[e.bank].clone(), rate, 0.7);
        DseRenderer { inner: Mutex::new(renderer) }
    }

    /// Advances one block, returning its frames when produce is set and the block has any.
    #[pyo3(signature = (produce=false))]
    fn step(&self, py: Python<'_>, produce: bool) -> PyResult<Option<Py<PyAny>>> {
        let out = py.detach(|| lock(&self.inner).step(produce));
        block(py, out)
    }

    /// Returns the frame reached after rendering without output up to the target.
    fn fast_forward_to(&self, py: Python<'_>, target: i64) -> i64 {
        py.detach(|| lock(&self.inner).fast_forward_to(target))
    }

    /// Sets the channel view of the mix: "voices" or "tracks" with the muted channels by number, None for the plain mix.
    #[pyo3(signature = (unit=None, muted=Vec::new()))]
    fn set_channels(&self, unit: Option<&str>, muted: Vec<bool>) {
        lock(&self.inner).channels = view(unit, muted);
    }

    /// Returns the taps of the last produced block, None without a channel view.
    #[getter]
    fn taps(&self, py: Python<'_>) -> PyResult<Option<Taps>> {
        taps(py, lock(&self.inner).channels.as_ref())
    }

    /// Returns an independent copy at the same position.
    fn snapshot(&self) -> DseRenderer {
        DseRenderer { inner: Mutex::new(lock(&self.inner).clone()) }
    }

    #[getter]
    fn emitted(&self) -> i64 {
        lock(&self.inner).emitted
    }

    #[getter]
    fn finished(&self) -> bool {
        lock(&self.inner).finished
    }
}

/// Registers the renderer classes and functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SdatRenderer>()?;
    m.add_class::<CtrRenderer>()?;
    m.add_class::<DseRenderer>()?;
    m.add_function(wrap_pyfunction!(preview_variables, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_renderer, m)?)?;
    Ok(())
}
