//! One-shot renders and batch exports, with progress and cancel callbacks.

use std::collections::{BTreeSet, HashMap};
use std::io;
use std::path::PathBuf;

use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use dualrip_core::channels::{Channels, Unit};
use dualrip_core::convert::AudioFormat;
use dualrip_core::ctr::archive::{CtrArchive as CoreCtrArchive, StreamMode};
use dualrip_core::export::{self, RenderResult as CoreResult, Summary};

use crate::ctr::{CtrArchive, CtrSound};
use crate::dse::{DseArchive, DseEntry};
use crate::live::channels_array;
use crate::sbin::SbinArchive;
use crate::sdat::{BankResolver, SdatFile, SeqArc, SeqEntry};
use crate::sdfd::{SdfdArchive, SdfdSound};
use crate::stereo_array;

/// Stop flag shared with a render in progress.
#[pyclass(module = "dualrip._core", frozen)]
pub struct CancelToken {
    flag: std::sync::Arc<dualrip_core::cancel::Cancel>,
}

#[pymethods]
impl CancelToken {
    #[new]
    fn new() -> CancelToken {
        CancelToken { flag: std::sync::Arc::new(dualrip_core::cancel::Cancel::new()) }
    }

    fn cancel(&self) {
        self.flag.set();
    }

    fn is_set(&self) -> bool {
        self.flag.is_set()
    }
}

/// Outcome of one rendered sound, with its audio when kept.
#[pyclass(module = "dualrip._core", get_all, set_all)]
pub struct RenderResult {
    pub index: usize,
    pub name: String,
    /// Status: ok, loop, empty, null or error.
    pub status: String,
    pub bank_label: String,
    pub duration: f64,
    pub loop_start: Option<f64>,
    pub loop_end: Option<f64>,
    /// Audio as an int16 (frames, 2) array, None when not kept.
    pub audio: Option<Py<PyAny>>,
    pub error: String,
    /// Rate of a sound at its native rate, None when it is the one requested.
    pub rate: Option<u32>,
    pub reason: String,
    pub variant: String,
    /// Kept samples of each channel as an int16 (channels, kept) array, one in every taps_step frames, None without a channel view.
    pub taps: Option<Py<PyAny>>,
    pub taps_step: usize,
    /// Track and program of each channel, -1 when unknown.
    pub owners: Vec<(i32, i32)>,
}

#[pymethods]
impl RenderResult {
    #[new]
    #[pyo3(signature = (
        index, name, status, bank_label=String::new(), duration=0.0, loop_start=None, loop_end=None, audio=None, error=String::new(), rate=None,
        reason=String::new()
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        index: usize,
        name: String,
        status: String,
        bank_label: String,
        duration: f64,
        loop_start: Option<f64>,
        loop_end: Option<f64>,
        audio: Option<Py<PyAny>>,
        error: String,
        rate: Option<u32>,
        reason: String,
    ) -> RenderResult {
        RenderResult {
            index,
            name,
            status,
            bank_label,
            duration,
            loop_start,
            loop_end,
            audio,
            error,
            rate,
            reason,
            variant: String::new(),
            taps: None,
            taps_step: 1,
            owners: Vec::new(),
        }
    }
}

/// Returns the Python result of a core render, its audio as an array when kept.
fn result(py: Python<'_>, res: CoreResult) -> PyResult<RenderResult> {
    let audio = res.audio.as_deref().map(|samples| stereo_array(py, samples)).transpose()?;
    let taps = res.taps.as_ref().map(|recorded| channels_array(py, &recorded.taps)).transpose()?;
    let (taps_step, owners) = res.taps.as_ref().map_or((1, Vec::new()), |r| (r.step, r.owners.iter().map(|o| (o.track, o.program)).collect()));
    Ok(RenderResult {
        index: res.index,
        name: res.name,
        status: res.status.to_string(),
        bank_label: res.bank_label,
        duration: res.duration,
        loop_start: res.loop_start,
        loop_end: res.loop_end,
        audio,
        error: res.error,
        rate: res.rate,
        reason: res.reason,
        variant: res.variant,
        taps,
        taps_step,
        owners,
    })
}

/// Returns the muted flags of a channel view given as (unit, muted), None without one.
fn muted_of(channels: &Option<(String, Vec<bool>)>) -> Option<Vec<bool>> {
    channels.as_ref().map(|(_, muted)| muted.clone())
}

/// Python callbacks of one batch, the first error they raise kept for the caller.
struct Callbacks {
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
    failure: Option<PyErr>,
}

impl Callbacks {
    /// Returns the callbacks of one batch with no failure recorded.
    fn new(progress: Option<Py<PyAny>>, should_cancel: Option<Py<PyAny>>) -> Callbacks {
        Callbacks { progress, should_cancel, failure: None }
    }

    /// Reports one result to the progress callback, without its audio.
    fn report(&mut self, done: usize, total: usize, res: &CoreResult) {
        let Some(progress) = &self.progress else { return };
        if self.failure.is_some() {
            return;
        }
        let outcome = Python::attach(|py| -> PyResult<()> {
            let bare = CoreResult { audio: None, ..res.clone() };
            progress.call1(py, (done, total, result(py, bare)?))?;
            Ok(())
        });
        if let Err(error) = outcome {
            self.failure = Some(error);
        }
    }

    /// Asks the cancel callback, stopping as well once a callback failed.
    fn cancelled(&mut self) -> bool {
        if self.failure.is_some() {
            return true;
        }
        let Some(should_cancel) = &self.should_cancel else { return false };
        match Python::attach(|py| should_cancel.call0(py).and_then(|value| value.is_truthy(py))) {
            Ok(value) => value,
            Err(error) => {
                self.failure = Some(error);
                true
            }
        }
    }

    /// Returns the summary as a dict, or the error a callback raised.
    fn finish(self, py: Python<'_>, summary: io::Result<Summary>) -> PyResult<Py<PyDict>> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        let summary = summary.map_err(|error| match error.kind() {
            io::ErrorKind::InvalidInput => PyValueError::new_err(error.to_string()),
            _ => PyOSError::new_err(error.to_string()),
        })?;
        let dict = PyDict::new(py);
        dict.set_item("arc_id", summary.arc_id)?;
        dict.set_item("arc_name", summary.arc_name)?;
        dict.set_item("out_dir", summary.out_dir)?;
        dict.set_item("note", summary.note)?;
        dict.set_item("cancelled", summary.cancelled)?;
        dict.set_item("total", summary.total)?;
        dict.set_item("ok", summary.counts.ok)?;
        dict.set_item("loop", summary.counts.looping)?;
        dict.set_item("empty", summary.counts.empty)?;
        dict.set_item("null", summary.counts.null)?;
        dict.set_item("error", summary.counts.error)?;
        Ok(dict.unbind())
    }
}

/// Returns the summary dict of a batch export run without the GIL.
fn run_batch(
    py: Python<'_>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
    batch: impl FnOnce(&mut dyn FnMut(usize, usize, &CoreResult), &mut dyn FnMut() -> bool) -> io::Result<Summary> + Send,
) -> PyResult<Py<PyDict>> {
    let mut callbacks = Callbacks::new(progress, should_cancel);
    let summary = py.detach(|| {
        let shared = std::cell::RefCell::new(&mut callbacks);
        let mut report = |done: usize, total: usize, res: &CoreResult| shared.borrow_mut().report(done, total, res);
        let mut cancel = || shared.borrow_mut().cancelled();
        batch(&mut report, &mut cancel)
    });
    callbacks.finish(py, summary)
}

/// Returns the overrides of a parsed bank map.
fn overrides(map: Option<Vec<(usize, Vec<usize>)>>) -> Vec<(usize, Vec<usize>)> {
    map.unwrap_or_default()
}

/// Renders one SDAT entry with its audio.
#[pyfunction]
#[pyo3(signature = (sdat, seqarc, entry, rate=44100.0, resolver=None, variables=None, variant=None, channels=None))]
#[allow(clippy::too_many_arguments)]
fn render_one(
    py: Python<'_>,
    sdat: &SdatFile,
    seqarc: &SeqArc,
    entry: &SeqEntry,
    rate: f64,
    resolver: Option<&BankResolver>,
    variables: Option<(u8, i16)>,
    variant: Option<usize>,
    channels: Option<(String, Vec<bool>)>,
) -> PyResult<RenderResult> {
    let core_entry = entry.core();
    let vars: Vec<(u8, i16)> = variables.into_iter().collect();
    let forced = crate::sdat::forced_draws(seqarc.blob_bytes(), &core_entry, variant);
    let view = channels.map(|(unit, muted)| Channels::new(Unit::parse(&unit), muted));
    let blob = seqarc.blob_bytes();
    let res = match resolver {
        Some(resolver) => py.detach(|| export::render_one(&sdat.inner, blob, &core_entry, rate, &resolver.inner, &vars, &forced, view.as_ref())),
        None => {
            let own = BankResolver::new_for(sdat, seqarc);
            py.detach(|| export::render_one(&sdat.inner, blob, &core_entry, rate, &own.inner, &vars, &forced, view.as_ref()))
        }
    };
    result(py, res)
}

/// Decodes one SDAT stream at its native rate.
#[pyfunction]
#[pyo3(signature = (sdat, stream_id, name, keep_audio=true, channels=None))]
fn render_strm_one(
    py: Python<'_>,
    sdat: &SdatFile,
    stream_id: usize,
    name: &str,
    keep_audio: bool,
    channels: Option<(String, Vec<bool>)>,
) -> PyResult<RenderResult> {
    let muted = muted_of(&channels);
    let (res, _pcm) = py.detach(|| export::render_strm_one(&sdat.inner, stream_id, name, keep_audio, muted.as_deref()));
    result(py, res)
}

/// Renders one 3DS sound, or one stereo layer of a multi-channel stream.
#[pyfunction]
#[pyo3(signature = (archive, sound, rate, keep_audio=true, layer=None, channels=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn render_ctr_one(
    py: Python<'_>,
    archive: &CtrArchive,
    sound: &CtrSound,
    rate: f64,
    keep_audio: bool,
    layer: Option<usize>,
    channels: Option<(String, Vec<bool>)>,
    cancel: Option<&CancelToken>,
) -> PyResult<RenderResult> {
    let flag = cancel.map(|token| token.flag.clone());
    let (res, _pcm) = archive.with_render(py, |inner| {
        inner.view = channels.map(|(unit, muted)| Channels::new(Unit::parse(&unit), muted));
        let found = export::render_ctr_one(inner, &sound.inner, rate, keep_audio, layer, flag.as_deref());
        inner.view = None;
        found
    });
    result(py, res)
}

/// Renders one DSE sound at its own rate.
#[pyfunction]
#[pyo3(signature = (archive, entry, rate, keep_audio=true, channels=None))]
fn render_dse_one(
    py: Python<'_>,
    archive: &DseArchive,
    entry: &DseEntry,
    rate: f64,
    keep_audio: bool,
    channels: Option<(String, Vec<bool>)>,
) -> PyResult<RenderResult> {
    let muted = muted_of(&channels);
    let (res, _pcm) = py.detach(|| export::render_dse_one(&archive.inner, entry.entry(), rate, keep_audio, muted.as_deref()));
    result(py, res)
}

/// Renders one variant of an SDFD sound with the ROM's own driver.
#[pyfunction]
#[pyo3(signature = (archive, sound, rate, variant=0, keep_audio=true, channels=None, cancel=None))]
#[allow(clippy::too_many_arguments)]
fn render_sdfd_one(
    py: Python<'_>,
    archive: &SdfdArchive,
    sound: &SdfdSound,
    rate: f64,
    variant: usize,
    keep_audio: bool,
    channels: Option<(String, Vec<bool>)>,
    cancel: Option<&CancelToken>,
) -> PyResult<RenderResult> {
    let view = channels.map(|(unit, muted)| Channels::new(Unit::parse(&unit), muted));
    let flag = cancel.map(|token| token.flag.clone());
    let (res, _pcm) = py.detach(|| export::render_sdfd_one(&archive.inner, sound.sound(), variant, rate, keep_audio, view, flag.as_deref()));
    result(py, res)
}

/// Decodes one sample of an SDFD block at its own rate.
#[pyfunction]
#[pyo3(signature = (archive, block, offset, keep_audio=true, channels=None))]
fn render_sdfd_sample(
    py: Python<'_>,
    archive: &SdfdArchive,
    block: usize,
    offset: usize,
    keep_audio: bool,
    channels: Option<(String, Vec<bool>)>,
) -> PyResult<RenderResult> {
    let muted = muted_of(&channels);
    let res = py.detach(|| export::render_sdfd_sample(&archive.inner, block, offset, keep_audio, muted.as_deref()));
    result(py, res)
}

/// One wave as its archive stores it: where it lies, how it is encoded and which banks play it.
#[pyclass(module = "dualrip._core", get_all, frozen)]
pub struct StoredWave {
    /// Position of the wave in its archive.
    pub index: usize,
    /// Offset of the wave's header in its archive.
    pub offset: usize,
    /// Encoding of the stored samples: PCM8, PCM16, IMA-ADPCM or DSP-ADPCM.
    pub encoding: String,
    /// Channels the wave stores.
    pub channels: usize,
    /// Sample rate in Hz.
    pub rate: u32,
    /// Frames of the wave.
    pub frames: usize,
    /// Loop start in frames, None for a wave played once.
    pub loop_start: Option<usize>,
    /// Banks whose instruments play the wave, empty when none does.
    pub banks: Vec<usize>,
    /// Sounds that play the wave themselves, by sound index, empty when none does.
    pub sounds: Vec<usize>,
}

impl From<export::StoredWave> for StoredWave {
    fn from(wave: export::StoredWave) -> StoredWave {
        StoredWave {
            index: wave.index,
            offset: wave.offset,
            encoding: wave.encoding.to_string(),
            channels: wave.channels,
            rate: wave.rate,
            frames: wave.frames,
            loop_start: wave.loop_start,
            banks: wave.banks,
            sounds: wave.sounds,
        }
    }
}

/// Returns every wave of an SDAT wave archive as the archive stores it.
#[pyfunction]
fn sdat_waves(py: Python<'_>, sdat: &SdatFile, war: usize) -> Vec<StoredWave> {
    py.detach(|| export::sdat_waves(&sdat.inner, war)).into_iter().map(StoredWave::from).collect()
}

/// Returns every sample an SDFD block stores, those no instrument plays included.
#[pyfunction]
fn sdfd_waves(py: Python<'_>, archive: &SdfdArchive, block: usize) -> Vec<StoredWave> {
    py.detach(|| export::sdfd_waves(&archive.inner, block)).into_iter().map(StoredWave::from).collect()
}

/// Decodes one wave of an SDAT wave archive at its own rate, as stored.
#[pyfunction]
#[pyo3(signature = (sdat, war, wave, keep_audio=true, channels=None))]
fn render_sdat_wave(
    py: Python<'_>,
    sdat: &SdatFile,
    war: usize,
    wave: usize,
    keep_audio: bool,
    channels: Option<(String, Vec<bool>)>,
) -> PyResult<RenderResult> {
    let muted = muted_of(&channels);
    let (res, _pcm) = py.detach(|| export::render_sdat_wave(&sdat.inner, war, wave, keep_audio, muted.as_deref()));
    result(py, res)
}

/// Exports the waves of one SDAT wave archive as stored, all of them or only the positions given.
#[pyfunction]
#[pyo3(signature = (sdat, war, out_root, format="wav", only=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_wave_archive(
    py: Python<'_>,
    sdat: &SdatFile,
    war: usize,
    out_root: PathBuf,
    format: &str,
    only: Option<BTreeSet<usize>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| {
        export::rip_wave_archive(&sdat.inner, war, only.as_deref(), &out_root, format, report, cancel)
    })
}

/// Exports the samples one SDFD block stores, all of them or only the positions given.
#[pyfunction]
#[pyo3(signature = (archive, block, out_root, format="wav", only=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_sdfd_samples(
    py: Python<'_>,
    archive: &SdfdArchive,
    block: usize,
    out_root: PathBuf,
    format: &str,
    only: Option<BTreeSet<usize>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| {
        export::rip_sdfd_samples(&archive.inner, block, only.as_deref(), &out_root, format, report, cancel)
    })
}

/// Returns every wave of a 3DS wave archive as the archive stores it.
#[pyfunction]
fn ctr_waves(py: Python<'_>, archive: &CtrArchive, war: usize) -> Vec<StoredWave> {
    let guard = archive.read_lock(py);
    let inner: &CoreCtrArchive = &guard;
    py.detach(|| export::ctr_waves(inner, war)).into_iter().map(StoredWave::from).collect()
}

/// Decodes one wave of a 3DS wave archive at its own rate, its channels as stored.
#[pyfunction]
#[pyo3(signature = (archive, war, wave, keep_audio=true, channels=None))]
fn render_ctr_wave(
    py: Python<'_>,
    archive: &CtrArchive,
    war: usize,
    wave: usize,
    keep_audio: bool,
    channels: Option<(String, Vec<bool>)>,
) -> PyResult<RenderResult> {
    let muted = muted_of(&channels);
    let guard = archive.read_lock(py);
    let inner: &CoreCtrArchive = &guard;
    let (res, _pcm) = py.detach(|| export::render_ctr_wave(inner, war, wave, keep_audio, muted.as_deref()));
    result(py, res)
}

/// Exports the waves of one 3DS wave archive as stored, all of them or only the positions given.
#[pyfunction]
#[pyo3(signature = (archive, war, out_root, format="wav", only=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_ctr_war(
    py: Python<'_>,
    archive: &CtrArchive,
    war: usize,
    out_root: PathBuf,
    format: &str,
    only: Option<BTreeSet<usize>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    let mut callbacks = Callbacks::new(progress, should_cancel);
    let summary = archive.with_render(py, |inner| {
        let shared = std::cell::RefCell::new(&mut callbacks);
        let mut report = |done: usize, total: usize, res: &CoreResult| shared.borrow_mut().report(done, total, res);
        let mut cancel = || shared.borrow_mut().cancelled();
        export::rip_ctr_war(inner, war, only.as_deref(), &out_root, format, &mut report, &mut cancel)
    });
    callbacks.finish(py, summary)
}

/// Returns the index of a DSE bank from its member key.
fn dse_bank(archive: &DseArchive, key: &str) -> PyResult<usize> {
    archive.inner.bank_keys.iter().position(|bank| bank == key).ok_or_else(|| PyValueError::new_err(format!("no bank {key:?}")))
}

/// Returns every sample of a DSE sample bank as the bank stores it, by sample id.
#[pyfunction]
fn dse_waves(py: Python<'_>, archive: &DseArchive, bank: &str) -> PyResult<Vec<StoredWave>> {
    let bank = dse_bank(archive, bank)?;
    Ok(py.detach(|| export::dse_waves(&archive.inner, bank)).into_iter().map(StoredWave::from).collect())
}

/// Decodes one sample of a DSE sample bank at its own rate, as stored.
#[pyfunction]
#[pyo3(signature = (archive, bank, sample, keep_audio=true, channels=None))]
fn render_dse_wave(
    py: Python<'_>,
    archive: &DseArchive,
    bank: &str,
    sample: usize,
    keep_audio: bool,
    channels: Option<(String, Vec<bool>)>,
) -> PyResult<RenderResult> {
    let bank = dse_bank(archive, bank)?;
    let muted = muted_of(&channels);
    let (res, _pcm) = py.detach(|| export::render_dse_wave(&archive.inner, bank, sample, keep_audio, muted.as_deref()));
    result(py, res)
}

/// Exports the samples of one DSE sample bank as stored, all of them or only the sample ids given.
#[pyfunction]
#[pyo3(signature = (archive, bank, out_root, format="wav", only=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_dse_samples(
    py: Python<'_>,
    archive: &DseArchive,
    bank: &str,
    out_root: PathBuf,
    format: &str,
    only: Option<BTreeSet<usize>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let bank = dse_bank(archive, bank)?;
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| {
        export::rip_dse_samples(&archive.inner, bank, only.as_deref(), &out_root, format, report, cancel)
    })
}

/// Exports the given standalone sequences to the SSEQ folder.
#[pyfunction]
#[pyo3(signature = (sdat, seq_ids, out_root, format="wav", rate=44100.0, override_map=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_sequences(
    py: Python<'_>,
    sdat: &SdatFile,
    seq_ids: Vec<usize>,
    out_root: PathBuf,
    format: &str,
    rate: f64,
    override_map: Option<Vec<(usize, Vec<usize>)>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let map = overrides(override_map);
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| {
        export::rip_sequences(&sdat.inner, &seq_ids, &out_root, format, rate, &map, report, cancel)
    })
}

/// Exports one sequence archive to its own folder.
#[pyfunction]
#[pyo3(signature = (sdat, arc_id, out_root, format="wav", rate=44100.0, override_map=None, only=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_archive(
    py: Python<'_>,
    sdat: &SdatFile,
    arc_id: usize,
    out_root: PathBuf,
    format: &str,
    rate: f64,
    override_map: Option<Vec<(usize, Vec<usize>)>>,
    only: Option<BTreeSet<usize>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let map = overrides(override_map);
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| {
        export::rip_archive(&sdat.inner, arc_id, &out_root, format, rate, &map, only.as_deref(), report, cancel)
    })
}

/// Exports SDAT streams to the STRM folder.
#[pyfunction]
#[pyo3(signature = (sdat, stream_ids, out_root, format="wav", progress=None, should_cancel=None))]
fn rip_streams(
    py: Python<'_>,
    sdat: &SdatFile,
    stream_ids: Vec<usize>,
    out_root: PathBuf,
    format: &str,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| export::rip_streams(&sdat.inner, &stream_ids, &out_root, format, report, cancel))
}

/// Exports one folder of a 3DS archive.
#[pyfunction]
#[pyo3(signature = (
    archive, folder, out_root, format="wav", rate=32728.0, only=None, layers=None, stream_mode="multiple", all_groups=false, progress=None, should_cancel=None
))]
#[allow(clippy::too_many_arguments)]
fn rip_ctr_folder(
    py: Python<'_>,
    archive: &CtrArchive,
    folder: &str,
    out_root: PathBuf,
    format: &str,
    rate: f64,
    only: Option<BTreeSet<usize>>,
    layers: Option<HashMap<usize, BTreeSet<usize>>>,
    stream_mode: &str,
    all_groups: bool,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let mode = match stream_mode {
        "multiple" => StreamMode::Multiple,
        "single" => StreamMode::Single,
        "both" => StreamMode::Both,
        other => return Err(PyValueError::new_err(format!("unknown stream mode {other:?}"))),
    };
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    let mut callbacks = Callbacks::new(progress, should_cancel);
    let summary = archive.with_render(py, |inner| {
        let shared = std::cell::RefCell::new(&mut callbacks);
        let mut report = |done: usize, total: usize, res: &CoreResult| shared.borrow_mut().report(done, total, res);
        let mut cancel = || shared.borrow_mut().cancelled();
        export::rip_ctr_folder(inner, folder, &out_root, format, rate, only.as_deref(), layers.as_ref(), mode, all_groups, &mut report, &mut cancel)
    });
    callbacks.finish(py, summary)
}

/// Exports one folder of a DSE sound set.
#[pyfunction]
#[pyo3(signature = (archive, folder, out_root, format="wav", rate=32728.0, only=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_dse_folder(
    py: Python<'_>,
    archive: &DseArchive,
    folder: &str,
    out_root: PathBuf,
    format: &str,
    rate: f64,
    only: Option<BTreeSet<usize>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| {
        export::rip_dse_folder(&archive.inner, folder, &out_root, format, rate, only.as_deref(), report, cancel)
    })
}

/// Exports one folder of SDFD sound data, one WAV per variant, the wanted variants of each sound only when given.
#[pyfunction]
#[pyo3(signature = (archive, folder, out_root, format="wav", rate=44100.0, only=None, variants=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_sdfd_folder(
    py: Python<'_>,
    archive: &SdfdArchive,
    folder: &str,
    out_root: PathBuf,
    format: &str,
    rate: f64,
    only: Option<BTreeSet<usize>>,
    variants: Option<HashMap<usize, BTreeSet<usize>>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| {
        export::rip_sdfd_folder(&archive.inner, folder, &out_root, format, rate, only.as_deref(), variants.as_ref(), report, cancel)
    })
}

/// Decodes one entry of a bank file at its own rate, looping where the game's engine loops it.
#[pyfunction]
#[pyo3(signature = (archive, file, entry, keep_audio=true, channels=None))]
fn render_sbin_one(
    py: Python<'_>,
    archive: &SbinArchive,
    file: usize,
    entry: usize,
    keep_audio: bool,
    channels: Option<(String, Vec<bool>)>,
) -> PyResult<RenderResult> {
    let muted = muted_of(&channels);
    let (res, _pcm) = py.detach(|| export::render_sbin_one(&archive.inner, file, entry, keep_audio, muted.as_deref()));
    result(py, res)
}

/// Exports the entries of one bank file, the wanted entries only when given.
#[pyfunction]
#[pyo3(signature = (archive, file, out_root, format="wav", only=None, progress=None, should_cancel=None))]
#[allow(clippy::too_many_arguments)]
fn rip_sbin_file(
    py: Python<'_>,
    archive: &SbinArchive,
    file: usize,
    out_root: PathBuf,
    format: &str,
    only: Option<BTreeSet<usize>>,
    progress: Option<Py<PyAny>>,
    should_cancel: Option<Py<PyAny>>,
) -> PyResult<Py<PyDict>> {
    let only: Option<Vec<usize>> = only.map(|set| set.into_iter().collect());
    let format = audio_format(format)?;
    run_batch(py, progress, should_cancel, |report, cancel| {
        export::rip_sbin_file(&archive.inner, file, &out_root, format, only.as_deref(), report, cancel)
    })
}

/// Returns the export file format of a name, or an error naming the known ones.
fn audio_format(name: &str) -> PyResult<AudioFormat> {
    AudioFormat::parse(name).ok_or_else(|| PyValueError::new_err(format!("unknown export format {name:?} (wav, lwav, bcwav, strm)")))
}

/// Writes a stereo int16 render to path in an export format, with its loop when given, and returns the path written.
#[pyfunction]
#[pyo3(signature = (path, audio, rate, loop_start=None, loop_end=None, format="wav"))]
fn write_sound(path: PathBuf, audio: Vec<[i16; 2]>, rate: u32, loop_start: Option<u32>, loop_end: Option<u32>, format: &str) -> PyResult<PathBuf> {
    let format = audio_format(format)?;
    let samples: Vec<i16> = audio.iter().flatten().copied().collect();
    let loops = loop_start.zip(loop_end);
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let (name, bytes) = dualrip_core::convert::convert(&name, dualrip_core::wav::encode(&samples, 2, rate, loops), format);
    let target = path.with_file_name(name);
    std::fs::write(&target, bytes).map_err(|e| PyOSError::new_err(e.to_string()))?;
    Ok(target)
}

/// Registers the export classes and functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CancelToken>()?;
    m.add_class::<RenderResult>()?;
    m.add_class::<StoredWave>()?;
    m.add_function(wrap_pyfunction!(sdat_waves, m)?)?;
    m.add_function(wrap_pyfunction!(sdfd_waves, m)?)?;
    m.add_function(wrap_pyfunction!(render_sdat_wave, m)?)?;
    m.add_function(wrap_pyfunction!(rip_wave_archive, m)?)?;
    m.add_function(wrap_pyfunction!(rip_sdfd_samples, m)?)?;
    m.add_function(wrap_pyfunction!(ctr_waves, m)?)?;
    m.add_function(wrap_pyfunction!(render_ctr_wave, m)?)?;
    m.add_function(wrap_pyfunction!(rip_ctr_war, m)?)?;
    m.add_function(wrap_pyfunction!(dse_waves, m)?)?;
    m.add_function(wrap_pyfunction!(render_dse_wave, m)?)?;
    m.add_function(wrap_pyfunction!(rip_dse_samples, m)?)?;
    m.add_function(wrap_pyfunction!(render_one, m)?)?;
    m.add_function(wrap_pyfunction!(render_strm_one, m)?)?;
    m.add_function(wrap_pyfunction!(render_ctr_one, m)?)?;
    m.add_function(wrap_pyfunction!(render_dse_one, m)?)?;
    m.add_function(wrap_pyfunction!(render_sdfd_one, m)?)?;
    m.add_function(wrap_pyfunction!(render_sdfd_sample, m)?)?;
    m.add_function(wrap_pyfunction!(rip_sdfd_folder, m)?)?;
    m.add_function(wrap_pyfunction!(render_sbin_one, m)?)?;
    m.add_function(wrap_pyfunction!(write_sound, m)?)?;
    m.add_function(wrap_pyfunction!(rip_sbin_file, m)?)?;
    m.add_function(wrap_pyfunction!(rip_sequences, m)?)?;
    m.add_function(wrap_pyfunction!(rip_archive, m)?)?;
    m.add_function(wrap_pyfunction!(rip_streams, m)?)?;
    m.add_function(wrap_pyfunction!(rip_ctr_folder, m)?)?;
    m.add_function(wrap_pyfunction!(rip_dse_folder, m)?)?;
    Ok(())
}
