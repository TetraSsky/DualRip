//! SDAT archives, their sequence views and the bank resolver.

use std::path::PathBuf;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use dualrip_core::bankmap::{self, Target};
use dualrip_core::choices::{choices, Choices, Forced, Format};
use dualrip_core::open::{self, RomSdat as CoreRomSdat};
use dualrip_core::sdat::info::{ArcId, SeqArcView};
use dualrip_core::sdat::Sdat;

use crate::{bytes, open_error};

/// An SDAT archive, loose or from a ROM.
#[pyclass(module = "dualrip._core", frozen)]
pub struct SdatFile {
    pub inner: Arc<Sdat>,
}

#[pymethods]
impl SdatFile {
    /// Opens a loose .sdat file.
    #[new]
    fn new(py: Python<'_>, path: PathBuf) -> PyResult<SdatFile> {
        let sdat = py.detach(|| open::open_sdat(&path)).map_err(open_error)?;
        Ok(SdatFile { inner: Arc::new(sdat) })
    }

    /// Returns (index, name, entry count) of every non-null sequence archive.
    #[getter]
    fn seqarc_list(&self) -> Vec<(usize, String, usize)> {
        self.inner.seqarc_list()
    }

    /// Returns (index, name, bank id) of every non-null standalone sequence.
    #[getter]
    fn sequence_list(&self) -> Vec<(usize, String, u16)> {
        self.inner.sequence_list()
    }

    /// Returns (index, name, volume) of every non-null stream.
    #[getter]
    fn stream_list(&self) -> Vec<(usize, String, u8)> {
        self.inner.stream_list()
    }

    /// Returns (index, name, wave ids) of every bank, None for null banks.
    #[getter]
    fn bank_list(&self) -> Vec<(usize, Option<String>, Option<Vec<Option<u16>>>)> {
        self.inner.bank_list()
    }

    /// Returns (index, name, wave count) of every non-null wave archive.
    #[getter]
    fn wave_archive_list(&self) -> Vec<(usize, String, usize)> {
        self.inner.wave_archive_list()
    }

    /// Whether the ROM's own sound driver was found.
    #[getter]
    fn has_driver(&self) -> bool {
        self.inner.program.is_some()
    }

    /// Returns the mixes the game's code makes of a standalone sequence by muting tracks, each a mask of the muted tracks.
    fn track_mixes(&self, sid: usize) -> Vec<u16> {
        dualrip_core::trackmix::combos(dualrip_core::export::sequence_mixes(&self.inner, sid))
    }

    /// Returns the numbers of the tracks of a sequence starting at offset start of blob that play a note bank bank_id can sound, in order.
    fn entry_tracks(&self, blob: &[u8], start: usize, bank_id: usize) -> Vec<u16> {
        dualrip_core::export::entry_tracks(&self.inner, blob, start, bank_id).into_iter().map(u16::from).collect()
    }

    /// Masks of muted tracks found in the game's code, tied to a sequence or not.
    #[getter]
    fn track_presets(&self) -> Vec<u16> {
        self.inner.program.as_ref().map(|program| program.mixes.presets.clone()).unwrap_or_default()
    }

    #[getter]
    fn num_banks(&self) -> usize {
        self.inner.num_banks()
    }

    /// Returns the name of a bank slot, None when it has none.
    fn bank_name(&self, bid: usize) -> Option<String> {
        self.inner.bank_name(bid)
    }

    /// Returns whether a bank slot is null.
    fn bank_is_null(&self, bid: usize) -> bool {
        self.inner.bank_is_null(bid)
    }

    /// Returns the wave archive ids of a bank, None when the bank is null.
    fn bank_wave_ids(&self, bid: usize) -> Option<Vec<Option<u16>>> {
        self.inner.bank_meta(bid).map(|meta| meta.wave_ids.to_vec())
    }

    /// Returns one sequence archive with its entries.
    fn seqarc(&self, id: usize) -> PyResult<SeqArc> {
        self.inner.seqarc(id).map(SeqArc::from).ok_or_else(|| PyValueError::new_err(format!("sequence archive {id} is null")))
    }

    /// Returns one standalone sequence as a one-entry archive.
    fn sequence(&self, id: usize) -> PyResult<SeqArc> {
        self.inner.sequence(id).map(SeqArc::from).ok_or_else(|| PyValueError::new_err(format!("sequence {id} is null")))
    }

    /// Returns the header of one stream.
    fn stream(&self, id: usize) -> PyResult<StreamHeader> {
        let strm = self.inner.stream(id).ok_or_else(|| PyValueError::new_err(format!("stream {id} is null")))?;
        Ok(StreamHeader { codec_name: strm.codec_name(), channels: strm.channels, sample_rate: u32::from(strm.sample_rate) })
    }
}

/// Codec, channel count and rate of a stream.
#[pyclass(module = "dualrip._core", frozen, get_all)]
pub struct StreamHeader {
    pub codec_name: String,
    pub channels: usize,
    pub sample_rate: u32,
}

/// One entry of a sequence archive, with None fields for a null slot.
#[pyclass(module = "dualrip._core", frozen, get_all)]
#[derive(Clone)]
pub struct SeqEntry {
    pub index: usize,
    pub name: String,
    pub bank_id: Option<u16>,
    pub volume: Option<u8>,
    pub cpr: Option<u8>,
    pub offset: Option<i32>,
}

impl SeqEntry {
    /// Returns the entry as the export functions take it.
    pub fn core(&self) -> dualrip_core::export::SeqEntry {
        dualrip_core::export::SeqEntry {
            index: self.index,
            name: self.name.clone(),
            bank_id: usize::from(self.bank_id.unwrap_or(0)),
            volume: i32::from(self.volume.unwrap_or(0)),
            priority: i32::from(self.cpr.unwrap_or(0)),
            offset: self.offset.and_then(|offset| usize::try_from(offset).ok()),
        }
    }
}

/// A sequence archive or a standalone sequence, with its event blob and entries.
#[pyclass(module = "dualrip._core", frozen)]
pub struct SeqArc {
    arc_id: ArcId,
    #[pyo3(get)]
    name: String,
    blob: Arc<[u8]>,
    entries: Vec<SeqEntry>,
}

impl From<SeqArcView> for SeqArc {
    fn from(view: SeqArcView) -> SeqArc {
        let entries = view
            .entries
            .into_iter()
            .map(|e| SeqEntry { index: e.index, name: e.name, bank_id: e.bank_id, volume: e.volume, cpr: e.cpr, offset: e.offset })
            .collect();
        SeqArc { arc_id: view.arc_id, name: view.name, blob: Arc::from(view.blob), entries }
    }
}

impl SeqArc {
    /// Returns the event blob.
    pub fn blob_bytes(&self) -> &[u8] {
        &self.blob
    }

    /// Returns the bank resolver targets of every entry.
    fn targets(&self) -> Vec<Target> {
        self.entries
            .iter()
            .map(|e| Target {
                index: e.index,
                bank_id: usize::from(e.bank_id.unwrap_or(0)),
                offset: e.offset.and_then(|offset| usize::try_from(offset).ok()),
            })
            .collect()
    }
}

#[pymethods]
impl SeqArc {
    /// Returns the archive index, or ("SSEQ", index) for a standalone sequence.
    #[getter]
    fn arc_id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self.arc_id {
            ArcId::Archive(id) => Ok(id.into_pyobject(py)?.into_any()),
            ArcId::Sequence(id) => Ok(PyTuple::new(py, [("SSEQ").into_pyobject(py)?.into_any(), id.into_pyobject(py)?.into_any()])?.into_any()),
        }
    }

    #[getter]
    fn blob(&self, py: Python<'_>) -> Py<PyAny> {
        bytes(py, &self.blob)
    }

    #[getter]
    fn entries(&self) -> Vec<SeqEntry> {
        self.entries.clone()
    }
}

/// Resolves the bank of entries that point at a null bank slot.
#[pyclass(module = "dualrip._core", frozen)]
pub struct BankResolver {
    sdat: Arc<Sdat>,
    pub inner: bankmap::BankResolver,
}

impl BankResolver {
    /// Returns a resolver over every entry of an archive, without overrides.
    pub fn new_for(sdat: &SdatFile, seqarc: &SeqArc) -> BankResolver {
        BankResolver::new(sdat, seqarc, None)
    }

    /// Returns the bank an entry plays with.
    pub fn resolve_entry(&self, entry: &SeqEntry) -> PyResult<usize> {
        let offset = entry
            .offset
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| PyValueError::new_err(format!("entry {} is null", entry.index)))?;
        Ok(self.inner.resolve(&self.sdat, entry.index, usize::from(entry.bank_id.unwrap_or(0)), offset))
    }
}

#[pymethods]
impl BankResolver {
    #[new]
    #[pyo3(signature = (sdat, seqarc, override_map=None))]
    fn new(sdat: &SdatFile, seqarc: &SeqArc, override_map: Option<Vec<(usize, Vec<usize>)>>) -> BankResolver {
        let overrides = override_map.unwrap_or_default();
        let inner = bankmap::BankResolver::new(&sdat.inner, &seqarc.targets(), &seqarc.blob, &overrides);
        BankResolver { sdat: sdat.inner.clone(), inner }
    }

    fn resolve(&self, entry: &SeqEntry) -> PyResult<usize> {
        self.resolve_entry(entry)
    }

    /// Returns the note shown when some slots are resolved automatically.
    #[getter]
    fn note(&self) -> Option<String> {
        self.inner.note()
    }
}

/// One SDAT file of an NDS ROM with its header counts.
#[pyclass(module = "dualrip._core", frozen)]
pub struct RomSdat {
    inner: CoreRomSdat,
}

#[pymethods]
impl RomSdat {
    #[getter]
    fn index(&self) -> usize {
        self.inner.index
    }

    #[getter]
    fn size(&self) -> usize {
        self.inner.size
    }

    #[getter]
    fn seqarcs(&self) -> usize {
        self.inner.seqarcs
    }

    #[getter]
    fn sseqs(&self) -> usize {
        self.inner.sseqs
    }

    #[getter]
    fn strms(&self) -> usize {
        self.inner.strms
    }

    #[getter]
    fn banks(&self) -> usize {
        self.inner.banks
    }

    #[getter]
    fn swars(&self) -> usize {
        self.inner.swars
    }

    /// Returns the parsed archive, with the ROM's sound driver attached unless driver is False.
    #[pyo3(signature = (driver=true))]
    fn open(&self, driver: bool) -> PyResult<SdatFile> {
        let mut sdat = self.inner.sdat().map_err(open_error)?;
        if !driver {
            sdat.program = None;
        }
        Ok(SdatFile { inner: Arc::new(sdat) })
    }
}

/// Returns the SDAT files of an NDS ROM, or raises ValueError when it has none.
#[pyfunction]
fn find_sdats_in_rom(py: Python<'_>, path: PathBuf) -> PyResult<Vec<RomSdat>> {
    let found = py.detach(|| open::find_sdats_in_rom(&path)).map_err(open_error)?;
    Ok(found.into_iter().map(|inner| RomSdat { inner }).collect())
}

/// Returns the bank map parsed from text such as "4=32,30=6", or raises ValueError.
#[pyfunction]
fn parse_bank_map(text: &str) -> PyResult<Vec<(usize, Vec<usize>)>> {
    bankmap::parse_bank_map(text).map_err(PyValueError::new_err)
}

/// Returns the random choices of the sequence an entry starts in blob.
fn entry_choices(blob: &[u8], entry: &dualrip_core::export::SeqEntry) -> Choices {
    entry.offset.map(|offset| choices(Format::Sseq, blob, offset)).unwrap_or_default()
}

/// Returns the values the draws of an entry return in a variant of its random choices, none without a variant.
pub fn forced_draws(blob: &[u8], entry: &dualrip_core::export::SeqEntry, variant: Option<usize>) -> Vec<Forced> {
    variant.map(|k| entry_choices(blob, entry).forced(k)).unwrap_or_default()
}

/// Returns what each variant of an entry's random choices picks, empty when it makes no choice.
#[pyfunction]
fn sequence_variants(blob: &[u8], entry: &SeqEntry) -> Vec<String> {
    let found = entry_choices(blob, &entry.core());
    (0..found.variants.len()).map(|k| found.label(k)).collect()
}

/// Returns the numbers of the tracks that play a note in the sequence starting at offset start, a 3DS sequence when ctr is set, without its bank.
#[pyfunction]
#[pyo3(signature = (blob, start, ctr=false))]
fn sequence_tracks(blob: &[u8], start: usize, ctr: bool) -> Vec<u16> {
    let format = if ctr { dualrip_core::choices::Format::Cseq } else { dualrip_core::choices::Format::Sseq };
    dualrip_core::choices::sequence_tracks(format, blob, start, &|_, _| true).into_iter().map(u16::from).collect()
}

/// Registers the SDAT classes and functions on the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SdatFile>()?;
    m.add_class::<StreamHeader>()?;
    m.add_class::<SeqEntry>()?;
    m.add_class::<SeqArc>()?;
    m.add_class::<BankResolver>()?;
    m.add_class::<RomSdat>()?;
    m.add_function(wrap_pyfunction!(find_sdats_in_rom, m)?)?;
    m.add_function(wrap_pyfunction!(parse_bank_map, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_variants, m)?)?;
    m.add_function(wrap_pyfunction!(sequence_tracks, m)?)?;
    Ok(())
}
