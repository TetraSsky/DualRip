//! Export: sound renders, batch folders and the manifest.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::bankmap::{empty_reason, game_program_variable, BankResolver, Target};
use crate::cancel::Cancel;
use crate::channels::{file_channels, recording_step, Channels, Recorded, Unit};
use crate::choices::{choices, Forced, Format};
use crate::convert::{convert, AudioFormat};
use crate::ctr::archive::{self as ctr_archive, CtrArchive, RenderStats, Rendered, Sound as CtrSound, StreamMode};
use crate::dse::archive::{Archive as DseArchive, Entry as DseEntry};
use crate::dse::smdl::Event;
use crate::lle::render::LleRenderer;
use crate::pytext::{repr_bytes, unpack_short};
use crate::sbin::archive::SbinArchive;
use crate::sdat::sbnk::BankEntry;
use crate::sdat::{cprims::cnv_scale, render::LiveRenderer, strm::Strm, ArchiveEntry, Sdat};
use crate::sdfd::archive::{SdfdArchive, SdfdSound};
use crate::wav;

/// Columns of every manifest.csv, in output order.
pub const MANIFEST_HEADER: [&str; 10] =
    ["index", "name", "kind", "bank", "entry_volume", "duration_s", "peak", "loop_start_s", "loop_end_s", "status"];

/// Returns a file name from a sound name: alphanumerics, underscore and dash only.
pub fn sanitize(name: &str) -> String {
    name.chars().map(|c| if c.is_alphanumeric() || c == '_' || c == '-' { c } else { '_' }).collect()
}

/// Returns a float with three decimals, trailing zeros trimmed, one kept for wholes.
pub fn number(value: f64) -> String {
    let mut text = format!("{value:.3}");
    while text.ends_with('0') && !text.ends_with(".0") {
        text.pop();
    }
    text
}

/// One manifest row of ten csv field values.
pub struct Row {
    /// Field values of the row, in column order.
    pub values: Vec<String>,
}

impl Row {
    /// Returns the row of one exported sound.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        index: usize,
        name: &str,
        kind: &str,
        bank: &str,
        entry_volume: Option<i32>,
        duration: f64,
        peak: i64,
        loop_start: Option<f64>,
        loop_end: Option<f64>,
        status: &str,
    ) -> Row {
        let duration_text = match status {
            "ok" | "loop" => number(duration),
            "empty" => "0.0".to_string(),
            _ => String::new(),
        };
        let peak_text = if status == "error" { String::new() } else { peak.to_string() };
        Row {
            values: vec![
                index.to_string(),
                name.to_string(),
                kind.to_string(),
                bank.to_string(),
                entry_volume.map(|value| value.to_string()).unwrap_or_default(),
                duration_text,
                peak_text,
                loop_start.map(number).unwrap_or_default(),
                loop_end.map(number).unwrap_or_default(),
                status.to_string(),
            ],
        }
    }

    /// Returns one csv line, quoting fields that contain a comma, quote or line break.
    pub fn to_csv(&self) -> String {
        let fields: Vec<String> = self
            .values
            .iter()
            .map(|value| {
                if value.contains(',') || value.contains('"') || value.contains('\n') || value.contains('\r') {
                    format!("\"{}\"", value.replace('"', "\"\""))
                } else {
                    value.clone()
                }
            })
            .collect();
        fields.join(",")
    }
}

/// Returns the manifest text, a header and one CRLF-terminated line per row.
pub fn manifest_text(rows: &[Row]) -> String {
    let mut text = String::new();
    text.push_str(&MANIFEST_HEADER.join(","));
    text.push_str("\r\n");
    for row in rows {
        text.push_str(&row.to_csv());
        text.push_str("\r\n");
    }
    text
}

/// Writes the manifest text of the rows to path.
pub fn write_manifest(path: &Path, rows: &[Row]) -> io::Result<()> {
    std::fs::write(path, manifest_text(rows))
}

/// Counts of the renders of a batch per status.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Counters {
    /// Renders with sound and no loop.
    pub ok: usize,
    /// Renders with a loop.
    pub looping: usize,
    /// Renders with no sound.
    pub empty: usize,
    /// Entries without a sequence.
    pub null: usize,
    /// Renders that failed.
    pub error: usize,
}

impl Counters {
    /// Counts one render by its status.
    pub fn add(&mut self, status: &str) {
        match status {
            "ok" => self.ok += 1,
            "loop" => self.looping += 1,
            "empty" => self.empty += 1,
            "error" => self.error += 1,
            _ => self.null += 1,
        }
    }
}

/// Outcome of one rendered entry.
#[derive(Debug, Clone, Default)]
pub struct RenderResult {
    /// Index of the entry.
    pub index: usize,
    /// Name of the entry.
    pub name: String,
    /// Ok, loop, empty, null or error.
    pub status: &'static str,
    /// Bank column of the manifest.
    pub bank_label: String,
    /// Length in seconds.
    pub duration: f64,
    /// Loop start in seconds.
    pub loop_start: Option<f64>,
    /// Loop end in seconds.
    pub loop_end: Option<f64>,
    /// Loop points in frames at the sample rate.
    pub loop_marks: Option<(i64, i64)>,
    /// Peak absolute sample as the manifest reports it.
    pub peak: i64,
    /// Interleaved stereo int16 samples, kept only when asked for.
    pub audio: Option<Vec<i16>>,
    /// Message of a failed render, empty otherwise.
    pub error: String,
    /// Native rate of a stream, None when the rate is the one requested.
    pub rate: Option<u32>,
    /// Rate of the samples, the native one or the one requested.
    pub sample_rate: u32,
    /// Why a sound rendered empty, empty otherwise.
    pub reason: String,
    /// Suffix of the file name when several renders exist for one entry.
    pub variant: String,
    /// Taps of each channel over the render, kept for the preview's scopes when a channel view was given.
    pub taps: Option<Recorded>,
}

impl RenderResult {
    /// Returns a result with the given status and no audio.
    fn bare(index: usize, name: &str, status: &'static str) -> RenderResult {
        RenderResult { index, name: name.to_string(), status, ..RenderResult::default() }
    }

    /// Returns the result of an entry without a sequence.
    pub fn null(index: usize, name: &str) -> RenderResult {
        RenderResult::bare(index, name, "null")
    }

    /// Returns the result of an entry that failed, with its message.
    pub fn error(index: usize, name: &str, bank_label: String, error: String) -> RenderResult {
        RenderResult { bank_label, error, ..RenderResult::bare(index, name, "error") }
    }
}

/// Planar samples of one render at its native rate, with loop points in frames.
#[derive(Debug, Clone, Default)]
pub struct Pcm {
    /// Sample rate in Hz.
    pub rate: u32,
    /// Planar samples, one vector per channel.
    pub channels: Vec<Vec<i16>>,
    /// Loop start and end in frames.
    pub loop_marks: Option<(i64, i64)>,
}

impl Pcm {
    /// Returns the frames of the render.
    pub fn frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    /// Returns the highest absolute sample over every channel.
    pub fn peak(&self) -> i64 {
        peak_of(self.channels.iter().flatten())
    }

    /// Returns every channel interleaved frame by frame.
    pub fn interleaved(&self) -> Vec<i16> {
        let mut out = Vec::with_capacity(self.frames() * self.channels.len());
        for frame in 0..self.frames() {
            for channel in &self.channels {
                out.push(channel.get(frame).copied().unwrap_or(0));
            }
        }
        out
    }

    /// Returns the interleaved stereo view, with a mono render copied to both sides.
    pub fn stereo(&self) -> Vec<i16> {
        let left = self.channels.first();
        let right = self.channels.get(1).or(left);
        let mut out = Vec::with_capacity(self.frames() * 2);
        for frame in 0..self.frames() {
            out.push(left.and_then(|channel| channel.get(frame)).copied().unwrap_or(0));
            out.push(right.and_then(|channel| channel.get(frame)).copied().unwrap_or(0));
        }
        out
    }
}

impl From<Rendered> for Pcm {
    fn from(rendered: Rendered) -> Pcm {
        Pcm {
            rate: rendered.native_rate,
            channels: rendered.channels,
            loop_marks: rendered.loop_points.map(|(start, end)| (i64::from(start), i64::from(end))),
        }
    }
}

/// One sequence of an archive or a standalone SSEQ, as the render functions read it.
#[derive(Debug, Clone)]
pub struct SeqEntry {
    /// Index of the entry in its archive or table.
    pub index: usize,
    /// Name of the entry.
    pub name: String,
    /// Bank slot the entry names.
    pub bank_id: usize,
    /// Volume of the entry.
    pub volume: i32,
    /// Channel priority of the player.
    pub priority: i32,
    /// Start of the sequence in the event blob, None for a null slot.
    pub offset: Option<usize>,
}

/// What one batch export reports when it ends.
#[derive(Debug, Clone)]
pub struct Summary {
    /// Identifier of the exported archive.
    pub arc_id: String,
    /// Name of the exported archive.
    pub arc_name: String,
    /// Output folder.
    pub out_dir: PathBuf,
    /// Note on resolved or unapplied data, when any.
    pub note: Option<String>,
    /// Batch was cancelled before its end.
    pub cancelled: bool,
    /// Entries asked for, not files.
    pub total: usize,
    /// Counts of renders per status.
    pub counts: Counters,
}

/// Returns the peak absolute sample of a set of samples.
fn peak_of<'a>(samples: impl IntoIterator<Item = &'a i16>) -> i64 {
    samples.into_iter().map(|value| i64::from(*value).abs()).max().unwrap_or(0)
}

/// Returns the status of a render from its length, its peak and whether it loops.
fn status_of(frames: usize, peak: i64, looped: bool) -> &'static str {
    if frames == 0 || peak == 0 {
        "empty"
    } else if looped {
        "loop"
    } else {
        "ok"
    }
}

/// Returns the loop points as the WAV smpl chunk takes them.
fn wav_loops(marks: Option<(i64, i64)>) -> Option<(u32, u32)> {
    marks.map(|(start, end)| (start.max(0) as u32, end.max(0) as u32))
}

/// Returns the bank column of a sequence entry, the resolved bank after an arrow when it differs.
fn bank_label(bank_id: usize, resolved: usize) -> String {
    if resolved == bank_id {
        bank_id.to_string()
    } else {
        format!("{bank_id}->{resolved}")
    }
}

/// Returns the manifest row of one render, with the name, kind, bank and volume given.
pub fn manifest_row(res: &RenderResult, name: &str, kind: &str, bank: &str, volume: Option<i32>) -> Row {
    let mut row = Row::new(res.index, name, kind, bank, volume, res.duration, res.peak, res.loop_start, res.loop_end, res.status);
    if res.status == "error" {
        row.values[9] = format!("ERROR: {}", res.error);
    }
    row
}

/// Output folder of one batch export, with its manifest rows and progress callbacks.
pub struct Batch<'a> {
    dir: PathBuf,
    format: AudioFormat,
    rows: Vec<Row>,
    counts: Counters,
    progress: &'a mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &'a mut dyn FnMut() -> bool,
    cancelled: bool,
}

impl<'a> Batch<'a> {
    /// Creates the output folder of a batch and returns the batch writing into it.
    fn open(
        dir: PathBuf,
        format: AudioFormat,
        progress: &'a mut dyn FnMut(usize, usize, &RenderResult),
        should_cancel: &'a mut dyn FnMut() -> bool,
    ) -> io::Result<Batch<'a>> {
        std::fs::create_dir_all(&dir)?;
        Ok(Batch { dir, format, rows: Vec::new(), counts: Counters::default(), progress, should_cancel, cancelled: false })
    }

    /// Writes one file of the output folder, a sound in the batch's file format.
    fn write(&self, name: &str, bytes: &[u8]) -> io::Result<()> {
        let (name, bytes) = convert(name, bytes.to_vec(), self.format);
        std::fs::write(self.dir.join(name), bytes)
    }

    /// Adds one manifest row, counted under its status.
    fn row(&mut self, row: Row, status: &str) {
        self.counts.add(status);
        self.rows.push(row);
    }

    /// Reports one result to the caller.
    fn report(&mut self, done: usize, total: usize, res: &RenderResult) {
        (self.progress)(done, total, res);
    }

    /// Asks the caller whether to stop, remembering that it did.
    fn stop(&mut self) -> bool {
        if (self.should_cancel)() {
            self.cancelled = true;
        }
        self.cancelled
    }

    /// Writes the manifest and returns the summary of the batch.
    fn finish(self, arc_id: String, arc_name: String, total: usize, note: Option<String>) -> io::Result<Summary> {
        write_manifest(&self.dir.join("manifest.csv"), &self.rows)?;
        Ok(Summary { arc_id, arc_name, out_dir: self.dir, note, cancelled: self.cancelled, total, counts: self.counts })
    }
}

/// Runs one step per job, reporting the result each step returns and stopping once cancel is asked.
fn run_entries<T>(batch: &mut Batch<'_>, jobs: Vec<T>, mut step: impl FnMut(&mut Batch<'_>, T) -> io::Result<RenderResult>) -> io::Result<()> {
    let total = jobs.len();
    for (done, job) in jobs.into_iter().enumerate() {
        let last = step(batch, job)?;
        batch.report(done + 1, total, &last);
        if batch.stop() {
            break;
        }
    }
    Ok(())
}

/// Writes the variants of one SDAT entry as they come, returning the last one without its audio.
fn keep_sdat(
    batch: &mut Batch<'_>,
    variants: Vec<RenderResult>,
    index: usize,
    entry_name: &str,
    kind: &str,
    volume: Option<i32>,
) -> io::Result<RenderResult> {
    let mut last = RenderResult::default();
    for mut res in variants {
        if let Some(audio) = res.audio.take() {
            let variant = if res.variant.is_empty() { String::new() } else { format!("_{}", res.variant) };
            let file = format!("{index:03}_{}{variant}.wav", sanitize(entry_name));
            batch.write(&file, &wav::encode(&audio, 2, res.sample_rate, wav_loops(res.loop_marks)))?;
        }
        let name = res.name.clone();
        let bank = res.bank_label.clone();
        batch.row(manifest_row(&res, &name, kind, &bank, volume), res.status);
        last = res;
    }
    Ok(last)
}

/// Returns the program variable of a sequence and its groups of equal bank entries, or None when the program is fixed.
pub fn program_choices(sdat: &Sdat, blob: &[u8], offset: usize, bank_id: usize) -> Option<(u8, Vec<Vec<usize>>)> {
    let var = game_program_variable(blob, offset)?;
    let meta = sdat.bank_meta(bank_id)?;
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (position, entry) in meta.entries.iter().enumerate() {
        match groups.iter_mut().find(|group| meta.entries[group[0]] == *entry) {
            Some(group) => group.push(position),
            None => groups.push(vec![position]),
        }
    }
    Some((var, groups))
}

/// Returns the single program choice of an entry as a variable value, or None when the program is fixed.
pub fn preview_variables(sdat: &Sdat, blob: &[u8], entry: &SeqEntry, bank_id: usize) -> Option<(u8, i16)> {
    let (var, groups) = program_choices(sdat, blob, entry.offset?, bank_id)?;
    let meta = sdat.bank_meta(bank_id)?;
    groups.iter().find(|values| meta.entries[values[0]].record != 0).map(|values| (var, values[0] as i16))
}

/// Returns "0, 2-4, 6-12" for sorted values.
fn spans(values: &[usize]) -> String {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &v in values {
        match out.last_mut() {
            Some(last) if v == last.1 + 1 => last.1 = v,
            _ => out.push((v, v)),
        }
    }
    out.iter().map(|&(a, b)| if a == b { format!("{a}") } else { format!("{a}-{b}") }).collect::<Vec<_>>().join(", ")
}

/// Inputs of one sequence render that come from the entry and the caller.
struct Job<'a> {
    blob: &'a [u8],
    start_offset: usize,
    volume: i32,
    priority: i32,
    rate: f64,
    variables: &'a [(u8, i16)],
    /// Values the draws return instead of random ones.
    forced: &'a [Forced],
    /// Unit and muted channels the render taps and leaves out, None for the plain mix.
    view: Option<&'a Channels>,
}

/// Rendering of one sequence entry and what the engine recorded about it.
struct Rendering {
    audio: Vec<i16>,
    looped: bool,
    marks: Option<(i64, i64)>,
    refusals: Vec<(&'static str, i32)>,
    from_driver: bool,
    taps: Option<Recorded>,
}

/// Returns the bank view the engine renders a bank with.
fn engine_bank(sdat: &Sdat, bank_id: usize) -> Result<(Vec<BankEntry>, Vec<Option<Vec<crate::sdat::swar::DecodedWave>>>), String> {
    sdat.bank(bank_id)
        .ok_or_else(|| format!("bank {bank_id} is a NULL/dynamic slot filled at runtime by the game, substitute a real bank with the bank map"))
}

/// Renderer of one sequence entry, the ROM's own sound driver when it takes the sequence, else the engine.
#[derive(Clone)]
pub enum SequenceRenderer {
    Driver(Box<LleRenderer>),
    Engine(Box<LiveRenderer>),
}

impl SequenceRenderer {
    /// Advances one block, returning its interleaved stereo frames when produce is set and the block has any.
    pub fn step(&mut self, produce: bool) -> Result<Option<Vec<i16>>, String> {
        match self {
            SequenceRenderer::Engine(r) => Ok(r.step(produce)),
            SequenceRenderer::Driver(r) => {
                let block = r.step(produce).map_err(|e| e.to_string())?;
                Ok(block.map(|(left, right)| {
                    let mut out = Vec::with_capacity(2 * left.len());
                    for (l, r) in left.iter().zip(&right) {
                        out.push((*l).clamp(-32768, 32767) as i16);
                        out.push((*r).clamp(-32768, 32767) as i16);
                    }
                    out
                }))
            }
        }
    }

    /// Runs without output up to the target frame and returns the frame reached.
    pub fn fast_forward_to(&mut self, target: i64) -> Result<i64, String> {
        match self {
            SequenceRenderer::Engine(r) => Ok(r.fast_forward_to(target)),
            SequenceRenderer::Driver(r) => r.fast_forward_to(target).map_err(|e| e.to_string()),
        }
    }

    /// Returns the number of frames emitted so far.
    pub fn emitted(&self) -> i64 {
        match self {
            SequenceRenderer::Engine(r) => r.emitted,
            SequenceRenderer::Driver(r) => r.emitted,
        }
    }

    /// Returns true when the sequence has ended.
    pub fn finished(&self) -> bool {
        match self {
            SequenceRenderer::Engine(r) => r.finished,
            SequenceRenderer::Driver(r) => r.finished,
        }
    }

    /// Returns the frame where the sound fell silent for good, or None while it has not.
    pub fn cut(&self) -> Option<i64> {
        match self {
            SequenceRenderer::Engine(r) => r.cut,
            SequenceRenderer::Driver(r) => r.cut,
        }
    }

    /// Returns true when a non-zero sample was rendered.
    pub fn audible(&self) -> bool {
        match self {
            SequenceRenderer::Engine(r) => r.audible,
            SequenceRenderer::Driver(r) => r.audible,
        }
    }

    /// Returns the loop points in frames, or None when there is no loop.
    pub fn loop_marks(&self) -> Option<(i64, i64)> {
        match self {
            SequenceRenderer::Engine(r) => r.loop_marks(),
            SequenceRenderer::Driver(r) => r.loop_marks(),
        }
    }

    /// Returns true when a loop has been detected.
    pub fn loop_detected(&self) -> bool {
        match self {
            SequenceRenderer::Engine(r) => r.loop_detected(),
            SequenceRenderer::Driver(r) => r.loop_detected(),
        }
    }

    /// Returns true when the ROM's own sound driver renders this entry.
    pub fn uses_driver(&self) -> bool {
        matches!(self, SequenceRenderer::Driver(_))
    }

    /// Sets the channel view of the mix, None for the plain mix.
    pub fn set_channels(&mut self, view: Option<Channels>) {
        match self {
            SequenceRenderer::Engine(r) => r.channels = view,
            SequenceRenderer::Driver(r) => r.channels = view,
        }
    }

    /// Returns the channel view of the mix, with the taps of the last block.
    pub fn channels(&self) -> Option<&Channels> {
        match self {
            SequenceRenderer::Engine(r) => r.channels.as_ref(),
            SequenceRenderer::Driver(r) => r.channels.as_ref(),
        }
    }
}

/// Returns the renderer of one entry, from the ROM's own sound driver when found, else from the engine.
fn renderer_for(sdat: &Sdat, bank_id: usize, job: &Job<'_>) -> Result<SequenceRenderer, String> {
    if let Some(program) = &sdat.program {
        let (bank, swars) = sdat.raw_bank(bank_id).ok_or_else(|| format!("bank {bank_id} is a NULL/dynamic slot filled at runtime by the game"))?;
        let volume_db = cnv_scale(job.volume as u8);
        if let Ok(r) = LleRenderer::new(
            &program.sections,
            program.entry.clone(),
            job.blob,
            job.start_offset as u32,
            &bank,
            &swars,
            volume_db,
            job.priority as u8,
            job.rate,
            2,
            2.0,
            job.variables,
            job.forced,
        ) {
            return Ok(SequenceRenderer::Driver(Box::new(r)));
        }
    }
    if let Some(slot) = sdat.banks.get(bank_id) {
        if slot.wave_ids.iter().flatten().any(|&wid| usize::from(wid) >= sdat.wave_archives.len()) {
            return Err("list index out of range".to_string());
        }
    }
    let (bank, archives) = engine_bank(sdat, bank_id)?;
    Ok(SequenceRenderer::Engine(Box::new(LiveRenderer::with_variables(
        job.blob.to_vec(),
        job.start_offset,
        bank,
        archives,
        job.volume,
        job.rate,
        2.0,
        job.priority,
        job.variables,
        job.forced,
    ))))
}

/// Returns the live renderer of one entry with a bank and variables already chosen.
pub fn sequence_renderer(
    sdat: &Sdat,
    blob: &[u8],
    entry: &SeqEntry,
    bank_id: usize,
    rate: f64,
    variables: &[(u8, i16)],
    forced: &[Forced],
) -> Result<SequenceRenderer, String> {
    let start_offset = entry.offset.ok_or_else(|| format!("entry {} is null", entry.index))?;
    let job = Job { blob, start_offset, volume: entry.volume, priority: entry.priority, rate, variables, forced, view: None };
    renderer_for(sdat, bank_id, &job)
}

/// Returns the rendering of one entry, from the ROM's own sound driver when found, else from the engine.
fn render_entry(sdat: &Sdat, bank_id: usize, job: &Job<'_>) -> Result<Rendering, String> {
    let mut renderer = renderer_for(sdat, bank_id, job)?;
    renderer.set_channels(job.view.map(|v| Channels::recording(v.unit, v.muted.clone(), recording_step(job.rate as u32))));
    match renderer {
        SequenceRenderer::Driver(mut r) => match r.render(u64::MAX) {
            Ok(audio) => {
                let taps = r.channels.as_mut().and_then(Channels::recorded);
                Ok(Rendering { audio, looped: r.loop_detected(), marks: r.loop_marks(), refusals: Vec::new(), from_driver: true, taps })
            }
            Err(e) => Err(e.to_string()),
        },
        SequenceRenderer::Engine(r) => {
            let rendering = r.render();
            Ok(Rendering {
                audio: rendering.audio,
                looped: rendering.looped,
                marks: rendering.loop_marks,
                refusals: rendering.refusals,
                from_driver: false,
                taps: rendering.taps,
            })
        }
    }
}

/// Returns taps cut or padded to the frames of the output they follow.
fn fit(mut taps: Recorded, frames: usize) -> Recorded {
    let kept = frames.div_ceil(taps.step);
    for tap in taps.taps.iter_mut() {
        tap.resize(kept, 0);
    }
    taps
}

/// Returns the refusals the engine records for an entry that the driver rendered silent.
fn engine_refusals(sdat: &Sdat, bank_id: usize, job: &Job<'_>) -> Result<Vec<(&'static str, i32)>, String> {
    let (bank, archives) = engine_bank(sdat, bank_id)?;
    let mut live = LiveRenderer::with_variables(
        job.blob.to_vec(),
        job.start_offset,
        bank,
        archives,
        job.volume,
        job.rate,
        2.0,
        job.priority,
        job.variables,
        job.forced,
    );
    // far past the end of any sound
    live.fast_forward_to(1 << 62);
    Ok(live.ply.refusals.clone())
}

/// Returns the stereo render of one sequence entry, with its empty reason when silent.
#[allow(clippy::too_many_arguments)]
pub fn render_one(
    sdat: &Sdat,
    blob: &[u8],
    entry: &SeqEntry,
    rate: f64,
    resolver: &BankResolver,
    variables: &[(u8, i16)],
    forced: &[Forced],
    view: Option<&Channels>,
) -> RenderResult {
    let Some(offset) = entry.offset else { return RenderResult::null(entry.index, &entry.name) };
    let resolved = resolver.resolve(sdat, entry.index, entry.bank_id, offset);
    let label = bank_label(entry.bank_id, resolved);
    if entry.volume == 0 {
        // the entry's volume adds the floor of the volume table to every voice, whatever the sequence sets
        let reason = empty_reason(blob, offset, 0, &[]).to_string();
        return RenderResult { bank_label: label, sample_rate: rate as u32, reason, ..RenderResult::bare(entry.index, &entry.name, "empty") };
    }
    let job = Job { blob, start_offset: offset, volume: entry.volume, priority: entry.priority, rate, variables, forced, view };
    let rendering = match render_entry(sdat, resolved, &job) {
        Ok(rendering) => rendering,
        Err(message) => return RenderResult::error(entry.index, &entry.name, entry.bank_id.to_string(), message),
    };
    let peak = peak_of(&rendering.audio);
    let frames = rendering.audio.len() / 2;
    let taps = rendering.taps.map(|taps| fit(taps, frames));
    let mut res =
        RenderResult { index: entry.index, name: entry.name.clone(), bank_label: label, sample_rate: rate as u32, taps, ..RenderResult::default() };
    if frames == 0 || peak == 0 {
        let refusals = if rendering.from_driver {
            match engine_refusals(sdat, resolved, &job) {
                Ok(refusals) => refusals,
                Err(message) => return RenderResult::error(entry.index, &entry.name, entry.bank_id.to_string(), message),
            }
        } else {
            rendering.refusals
        };
        res.status = "empty";
        res.reason = empty_reason(blob, offset, entry.volume, &refusals).to_string();
        return res;
    }
    res.status = status_of(frames, peak, rendering.looped);
    res.duration = frames as f64 / rate;
    res.loop_marks = rendering.marks;
    res.loop_start = rendering.marks.map(|(start, _)| start as f64 / rate);
    res.loop_end = rendering.marks.map(|(_, end)| end as f64 / rate);
    res.peak = peak;
    res.audio = Some(rendering.audio);
    res
}

/// Returns the renders of one entry: one per distinct sound when the game sets its program, times one per way its random choices play.
pub fn render_variants(sdat: &Sdat, blob: &[u8], entry: &SeqEntry, rate: f64, resolver: &BankResolver) -> Vec<RenderResult> {
    let Some(offset) = entry.offset else { return vec![render_one(sdat, blob, entry, rate, resolver, &[], &[], None)] };
    let resolved = resolver.resolve(sdat, entry.index, entry.bank_id, offset);
    let picked = choices(Format::Sseq, blob, offset);
    // each way the random choices play, with what it picks
    let ways: Vec<(String, Vec<Forced>)> = if picked.count() > 1 {
        (0..picked.count()).map(|k| (picked.label(k), picked.forced(k))).collect()
    } else {
        vec![(String::new(), Vec::new())]
    };
    let joined = |parts: [&str; 2], sep: &str| parts.iter().filter(|p| !p.is_empty()).copied().collect::<Vec<_>>().join(sep);
    let Some((var, groups)) = program_choices(sdat, blob, offset, resolved) else {
        if ways.len() == 1 {
            return vec![render_one(sdat, blob, entry, rate, resolver, &[], &[], None)];
        }
        // ways that sound the same make one file, numbered by its first way like the variant it is listed as
        let mut found: Vec<(Vec<usize>, RenderResult)> = Vec::new();
        for (k, (_, forced)) in ways.into_iter().enumerate() {
            let mut res = render_one(sdat, blob, entry, rate, resolver, &[], &forced, None);
            match found.iter_mut().find(|(_, first)| first.audio.is_some() && first.audio == res.audio) {
                Some((same, _)) => same.push(k),
                None => {
                    res.variant = format!("v{k}");
                    found.push((vec![k], res));
                }
            }
        }
        return found
            .into_iter()
            .map(|(ks, mut res)| {
                res.name = format!("{} ({}, {})", entry.name, res.variant, picked.label_of(&ks));
                res
            })
            .collect();
    };
    let mut out = Vec::new();
    for (label, forced) in ways {
        let mut found: Vec<(Vec<usize>, RenderResult)> = Vec::new();
        for values in &groups {
            let res = render_one(sdat, blob, entry, rate, resolver, &[(var, values[0] as i16)], &forced, None);
            if res.status != "ok" && res.status != "loop" {
                continue;
            }
            match found.iter_mut().find(|(_, first)| first.audio == res.audio) {
                Some((same, _)) => same.extend(values.iter().copied()),
                None => found.push((values.clone(), res)),
            }
        }
        if found.is_empty() {
            let mut res = render_one(sdat, blob, entry, rate, resolver, &[], &forced, None);
            if !label.is_empty() {
                res.name = format!("{} ({label})", entry.name);
            }
            out.push(res);
            continue;
        }
        for (mut values, mut res) in found {
            values.sort_unstable();
            let program = format!("program from variable {var}: {}", spans(&values));
            res.name = format!("{} ({})", entry.name, joined([&program, &label], ", "));
            out.push(res);
        }
    }
    // the renders are the entry's variants, numbered in order from 0
    if out.len() > 1 {
        for (k, res) in out.iter_mut().enumerate() {
            res.variant = format!("v{k}");
            res.name = res.name.replacen(&format!("{} (", entry.name), &format!("{} ({}, ", entry.name, res.variant), 1);
        }
    }
    out
}

/// Returns whether a program of a bank sounds a key, refused as the engine refuses a note-on: no program, an empty slot, a key out of its
/// ranges or a wave its archives do not hold.
fn bank_sounds(bank: &[BankEntry], waves: &[usize], program: i32, key: i32) -> bool {
    let Some(entry) = usize::try_from(program).ok().and_then(|p| bank.get(p)) else { return false };
    let (record, note) = match entry.record {
        16 => {
            let (Some(first), Some(last)) = (entry.notes.first(), entry.notes.last()) else { return false };
            if key < i32::from(first.low_note) || key > i32::from(last.high_note) {
                return false;
            }
            let Some(note) = entry.notes.get((key - i32::from(first.low_note)) as usize) else { return false };
            ((note.record & 0xFF) as u8, Some(note))
        }
        17 => {
            let Some(note) = entry.notes.iter().find(|note| key <= i32::from(note.high_note)) else { return false };
            ((note.record & 0xFF) as u8, Some(note))
        }
        record => (record, entry.notes.first()),
    };
    match record {
        1 => note.is_some_and(|note| waves.get(usize::from(note.wave_archive)).is_some_and(|&count| usize::from(note.wave) < count)),
        2 | 3 => true,
        _ => false,
    }
}

/// Returns the numbers of the tracks of a sequence that play a note its bank can sound, in order, every track with notes when the bank is not there.
pub fn entry_tracks(sdat: &Sdat, blob: &[u8], start: usize, bank_id: usize) -> Vec<u8> {
    let Some((bank, swars)) = sdat.raw_bank(bank_id) else { return crate::choices::sequence_tracks(Format::Sseq, blob, start, &|_, _| true) };
    let bank = crate::sdat::sbnk::parse(&bank);
    let waves: Vec<usize> = swars.iter().map(|swar| swar.as_deref().map_or(0, |data| crate::sdat::swar::parse(data).len())).collect();
    crate::choices::sequence_tracks(Format::Sseq, blob, start, &|program, key| bank_sounds(&bank, &waves, program, key))
}

/// Returns the masks of the tracks each state of the game leaves muted on a sequence, empty when its code does not tie any to it.
pub fn sequence_mixes(sdat: &Sdat, sid: usize) -> &[u16] {
    let mixes = sdat.program.as_ref().and_then(|program| u32::try_from(sid).ok().and_then(|q| program.mixes.sequences.get(&q)));
    mixes.map_or(&[], Vec::as_slice)
}

/// Returns the renders of a sequence with each set of tracks its game leaves muted, one per state of its code.
///
/// A mix that sounds like the plain renders or an earlier mix, or that leaves nothing heard, makes no file.
pub fn render_mixes(
    sdat: &Sdat,
    blob: &[u8],
    entry: &SeqEntry,
    rate: f64,
    resolver: &BankResolver,
    masks: &[u16],
    plain: &[RenderResult],
) -> Vec<RenderResult> {
    let mut out: Vec<RenderResult> = Vec::new();
    for &mask in masks {
        let tracks: Vec<usize> = (0..16).filter(|&t| mask >> t & 1 != 0).collect();
        let view = Channels::new(Unit::Tracks, (0..16).map(|t| mask >> t & 1 != 0).collect());
        let mut res = render_one(sdat, blob, entry, rate, resolver, &[], &[], Some(&view));
        res.taps = None;
        if !matches!(res.status, "ok" | "loop") || plain.iter().chain(&out).any(|other| other.audio.is_some() && other.audio == res.audio) {
            continue;
        }
        res.variant = format!("m{}", out.len() + 1);
        let noun = if tracks.len() == 1 { "track" } else { "tracks" };
        res.name = format!("{} (mix {}: {noun} {} muted)", entry.name, out.len() + 1, spans(&tracks));
        out.push(res);
    }
    out
}

/// Returns the parsed stream of a stream slot, or the message for a slot that cannot be read.
fn parse_stream(sdat: &Sdat, index: usize) -> Result<Strm, String> {
    let slot = sdat.streams.get(index).ok_or_else(|| "list index out of range".to_string())?;
    let file_id = slot.file_id.ok_or_else(|| format!("stream {index} is null"))?;
    let parsed = Strm::parse(sdat.file(file_id))?;
    match parsed.unsupported_codec() {
        Some(wave_type) => Err(format!("STRM wave type {wave_type} not supported")),
        None => Ok(parsed),
    }
}

/// Returns the render of one SDAT stream at its own rate, with its channels for the WAV file.
pub fn render_strm_one(sdat: &Sdat, stream_id: usize, name: &str, keep_audio: bool, muted: Option<&[bool]>) -> (RenderResult, Option<Pcm>) {
    let strm = match parse_stream(sdat, stream_id) {
        Ok(strm) => strm,
        Err(message) => return (RenderResult::error(stream_id, name, String::new(), message), None),
    };
    let count = strm.channels;
    let interleaved = strm.decode();
    let frames = if count == 0 { 0 } else { interleaved.len() / count };
    let rate = u32::from(strm.sample_rate);
    let loop_marks = strm.loop_points().map(|(start, end)| (i64::from(start), i64::from(end)));
    let mut pcm = Pcm { rate, channels: deinterleave(&interleaved, count), loop_marks };
    let taps = file_view(&mut pcm, muted);
    let stereo = pcm.stereo();
    let mut res = RenderResult { index: stream_id, name: name.to_string(), rate: Some(rate), sample_rate: rate, taps, ..RenderResult::default() };
    res.status = status_of(frames, pcm.peak(), loop_marks.is_some());
    res.duration = if frames == 0 { 0.0 } else { frames as f64 / f64::from(rate) };
    res.loop_start = loop_marks.map(|(start, _)| start as f64 / f64::from(rate));
    res.loop_end = loop_marks.map(|(_, end)| end as f64 / f64::from(rate));
    res.peak = peak_of(&stereo);
    if keep_audio {
        res.audio = Some(stereo);
    }
    (res, Some(pcm))
}

/// Taps the channels of a sound played from its file and silences the muted ones, None without muted flags.
fn file_view(pcm: &mut Pcm, muted: Option<&[bool]>) -> Option<Recorded> {
    muted.map(|muted| file_channels(&mut pcm.channels, muted, recording_step(pcm.rate)))
}

/// Returns the planar channels of interleaved samples with the given channel count.
fn deinterleave(interleaved: &[i16], count: usize) -> Vec<Vec<i16>> {
    (0..count).map(|c| interleaved.iter().skip(c).step_by(count).copied().collect()).collect()
}

/// Returns the reason a CSAR sound rendered empty, or an empty string.
fn ctr_empty_reason(sound: &CtrSound, stats: &RenderStats) -> &'static str {
    if stats.body_empty {
        "unused slot"
    } else if stats.notes > 0 && stats.notes == stats.rejected {
        "notes rejected by bank"
    } else if sound.volume == Some(0) {
        "entry volume zero"
    } else {
        ""
    }
}

/// Returns the render of one CSAR sound, or of one stereo layer of a multi-channel stream.
pub fn render_ctr_one(
    archive: &mut CtrArchive,
    sound: &CtrSound,
    rate: f64,
    keep_audio: bool,
    layer: Option<usize>,
    cancel: Option<&Cancel>,
) -> (RenderResult, Option<Pcm>) {
    if sound.volume == Some(0) && matches!(sound.kind, "sequence" | "wave") {
        // the sound's volume adds the floor of the volume table to every voice, whatever the sequence sets
        let res = RenderResult { bank_label: sound.kind_label().to_string(), ..RenderResult::bare(sound.index, &sound.name, "empty") };
        // an empty render rather than none, so variants that are all silent still make one
        let pcm = Pcm { rate: rate as u32, channels: vec![Vec::new(); 2], loop_marks: None };
        return (RenderResult { reason: "entry volume zero".to_string(), ..res }, Some(pcm));
    }
    let mut stats = RenderStats::default();
    let mut rendered = match archive.render(sound, rate, layer, &mut stats, cancel) {
        Ok(rendered) => rendered,
        Err(crate::dse::Error::Cancelled) => {
            return (RenderResult::bare(sound.index, &sound.name, "cancelled"), None);
        }
        Err(error) => return (RenderResult::error(sound.index, &sound.name, String::new(), error.to_string()), None),
    };
    let taps = rendered.taps.take();
    let pcm = Pcm::from(rendered);
    let frames = pcm.frames();
    let peak = pcm.peak();
    let rate_native = f64::from(pcm.rate);
    let status = status_of(frames, peak, pcm.loop_marks.is_some());
    let mut res = RenderResult {
        index: sound.index,
        name: sound.name.clone(),
        status,
        bank_label: sound.kind_label().to_string(),
        rate: Some(pcm.rate),
        sample_rate: pcm.rate,
        taps,
        ..RenderResult::default()
    };
    res.duration = if frames == 0 || rate_native == 0.0 { 0.0 } else { frames as f64 / rate_native };
    res.loop_start = pcm.loop_marks.map(|(start, _)| start as f64 / rate_native);
    res.loop_end = pcm.loop_marks.map(|(_, end)| end as f64 / rate_native);
    res.peak = peak;
    if status == "empty" {
        res.reason = ctr_empty_reason(sound, &stats).to_string();
    }
    if keep_audio {
        res.audio = Some(pcm.stereo());
    }
    (res, Some(pcm))
}

/// Returns the reason a DSE sound rendered empty, or an empty string.
fn dse_empty_reason(entry: &DseEntry, stats: &[(&'static str, usize)]) -> &'static str {
    if let Some(&(first, _)) = stats.first() {
        // the reason met first wins a tie
        let mut best = (first, 0);
        for &(reason, count) in stats {
            if count > best.1 {
                best = (reason, count);
            }
        }
        return best.0;
    }
    if !entry.events.is_empty() && !entry.events.iter().any(|event| matches!(event, Event::On { .. })) {
        "no notes"
    } else {
        ""
    }
}

/// Returns the text for a SADL that does not decode.
fn sadl_error(data: &[u8], error: &crate::dse::Error) -> String {
    match error {
        crate::dse::Error::NotSadl => format!("not a SADL file (magic {})", repr_bytes(&data[..data.len().min(4)])),
        crate::dse::Error::UnsupportedCodec(codec) => format!("SADL codec 0x{codec:x} not supported (only Procyon 0xb0)"),
        other => other.to_string(),
    }
}

/// Returns the label of a DSE sound kind.
fn dse_kind_label(kind: &str) -> &'static str {
    match kind {
        "seq" => "Music sequence (SMDL)",
        "sfx" => "Sound effect (SEDL)",
        _ => "Stream (SADL)",
    }
}

/// Returns the render of one DSE sound at its own rate and loop points.
pub fn render_dse_one(archive: &DseArchive, entry: &DseEntry, rate: f64, keep_audio: bool, muted: Option<&[bool]>) -> (RenderResult, Option<Pcm>) {
    let (samples, out_rate, loop_marks, stats, tracks) = match entry.stream {
        Some(index) => match crate::dse::sadl::decode(&archive.streams[index]) {
            Ok((out_rate, samples, points)) => (samples, out_rate, points.map(|(a, b)| (i64::from(a), i64::from(b))), Vec::new(), None),
            Err(error) => return (RenderResult::error(entry.index, &entry.name, String::new(), sadl_error(&archive.streams[index], &error)), None),
        },
        None => {
            // the sequencer's voices take no hardware channel, so its view is by track
            let view = muted.map(|m| Channels::recording(Unit::Tracks, m.to_vec(), recording_step(rate as u32)));
            let (samples, stats, tracks) = crate::dse::synth::render_counted(
                Arc::clone(&entry.events),
                entry.tpqn,
                entry.ntrk,
                Arc::clone(&archive.banks[entry.preset]),
                Arc::clone(&archive.banks[entry.bank]),
                rate as u32,
                0.7,
                view,
            );
            (samples, rate as u32, None, stats, tracks)
        }
    };
    let mut pcm = Pcm { rate: out_rate, channels: deinterleave(&samples, 2), loop_marks };
    // a stream's channels are those of its file
    let taps = if entry.stream.is_some() { file_view(&mut pcm, muted) } else { tracks };
    let samples = pcm.interleaved();
    let frames = samples.len() / 2;
    let peak = peak_of(&samples);
    let status = status_of(frames, peak, loop_marks.is_some());
    let rate_native = f64::from(out_rate);
    let mut res = RenderResult {
        index: entry.index,
        name: entry.name.clone(),
        status,
        bank_label: dse_kind_label(entry.kind).to_string(),
        taps,
        rate: Some(out_rate),
        sample_rate: out_rate,
        ..RenderResult::default()
    };
    res.duration = if frames == 0 { 0.0 } else { frames as f64 / rate_native };
    res.loop_start = loop_marks.map(|(start, _)| start as f64 / rate_native);
    res.loop_end = loop_marks.map(|(_, end)| end as f64 / rate_native);
    res.peak = peak;
    if status == "empty" {
        res.reason = dse_empty_reason(entry, &stats).to_string();
    }
    if keep_audio {
        res.audio = Some(pcm.stereo());
    }
    (res, Some(pcm))
}

/// Returns the sequences of an SDAT as the `SSEQ` folder, one WAV per playable variant.
#[allow(clippy::too_many_arguments)]
pub fn rip_sequences(
    sdat: &Sdat,
    seq_ids: &[usize],
    out_root: &Path,
    format: AudioFormat,
    rate: f64,
    overrides: &[(usize, Vec<usize>)],
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let mut batch = Batch::open(out_root.join("SSEQ"), format, progress, should_cancel)?;
    let mut note = None;
    let jobs: Vec<usize> = seq_ids.to_vec();
    run_entries(&mut batch, jobs, |batch, sid| {
        let Some(sequence) = sdat.sequences.get(sid).filter(|sequence| sequence.file_id.is_some()) else {
            let name = format!("SSEQ_{sid}");
            let res = RenderResult::error(sid, &name, String::new(), format!("sequence {sid} is null"));
            batch.row(manifest_row(&res, &name, "seq", "", None), "error");
            return Ok(res);
        };
        let name = sequence.name.clone().unwrap_or_else(|| format!("SSEQ_{sid}"));
        let bank_id = usize::from(sequence.bank_id);
        let volume = i32::from(sequence.volume);
        let file_id = sequence.file_id.unwrap_or_default();
        let Some(blob) = sdat.sequence_events(file_id) else {
            let text = unpack_short(sdat.file(file_id).len(), 0x18, 4).unwrap_or_default();
            let res = RenderResult::error(sid, &name, bank_id.to_string(), text);
            batch.row(manifest_row(&res, &name, "seq", &bank_id.to_string(), Some(volume)), "error");
            return Ok(res);
        };
        let targets = [Target { index: sid, bank_id, offset: Some(0) }];
        let resolver = BankResolver::new(sdat, &targets, &blob, overrides);
        if note.is_none() {
            note = resolver.note();
        }
        let entry = SeqEntry { index: sid, name: name.clone(), bank_id, volume, priority: i32::from(sequence.channel_pressure), offset: Some(0) };
        let mut variants = render_variants(sdat, &blob, &entry, rate, &resolver);
        let mixes = render_mixes(sdat, &blob, &entry, rate, &resolver, sequence_mixes(sdat, sid), &variants);
        // with its mixes, the whole sequence is mix 0, so every file of the sequence has its suffix
        if let [whole] = variants.as_mut_slice() {
            if !mixes.is_empty() && whole.variant.is_empty() {
                whole.variant = "m0".to_string();
                whole.name = format!("{} (mix 0: all tracks)", entry.name);
            }
        }
        variants.extend(mixes);
        keep_sdat(batch, variants, sid, &name, "seq", Some(volume))
    })?;
    let total = seq_ids.len();
    let mut summary = batch.finish("SSEQ".to_string(), "SSEQ (music)".to_string(), total, None)?;
    summary.note = note;
    Ok(summary)
}

/// Returns one sequence archive as its own folder, one WAV per playable variant.
#[allow(clippy::too_many_arguments)]
pub fn rip_archive(
    sdat: &Sdat,
    arc_id: usize,
    out_root: &Path,
    format: AudioFormat,
    rate: f64,
    overrides: &[(usize, Vec<usize>)],
    only: Option<&[usize]>,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let archive = sdat
        .sequence_archives
        .get(arc_id)
        .filter(|archive| archive.file_id.is_some())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("sequence archive {arc_id} is null")))?;
    let name = archive.name.clone().unwrap_or_else(|| format!("SEQARC_{arc_id}"));
    let targets: Vec<Target> = archive
        .entries
        .iter()
        .enumerate()
        .map(|(position, entry)| Target { index: position, bank_id: usize::from(entry.bank_id), offset: usize::try_from(entry.offset).ok() })
        .collect();
    let resolver = BankResolver::new(sdat, &targets, &archive.events, overrides);
    let todo: Vec<(usize, &ArchiveEntry)> =
        archive.entries.iter().enumerate().filter(|(position, _)| only.map_or(true, |wanted| wanted.contains(position))).collect();
    let total = todo.len();
    let mut batch = Batch::open(out_root.join(sanitize(&format!("{arc_id:03}_{name}"))), format, progress, should_cancel)?;
    run_entries(&mut batch, todo, |batch, (position, entry)| {
        let sound_name = entry.name.clone().unwrap_or_else(|| format!("SEQ_{position}"));
        let seq = SeqEntry {
            index: position,
            name: sound_name.clone(),
            bank_id: usize::from(entry.bank_id),
            volume: i32::from(entry.volume),
            priority: i32::from(entry.channel_pressure),
            offset: usize::try_from(entry.offset).ok(),
        };
        let variants = render_variants(sdat, &archive.events, &seq, rate, &resolver);
        // a null slot has no volume to report
        let volume = seq.offset.map(|_| seq.volume);
        keep_sdat(batch, variants, position, &sound_name, "sfx", volume)
    })?;
    batch.finish(arc_id.to_string(), name, total, resolver.note())
}

/// Returns the SDAT streams as the `STRM` folder, each at its native rate.
pub fn rip_streams(
    sdat: &Sdat,
    stream_ids: &[usize],
    out_root: &Path,
    format: AudioFormat,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let mut batch = Batch::open(out_root.join("STRM"), format, progress, should_cancel)?;
    let jobs: Vec<usize> = stream_ids.to_vec();
    run_entries(&mut batch, jobs, |batch, sid| {
        let name = match sdat.streams.get(sid) {
            Some(slot) if slot.file_id.is_some() => slot.name.clone().unwrap_or_else(|| format!("STRM_{sid}")),
            _ => format!("STRM_{sid}"),
        };
        let volume = sdat.streams.get(sid).filter(|slot| slot.file_id.is_some()).map(|slot| i32::from(slot.volume));
        let (res, pcm) = render_strm_one(sdat, sid, &name, false, None);
        if let (true, Some(pcm)) = (res.status == "ok" || res.status == "loop", pcm) {
            let file = format!("{sid:03}_{}.wav", sanitize(&name));
            batch.write(&file, &wav::encode(&pcm.interleaved(), pcm.channels.len() as u16, pcm.rate, wav_loops(pcm.loop_marks)))?;
        }
        batch.row(manifest_row(&res, &name, "strm", "", volume), res.status);
        Ok(res)
    })?;
    batch.finish("STRM".to_string(), "STRM (streams)".to_string(), stream_ids.len(), None)
}

/// Returns the stereo layers a sound has, one for anything but a multi-channel stream.
fn layer_count(archive: &CtrArchive, sound: &CtrSound) -> usize {
    match sound.kind_label() {
        "strm" => archive.stream_layers(sound).unwrap_or(1),
        "req" | "evt" | "seq" => archive.request_variants(sound),
        _ => 1,
    }
}

/// Returns the number of files a sound produces in the chosen stream mode.
fn stream_files(archive: &CtrArchive, sound: &CtrSound, layers: Option<&HashMap<usize, BTreeSet<usize>>>, mode: StreamMode) -> usize {
    let n = layer_count(archive, sound);
    if matches!(sound.kind_label(), "req" | "evt" | "seq") {
        // a request writes one file per draw, an event or a sequence one per variant, whatever the stream mode
        return match layers.and_then(|wanted| wanted.get(&sound.index)) {
            Some(wanted) if !wanted.is_empty() => wanted.len(),
            _ => n,
        };
    }
    if n <= 1 {
        return 1;
    }
    let n = match layers.and_then(|wanted| wanted.get(&sound.index)) {
        Some(wanted) if !wanted.is_empty() => wanted.len(),
        _ => n,
    };
    match mode {
        StreamMode::Multiple => n,
        StreamMode::Single => 1,
        StreamMode::Both => n + 1,
    }
}

/// Returns the layers to render of a multi-channel stream, the wanted ones or all.
fn wanted_layers(total_layers: usize, layers: Option<&HashMap<usize, BTreeSet<usize>>>, index: usize) -> Vec<usize> {
    match layers.and_then(|wanted| wanted.get(&index)) {
        Some(wanted) if !wanted.is_empty() => wanted.iter().copied().collect(),
        _ => (0..total_layers).collect(),
    }
}

/// Returns the summary of one 3DS sound folder written as WAV files and a manifest, shaped by the stream mode and layers.
#[allow(clippy::too_many_arguments)]
pub fn rip_ctr_folder(
    archive: &mut CtrArchive,
    folder: &str,
    out_root: &Path,
    format: AudioFormat,
    rate: f64,
    only: Option<&[usize]>,
    layers: Option<&HashMap<usize, BTreeSet<usize>>>,
    stream_mode: StreamMode,
    all_groups: bool,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let members: Vec<CtrSound> = archive
        .folders
        .iter()
        .find(|candidate| candidate.key == folder)
        .map(|candidate| candidate.sounds.iter().filter(|sound| only.map_or(true, |wanted| wanted.contains(&sound.index))).cloned().collect())
        .unwrap_or_default();
    let total = members.len();
    let mut total_files: usize = members.iter().map(|sound| stream_files(archive, sound, layers, stream_mode)).sum();
    let unapplied_before = archive.unapplied.clone();
    let mut batch = Batch::open(out_root.join(sanitize(folder)), format, progress, should_cancel)?;
    let mut written = 0usize;
    for sound in &members {
        let kind = sound.kind_label();
        let bank = sound.bank_cell();
        let volume = sound.volume.map(i32::from);
        let (res, pcm) = render_ctr_one(archive, sound, rate, false, None, None);
        let mut files = 0usize;
        let choices = if kind == "seq" { layer_count(archive, sound) } else { 1 };
        if choices > 1 && res.status != "error" {
            // each variant of the sequence's random choices is its own file whatever the random render gave, variants that sound the same make one
            let picked = archive.sequence_choices(sound);
            let mut found: Vec<(Vec<usize>, RenderResult, Option<Pcm>)> = Vec::new();
            for k in wanted_layers(choices, layers, sound.index) {
                let (variant_res, variant_pcm) = render_ctr_one(archive, sound, rate, false, Some(k), None);
                let samples = variant_pcm.as_ref().map(Pcm::interleaved);
                match found.iter_mut().find(|(_, _, pcm)| samples.is_some() && pcm.as_ref().map(Pcm::interleaved) == samples) {
                    Some((same, _, _)) => same.push(k),
                    None => found.push((vec![k], variant_res, variant_pcm)),
                }
            }
            for (ks, variant_res, variant_pcm) in found {
                let first = ks[0];
                if let Some(variant_pcm) = variant_pcm.filter(|_| variant_res.status == "ok" || variant_res.status == "loop") {
                    batch.write(&format!("{}_v{first}.wav", sanitize(&sound.name)), &ctr_archive::encode(&variant_pcm))?;
                }
                let name = format!("{} (v{first}, {})", sound.name, picked.label_of(&ks));
                batch.row(manifest_row(&variant_res, &name, kind, &bank, volume), variant_res.status);
                files += 1;
                written += 1;
                batch.report(written, total_files, &variant_res);
            }
        } else if all_groups && res.status == "error" && res.error.contains(" one of: ") {
            // one file per group variant of the bank
            let labels: Vec<String> =
                res.error.split_once(" one of: ").map(|(_, rest)| rest.split(", ").map(String::from).collect()).unwrap_or_default();
            let previous = archive.prefer_group().unwrap_or_default();
            for label in labels {
                archive.set_prefer_group(&label);
                let (sub, sub_pcm) = render_ctr_one(archive, sound, rate, false, None, None);
                let Some(sub_pcm) = sub_pcm.filter(|_| sub.status == "ok" || sub.status == "loop") else { continue };
                let file = format!("{}__{}.wav", sanitize(&sound.name), sanitize(&label));
                batch.write(&file, &ctr_archive::encode(&sub_pcm))?;
                let name = format!("{} ({label})", sound.name);
                batch.row(manifest_row(&sub, &name, kind, &bank, volume), sub.status);
                files += 1;
                written += 1;
                total_files += 1;
                batch.report(written, total_files, &sub);
            }
            archive.set_prefer_group(&previous);
        } else if let (Some(pcm), true) = (pcm, res.status == "ok" || res.status == "loop") {
            let total_layers = layer_count(archive, sound);
            if matches!(kind, "req" | "evt") && total_layers > 1 {
                // each draw of a request and each variant of an event is its own file
                for k in wanted_layers(total_layers, layers, sound.index) {
                    let (variant_res, variant_pcm) = render_ctr_one(archive, sound, rate, false, Some(k), None);
                    // a variant of an event is v, a draw of a request is d
                    let tag = format!("{}{k}", if kind == "evt" { "v" } else { "d" });
                    if let Some(variant_pcm) = variant_pcm.filter(|_| variant_res.status == "ok" || variant_res.status == "loop") {
                        batch.write(&format!("{}_{tag}.wav", sanitize(&sound.name)), &ctr_archive::encode(&variant_pcm))?;
                    }
                    let label = archive.layer_label(sound, k);
                    let name = if label.is_empty() { format!("{} ({tag})", sound.name) } else { format!("{} ({tag}, {label})", sound.name) };
                    batch.row(manifest_row(&variant_res, &name, kind, &bank, volume), variant_res.status);
                    files += 1;
                    written += 1;
                    batch.report(written, total_files, &variant_res);
                }
            } else if total_layers > 1 {
                // a multi-channel file keeps every layer in channel order
                if stream_mode == StreamMode::Single || stream_mode == StreamMode::Both {
                    batch.write(&format!("{}.wav", sanitize(&sound.name)), &ctr_archive::encode(&pcm))?;
                    let name = format!("{} ({} ch)", sound.name, total_layers * 2);
                    batch.row(manifest_row(&res, &name, kind, &bank, volume), res.status);
                    files += 1;
                    written += 1;
                    batch.report(written, total_files, &res);
                }
                if stream_mode == StreamMode::Multiple || stream_mode == StreamMode::Both {
                    for k in wanted_layers(total_layers, layers, sound.index) {
                        let (layer_res, layer_pcm) = render_ctr_one(archive, sound, rate, false, Some(k), None);
                        if let Some(layer_pcm) = layer_pcm {
                            let file = format!("{}_c{}-{}.wav", sanitize(&sound.name), 2 * k, 2 * k + 1);
                            batch.write(&file, &ctr_archive::encode(&layer_pcm))?;
                        }
                        let name = format!("{} (ch {}-{})", sound.name, 2 * k, 2 * k + 1);
                        batch.row(manifest_row(&layer_res, &name, kind, &bank, volume), layer_res.status);
                        files += 1;
                        written += 1;
                        batch.report(written, total_files, &layer_res);
                    }
                }
            } else {
                batch.write(&format!("{}.wav", sanitize(&sound.name)), &ctr_archive::encode(&pcm))?;
                batch.row(manifest_row(&res, &sound.name, kind, &bank, volume), res.status);
                files = 1;
                written += 1;
                batch.report(written, total_files, &res);
            }
        }
        if files == 0 {
            batch.row(manifest_row(&res, &sound.name, kind, &bank, volume), res.status);
            batch.report(written, total_files, &res);
        }
        if batch.stop() {
            break;
        }
    }
    let mut new_unapplied: Vec<(&str, usize)> = archive
        .unapplied
        .iter()
        .filter(|(name, count)| **count > unapplied_before.get(*name).copied().unwrap_or(0))
        .map(|(name, count)| (*name, count - unapplied_before.get(name).copied().unwrap_or(0)))
        .collect();
    new_unapplied.sort_unstable();
    let note = (!new_unapplied.is_empty()).then(|| {
        let list: Vec<String> = new_unapplied.iter().map(|(name, count)| format!("{name} x{count}")).collect();
        format!("parsed-but-unapplied commands (fidelity caveats): {}", list.join(", "))
    });
    batch.finish(folder.to_string(), folder.to_string(), total, note)
}

/// Returns one DSE folder as WAV files and a manifest, with duplicate names given the entry index.
#[allow(clippy::too_many_arguments)]
pub fn rip_dse_folder(
    archive: &DseArchive,
    folder: &str,
    out_root: &Path,
    format: AudioFormat,
    rate: f64,
    only: Option<&[usize]>,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let kind = match folder {
        "SEQ" => "seq",
        "SFX" => "sfx",
        _ => "stream",
    };
    let mut members: Vec<&DseEntry> = archive.entries.iter().filter(|entry| entry.kind == kind).collect();
    members.sort_by(|a, b| a.name.cmp(&b.name));
    let todo: Vec<&DseEntry> = members.into_iter().filter(|entry| only.map_or(true, |wanted| wanted.contains(&entry.index))).collect();
    let total = todo.len();
    let mut batch = Batch::open(out_root.join(sanitize(folder)), format, progress, should_cancel)?;
    let mut seen: HashSet<String> = HashSet::new();
    run_entries(&mut batch, todo, |batch, entry| {
        let (res, pcm) = render_dse_one(archive, entry, rate, false, None);
        if let (true, Some(pcm)) = (res.status == "ok" || res.status == "loop", pcm) {
            let mut name = sanitize(&entry.name);
            if seen.contains(&name) {
                name = format!("{name}_{}", entry.index);
            }
            seen.insert(name.clone());
            batch.write(&format!("{name}.wav"), &wav::encode(&pcm.interleaved(), 2, pcm.rate, wav_loops(pcm.loop_marks)))?;
        }
        batch.row(manifest_row(&res, &res.name, entry.kind, &entry.bank_name, None), res.status);
        Ok(res)
    })?;
    batch.finish(folder.to_string(), folder.to_string(), total, None)
}

/// Renders one variant of an SDFD sound with the game's driver.
pub fn render_sdfd_one(
    archive: &SdfdArchive,
    sound: &SdfdSound,
    variant: usize,
    rate: f64,
    keep_audio: bool,
    view: Option<Channels>,
    cancel: Option<&Cancel>,
) -> (RenderResult, Option<Pcm>) {
    let name = sound.name();
    let view = view.map(|v| Channels::recording(Unit::Voices, v.muted, recording_step(rate as u32)));
    let rendered = match archive.render(sound.index, variant, rate, view, cancel) {
        Ok(rendered) => rendered,
        Err(crate::dse::Error::Cancelled) => return (RenderResult::bare(sound.index, &name, "cancelled"), None),
        Err(error) => return (RenderResult::error(sound.index, &name, sound.kind.to_string(), error.to_string()), None),
    };
    let loop_marks = rendered.loop_points.map(|(start, end)| (i64::from(start), i64::from(end)));
    let pcm = Pcm { rate: rate as u32, channels: vec![rendered.left, rendered.right], loop_marks };
    let samples = pcm.interleaved();
    let frames = samples.len() / 2;
    let peak = peak_of(&samples);
    let status = status_of(frames, peak, loop_marks.is_some());
    let mut res = RenderResult {
        index: sound.index,
        name,
        status,
        bank_label: sound.kind.to_string(),
        taps: rendered.taps,
        rate: Some(rate as u32),
        sample_rate: rate as u32,
        ..RenderResult::default()
    };
    res.duration = frames as f64 / rate;
    res.loop_start = loop_marks.map(|(start, _)| start as f64 / rate);
    res.loop_end = loop_marks.map(|(_, end)| end as f64 / rate);
    res.peak = peak;
    if keep_audio {
        res.audio = Some(pcm.stereo());
    }
    (res, Some(pcm))
}

/// Decodes one sample of an SDFD block at its own rate, as its raw data plays.
pub fn render_sdfd_sample(archive: &SdfdArchive, block: usize, offset: usize, keep_audio: bool, muted: Option<&[bool]>) -> RenderResult {
    let name = format!("sample {offset:#x}");
    let Some((samples, rate, loop_start)) = archive.sample_pcm(block, offset) else {
        return RenderResult::error(offset, &name, String::new(), "unreadable sample".to_string());
    };
    let looped = loop_to_end(loop_start, samples.len());
    stored_result(offset, name, vec![samples], rate, looped, keep_audio, muted).0
}

/// Exports one folder of an SDFD archive, one WAV per variant of each sound, the wanted variants only when given.
#[allow(clippy::too_many_arguments)]
pub fn rip_sdfd_folder(
    archive: &SdfdArchive,
    folder: &str,
    out_root: &Path,
    format: AudioFormat,
    rate: f64,
    only: Option<&[usize]>,
    variants: Option<&HashMap<usize, BTreeSet<usize>>>,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let members = archive.folders().into_iter().find(|(key, _)| key == folder).map(|(_, members)| members).unwrap_or_default();
    let todo: Vec<usize> = members.into_iter().filter(|index| only.is_none_or(|wanted| wanted.contains(index))).collect();
    let total: usize = todo.iter().map(|&index| archive.sound(index).map_or(1, |sound| sound.variants.len().max(1))).sum();
    let mut batch = Batch::open(out_root.join(sanitize(folder)), format, progress, should_cancel)?;
    run_entries(&mut batch, todo, |batch, index| {
        let sound = archive.sound(index).expect("a folder lists the archive's sounds");
        let count = sound.variants.len().max(1);
        let wanted: Vec<usize> = match variants.and_then(|chosen| chosen.get(&index)) {
            Some(chosen) if !chosen.is_empty() => chosen.iter().copied().filter(|&k| k < count).collect(),
            _ => (0..count).collect(),
        };
        let mut last = None;
        for k in wanted {
            let (res, pcm) = render_sdfd_one(archive, sound, k, rate, false, None, None);
            let file = if count > 1 { format!("{}_v{k}", sanitize(&sound.name())) } else { sanitize(&sound.name()) };
            if let (true, Some(pcm)) = (res.status == "ok" || res.status == "loop", pcm) {
                batch.write(&format!("{file}.wav"), &wav::encode(&pcm.interleaved(), 2, pcm.rate, wav_loops(pcm.loop_marks)))?;
            }
            let label = sound.variant_label(k);
            let name = match (count > 1, label.is_empty()) {
                (true, true) => format!("{} (v{k})", sound.name()),
                (true, false) => format!("{} (v{k}, {label})", sound.name()),
                (false, true) => sound.name(),
                (false, false) => format!("{} ({label})", sound.name()),
            };
            batch.row(manifest_row(&res, &name, sound.kind, "", Some(sound.volume as i32)), res.status);
            last = Some(res);
        }
        Ok(last.unwrap_or_else(|| RenderResult::error(index, &sound.name(), sound.kind.to_string(), String::new())))
    })?;
    batch.finish(folder.to_string(), folder.to_string(), total, None)
}

/// Returns the kind of a bank file's entries for the manifest: a streamed file or a loaded bank.
fn sbin_kind(streamed: bool) -> &'static str {
    if streamed {
        "stream"
    } else {
        "sample"
    }
}

/// Decodes one entry of a bank file at its own rate, looping where the game's engine loops it.
pub fn render_sbin_one(archive: &SbinArchive, file: usize, entry: usize, keep_audio: bool, muted: Option<&[bool]>) -> (RenderResult, Option<Pcm>) {
    let Some(bank) = archive.files.get(file) else {
        return (RenderResult::error(entry, "", String::new(), "file index out of range".to_string()), None);
    };
    let name = bank.entry_name(entry);
    let Some((samples, rate, marks)) = bank.pcm(entry) else {
        return (RenderResult::error(entry, &name, String::new(), "entry index out of range".to_string()), None);
    };
    let frames = samples.len();
    let loop_marks = marks.map(|(start, end)| (start as i64, end as i64));
    let mut pcm = Pcm { rate, channels: vec![samples], loop_marks };
    let taps = file_view(&mut pcm, muted);
    let peak = pcm.peak();
    let per_second = f64::from(rate.max(1));
    let mut res = RenderResult {
        taps,
        index: entry,
        name,
        status: status_of(frames, peak, loop_marks.is_some()),
        bank_label: sbin_kind(bank.streamed).to_string(),
        rate: Some(rate),
        sample_rate: rate,
        ..RenderResult::default()
    };
    res.duration = frames as f64 / per_second;
    res.loop_start = loop_marks.map(|(start, _)| start as f64 / per_second);
    res.loop_end = loop_marks.map(|(_, end)| end as f64 / per_second);
    res.peak = peak;
    if keep_audio {
        res.audio = Some(pcm.stereo());
    }
    (res, Some(pcm))
}

/// Exports the entries of one bank file as WAV files and a manifest, the wanted entries only when given.
pub fn rip_sbin_file(
    archive: &SbinArchive,
    file: usize,
    out_root: &Path,
    format: AudioFormat,
    only: Option<&[usize]>,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let bank = archive.files.get(file).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "file index out of range"))?;
    let todo: Vec<usize> = (0..bank.entries.len()).filter(|index| only.is_none_or(|wanted| wanted.contains(index))).collect();
    let total = todo.len();
    let mut batch = Batch::open(out_root.join(sanitize(&bank.name)), format, progress, should_cancel)?;
    run_entries(&mut batch, todo, |batch, entry| {
        let (res, pcm) = render_sbin_one(archive, file, entry, false, None);
        if let (true, Some(pcm)) = (res.status == "ok" || res.status == "loop", pcm) {
            batch.write(&format!("{}.wav", sanitize(&res.name)), &wav::encode(&pcm.interleaved(), 1, pcm.rate, wav_loops(pcm.loop_marks)))?;
        }
        let volume = bank.entries.get(entry).map(|header| i32::from(header.volume.min(127)));
        batch.row(manifest_row(&res, &res.name, sbin_kind(bank.streamed), "", volume), res.status);
        Ok(res)
    })?;
    batch.finish(bank.name.clone(), bank.name.clone(), total, None)
}

/// One wave as its archive stores it: where it lies, how it is encoded and which banks play it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredWave {
    /// Position of the wave in its archive.
    pub index: usize,
    /// Offset of the wave's header in its archive.
    pub offset: usize,
    /// Encoding of the stored samples: PCM8, PCM16, IMA-ADPCM or DSP-ADPCM.
    pub encoding: &'static str,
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

/// Returns the name of the encoding of a DS wave from its format number.
fn ds_encoding(format: u32) -> &'static str {
    match format {
        0 => "PCM8",
        1 => "PCM16",
        _ => "IMA-ADPCM",
    }
}

/// Returns the waves of one SDAT wave archive and its bytes, None for a missing or null slot.
fn wave_archive(sdat: &Sdat, war: usize) -> Option<(&[u8], Vec<crate::sdat::swar::Swav>)> {
    let data = sdat.file(sdat.wave_archives.get(war)?.file_id?);
    Some((data, crate::sdat::swar::parse(data)))
}

/// Returns the banks of an SDAT whose instruments play each wave, keyed by wave archive and wave.
fn wave_users(sdat: &Sdat) -> HashMap<(usize, usize), Vec<usize>> {
    let mut users: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for (bid, slot) in sdat.banks.iter().enumerate() {
        let Some(file_id) = slot.file_id else { continue };
        let mut played = BTreeSet::new();
        for entry in crate::sdat::sbnk::parse(sdat.file(file_id)) {
            for note in &entry.notes {
                // a drum set or key split names each range's record, any other slot is its own record
                let record = if matches!(entry.record, 16 | 17) { (note.record & 0xFF) as u8 } else { entry.record };
                let war = slot.wave_ids.get(usize::from(note.wave_archive)).copied().flatten();
                if let (1, Some(war)) = (record, war) {
                    played.insert((usize::from(war), usize::from(note.wave)));
                }
            }
        }
        for key in played {
            users.entry(key).or_default().push(bid);
        }
    }
    users
}

/// Returns every wave of an SDAT wave archive as the archive stores it, empty for a missing or null slot.
pub fn sdat_waves(sdat: &Sdat, war: usize) -> Vec<StoredWave> {
    let Some((_data, headers)) = wave_archive(sdat, war) else { return Vec::new() };
    let users = wave_users(sdat);
    headers
        .iter()
        .enumerate()
        .map(|(index, header)| StoredWave {
            index,
            offset: header.offset,
            encoding: ds_encoding(u32::from(header.wave_type)),
            rate: wave_rate(header),
            frames: (header.loop_start + header.length) as usize,
            loop_start: (header.looping == 1).then_some(header.loop_start as usize),
            channels: 1,
            banks: users.get(&(war, index)).cloned().unwrap_or_default(),
            sounds: Vec::new(),
        })
        .collect()
}

/// Returns the rate of an SDAT wave: its rate field, else the rate its timer gives the hardware.
fn wave_rate(header: &crate::sdat::swar::Swav) -> u32 {
    if header.sample_rate > 0 {
        u32::from(header.sample_rate)
    } else if header.time > 0 {
        (crate::sdat::cprims::ARM7_CLOCK / 2.0 / f64::from(header.time)).round() as u32
    } else {
        0
    }
}

/// Returns every sample an SDFD block stores, those no instrument plays included, as the block stores them.
pub fn sdfd_waves(archive: &SdfdArchive, block: usize) -> Vec<StoredWave> {
    archive
        .samples(block)
        .into_iter()
        .enumerate()
        .map(|(index, (stored, banks))| {
            let (frames, loop_start) = archive.sample_pcm(block, stored.offset).map_or((0, None), |(pcm, _, start)| (pcm.len(), start));
            let encoding = ds_encoding(stored.format);
            StoredWave { index, offset: stored.offset, encoding, channels: 1, rate: stored.rate, frames, loop_start, banks, sounds: Vec::new() }
        })
        .collect()
}

/// Returns the loop of a wave that loops from a start to its last frame.
fn loop_to_end(loop_start: Option<usize>, frames: usize) -> Option<(usize, usize)> {
    loop_start.map(|start| (start, frames))
}

/// Returns the result of a wave played as stored, its channels as stored and at its own rate, with its loop and its samples.
fn stored_result(
    index: usize,
    name: String,
    channels: Vec<Vec<i16>>,
    rate: u32,
    looped: Option<(usize, usize)>,
    keep_audio: bool,
    muted: Option<&[bool]>,
) -> (RenderResult, Pcm) {
    let frames = channels.iter().map(Vec::len).max().unwrap_or(0);
    let loop_marks = looped.filter(|&(start, end)| start < end && end <= frames).map(|(start, end)| (start as i64, end as i64));
    let mut pcm = Pcm { rate, channels, loop_marks };
    let taps = file_view(&mut pcm, muted);
    let peak = pcm.peak();
    let seconds = |frame: i64| frame as f64 / f64::from(rate.max(1));
    let mut res = RenderResult {
        taps,
        index,
        name,
        status: status_of(frames, peak, loop_marks.is_some()),
        rate: Some(rate),
        sample_rate: rate,
        ..RenderResult::default()
    };
    res.duration = seconds(frames as i64);
    res.loop_start = loop_marks.map(|(start, _)| seconds(start));
    res.loop_end = loop_marks.map(|(_, end)| seconds(end));
    res.loop_marks = loop_marks;
    res.peak = peak;
    if keep_audio {
        // a mono wave is heard on both sides
        res.audio = Some(pcm.stereo());
    }
    (res, pcm)
}

/// Decodes one wave of an SDAT wave archive at its own rate, as its archive stores it.
pub fn render_sdat_wave(sdat: &Sdat, war: usize, wave: usize, keep_audio: bool, muted: Option<&[bool]>) -> (RenderResult, Option<Pcm>) {
    let name = format!("WAVE_{wave:03}");
    let Some((data, headers)) = wave_archive(sdat, war) else {
        return (RenderResult::error(wave, &name, String::new(), "no wave archive in this slot".to_string()), None);
    };
    let Some(header) = headers.get(wave) else { return (RenderResult::error(wave, &name, String::new(), "no such wave".to_string()), None) };
    let frames = (header.loop_start + header.length) as usize;
    let mut samples: Vec<i16> = crate::sdat::swar::decode(data, header.offset).into_iter().map(|value| value.clamp(-32768, 32767) as i16).collect();
    samples.truncate(frames);
    let looped = loop_to_end((header.looping == 1).then_some(header.loop_start as usize), samples.len());
    let (res, pcm) = stored_result(wave, name, vec![samples], wave_rate(header), looped, keep_audio, muted);
    (res, Some(pcm))
}

/// Returns the banks column of a stored wave: the banks that play it, separated by spaces.
fn wave_banks(wave: &StoredWave, number: impl Fn(usize) -> usize) -> String {
    wave.banks.iter().map(|&bank| number(bank).to_string()).collect::<Vec<_>>().join(" ")
}

/// Writes one stored wave as a WAV of its own channels with its loop, and its manifest row, returning its result.
fn keep_wave(batch: &mut Batch<'_>, wave: &StoredWave, res: RenderResult, pcm: Option<Pcm>, banks: &str) -> io::Result<RenderResult> {
    if let (true, Some(pcm)) = (res.status == "ok" || res.status == "loop", pcm) {
        let file = format!("{:03}.wav", wave.index);
        batch.write(&file, &wav::encode(&pcm.interleaved(), pcm.channels.len() as u16, pcm.rate, wav_loops(pcm.loop_marks)))?;
    }
    let kind = format!("{} {} Hz", wave.encoding, wave.rate);
    let name = res.name.clone();
    batch.row(manifest_row(&res, &name, &kind, banks, None), res.status);
    Ok(res)
}

/// Writes the waves of one SDAT wave archive as stored, one mono WAV each, all of them or only the positions given.
pub fn rip_wave_archive(
    sdat: &Sdat,
    war: usize,
    only: Option<&[usize]>,
    out_root: &Path,
    format: AudioFormat,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let name = sdat.wave_archives.get(war).and_then(|archive| archive.name.clone()).unwrap_or_else(|| format!("SWAR_{war}"));
    let waves: Vec<StoredWave> = sdat_waves(sdat, war).into_iter().filter(|wave| only.is_none_or(|wanted| wanted.contains(&wave.index))).collect();
    let total = waves.len();
    let mut batch = Batch::open(out_root.join("SWAR").join(sanitize(&format!("{war:03}_{name}"))), format, progress, should_cancel)?;
    run_entries(&mut batch, waves, |batch, wave| {
        let (res, pcm) = render_sdat_wave(sdat, war, wave.index, false, None);
        let banks = wave_banks(&wave, |bank| bank);
        keep_wave(batch, &wave, res, pcm, &banks)
    })?;
    batch.finish(format!("SWAR {war}"), name, total, None)
}

/// Writes the samples one SDFD block stores, one mono WAV each, all of them or only the positions given.
///
/// The bank column numbers each bank as the driver selects it: as is in the common block, from 64 in a level block.
pub fn rip_sdfd_samples(
    archive: &SdfdArchive,
    block: usize,
    only: Option<&[usize]>,
    out_root: &Path,
    format: AudioFormat,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let waves: Vec<StoredWave> =
        sdfd_waves(archive, block).into_iter().filter(|wave| only.is_none_or(|wanted| wanted.contains(&wave.index))).collect();
    let total = waves.len();
    let folder = format!("SAMPLES/{block:03}");
    let mut batch = Batch::open(out_root.join("SAMPLES").join(format!("{block:03}")), format, progress, should_cancel)?;
    let level = if block == 0 { 0 } else { usize::from(crate::sdfd::LEVEL_BANKS) };
    run_entries(&mut batch, waves, |batch, wave| {
        let name = format!("SAMPLE_{:03}", wave.index);
        let (res, pcm) = match archive.sample_pcm(block, wave.offset) {
            Some((samples, rate, start)) => {
                let looped = loop_to_end(start, samples.len());
                let (res, pcm) = stored_result(wave.index, name, vec![samples], rate, looped, false, None);
                (res, Some(pcm))
            }
            None => (RenderResult::error(wave.index, &name, String::new(), "unreadable sample".to_string()), None),
        };
        let banks = wave_banks(&wave, |bank| level + bank);
        keep_wave(batch, &wave, res, pcm, &banks)
    })?;
    batch.finish(folder.clone(), folder, total, None)
}

/// The banks and the wave sounds of a 3DS archive that play each wave, keyed by wave archive and wave.
type CtrWaveUsers = (HashMap<(u32, u32), Vec<usize>>, HashMap<(u32, u32), Vec<usize>>);

/// Returns which banks list each wave in their wave table and which wave sounds play it.
fn ctr_wave_users(archive: &CtrArchive) -> CtrWaveUsers {
    let mut banks: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    let mut sounds: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    let (Some(csar), Some(ctx)) = (archive.csar.as_ref(), archive.ctx.as_ref()) else { return (banks, sounds) };
    for (item, (file_id, _)) in csar.banks.iter().enumerate() {
        // a bank each group archive holds its own copy of plays the waves of every copy
        let copies = ctx.file_copies(*file_id).into_iter().filter_map(|blob| crate::ctr::cbnk::Cbnk::parse(blob).ok());
        let played: BTreeSet<(u32, u32)> = copies.flat_map(|bank| bank.waves).collect();
        for key in played {
            banks.entry(key).or_default().push(item);
        }
    }
    for sound in csar.sounds.iter().filter(|sound| sound.kind == "wave") {
        let mut played: BTreeSet<(u32, u32)> = BTreeSet::new();
        for data in ctx.file_copies(sound.file_id) {
            let Ok(cwsd) = crate::ctr::cwsd::Cwsd::parse(data) else { continue };
            let Some(Some(item)) = cwsd.items.get(sound.wsd_index as usize) else { continue };
            played.extend(item.notes.iter().flatten().filter_map(|note| cwsd.waves.get(note.wave_index as usize).copied()));
        }
        for key in played {
            sounds.entry(key).or_default().push(sound.index);
        }
    }
    (banks, sounds)
}

/// Returns the bytes of one wave archive of a 3DS archive, None when the slot or its file is missing.
fn ctr_war_bytes(archive: &CtrArchive, war: usize) -> Option<&[u8]> {
    let file_id = *archive.csar.as_ref()?.wars.get(war)?;
    archive.ctx.as_ref()?.file_bytes(file_id, "war").ok()
}

/// Returns every wave of one 3DS wave archive as the archive stores it, empty for a missing slot.
pub fn ctr_waves(archive: &CtrArchive, war: usize) -> Vec<StoredWave> {
    let Some(data) = ctr_war_bytes(archive, war) else { return Vec::new() };
    let Ok(blobs) = crate::ctr::cwave::parse_cwar(data) else { return Vec::new() };
    let (banks, sounds) = ctr_wave_users(archive);
    blobs
        .iter()
        .enumerate()
        .map(|(index, blob)| {
            let key = (war as u32, index as u32);
            let offset = blob.as_ptr() as usize - data.as_ptr() as usize;
            let info = crate::ctr::cwave::CwavInfo::parse(blob).ok();
            StoredWave {
                index,
                offset,
                encoding: info.as_ref().map_or("unreadable", |info| info.encoding()),
                channels: info.as_ref().map_or(0, |info| info.channels.len()),
                rate: info.as_ref().map_or(0, |info| info.rate),
                frames: info.as_ref().map_or(0, |info| info.loop_end as usize),
                loop_start: info.as_ref().and_then(|info| info.looping.then_some(info.loop_start as usize)),
                banks: banks.get(&key).cloned().unwrap_or_default(),
                sounds: sounds.get(&key).cloned().unwrap_or_default(),
            }
        })
        .collect()
}

/// Decodes one wave of a 3DS wave archive at its own rate, its channels as stored.
pub fn render_ctr_wave(archive: &CtrArchive, war: usize, wave: usize, keep_audio: bool, muted: Option<&[bool]>) -> (RenderResult, Option<Pcm>) {
    let name = format!("WAVE_{wave:03}");
    let Some(data) = ctr_war_bytes(archive, war) else {
        return (RenderResult::error(wave, &name, String::new(), "no wave archive in this slot".to_string()), None);
    };
    let blobs = crate::ctr::cwave::parse_cwar(data).unwrap_or_default();
    let Some(blob) = blobs.get(wave) else { return (RenderResult::error(wave, &name, String::new(), "no such wave".to_string()), None) };
    match crate::ctr::cwave::CwavInfo::decode(blob) {
        Ok((info, channels)) => {
            let looped = info.looping.then_some((info.loop_start as usize, info.loop_end as usize));
            let (res, pcm) = stored_result(wave, name, channels, info.rate, looped, keep_audio, muted);
            (res, Some(pcm))
        }
        Err(error) => (RenderResult::error(wave, &name, String::new(), format!("unreadable wave: {error}")), None),
    }
}

/// Writes the waves of one 3DS wave archive as stored, one WAV each, all of them or only the positions given.
pub fn rip_ctr_war(
    archive: &CtrArchive,
    war: usize,
    only: Option<&[usize]>,
    out_root: &Path,
    format: AudioFormat,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let name = format!("WAR_{war:03}");
    let waves: Vec<StoredWave> = ctr_waves(archive, war).into_iter().filter(|wave| only.is_none_or(|wanted| wanted.contains(&wave.index))).collect();
    let total = waves.len();
    let mut batch = Batch::open(out_root.join("CWAR").join(&name), format, progress, should_cancel)?;
    run_entries(&mut batch, waves, |batch, wave| {
        let (res, pcm) = render_ctr_wave(archive, war, wave.index, false, None);
        let banks = wave_banks(&wave, |bank| bank);
        keep_wave(batch, &wave, res, pcm, &banks)
    })?;
    batch.finish(format!("CWAR {war}"), name, total, None)
}

/// Returns the name of the encoding of a DSE sample from its format number.
fn dse_encoding(format: u16) -> &'static str {
    match format {
        0x000 => "PCM8",
        0x100 => "PCM16",
        0x200 => "IMA-ADPCM",
        _ => "unknown",
    }
}

/// Returns the frames a DSE sample's stored bytes decode to, zero for a format the engine does not decode.
fn dse_frames(sample: &crate::dse::swdl::Sample) -> usize {
    match sample.format {
        // the header's sample, then two samples a byte after the header word
        0x200 if sample.raw_len >= 4 => (sample.raw_len - 4) * 2 + 1,
        0x100 => sample.raw_len / 2,
        _ => 0,
    }
}

/// Returns every sample of one DSE sample bank as the bank stores it, by sample id, empty for a preset bank.
pub fn dse_waves(archive: &DseArchive, bank: usize) -> Vec<StoredWave> {
    archive
        .stored_samples(bank)
        .into_iter()
        .map(|(sample, presets)| StoredWave {
            index: usize::from(sample.id),
            offset: sample.raw_pos as usize,
            encoding: dse_encoding(sample.format),
            channels: 1,
            rate: sample.sample_rate,
            frames: dse_frames(sample),
            loop_start: (sample.loop_enabled && sample.loop_len > 0).then_some(sample.loop_beg as usize),
            banks: presets,
            sounds: Vec::new(),
        })
        .collect()
}

/// Decodes one sample of a DSE sample bank at its own rate, as the bank stores it.
pub fn render_dse_wave(archive: &DseArchive, bank: usize, id: usize, keep_audio: bool, muted: Option<&[bool]>) -> (RenderResult, Option<Pcm>) {
    let name = format!("SAMPLE_{id:03}");
    let Some(stored) = archive.banks.get(bank).filter(|stored| stored.is_sample_bank) else {
        return (RenderResult::error(id, &name, String::new(), "no sample bank in this slot".to_string()), None);
    };
    let Some(sample) = stored.samples.iter().find(|sample| usize::from(sample.id) == id) else {
        return (RenderResult::error(id, &name, String::new(), "no such sample".to_string()), None);
    };
    if dse_frames(sample) == 0 {
        let reason = format!("{} samples are not decoded", dse_encoding(sample.format));
        return (RenderResult::error(id, &name, String::new(), reason), None);
    }
    let samples = stored.sample_pcm(sample);
    // the engine loops between the loop start and its end, which may stop short of the last decoded frame
    let looped = (sample.loop_enabled && sample.loop_len > 0).then_some((sample.loop_beg as usize, (sample.loop_beg + sample.loop_len) as usize));
    let (res, pcm) = stored_result(id, name, vec![samples], sample.sample_rate, looped, keep_audio, muted);
    (res, Some(pcm))
}

/// Writes the samples of one DSE sample bank as stored, one mono WAV each, all of them or only the sample ids given.
///
/// The bank column names the preset banks that play each sample.
pub fn rip_dse_samples(
    archive: &DseArchive,
    bank: usize,
    only: Option<&[usize]>,
    out_root: &Path,
    format: AudioFormat,
    progress: &mut dyn FnMut(usize, usize, &RenderResult),
    should_cancel: &mut dyn FnMut() -> bool,
) -> io::Result<Summary> {
    let name = archive.bank_display.get(bank).cloned().unwrap_or_else(|| format!("SWDL_{bank}"));
    let waves: Vec<StoredWave> = dse_waves(archive, bank).into_iter().filter(|wave| only.is_none_or(|wanted| wanted.contains(&wave.index))).collect();
    let total = waves.len();
    let mut batch = Batch::open(out_root.join("SWDL").join(sanitize(&name)), format, progress, should_cancel)?;
    run_entries(&mut batch, waves, |batch, wave| {
        let (res, pcm) = render_dse_wave(archive, bank, wave.index, false, None);
        let banks: Vec<&str> = wave.banks.iter().filter_map(|&preset| archive.bank_display.get(preset).map(String::as_str)).collect();
        keep_wave(batch, &wave, res, pcm, &banks.join(" "))
    })?;
    batch.finish(format!("SWDL {name}"), name, total, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_keep_only_safe_characters() {
        assert_eq!(sanitize("BG_026"), "BG_026");
        assert_eq!(sanitize("a/b c.d"), "a_b_c_d");
        assert_eq!(sanitize("a\u{e9}b"), "a\u{e9}b");
    }

    #[test]
    fn whole_floats_keep_one_decimal() {
        assert_eq!(number(0.0), "0.0");
        assert_eq!(number(12.0), "12.0");
        assert_eq!(number(1.2344), "1.234");
        assert_eq!(number(1.2346), "1.235");
    }

    #[test]
    fn a_row_has_the_ten_columns() {
        let row = Row::new(7, "SOUND", "seq", "12->14", Some(100), 1.5, 4096, Some(0.25), Some(1.0), "loop");
        assert_eq!(row.to_csv(), "7,SOUND,seq,12->14,100,1.5,4096,0.25,1.0,loop");
    }

    #[test]
    fn an_empty_sound_has_no_loop_and_zero_duration() {
        let row = Row::new(1, "X", "sfx", "", None, 0.0, 0, None, None, "empty");
        assert_eq!(row.to_csv(), "1,X,sfx,,,0.0,0,,,empty");
    }

    #[test]
    fn a_comma_in_a_field_is_quoted() {
        let row = Row::new(1, "a,b", "seq", "", None, 0.0, 0, None, None, "ok");
        assert_eq!(row.to_csv(), "1,\"a,b\",seq,,,0.0,0,,,ok");
    }

    #[test]
    fn the_manifest_ends_its_lines_with_crlf() {
        let rows = [Row::new(0, "A", "seq", "", None, 1.0, 5, None, None, "ok")];
        let text = manifest_text(&rows);
        let header = format!("{}\r\n", MANIFEST_HEADER.join(","));
        assert!(text.starts_with(&header), "{text:?}");
        assert!(text.ends_with("0,A,seq,,,1.0,5,,,ok\r\n"), "{text:?}");
    }

    #[test]
    fn a_stream_duration_counts_frames_not_samples() {
        let pcm = Pcm { rate: 4000, channels: vec![vec![0; 4], vec![0; 4]], loop_marks: None };
        assert_eq!(pcm.frames(), 4);
        assert_eq!(pcm.stereo().len(), 8);
        assert_eq!(pcm.frames() as f64 / f64::from(pcm.rate), 0.001);
    }

    #[test]
    fn a_mono_render_is_heard_on_both_sides() {
        let pcm = Pcm { rate: 8, channels: vec![vec![1, 2]], loop_marks: None };
        assert_eq!(pcm.stereo(), vec![1, 1, 2, 2]);
        assert_eq!(pcm.interleaved(), vec![1, 2]);
    }

    #[test]
    fn sadl_failures_name_the_magic() {
        assert_eq!(sadl_error(b"RIFF....", &crate::dse::Error::NotSadl), "not a SADL file (magic b'RIFF')");
        assert_eq!(sadl_error(&[], &crate::dse::Error::NotSadl), "not a SADL file (magic b'')");
        assert_eq!(sadl_error(b"SADL", &crate::dse::Error::UnsupportedCodec(0x70)), "SADL codec 0x70 not supported (only Procyon 0xb0)");
    }

    #[test]
    fn an_error_row_carries_its_reason_in_the_status() {
        let res = RenderResult::error(4, "NAME", String::new(), "stream 4 is null".to_string());
        let row = manifest_row(&res, "NAME", "strm", "", Some(120));
        assert_eq!(row.to_csv(), "4,NAME,strm,,120,,,,,ERROR: stream 4 is null");
    }

    #[test]
    fn a_rendered_row_keeps_the_manifest_shape() {
        let res = RenderResult {
            index: 3,
            name: "SEQ_A".to_string(),
            status: "loop",
            duration: 1.0009765625,
            peak: 1234,
            loop_start: Some(0.0),
            loop_end: Some(0.501),
            ..RenderResult::default()
        };
        let row = manifest_row(&res, "SEQ_A", "seq", "1", Some(100));
        assert_eq!(row.to_csv(), "3,SEQ_A,seq,1,100,1.001,1234,0.0,0.501,loop");
    }

    /// Returns a render result of the given status for the batch tests.
    fn fake(index: usize, status: &'static str) -> RenderResult {
        RenderResult { index, name: format!("S{index}"), status, duration: 0.5, peak: 7, ..RenderResult::default() }
    }

    /// Returns a fresh output folder under the system temp directory.
    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("dualrip_export_test_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn progress_reports_each_entry_in_order_after_its_render() {
        let dir = scratch_dir("order");
        let mut seen: Vec<(usize, usize, usize)> = Vec::new();
        let mut progress = |done: usize, total: usize, res: &RenderResult| seen.push((done, total, res.index));
        let mut cancel = || false;
        let mut batch = Batch::open(dir.clone(), AudioFormat::Wav, &mut progress, &mut cancel).unwrap();
        run_entries(&mut batch, vec![10, 11, 12], |batch, index| {
            let res = fake(index, "ok");
            batch.row(manifest_row(&res, &res.name, "sfx", "", None), res.status);
            Ok(res)
        })
        .unwrap();
        let summary = batch.finish("A".to_string(), "A".to_string(), 3, None).unwrap();
        drop(progress);
        assert_eq!(seen, vec![(1, 3, 10), (2, 3, 11), (3, 3, 12)]);
        assert!(!summary.cancelled);
        assert_eq!(summary.counts.ok, 3);
        assert_eq!(summary.total, 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cancel_stops_after_the_entry_and_writes_what_was_done() {
        let dir = scratch_dir("cancel");
        let mut reported = 0usize;
        let mut progress = |_: usize, _: usize, _: &RenderResult| reported += 1;
        let mut asks = 0usize;
        let mut cancel = || {
            asks += 1;
            asks == 2
        };
        let mut batch = Batch::open(dir.clone(), AudioFormat::Wav, &mut progress, &mut cancel).unwrap();
        let mut rendered = Vec::new();
        run_entries(&mut batch, vec![0, 1, 2, 3], |batch, index| {
            rendered.push(index);
            let res = fake(index, if index == 1 { "empty" } else { "ok" });
            batch.row(manifest_row(&res, &res.name, "sfx", "", None), res.status);
            Ok(res)
        })
        .unwrap();
        let summary = batch.finish("A".to_string(), "A".to_string(), 4, None).unwrap();
        drop(progress);
        drop(cancel);
        assert_eq!(rendered, vec![0, 1], "the entry after the cancel is not rendered");
        assert_eq!(reported, 2);
        assert!(summary.cancelled);
        assert_eq!(summary.counts, Counters { ok: 1, empty: 1, ..Counters::default() });
        let manifest = std::fs::read_to_string(dir.join("manifest.csv")).unwrap();
        assert_eq!(manifest.lines().count(), 3, "{manifest:?}");
        assert!(manifest.contains("\r\n0,S0,"), "{manifest:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn each_wav_is_on_disk_before_the_next_entry_renders() {
        let dir = scratch_dir("stream");
        let mut on_disk_at_report: Vec<bool> = Vec::new();
        let check_dir = dir.clone();
        let mut progress = |_: usize, _: usize, res: &RenderResult| {
            on_disk_at_report.push(check_dir.join(format!("{:03}_S{}.wav", res.index, res.index)).exists());
        };
        let mut cancel = || false;
        let mut batch = Batch::open(dir.clone(), AudioFormat::Wav, &mut progress, &mut cancel).unwrap();
        run_entries(&mut batch, vec![0, 1], |batch, index| {
            batch.write(&format!("{index:03}_S{index}.wav"), &wav::encode(&[1, -1], 2, 8000, None))?;
            Ok(fake(index, "ok"))
        })
        .unwrap();
        batch.finish("A".to_string(), "A".to_string(), 2, None).unwrap();
        drop(progress);
        assert_eq!(on_disk_at_report, vec![true, true]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_null_or_failed_entry_still_gets_its_manifest_row() {
        let dir = scratch_dir("rows");
        let mut progress = |_: usize, _: usize, _: &RenderResult| {};
        let mut cancel = || false;
        let mut batch = Batch::open(dir.clone(), AudioFormat::Wav, &mut progress, &mut cancel).unwrap();
        run_entries(&mut batch, vec![0, 1], |batch, index| {
            if index == 0 {
                let res = RenderResult::null(index, "N");
                batch.row(manifest_row(&res, "N", "sfx", "", Some(5)), "null");
                Ok(res)
            } else {
                let res = RenderResult::error(index, "E", String::new(), "boom".to_string());
                batch.row(manifest_row(&res, "E", "sfx", "", None), "error");
                Ok(res)
            }
        })
        .unwrap();
        let summary = batch.finish("A".to_string(), "A".to_string(), 2, None).unwrap();
        assert_eq!(summary.counts, Counters { null: 1, error: 1, ..Counters::default() });
        let manifest = std::fs::read_to_string(dir.join("manifest.csv")).unwrap();
        assert!(manifest.ends_with("0,N,sfx,,5,,0,,,null\r\n1,E,sfx,,,,,,,ERROR: boom\r\n"), "{manifest:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// Dumps every render of a source file to a text file, env-gated.
#[cfg(test)]
mod dump {
    use super::*;
    use crate::bankmap::BankResolver;
    use crate::ctr::archive::CtrArchive;
    use crate::open;
    use std::fmt::Write as _;

    /// Appends one line per render: source, index, name, status, duration, loop, reason, error, variant.
    fn line(out: &mut String, source: &str, res: &RenderResult) {
        let looping = match (res.loop_start, res.loop_end) {
            (Some(start), Some(end)) => format!("{start:.3}-{end:.3}"),
            _ => "-".to_string(),
        };
        let dash = |text: &str| if text.is_empty() { "-".to_string() } else { text.to_string() };
        let _ = writeln!(
            out,
            "{source}|{}|{}|{}|{:.3}|{looping}|{}|{}|{}",
            res.index,
            res.name,
            res.status,
            res.duration,
            dash(&res.reason),
            dash(&res.error),
            dash(&res.variant)
        );
    }

    /// Appends the sequence archives, the standalone sequences and the streams of one SDAT.
    fn sdat_lines(out: &mut String, sdat: &Sdat, rate: f64) {
        for (arc, archive) in sdat.sequence_archives.iter().enumerate() {
            if archive.file_id.is_none() {
                continue;
            }
            let targets: Vec<Target> = archive
                .entries
                .iter()
                .enumerate()
                .map(|(position, entry)| Target { index: position, bank_id: usize::from(entry.bank_id), offset: usize::try_from(entry.offset).ok() })
                .collect();
            let resolver = BankResolver::new(sdat, &targets, &archive.events, &[]);
            for (position, entry) in archive.entries.iter().enumerate() {
                let seq = SeqEntry {
                    index: position,
                    name: entry.name.clone().unwrap_or_else(|| format!("SEQ_{position}")),
                    bank_id: usize::from(entry.bank_id),
                    volume: i32::from(entry.volume),
                    priority: i32::from(entry.channel_pressure),
                    offset: usize::try_from(entry.offset).ok(),
                };
                for res in render_variants(sdat, &archive.events, &seq, rate, &resolver) {
                    line(out, &format!("ssar{arc}"), &res);
                }
            }
        }
        for (index, sequence) in sdat.sequences.iter().enumerate() {
            let Some(file_id) = sequence.file_id else { continue };
            let Some(blob) = sdat.sequence_events(file_id) else { continue };
            let name = sequence.name.clone().unwrap_or_else(|| format!("SSEQ_{index}"));
            let bank_id = usize::from(sequence.bank_id);
            let targets = [Target { index, bank_id, offset: Some(0) }];
            let resolver = BankResolver::new(sdat, &targets, &blob, &[]);
            let seq = SeqEntry {
                index,
                name,
                bank_id,
                volume: i32::from(sequence.volume),
                priority: i32::from(sequence.channel_pressure),
                offset: Some(0),
            };
            for res in render_variants(sdat, &blob, &seq, rate, &resolver) {
                line(out, "sseq", &res);
            }
        }
        for (index, slot) in sdat.streams.iter().enumerate() {
            if slot.file_id.is_none() {
                continue;
            }
            let name = slot.name.clone().unwrap_or_else(|| format!("STRM_{index}"));
            let (res, _) = render_strm_one(sdat, index, &name, false, None);
            line(out, "strm", &res);
        }
    }

    /// Appends every sound of one 3DS archive in index order.
    fn ctr_lines(out: &mut String, archive: &mut CtrArchive, rate: f64) {
        let mut sounds = archive.sounds.clone();
        sounds.sort_by_key(|sound| sound.index);
        for sound in &sounds {
            let (res, _) = render_ctr_one(archive, sound, rate, false, None, None);
            line(out, "ctr", &res);
        }
    }

    /// Writes one line per render of the source file named in the environment to the output file named in the environment.
    #[test]
    #[ignore]
    fn parity_dump() {
        let (Ok(src), Ok(out_path)) = (std::env::var("DUALRIP_PARITY_SRC"), std::env::var("DUALRIP_PARITY_OUT")) else { return };
        let path = std::path::Path::new(&src);
        let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
        let mut out = String::new();
        if ext == "nds" {
            match open::find_sdats_in_rom(path) {
                Ok(sdats) => {
                    for found in &sdats {
                        sdat_lines(&mut out, &found.sdat().unwrap(), 44100.0);
                    }
                }
                Err(_) => {
                    let archive = open::open_dse_rom(path).unwrap();
                    let mut entries: Vec<usize> = (0..archive.entries.len()).collect();
                    entries.sort_by_key(|&i| archive.entries[i].index);
                    for i in entries {
                        let (res, _) = render_dse_one(&archive, &archive.entries[i], 32728.0, false, None);
                        line(&mut out, "dse", &res);
                    }
                }
            }
        } else if ext == "sdat" {
            sdat_lines(&mut out, &open::open_sdat(path).unwrap(), 44100.0);
        } else if ext == "bcsar" {
            let mut archive = open::open_bcsar(path).unwrap();
            ctr_lines(&mut out, &mut archive, 44100.0);
        } else {
            for mut archive in open::open_ctr_rom(path, None).unwrap() {
                ctr_lines(&mut out, &mut archive, 44100.0);
            }
        }
        std::fs::write(out_path, out).unwrap();
    }
}
