//! Command-line export of DS and 3DS sound data to WAV and a manifest.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use std::collections::{BTreeSet, HashMap};

use dualrip_core::bankmap::parse_bank_map;
use dualrip_core::convert::AudioFormat;
use dualrip_core::ctr::archive::{CtrArchive, StreamMode};
use dualrip_core::export::{self, Counters, RenderResult, Summary};
use dualrip_core::open::{self, OpenError};
use dualrip_core::pytext::{parse_int, repr_str};
use dualrip_core::sdat::Sdat;

/// The usage block of the argument parser, printed on errors.
const USAGE: &str = concat!(
    "usage: DualRip-cli [-h] --file FILE [--archive-index N] [--archive ARCHIVE]\n",
    "    [--sequence N [N ...]] [--stream N [N ...]] [--samples] [--folder NAME [NAME ...]]\n",
    "    [--list] [--out OUT] [--rate RATE] [--only [ONLY ...]] [--bank-map BANK_MAP]\n",
    "    [--group NAME] [--group-all] [--stream-mode {multiple,single,both}]\n",
    "    [--layer N [N ...]] [--format {wav,lwav,bcwav,strm}] [--boot9 PATH] [--version]",
);

/// The option list printed by --help, each description under its option.
const HELP: &str = "
Rip Nintendo DS SDAT (SSAR + SSEQ) or 3DS CSAR sounds to WAV - raw export,
loop cut once the sound repeats, loop points in manifest + smpl chunk.

options:
    -h, --help
        show this help message and exit
    --file FILE
        path to sound_data.sdat, a .nds ROM, a 3DS ROM (.cia/.3ds) or a .bcsar sound archive (use --archive-index to pick when it holds multiple archives)
    --archive-index N
        index of the SDAT/CSAR inside a multi-archive file (0=first). If omitted and there are several, they are listed and the program exits.
    --archive ARCHIVE
        NDS: SSAR index, or \"all\" (sound effects). Default \"all\" when --sequence is not given
    --sequence N [N ...]
        NDS: SSEQ indices, or \"all\" (music). Extracts music into an SSEQ/ subfolder
    --stream N [N ...]
        NDS: STRM indices, or \"all\" (streamed audio). Extracts into a STRM/ subfolder at each stream native rate
    --samples
        Every wave as its archive stores it, before pitch, volume and envelope, one WAV each with its channels and its loop: the waves of each SDAT wave archive into SWAR/, the samples of each SDFD block into SAMPLES/, the samples of each DSE sample bank into SWDL/, the waves of each 3DS wave archive into CWAR/, those nothing plays included
    --folder NAME [NAME ...]
        3DS: CSAR folder name(s) (see --list), or \"all\" (default)
    --list
        list archives/folders and exit without ripping
    --out OUT
        output directory
    --rate RATE
        output sample rate
    --only [ONLY ...]
        render only these entry/sound indices
    --bank-map BANK_MAP
        NDS only: override bank resolution for NULL/dynamic slots, as \"4=32\" or \"4=32+33+43\". Candidates are tried in order, the first full-coverage bank wins. Without this flag, resolution is automatic.
    --group NAME
        3DS only: when a bank or wave archive exists in several per-group variants, pick the variant whose group label contains NAME (the error message lists the candidates). Without this flag, such a sound is reported as ambiguous instead of being guessed.
    --group-all
        3DS only: for an ambiguous sound, write one file per candidate group (NAME__GROUP.wav) instead of failing on it.
    --stream-mode {multiple,single,both}
        3DS only: how a multi-channel stream is written - multiple (one WAV per stereo layer, default), single (one WAV with every channel in order) or both.
    --layer N [N ...]
        3DS only: export only these stereo layers (0 = c0-1, 1 = c2-3, ...) of the selected streams.
    --format {wav,lwav,bcwav,strm}
        file format of the exported sounds: wav (default), lwav (the same RIFF file under a looping extension), bcwav or strm (16-bit PCM with the loop in the header)
    --boot9 PATH
        3DS only: console boot ROM dump (boot9.bin), needed to open an encrypted .cia/.3ds. Decrypted ROMs open without it.
    --version
        show program's version number and exit";

/// Returns the app's version.
fn version() -> &'static str {
    let text = include_str!("../../../../dualrip/_version.py");
    text.split('\'').nth(1).unwrap_or("?")
}

/// Native mixing rate of the DSE engine.
const DSE_RATE: f64 = 32728.0;
/// Default output sample rate.
const CLI_RATE: i64 = 44100;

/// How many values an option takes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Values {
    /// A switch with no value.
    Switch,
    /// Exactly one value.
    Single,
    /// Zero or more values.
    Any,
    /// One or more values.
    Several,
}

/// One option of the argument parser.
struct Spec {
    name: &'static str,
    values: Values,
    int: bool,
    choices: &'static [&'static str],
}

/// Builds an option spec without choices.
const fn spec(name: &'static str, values: Values, int: bool) -> Spec {
    Spec { name, values, int, choices: &[] }
}

/// Options in declaration order, which orders the abbreviation messages.
const SPECS: &[Spec] = &[
    spec("-h", Values::Switch, false),
    spec("--help", Values::Switch, false),
    spec("--file", Values::Single, false),
    spec("--archive-index", Values::Single, true),
    spec("--archive", Values::Single, false),
    spec("--sequence", Values::Several, false),
    spec("--stream", Values::Several, false),
    spec("--samples", Values::Switch, false),
    spec("--folder", Values::Several, false),
    spec("--list", Values::Switch, false),
    spec("--out", Values::Single, false),
    spec("--rate", Values::Single, true),
    spec("--only", Values::Any, true),
    spec("--bank-map", Values::Single, false),
    spec("--group", Values::Single, false),
    spec("--group-all", Values::Switch, false),
    Spec { name: "--stream-mode", values: Values::Single, int: false, choices: &["multiple", "single", "both"] },
    spec("--layer", Values::Several, true),
    Spec { name: "--format", values: Values::Single, int: false, choices: &["wav", "lwav", "bcwav", "strm"] },
    spec("--boot9", Values::Single, false),
    spec("--version", Values::Switch, false),
];

/// What one command-line word is to the parser.
enum Token {
    /// A value, or a word no option takes a value for.
    Word,
    /// An option, with the value attached with '='.
    Option(usize, Option<String>),
    /// An option the parser does not know.
    Unknown,
}

/// Returns true for words like "-5" or "-1.5", which the parser reads as values.
fn is_negative_number(word: &str) -> bool {
    let Some(rest) = word.strip_prefix('-') else { return false };
    let all_digits = |text: &str| text.chars().all(|c| c.is_ascii_digit());
    match rest.split_once('.') {
        None => !rest.is_empty() && all_digits(rest),
        Some((whole, fraction)) => all_digits(whole) && !fraction.is_empty() && all_digits(fraction),
    }
}

/// Returns the token for one command-line word, or an error for an ambiguous long option abbreviation.
fn classify(word: &str) -> Result<Token, String> {
    if !word.starts_with('-') || word.len() == 1 {
        return Ok(Token::Word);
    }
    if let Some(index) = SPECS.iter().position(|spec| spec.name == word) {
        return Ok(Token::Option(index, None));
    }
    let (name, value) = match word.split_once('=') {
        Some((name, value)) => (name, Some(value.to_string())),
        None => (word, None),
    };
    if let Some(index) = SPECS.iter().position(|spec| spec.name == name) {
        return Ok(Token::Option(index, value));
    }
    if word.starts_with("--") {
        let matches: Vec<usize> =
            SPECS.iter().enumerate().filter(|(_, spec)| spec.name.starts_with("--") && spec.name.starts_with(name)).map(|(index, _)| index).collect();
        match matches.as_slice() {
            [] => {}
            [index] => return Ok(Token::Option(*index, value)),
            many => {
                let names: Vec<&str> = many.iter().map(|&index| SPECS[index].name).collect();
                return Err(format!("ambiguous option: {word} could match {}", names.join(", ")));
            }
        }
    }
    if is_negative_number(word) || word.contains(' ') {
        return Ok(Token::Word);
    }
    Ok(Token::Unknown)
}

/// The command line after parsing.
struct Args {
    file: Option<PathBuf>,
    out: Option<PathBuf>,
    rate: i64,
    list: bool,
    only: Vec<i64>,
    sequence: Option<Vec<String>>,
    stream: Option<Vec<String>>,
    samples: bool,
    archive: Option<String>,
    folder: Option<Vec<String>>,
    bank_map: String,
    group: String,
    group_all: bool,
    stream_mode: String,
    format: String,
    layer: Vec<i64>,
    boot9: Option<PathBuf>,
    archive_index: Option<i64>,
}

impl Default for Args {
    fn default() -> Args {
        Args {
            file: None,
            out: None,
            rate: CLI_RATE,
            list: false,
            only: Vec::new(),
            sequence: None,
            stream: None,
            samples: false,
            archive: None,
            folder: None,
            bank_map: String::new(),
            group: String::new(),
            group_all: false,
            stream_mode: "multiple".to_string(),
            format: "wav".to_string(),
            layer: Vec::new(),
            boot9: None,
            archive_index: None,
        }
    }
}

/// How the command line ends before any export.
enum Stop {
    /// Text for stdout, exit 0.
    Print(String),
    /// The message after the usage on stderr, exit 2.
    Usage(String),
}

/// Returns the parsed arguments, or the Stop to end with when the command line is invalid.
fn parse_args(raw: &[String]) -> Result<Args, Stop> {
    let tokens = raw.iter().map(|word| classify(word)).collect::<Result<Vec<Token>, String>>().map_err(Stop::Usage)?;
    let mut args = Args::default();
    let mut extras: Vec<String> = Vec::new();
    let mut index = 0;
    while index < raw.len() {
        let (position, explicit) = match &tokens[index] {
            Token::Word | Token::Unknown => {
                extras.push(raw[index].clone());
                index += 1;
                continue;
            }
            Token::Option(position, explicit) => (*position, explicit.clone()),
        };
        index += 1;
        let spec = &SPECS[position];
        let mut values: Vec<String> = Vec::new();
        if spec.values == Values::Switch {
            if let Some(text) = explicit {
                return Err(Stop::Usage(format!("argument {}: ignored explicit argument {}", spec.name, repr_str(&text))));
            }
        } else if let Some(text) = explicit {
            values.push(text);
        } else {
            while index < raw.len() && matches!(tokens[index], Token::Word) {
                values.push(raw[index].clone());
                index += 1;
                if spec.values == Values::Single {
                    break;
                }
            }
        }
        if values.is_empty() {
            match spec.values {
                Values::Single => return Err(Stop::Usage(format!("argument {}: expected one argument", spec.name))),
                Values::Several => return Err(Stop::Usage(format!("argument {}: expected at least one argument", spec.name))),
                Values::Switch | Values::Any => {}
            }
        }
        for value in &values {
            if spec.int && parse_int(value).is_err() {
                return Err(Stop::Usage(format!("argument {}: invalid int value: {}", spec.name, repr_str(value))));
            }
            if !spec.choices.is_empty() && !spec.choices.contains(&value.as_str()) {
                let choices: Vec<String> = spec.choices.iter().map(|choice| repr_str(choice)).collect();
                return Err(Stop::Usage(format!("argument {}: invalid choice: {} (choose from {})", spec.name, repr_str(value), choices.join(", "))));
            }
        }
        let ints: Vec<i64> = values.iter().filter_map(|value| parse_int(value).ok()).collect();
        match spec.name {
            "-h" | "--help" => return Err(Stop::Print(format!("{USAGE}\n{HELP}\n"))),
            "--version" => return Err(Stop::Print(format!("DualRip {}\n", version()))),
            "--list" => args.list = true,
            "--group-all" => args.group_all = true,
            "--samples" => args.samples = true,
            "--file" => args.file = values.first().map(PathBuf::from),
            "--out" => args.out = values.first().map(PathBuf::from),
            "--boot9" => args.boot9 = values.first().map(PathBuf::from),
            "--archive" => args.archive = values.first().cloned(),
            "--bank-map" => args.bank_map = values.first().cloned().unwrap_or_default(),
            "--group" => args.group = values.first().cloned().unwrap_or_default(),
            "--stream-mode" => args.stream_mode = values.first().cloned().unwrap_or_default(),
            "--format" => args.format = values.first().cloned().unwrap_or_default(),
            "--archive-index" => args.archive_index = ints.first().copied(),
            "--rate" => args.rate = ints.first().copied().unwrap_or(CLI_RATE),
            "--only" => args.only = ints,
            "--layer" => args.layer = ints,
            "--sequence" => args.sequence = Some(values),
            "--stream" => args.stream = Some(values),
            "--folder" => args.folder = Some(values),
            _ => {}
        }
    }
    if args.file.is_none() {
        return Err(Stop::Usage("the following arguments are required: --file".to_string()));
    }
    if !extras.is_empty() {
        return Err(Stop::Usage(format!("unrecognized arguments: {}", extras.join(" "))));
    }
    Ok(args)
}

/// Prints an unexpected failure as its kind and message and returns its exit code.
fn uncaught(kind: &str, message: &str) -> ExitCode {
    eprintln!("{kind}: {message}");
    ExitCode::from(1)
}

/// Prints one sound's progress line.
fn print_progress(res: &RenderResult) {
    match res.status {
        "empty" => println!("[{:>3}] {}: EMPTY", res.index, res.name),
        "error" => println!("[{:>3}] {}: ERROR {}", res.index, res.name, res.error),
        _ => {
            if res.index % 25 == 0 {
                println!("[{:>3}] {}: {:.2}s {}", res.index, res.name, res.duration, res.status);
            }
        }
    }
}

/// Prints the note of an SDAT summary when there is one, then its counts.
fn print_sdat_summary(summary: &Summary) {
    if let Some(text) = &summary.note {
        println!("note: {text} (--bank-map overrides this)");
    }
    print_counts(&summary.counts);
}

/// Prints the counts of an export as one summary line.
fn print_counts(counts: &Counters) {
    let mut line = format!("-> {} WAV written ({} looping), {} empty", counts.ok + counts.looping, counts.looping, counts.empty);
    if counts.error > 0 {
        line += &format!(", {} ERRORS (see manifest.csv)", counts.error);
    }
    println!("{line}");
}

/// Returns the identifiers a selection names, where "all" selects every available one.
fn selection(values: &[String], available: &[usize]) -> Result<Vec<i64>, String> {
    if values.len() == 1 && values[0] == "all" {
        return Ok(available.iter().map(|&id| id as i64).collect());
    }
    values.iter().map(|value| parse_int(value)).collect()
}

/// Returns the index for a non-negative id, or usize::MAX for a negative one, which no archive has.
fn as_index(id: i64) -> usize {
    usize::try_from(id).unwrap_or(usize::MAX)
}

/// Returns the sequence archive index, or the failure kind and message.
fn checked_archive(archive: &Sdat, id: i64) -> Result<usize, (&'static str, String)> {
    let index = usize::try_from(id).ok().filter(|&index| index < archive.sequence_archives.len());
    let Some(index) = index else { return Err(("IndexError", "list index out of range".to_string())) };
    if archive.sequence_archives[index].file_id.is_none() {
        return Err(("ValueError", format!("sequence archive {id} is null")));
    }
    Ok(index)
}

/// Returns the sequence index, or the failure kind and message.
fn checked_sequence(archive: &Sdat, id: i64) -> Result<usize, (&'static str, String)> {
    let index = usize::try_from(id).ok().filter(|&index| index < archive.sequences.len());
    let Some(index) = index else { return Err(("IndexError", "list index out of range".to_string())) };
    if archive.sequences[index].file_id.is_none() {
        return Err(("ValueError", format!("sequence {id} is null")));
    }
    Ok(index)
}

/// Parses the command line and runs the export, returning the exit code.
fn main() -> ExitCode {
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&raw) {
        Ok(args) => args,
        Err(Stop::Print(text)) => {
            print!("{text}");
            return ExitCode::SUCCESS;
        }
        Err(Stop::Usage(message)) => {
            eprintln!("{USAGE}");
            eprintln!("DualRip-cli: error: {message}");
            return ExitCode::from(2);
        }
    };
    let file = args.file.clone().unwrap_or_default();
    run_file(&args, &file)
}

/// Returns the file name of a path, empty when there is none.
fn file_name(path: &Path) -> String {
    path.file_name().map(|name| name.to_string_lossy().to_string()).unwrap_or_default()
}

/// Exports one input file, choosing its format from the extension and the header bytes.
fn run_file(args: &Args, path: &Path) -> ExitCode {
    let ext = path.extension().map(|ext| ext.to_string_lossy().to_lowercase()).unwrap_or_default();
    let mut head = vec![0u8; 0x200];
    let got = std::fs::File::open(path).and_then(|mut file| {
        use std::io::Read;
        file.read(&mut head)
    });
    let head = match got {
        Ok(n) => &head[..n],
        Err(error) => {
            eprintln!("error: {}: {error}", path.display());
            return ExitCode::from(1);
        }
    };
    let magic3ds = head.get(0x100..0x104).map(|m| m == b"NCSD" || m == b"NCCH").unwrap_or(false);
    if ext == "cia" || ext == "3ds" || (magic3ds && ext != "bcsar") {
        return run_ctr_rom(args, path);
    }
    if ext == "bcsar" || head.starts_with(b"CSAR") {
        return run_bcsar(args, path);
    }
    if ext != "nds" || head.starts_with(b"SDAT") {
        warn_nds(args);
        return match open::open_sdat(path) {
            Ok(sdat) => run_sdat(args, sdat, false),
            Err(error) => {
                eprintln!("error: {error}");
                ExitCode::from(1)
            }
        };
    }
    run_nds(args, path)
}

/// Exports one SDAT of an NDS ROM, or its DSE audio when the ROM has no SDAT.
fn run_nds(args: &Args, path: &Path) -> ExitCode {
    let name = file_name(path);
    let sdats = match open::find_sdats_in_rom(path) {
        Ok(sdats) => sdats,
        Err(OpenError::NoSdat { .. }) => return run_dse(args, path),
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::from(1);
        }
    };
    warn_nds(args);
    let chosen = match args.archive_index {
        Some(index) if usize::try_from(index).is_ok_and(|index| index < sdats.len()) => index as usize,
        Some(index) => {
            println!("error: --archive-index {index} out of range (0-{})", sdats.len() - 1);
            return ExitCode::from(1);
        }
        None if sdats.len() == 1 => 0,
        None => {
            println!("{name} contains {} SDAT files. Use --archive-index to pick one:", sdats.len());
            for (i, found) in sdats.iter().enumerate() {
                println!(
                    "[{i}] {} KB — {} SSAR, {} SSEQ, {} STRM, {} SBNK, {} SWAR",
                    kilobytes(found.size),
                    found.seqarcs,
                    found.sseqs,
                    found.strms,
                    found.banks,
                    found.swars
                );
            }
            return ExitCode::from(1);
        }
    };
    let found = &sdats[chosen];
    println!("Using SDAT #{} ({} KB) from {name}", found.index, kilobytes(found.size));
    match found.sdat() {
        Ok(sdat) => run_sdat(args, sdat, true),
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(1)
        }
    }
}

/// Returns the size in KB, rounded half to even.
fn kilobytes(size: usize) -> usize {
    let (whole, rest) = (size / 1024, size % 1024);
    if rest > 512 || (rest == 512 && whole % 2 == 1) {
        whole + 1
    } else {
        whole
    }
}

/// Warns about options that mean nothing for DS input.
fn warn_nds(args: &Args) {
    if args.folder.is_some() {
        println!("warning: --folder has no effect on NDS input, ignored (use --archive/--sequence)");
    }
    if !args.group.is_empty() {
        println!("warning: --group has no effect on NDS input, ignored");
    }
    if args.stream_mode != "multiple" {
        println!("warning: --stream-mode has no effect on NDS input, ignored");
    }
    if !args.layer.is_empty() {
        println!("warning: --layer has no effect on NDS input, ignored");
    }
}

/// Lists or exports an SDAT's sequences, archives and streams.
fn run_sdat(args: &Args, archive: Sdat, from_rom: bool) -> ExitCode {
    if from_rom {
        if archive.program.is_some() {
            println!("sound driver: the ROM's own, run to render");
        } else {
            println!("sound driver: not found in the ROM, rendered by the engine");
        }
    }
    if args.list {
        for (index, seqarc) in archive.sequence_archives.iter().enumerate() {
            if seqarc.file_id.is_none() {
                continue;
            }
            println!("[{:>3}] {}  ({} sounds)", index, seqarc.name.as_deref().unwrap_or("-"), seqarc.entries.len());
        }
        let sequences = archive.sequences.iter().filter(|s| s.file_id.is_some()).count();
        if sequences > 0 {
            println!("SSEQ (music): {sequences} sequences");
        }
        let streams = archive.streams.iter().filter(|s| s.file_id.is_some()).count();
        if streams > 0 {
            println!("STRM (streams): {streams} sounds");
        }
        let wars = archive.wave_archive_list();
        if !wars.is_empty() {
            let waves: usize = wars.iter().map(|(_, _, count)| count).sum();
            println!("SWAR (raw samples, --samples): {} wave archives, {waves} waves", wars.len());
        }
        return ExitCode::SUCCESS;
    }

    let overrides = match parse_bank_map(&args.bank_map) {
        Ok(overrides) => overrides,
        Err(message) => return uncaught("ValueError", &message),
    };
    let rate = args.rate as f64;
    let only_ids: Vec<usize> = args.only.iter().map(|&id| as_index(id)).filter(|&id| id != usize::MAX).collect();
    let only = if args.only.is_empty() { None } else { Some(only_ids.as_slice()) };
    let out = args.out.clone().unwrap_or_else(|| PathBuf::from("DualRip_out"));

    let all_archives: Vec<usize> = (0..archive.sequence_archives.len()).filter(|&index| archive.sequence_archives[index].file_id.is_some()).collect();
    let all_sequences: Vec<usize> = (0..archive.sequences.len()).filter(|&index| archive.sequences[index].file_id.is_some()).collect();
    let all_streams: Vec<usize> = (0..archive.streams.len()).filter(|&index| archive.streams[index].file_id.is_some()).collect();

    let mut archive_sel = args.archive.clone();
    if archive_sel.is_none() && args.sequence.is_none() && args.stream.is_none() && !args.samples {
        archive_sel = Some("all".to_string());
    }
    let arc_ids: Vec<i64> = match archive_sel.as_deref() {
        Some("all") => all_archives.iter().map(|&id| id as i64).collect(),
        Some(value) => match parse_int(value) {
            Ok(id) => vec![id],
            Err(message) => return uncaught("ValueError", &message),
        },
        None => Vec::new(),
    };
    for id in arc_ids {
        let arc_id = match checked_archive(&archive, id) {
            Ok(arc_id) => arc_id,
            Err((kind, message)) => return uncaught(kind, &message),
        };
        let seqarc = &archive.sequence_archives[arc_id];
        let name = seqarc.name.clone().unwrap_or_else(|| format!("SEQARC_{arc_id}"));
        let count = seqarc.entries.len();
        println!("=== {name}: {count} sounds");
        let summary = match export::rip_archive(
            &archive,
            arc_id,
            &out,
            audio_format(args),
            rate,
            &overrides,
            only,
            &mut |_, _, res| print_progress(res),
            &mut || false,
        ) {
            Ok(summary) => summary,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::from(1);
            }
        };
        print_sdat_summary(&summary);
    }

    if let Some(values) = &args.sequence {
        let ids = match selection(values, &all_sequences) {
            Ok(ids) => ids,
            Err(message) => return uncaught("ValueError", &message),
        };
        println!("=== SSEQ (music): {} sequences", ids.len());
        let mut indices = Vec::with_capacity(ids.len());
        for id in ids {
            match checked_sequence(&archive, id) {
                Ok(index) => indices.push(index),
                Err((kind, message)) => return uncaught(kind, &message),
            }
        }
        let summary = match export::rip_sequences(
            &archive,
            &indices,
            &out,
            audio_format(args),
            rate,
            &overrides,
            &mut |_, _, res| print_progress(res),
            &mut || false,
        ) {
            Ok(summary) => summary,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::from(1);
            }
        };
        print_sdat_summary(&summary);
    }

    if let Some(values) = &args.stream {
        let ids = match selection(values, &all_streams) {
            Ok(ids) => ids,
            Err(message) => return uncaught("ValueError", &message),
        };
        println!("=== STRM (streams): {} sounds", ids.len());
        let indices: Vec<usize> = ids.iter().map(|&id| as_index(id)).collect();
        let summary = match export::rip_streams(&archive, &indices, &out, audio_format(args), &mut |_, _, res| print_progress(res), &mut || false) {
            Ok(summary) => summary,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::from(1);
            }
        };
        print_counts(&summary.counts);
    }

    if args.samples {
        for (war, name, count) in archive.wave_archive_list() {
            println!("=== SWAR {war:03} {name} (raw samples): {count} waves");
            match export::rip_wave_archive(&archive, war, None, &out, audio_format(args), &mut |_, _, res| print_progress(res), &mut || false) {
                Ok(summary) => print_counts(&summary.counts),
                Err(error) => {
                    eprintln!("error: {error}");
                    return ExitCode::from(1);
                }
            }
        }
    }
    ExitCode::SUCCESS
}

/// Lists or exports the folders of a ROM's SDFD sound data, played by the ROM's own driver.
fn run_sdfd(args: &Args, path: &Path) -> ExitCode {
    let archive = match open::open_sdfd_rom(path) {
        Ok(archive) => archive,
        Err(_) => return run_sbin(args, path),
    };
    let folders = archive.folders();
    if args.list {
        let count = |kind: &str| archive.sounds.iter().filter(|sound| sound.kind == kind).count();
        let variants: usize = archive.sounds.iter().map(|sound| sound.variants.len()).sum();
        println!(
            "{}: {} sounds ({} music, {} jingles, {} effects), {variants} variants, {} blocks",
            archive.label,
            archive.sounds.len(),
            count("music"),
            count("jingle"),
            count("sfx"),
            archive.blocks.len()
        );
        for (name, members) in &folders {
            println!("{name}  ({} sounds)", members.len());
        }
        let waves: usize = archive.blocks.iter().map(|block| archive.samples(block.index).len()).sum();
        println!("SAMPLES (raw samples, --samples): {waves} samples in {} blocks", archive.blocks.len());
        return ExitCode::SUCCESS;
    }
    let present: Vec<&str> = folders.iter().map(|(name, _)| name.as_str()).collect();
    let selected: Vec<&str> = match &args.folder {
        None if args.samples => Vec::new(),
        None => present.clone(),
        Some(list) if list.len() == 1 && list[0] == "all" => present.clone(),
        Some(list) => {
            let unknown: Vec<&str> = list.iter().map(String::as_str).filter(|name| !present.contains(name)).collect();
            if !unknown.is_empty() {
                println!("error: unknown folder(s): {} (see --list)", unknown.join(", "));
                return ExitCode::from(1);
            }
            list.iter().map(String::as_str).collect()
        }
    };
    let only_ids: Vec<usize> = args.only.iter().map(|&id| as_index(id)).filter(|&id| id != usize::MAX).collect();
    let only = if args.only.is_empty() { None } else { Some(only_ids.as_slice()) };
    let out = args.out.clone().unwrap_or_else(|| PathBuf::from("DualRip_out"));
    for folder in selected {
        let count = folders.iter().find(|(name, _)| name == folder).map_or(0, |(_, members)| members.len());
        println!("=== {folder}: {count} sounds");
        let summary = match export::rip_sdfd_folder(
            &archive,
            folder,
            &out,
            audio_format(args),
            args.rate as f64,
            only,
            None,
            &mut |_, _, res| print_progress(res),
            &mut || false,
        ) {
            Ok(summary) => summary,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::from(1);
            }
        };
        print_counts(&summary.counts);
    }
    if args.samples {
        for block in archive.blocks.iter().map(|block| block.index) {
            let count = archive.samples(block).len();
            if count == 0 {
                continue;
            }
            println!("=== SAMPLES/{block:03} (raw samples): {count} samples");
            match export::rip_sdfd_samples(&archive, block, None, &out, audio_format(args), &mut |_, _, res| print_progress(res), &mut || false) {
                Ok(summary) => print_counts(&summary.counts),
                Err(error) => {
                    eprintln!("error: {error}");
                    return ExitCode::from(1);
                }
            }
        }
    }
    ExitCode::SUCCESS
}

/// Returns the file format of the exported sounds.
fn audio_format(args: &Args) -> AudioFormat {
    AudioFormat::parse(&args.format).unwrap_or_default()
}

/// Lists or exports the sample bank files of a ROM, looped where the game's engine loops them.
fn run_sbin(args: &Args, path: &Path) -> ExitCode {
    let archive = match open::open_sbin_rom(path) {
        Ok(archive) => archive,
        Err(_) => {
            println!("no SDAT, DSE, SDFD or sample bank audio found in {}", file_name(path));
            return ExitCode::from(1);
        }
    };
    let present: Vec<&str> = archive.files.iter().map(|file| file.name.as_str()).collect();
    if args.list {
        let looped: usize = archive.files.iter().map(|file| file.loops.len()).sum();
        let total: usize = archive.files.iter().map(|file| file.entries.len()).sum();
        println!("{}: {} bank files, {total} samples, {looped} looping", archive.label, archive.files.len());
        for file in &archive.files {
            let how = if file.streamed { "streamed" } else { "loaded" };
            println!("{}  ({} samples, {how}, {} looping)", file.name, file.entries.len(), file.loops.len());
        }
        return ExitCode::SUCCESS;
    }
    let selected: Vec<&str> = match &args.folder {
        None => present.clone(),
        Some(list) if list.len() == 1 && list[0] == "all" => present.clone(),
        Some(list) => {
            let unknown: Vec<&str> = list.iter().map(String::as_str).filter(|name| !present.contains(name)).collect();
            if !unknown.is_empty() {
                println!("error: unknown folder(s): {} (see --list)", unknown.join(", "));
                return ExitCode::from(1);
            }
            list.iter().map(String::as_str).collect()
        }
    };
    let only_ids: Vec<usize> = args.only.iter().map(|&id| as_index(id)).filter(|&id| id != usize::MAX).collect();
    let only = if args.only.is_empty() { None } else { Some(only_ids.as_slice()) };
    let out = args.out.clone().unwrap_or_else(|| PathBuf::from("DualRip_out"));
    for name in selected {
        let Some(file) = archive.files.iter().position(|file| file.name == name) else { continue };
        println!("=== {name}: {} samples", archive.files[file].entries.len());
        let summary = match export::rip_sbin_file(&archive, file, &out, audio_format(args), only, &mut |_, _, res| print_progress(res), &mut || false)
        {
            Ok(summary) => summary,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::from(1);
            }
        };
        print_counts(&summary.counts);
    }
    ExitCode::SUCCESS
}

/// Lists or exports a DSE archive's folders.
fn run_dse(args: &Args, path: &Path) -> ExitCode {
    let archive = match open::open_dse_rom(path) {
        Ok(archive) if !archive.entries.is_empty() => archive,
        _ => return run_sdfd(args, path),
    };
    if args.stream_mode != "multiple" {
        println!("warning: --stream-mode has no effect on DSE input, ignored");
    }
    if !args.layer.is_empty() {
        println!("warning: --layer has no effect on DSE input, ignored");
    }
    let label = archive.label.clone();
    if args.list {
        let counts = archive.counts();
        println!("{label}: {} sounds ({} SMDL, {} SEDL, {} SADL)", archive.entries.len(), counts.seq, counts.sfx, counts.stream);
        for (name, members) in archive.folders() {
            println!("{name}  ({} sounds)", members.len());
        }
        if archive.unresolved > 0 {
            println!("({} unresolved)", archive.unresolved);
        }
        let banks = archive.sample_banks();
        let samples: usize = banks.iter().map(|(_, _, bank)| bank.samples.len()).sum();
        println!("SWDL (raw samples, --samples): {} sample banks, {samples} samples", banks.len());
        return ExitCode::SUCCESS;
    }
    let present: Vec<&str> = archive.folders().iter().map(|(name, _)| *name).collect();
    let selected_folders: Vec<&str> = match &args.folder {
        None if args.samples => Vec::new(),
        None => present.clone(),
        Some(list) if list.len() == 1 && list[0] == "all" => present.clone(),
        Some(list) => {
            let unknown: Vec<&str> = list.iter().map(String::as_str).filter(|name| !present.contains(name)).collect();
            if !unknown.is_empty() {
                println!("error: unknown folder(s): {} (see --list)", unknown.join(", "));
                return ExitCode::from(1);
            }
            list.iter().filter_map(|name| present.iter().find(|p| *p == name).copied()).collect()
        }
    };
    let rate = if args.rate == CLI_RATE { DSE_RATE } else { args.rate as f64 };
    let only_ids: Vec<usize> = args.only.iter().map(|&id| as_index(id)).filter(|&id| id != usize::MAX).collect();
    let only = if args.only.is_empty() { None } else { Some(only_ids.as_slice()) };
    let out = args.out.clone().unwrap_or_else(|| PathBuf::from("DualRip_out"));
    for folder_name in selected_folders {
        let kind = match folder_name {
            "SEQ" => "seq",
            "SFX" => "sfx",
            _ => "stream",
        };
        let count = archive.entries.iter().filter(|entry| entry.kind == kind).count();
        if count == 0 {
            continue;
        }
        println!("=== {folder_name}: {count} sounds");
        let summary = match export::rip_dse_folder(
            &archive,
            folder_name,
            &out,
            audio_format(args),
            rate,
            only,
            &mut |_, _, res| print_progress(res),
            &mut || false,
        ) {
            Ok(summary) => summary,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::from(1);
            }
        };
        print_counts(&summary.counts);
    }
    if args.samples {
        for (bank, stored) in archive.banks.iter().enumerate().filter(|(_, stored)| stored.is_sample_bank && !stored.samples.is_empty()) {
            println!("=== SWDL {} (raw samples): {} samples", archive.bank_display[bank], stored.samples.len());
            match export::rip_dse_samples(&archive, bank, None, &out, audio_format(args), &mut |_, _, res| print_progress(res), &mut || false) {
                Ok(summary) => print_counts(&summary.counts),
                Err(error) => {
                    eprintln!("error: {error}");
                    return ExitCode::from(1);
                }
            }
        }
    }
    ExitCode::SUCCESS
}

/// Lists or exports the CSAR archives of a 3DS image.
fn run_ctr_rom(args: &Args, path: &Path) -> ExitCode {
    let name = file_name(path);
    let mut archives = match open::open_ctr_rom(path, args.boot9.as_deref()) {
        Ok(archives) => archives,
        Err(OpenError::NeedsBoot9 { .. }) => {
            println!("error: {name} is encrypted. Provide the console boot ROM dump with --boot9 PATH.");
            return ExitCode::from(1);
        }
        Err(OpenError::Boot9 { path: boot9, message }) => {
            println!("error: Cannot load boot ROM file {}: {message}", boot9.display());
            return ExitCode::from(1);
        }
        Err(OpenError::NoCtrSound { .. }) => {
            eprintln!("error: no .bcsar archive or .bcstm/.mca stream found in {}", path.display());
            return ExitCode::from(1);
        }
        Err(OpenError::Image(text)) => {
            println!("error: {name}: {text}");
            return ExitCode::from(1);
        }
        Err(error) => {
            eprintln!("error: {error}");
            return ExitCode::from(1);
        }
    };
    let loose = archives[0].csar.is_none();
    let chosen = match args.archive_index {
        _ if loose => 0,
        Some(index) if usize::try_from(index).is_ok_and(|index| index < archives.len()) => index as usize,
        Some(index) => {
            println!("error: --archive-index {index} out of range (0-{})", archives.len() - 1);
            return ExitCode::from(1);
        }
        None if archives.len() > 1 => {
            println!("{name} contains {} CSAR sound archives. Use --archive-index to pick one:", archives.len());
            for (index, archive) in archives.iter().enumerate() {
                let counts = archive.counts();
                println!(
                    "[{index}] {name} [{}] — {} CSEQ, {} CWSD, {} BCSTM, {} CBNK, {} CWAR",
                    base_name(&archive.source),
                    counts.seq,
                    counts.wsd,
                    counts.strm,
                    archive.banks.len(),
                    archive.wars.len()
                );
            }
            return ExitCode::from(1);
        }
        None => 0,
    };
    let mut archive = archives.swap_remove(chosen);
    work_ctr(args, &mut archive)
}

/// Returns the last part of a RomFS path.
fn base_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

/// Lists or exports a loose CSAR archive.
fn run_bcsar(args: &Args, path: &Path) -> ExitCode {
    match open::open_bcsar(path) {
        Ok(mut archive) => work_ctr(args, &mut archive),
        Err(error) => {
            eprintln!("error: {error}");
            ExitCode::from(1)
        }
    }
}

/// Lists or exports one 3DS archive.
fn work_ctr(args: &Args, archive: &mut CtrArchive) -> ExitCode {
    let label = archive.label.clone();
    if args.archive.is_some() || args.sequence.is_some() {
        println!("warning: --archive/--sequence have no effect on 3DS input, ignored (use --folder)");
    }
    if !args.bank_map.is_empty() {
        println!("warning: --bank-map has no effect on 3DS input, ignored");
    }
    if !args.group.is_empty() {
        archive.set_prefer_group(&args.group);
    }
    if args.list {
        println!("{label}:");
        for folder in &archive.folders {
            println!("{}  ({} sounds)", folder.key, folder.sounds.len());
        }
        if !archive.wars.is_empty() {
            let waves: usize = (0..archive.wars.len()).filter_map(|war| archive.war_wave_count(war).ok()).sum();
            println!("CWAR (raw samples, --samples): {} wave archives, {waves} waves", archive.wars.len());
        }
        return ExitCode::SUCCESS;
    }

    let all: Vec<String> = archive.folders.iter().map(|folder| folder.key.clone()).collect();
    let selected: Vec<String> = match &args.folder {
        None if args.samples => Vec::new(),
        None => all.clone(),
        Some(list) if list.len() == 1 && list[0] == "all" => all.clone(),
        Some(list) => {
            let unknown: Vec<&str> = list.iter().map(String::as_str).filter(|name| !all.iter().any(|a| a == name)).collect();
            if !unknown.is_empty() {
                println!("error: unknown folder(s): {} (see --list)", unknown.join(", "));
                return ExitCode::from(1);
            }
            list.clone()
        }
    };

    let rate = args.rate as f64;
    let only_ids: Vec<usize> = args.only.iter().map(|&id| as_index(id)).filter(|&id| id != usize::MAX).collect();
    let only = if args.only.is_empty() { None } else { Some(only_ids.as_slice()) };
    let mut layer_sel = args.layer.clone();
    layer_sel.sort_unstable();
    layer_sel.dedup();
    let layer_ids: Vec<usize> = layer_sel.iter().map(|&k| as_index(k)).collect();
    let mode = match args.stream_mode.as_str() {
        "single" => StreamMode::Single,
        "both" => StreamMode::Both,
        _ => StreamMode::Multiple,
    };
    let out = args.out.clone().unwrap_or_else(|| PathBuf::from("DualRip_out"));
    for key in selected {
        let count = archive.folders.iter().find(|folder| folder.key == key).map(|folder| folder.sounds.len()).unwrap_or(0);
        println!("=== {key}: {count} sounds");
        if !layer_sel.is_empty() {
            let mut bad = Vec::new();
            if let Some(folder) = archive.folders.iter().find(|folder| folder.key == key) {
                for sound in folder.sounds.iter().filter(|sound| only.map(|wanted| wanted.contains(&sound.index)).unwrap_or(true)) {
                    let n = if sound.kind_label() == "strm" { archive.stream_layers(sound).unwrap_or(1) } else { 1 };
                    if layer_ids.iter().any(|&k| k >= n) {
                        bad.push(format!("{} has {n} layer(s)", sound.name));
                    }
                }
            }
            if !bad.is_empty() {
                let list = layer_sel.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(", ");
                println!("error: layer [{list}] out of range: {}", bad.iter().take(4).cloned().collect::<Vec<_>>().join(", "));
                return ExitCode::from(1);
            }
        }
        let layers: Option<HashMap<usize, BTreeSet<usize>>> = (!layer_sel.is_empty()).then(|| {
            let wanted: BTreeSet<usize> = layer_ids.iter().copied().collect();
            archive
                .folders
                .iter()
                .find(|folder| folder.key == key)
                .map(|folder| folder.sounds.iter().map(|sound| (sound.index, wanted.clone())).collect())
                .unwrap_or_default()
        });
        let summary = match export::rip_ctr_folder(
            archive,
            &key,
            &out,
            audio_format(args),
            rate,
            only,
            layers.as_ref(),
            mode,
            args.group_all,
            &mut |_, _, res| print_progress(res),
            &mut || false,
        ) {
            Ok(summary) => summary,
            Err(error) => {
                eprintln!("error: {error}");
                return ExitCode::from(1);
            }
        };
        if let Some(note) = &summary.note {
            println!("note: {note}");
        }
        print_counts(&summary.counts);
    }
    if args.samples {
        for war in 0..archive.wars.len() {
            let count = archive.war_wave_count(war).unwrap_or(0);
            if count == 0 {
                continue;
            }
            println!("=== CWAR WAR_{war:03} (raw samples): {count} waves");
            match export::rip_ctr_war(archive, war, None, &out, audio_format(args), &mut |_, _, res| print_progress(res), &mut || false) {
                Ok(summary) => print_counts(&summary.counts),
                Err(error) => {
                    eprintln!("error: {error}");
                    return ExitCode::from(1);
                }
            }
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(text: &str) -> Vec<String> {
        text.split_whitespace().map(String::from).collect()
    }

    /// Returns the usage error a command line stops with.
    fn usage_error(text: &str) -> String {
        match parse_args(&words(text)) {
            Err(Stop::Usage(message)) => message,
            Err(Stop::Print(_)) => panic!("printed instead of failing"),
            Ok(_) => panic!("accepted {text}"),
        }
    }

    #[test]
    fn negative_numbers_are_values_and_unknown_words_are_extras() {
        assert!(matches!(classify("-5"), Ok(Token::Word)));
        assert!(matches!(classify("-1.5"), Ok(Token::Word)));
        assert!(matches!(classify("-x"), Ok(Token::Unknown)));
        assert!(matches!(classify("-"), Ok(Token::Word)));
    }

    #[test]
    fn abbreviations_must_name_one_option() {
        assert_eq!(classify("--st").err().unwrap(), "ambiguous option: --st could match --stream, --stream-mode");
        assert!(matches!(classify("--stream-m"), Ok(Token::Option(_, None))));
        assert!(matches!(classify("--stream=3"), Ok(Token::Option(_, Some(ref value))) if value == "3"));
    }

    #[test]
    fn values_are_checked() {
        assert_eq!(usage_error("--file a.nds --rate x"), "argument --rate: invalid int value: 'x'");
        assert_eq!(usage_error("--file a.nds --only 1 x"), "argument --only: invalid int value: 'x'");
        assert_eq!(
            usage_error("--file a.nds --stream-mode foo"),
            "argument --stream-mode: invalid choice: 'foo' (choose from 'multiple', 'single', 'both')"
        );
        assert_eq!(usage_error("--file"), "argument --file: expected one argument");
        assert_eq!(usage_error("--file a.nds --sequence"), "argument --sequence: expected at least one argument");
        assert_eq!(usage_error("--file a.nds --list=1"), "argument --list: ignored explicit argument '1'");
    }

    #[test]
    fn missing_and_extra_words_end_the_parse() {
        assert_eq!(usage_error("--list"), "the following arguments are required: --file");
        assert_eq!(usage_error("--file a.nds --bogus x y"), "unrecognized arguments: --bogus x y");
    }

    #[test]
    fn negative_values_are_accepted_for_ints() {
        let args = parse_args(&words("--file a.nds --rate -5 --only -1 2")).ok().unwrap();
        assert_eq!(args.rate, -5);
        assert_eq!(args.only, vec![-1, 2]);
    }
}
