//! DSE container formats and their shared parsing error.

/// IMA-ADPCM decoding.
pub mod adpcm;
/// Member sets resolved to playable entries.
pub mod archive;
/// Envelope duration tables.
pub mod env;
/// GFSA archive reader.
pub mod gfsa;
/// SADL streamed audio.
pub mod sadl;
/// SEDL sound effect sequences.
pub mod sedl;
/// SMDL sequence parsing.
pub mod smdl;
/// SWDL bank parsing.
pub mod swdl;
/// Sequencer that drives the sampler.
pub mod synth;
/// Envelope phase table and sounding voice of one note.
pub mod voice;

/// Parsing failure common to the DSE containers.
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    NotSmdl,
    NoSongChunk,
    NotSedl,
    NotSadl,
    NotSwdl,
    NotGfsa,
    NotNds,
    NotSdat,
    UnsupportedVersion(u32),
    UnsupportedCodec(u8),
    UnknownCompression(u8),
    Truncated,
    /// The file is not a NW4C container.
    NotCtr,
    /// A file exists in several per-group variants with different contents, listed as candidates.
    Ambiguous {
        file: u32,
        what: String,
        count: usize,
        labels: Vec<String>,
    },
    /// A file is neither in the archive nor in any group.
    MissingFile {
        file: u32,
        what: String,
    },
    /// A failure with its final text, such as a file that cannot be read.
    Text(String),
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NotSmdl => write!(f, "not a SMDL"),
            Error::NoSongChunk => write!(f, "missing song chunk"),
            Error::NotSedl => write!(f, "not a SEDL"),
            Error::NotSadl => write!(f, "not a SADL"),
            Error::NotSwdl => write!(f, "not a SWDL"),
            Error::NotGfsa => write!(f, "not a GFSA"),
            Error::NotNds => write!(f, "not a DS ROM"),
            Error::NotSdat => write!(f, "not an SDAT"),
            Error::UnsupportedVersion(version) => write!(f, "unsupported version {version:#x}"),
            Error::UnsupportedCodec(codec) => write!(f, "unsupported codec {codec:#04x}"),
            Error::UnknownCompression(algo) => write!(f, "unknown compression {algo}"),
            Error::Truncated => write!(f, "truncated DSE chunk"),
            Error::NotCtr => write!(f, "not a NW4C container"),
            Error::Ambiguous { file, what, count, labels } => {
                write!(f, "file {file} ({what}) exists in {count} per-group variants, pass --group with one of: {}", labels.join(", "))
            }
            Error::MissingFile { file, what } => write!(f, "file {file} ({what}) not found anywhere"),
            Error::Text(text) => f.write_str(text),
            Error::Cancelled => f.write_str("cancelled"),
        }
    }
}
