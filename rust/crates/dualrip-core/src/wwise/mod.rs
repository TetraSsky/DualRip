//! Wwise sound engine data: packages, banks and encoded media.

/// Wwise soundbanks: sections, media index and the object hierarchy.
pub mod bank;
/// Plans of what an event plays: voices, times, gains and loops.
pub mod engine;
/// Mixing of a plan's voices to stereo samples.
pub mod mix;
/// Wwise file packages: the language map and the streamed file table.
pub mod pck;
/// A game's Wwise data as one set: the project and where its files lie.
pub mod set;
/// The tone generator source plugin.
pub mod tone;
/// Wwise encoded media: the RIFF header and DSP-ADPCM channels.
pub mod wem;
