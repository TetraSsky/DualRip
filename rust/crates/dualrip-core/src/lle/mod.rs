//! The ROM's ARM7 sound driver, run on the ARMv4T interpreter.

/// ARMv4T and ARMv6K interpreter.
pub mod cpu;
/// Decoding of ARM and Thumb instructions for the driver locator.
pub mod decode;
/// Runs the ARM7 sound driver frame by frame.
pub mod driver;
/// ARM7 program sections of a ROM image.
pub mod image;
/// Entry point location of the sound driver in an ARM7 program.
pub mod locate;
/// Sound hardware channels played from the registers written by the driver.
pub mod mixer;
/// Renders a sound by running the sound driver.
pub mod render;
/// The ARM7 sound driver of SDFD sound data, located by the shape of its code.
pub mod sdfd;
/// VFPv2 single and double precision arithmetic.
pub mod vfp;

/// The ARM7 program of a ROM and its sound driver's entry points.
#[derive(Debug, Clone)]
pub struct SoundProgram {
    /// RAM address and bytes of each section.
    pub sections: Vec<(u32, Vec<u8>)>,
    /// Entry points of the sound driver.
    pub entry: locate::Entry,
    /// Track masks the game's code mutes on its sequences.
    pub mixes: crate::trackmix::TrackMixes,
}

impl SoundProgram {
    /// Returns the ROM's sound driver, or None when its code is not found.
    pub fn from_rom(rom: &[u8]) -> Option<SoundProgram> {
        let sections = image::arm7_sections(rom);
        let entry = locate::locate(&sections)?;
        let mixes = crate::trackmix::find(rom, &sections);
        Some(SoundProgram { sections, entry, mixes })
    }
}
