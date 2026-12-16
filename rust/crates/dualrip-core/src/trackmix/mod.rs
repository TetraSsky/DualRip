//! Track mixes of a DS game: the sets of tracks its code mutes on a sequence, read from its ARM9 code.

pub mod arm;
pub mod flow;
pub mod image;
pub mod scan;

pub use scan::TrackMixes;

/// Returns the track masks a DS ROM mutes, tied to their sequences where the code proves it, from the ROM and its ARM7 sections.
pub fn find(rom: &[u8], arm7: &[(u32, Vec<u8>)]) -> TrackMixes {
    let arm9 = image::arm9_sections(rom);
    let arm7: Vec<image::Section> = arm7
        .iter()
        .enumerate()
        .map(|(k, (base, data))| image::Section {
            name: if k == 0 { "arm7".to_string() } else { format!("arm7.{k}") },
            base: *base,
            data: data.clone(),
        })
        .collect();
    if arm9.is_empty() || arm7.is_empty() {
        return TrackMixes::default();
    }
    scan::find(&arm9, &arm7)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes the Thumb decoding of every halfword of the main ARM9 section of the ROM named by TRACKMIX_THUMB_ROM to TRACKMIX_THUMB_OUT.
    #[test]
    #[ignore]
    fn thumb_dump() {
        use std::fmt::Write;
        let (Ok(rom), Ok(out)) = (std::env::var("TRACKMIX_THUMB_ROM"), std::env::var("TRACKMIX_THUMB_OUT")) else { return };
        let secs = image::arm9_sections(&std::fs::read(rom).unwrap());
        let view = flow::View::new(&secs, "arm9");
        let s = &secs[0];
        let mut text = String::new();
        for addr in (0..s.data.len() as u32 / 2 - 1).map(|k| (s.base + 2 * k) | 1) {
            let i = view.insn(addr).unwrap();
            let _ = writeln!(text, "{:08x} {} {:x} {:x} {:?}", addr & !1, i.next.wrapping_sub(addr), i.pc, i.cond, i.op);
        }
        std::fs::write(out, text).unwrap();
    }

    /// Prints the masks found in the ROMs of the folder named by the environment variable TRACKMIX_ROMS.
    #[test]
    #[ignore]
    fn roms() {
        let Ok(dir) = std::env::var("TRACKMIX_ROMS") else { return };
        let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).collect();
        paths.sort();
        for path in paths.into_iter().filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("nds"))) {
            let rom = std::fs::read(&path).unwrap();
            let t = std::time::Instant::now();
            let got = find(&rom, &crate::lle::image::arm7_sections(&rom));
            let seqs: Vec<String> = got.sequences.iter().map(|(q, ms)| format!("{q:#x}:{ms:x?}")).collect();
            println!(
                "{} | {} | presets {:x?} | {:.1}s",
                path.file_name().unwrap().to_string_lossy(),
                seqs.join(" "),
                got.presets,
                t.elapsed().as_secs_f64()
            );
        }
    }
}
