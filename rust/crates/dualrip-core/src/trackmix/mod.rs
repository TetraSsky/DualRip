//! Track mixes of a DS game: the sets of tracks its code mutes on a sequence, read from its ARM9 code.

pub mod arm;
pub mod flow;
pub mod image;
pub mod scan;

use std::collections::BTreeSet;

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

/// Returns every mix the masks make together: the union of each non-empty set of them, once each.
pub fn combos(masks: &[u16]) -> Vec<u16> {
    let mut out = BTreeSet::new();
    for k in 1u32..1 << masks.len().min(16) {
        out.insert(masks.iter().enumerate().filter(|(j, _)| k >> j & 1 != 0).fold(0u16, |u, (_, m)| u | m));
    }
    out.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn combos_merge_unions() {
        assert_eq!(combos(&[0x3, 0x3ffc]), vec![0x3, 0x3ffc, 0x3fff]);
        assert_eq!(combos(&[0x1, 0x3]), vec![0x1, 0x3]);
        assert!(combos(&[]).is_empty());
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
