//! 3DS sound engine: CSAR container, sequence and channel drivers.

/// Capcom ARC containers: the entry table and zlib-packed members.
pub mod arcfile;
/// Sound sets: folders, rendering and export.
pub mod archive;
/// CBNK instrument banks: wave table, instrument trees and velocity regions.
pub mod cbnk;
/// CSEQ driver math: integer ops, envelope conversions and lookup tables.
pub mod cprims;
/// Console crypto: AES-128, the key scrambler and the boot ROM keys.
pub mod crypto;
/// CSAR sound archive: STRG strings, INFO tables and FILE data.
pub mod csar;
/// CSEQ sequences: the DATA bytecode and the LABL entry points.
pub mod cseq;
/// CSTM streams: stream info, DSP-ADPCM decoding and per-block channel data.
pub mod cstm;
/// CWAV waves and CWAR wave archives.
pub mod cwave;
/// CWSD wave tables and wave-sound items.
pub mod cwsd;
/// MADP streams: header and channel coefficients, decoded as CSTM blocks.
pub mod mca;
/// Render entry points: a resumable CSEQ renderer and the whole-entry render.
pub mod render;
/// Rendering of SREQ requests the way the game plays them.
pub mod request;
/// ROM containers: NCSD/NCCH, RomFS and CA content, read from disk.
pub mod romrs;
/// CSEQ sequencer: command grammar, player and track interpreter.
pub mod sequencer;
/// Capcom sound tables: SNDB wave banks, SREQ request tables and STRQ stream tables.
pub mod sndtable;
/// Sound resolution: file lookup through the CSAR, group variants and banks.
pub mod sound;
/// CSEQ software voice state, release and reset.
pub mod voice;

#[cfg(test)]
mod tests {
    use super::csar::{Csar, FileEntry};

    struct Writer {
        bytes: Vec<u8>,
    }

    impl Writer {
        fn new(size: usize) -> Writer {
            Writer { bytes: vec![0; size] }
        }

        fn u8(&mut self, at: usize, value: u8) {
            self.bytes[at] = value;
        }

        fn u16(&mut self, at: usize, value: u16) {
            self.bytes[at..at + 2].copy_from_slice(&value.to_le_bytes());
        }

        fn u32(&mut self, at: usize, value: u32) {
            self.bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }

        fn i32(&mut self, at: usize, value: i32) {
            self.bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        }
    }

    pub(crate) fn sample_archive() -> Vec<u8> {
        let mut w = Writer::new(0x400);
        w.bytes[0..4].copy_from_slice(b"CSAR");
        w.u16(0x10, 3);
        let sections = [(0x2000u16, 0x40u32), (0x2001, 0x80), (0x2002, 0x300)];
        for (index, (id, offset)) in sections.iter().enumerate() {
            let at = 0x14 + index * 0x0C;
            w.u16(at, *id);
            w.u32(at + 4, *offset);
            w.u32(at + 8, 0x40);
        }

        w.u16(0x48, 0x2000);
        w.i32(0x4C, 0x0C);
        w.u32(0x54, 1);
        w.u16(0x58, 0x1F00);
        w.i32(0x5C, 0x10);
        w.i32(0x60, 6);
        w.bytes[0x64..0x6A].copy_from_slice(b"SEQ_A\0");

        let base = 0x88i64;
        let tables = [(0x2100u16, 0x100i64), (0x2101, 0x1C0), (0x2103, 0x200), (0x2104, 0x2C0), (0x2105, 0x240), (0x2106, 0x280)];
        for (index, (id, absolute)) in tables.iter().enumerate() {
            let at = 0x88 + index * 8;
            w.u16(at, *id);
            w.i32(at + 4, (*absolute - base) as i32);
        }

        w.u32(0x100, 1);
        w.u16(0x104, 0x2100);
        w.i32(0x108, 0x0C);
        w.u32(0x10C, 7);
        w.u32(0x110, 0);
        w.u8(0x114, 100);
        w.u16(0x118, 0x2203);
        w.i32(0x11C, 0x34);
        w.u32(0x120, 1);
        w.u32(0x124, 0);

        w.u16(0x140, 0x2100);
        w.i32(0x144, 0x40);
        w.u32(0x148, 5);
        w.u32(0x14C, 3);
        w.u32(0x150, 0x40);
        w.u32(0x154, 70);
        w.u32(0x180, 2);
        w.u32(0x184, 0x0100_0001);
        w.u32(0x188, 0x0100_0002);

        w.u32(0x1C0, 1);
        w.u16(0x1C4, 0x2101);
        w.i32(0x1C8, 0x0C);
        w.u32(0x1CC, 3);
        w.u32(0x1D8, 0);

        w.u32(0x200, 1);
        w.u16(0x204, 0x2103);
        w.i32(0x208, 0x0C);
        w.u32(0x20C, 4);

        w.u32(0x2C0, 0);

        w.u32(0x240, 1);
        w.u16(0x244, 0x2105);
        w.i32(0x248, 0x0C);
        w.u32(0x24C, 5);
        w.u32(0x250, 0);

        w.u32(0x280, 1);
        w.u16(0x284, 0x2106);
        w.i32(0x288, 0x0C);
        w.u16(0x28C, 0x220C);
        w.i32(0x290, 0x10);
        w.u16(0x29C, 0x1F00);
        w.i32(0x2A0, 0x10);
        w.i32(0x2A4, 4);

        w.bytes[0x318..0x31C].copy_from_slice(b"CSEQ");
        w.bytes
    }

    #[test]
    fn a_csar_archive_exposes_its_sounds_and_files() {
        let data = sample_archive();
        let archive = Csar::parse(&data).expect("parsed");
        assert_eq!(archive.names, vec!["SEQ_A".to_string()]);
        assert_eq!(archive.sounds.len(), 1);
        let sound = &archive.sounds[0];
        assert_eq!(sound.name, "SEQ_A");
        assert_eq!(sound.kind, "sequence");
        assert_eq!(sound.file_id, 7);
        assert_eq!(sound.volume, 100);
        assert_eq!(sound.bank_ids, vec![1, 2]);
        assert_eq!(sound.start_offset, 0x40);
        assert_eq!(sound.channel_prio, Some(70));
        assert_eq!(archive.banks.len(), 1);
        assert_eq!(archive.banks[0].0, 3);
        assert_eq!(archive.wars, vec![4]);
        assert_eq!(archive.files.len(), 1);
        assert!(matches!(archive.files[0], FileEntry::Internal { .. }));
        assert_eq!(archive.file_data(0), Some(&b"CSEQ"[..]));
        assert_eq!(archive.file_data(3), None);
    }

    #[test]
    fn a_bad_magic_is_refused() {
        let mut data = sample_archive();
        data[0] = b'X';
        assert!(Csar::parse(&data).is_err());
    }
}

#[cfg(test)]
mod archive_tests {
    use super::archive::{CtrArchive, KindCounts};
    use super::csar::Csar;
    use std::sync::Arc;

    #[test]
    fn a_csar_archive_exposes_its_metadata() {
        let csar = Arc::new(Csar::parse(super::tests::sample_archive()).unwrap());
        let archive = CtrArchive::new("rom.3ds".to_string(), csar, &[]);
        assert_eq!(archive.counts(), KindCounts { seq: 1, wsd: 0, strm: 0, req: 0, evt: 0, wem: 0 });
        let sound = archive.sound(0).expect("sound 0");
        assert_eq!(sound.name, "SEQ_A");
        assert_eq!(archive.sounds.len(), 1);
        assert!(archive.sound(1).is_none());
        assert_eq!(archive.banks.len(), 1);
        assert_eq!(archive.wars, vec![4]);
        assert_eq!(archive.stream_dir(0), "");
        assert!(!archive.may_use_driver());
        assert!(archive.sequence_lookup(sound).is_some());
        assert_eq!(archive.count_unused(&archive.sounds), 0);
    }
}
