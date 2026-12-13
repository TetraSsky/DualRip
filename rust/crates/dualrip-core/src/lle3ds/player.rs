//! A booted game with its sound archive player, driven by its nw::snd library.

use std::collections::HashMap;

use super::image::Image;
use super::kernel::{boot, Console, Hooks, CONFIG_SOUND_MODE};
use super::locate::Addresses;

/// Base of the device memory region for objects outside the game heap.
pub const REGION: u32 = 0x2000_0000;
/// Size of the device memory region.
pub const REGION_SIZE: u32 = 0x0200_0000;
/// Length in seconds of one archive player frame.
const UPDATE_SECONDS: f64 = 1.0 / 60.0;

/// A file of a sound: file id, group, offset in the group, size and archive offset.
pub type SoundFile = (u32, usize, usize, usize, Option<u32>);

/// The archive player of one sound, with its archive and groups in device memory.
pub struct Player {
    /// Console the player runs in.
    pub p: Console,
    /// Entry points of the sound library.
    pub a: Addresses,
    cursor: u32,
    /// Address of the archive player object.
    pub sap: u32,
    /// Lowest address of the archive data.
    pub data_lo: u32,
    /// End of the group data.
    pub data_hi: u32,
    /// Handle of the sound set up last.
    pub handle: u32,
}

/// Returns an error that names the step what.
fn fail<T>(what: &str) -> Result<T, String> {
    Err(what.to_string())
}

impl Player {
    /// Returns a player with the archive, groups and files set up in device memory, or an error naming the step that failed.
    pub fn new(
        image: &Image,
        a: &Addresses,
        h: &mut dyn Hooks,
        archive: &[u8],
        groups: &HashMap<usize, Vec<u8>>,
        files: &[SoundFile],
    ) -> Result<Player, String> {
        let mut p = boot(image)?;
        p.call(h, a.set_device_memory, &[0x300_0000], 200_000_000)?;
        let linear = p.call(h, a.linear_base, &[], 200_000_000)?.unwrap_or(0);
        // the sound system is up once the sound output mode has been read
        for &f in &a.snd_start {
            p.call(h, f, &[], 50_000_000)?;
            if p.k.config_reads.contains(&CONFIG_SOUND_MODE) {
                break;
            }
        }
        if !p.k.config_reads.contains(&CONFIG_SOUND_MODE) {
            return fail("nn::snd start-up");
        }
        p.map(REGION, REGION_SIZE);
        let mut pl = Player { p, a: a.clone(), cursor: REGION, sap: 0, data_lo: 0, data_hi: 0, handle: 0 };
        let param = pl.alloc(0x40);
        let mut init = Vec::new();
        for v in [0x20u32, 0, 0x4000, 0x2_0000, 0x21, 0x4000, 0x2000] {
            init.extend_from_slice(&v.to_le_bytes());
        }
        init.extend_from_slice(&[1, 1, 0, 0]);
        pl.p.write(param, &init)?;
        let work = pl.alloc(0x10_0000);
        if pl.p.call(h, a.system_init, &[param, work], 200_000_000)?.unwrap_or(0) == 0 {
            return fail("sound system init");
        }
        let archive_data = linear + 0x40_0000;
        pl.p.write(archive_data, archive)?;
        let end = files.iter().filter_map(|f| f.4.map(|at| at as usize + f.3)).chain([archive.len()]).max().unwrap_or(0);
        let mut top = (archive_data + end as u32 + 0xFFFF) & !0xFFFF;
        let mut group_at: HashMap<usize, u32> = HashMap::new();
        for &(_fid, g, off, size, at) in files {
            let blob = groups.get(&g).ok_or("a group of the sound is missing")?;
            if let std::collections::hash_map::Entry::Vacant(e) = group_at.entry(g) {
                e.insert(top);
                pl.p.write(top, blob)?;
                top = (top + blob.len() as u32 + 0xFFFF) & !0xFFFF;
            }
            if let Some(at) = at {
                // file declared past the archive image, copied there from the group
                pl.p.write(archive_data + at, &blob[off..off + size])?;
            }
        }
        if top >= linear + 0x280_0000 {
            return fail("archive and groups exceed device memory");
        }
        pl.data_lo = archive_data;
        pl.data_hi = top;
        let arc = pl.alloc(0x2000);
        pl.p.call(h, a.mem_archive_ctor, &[arc], 200_000_000)?;
        pl.p.call(h, a.mem_archive_init, &[arc, archive_data], 200_000_000)?;
        let dm = pl.alloc(0x2000);
        pl.p.call(h, a.dm_ctor, &[dm], 200_000_000)?;
        let dm_buf = pl.alloc(0x1_0000);
        pl.p.call(h, a.dm_init, &[dm, arc, dm_buf, 0x1_0000], 200_000_000)?;
        // the file table is the data manager's buffer: a count, then one address per file
        for &(fid, g, off, _size, _at) in files {
            pl.p.write(dm_buf + 4 + 4 * fid, &(group_at[&g] + off as u32).to_le_bytes())?;
        }
        pl.sap = pl.alloc(0x2000);
        let sap = pl.sap;
        pl.p.call(h, a.sap_ctor, &[sap], 200_000_000)?;
        // newer library versions take a per-sound user parameter size, set to none
        let need = pl.p.call(h, a.sap_mem, &[sap, arc, 0], 200_000_000)?;
        let strm = pl.p.call(h, a.sap_strm, &[sap, arc, 0], 200_000_000)?;
        let (Some(need), Some(strm)) = (need, strm) else { return fail("archive player sizes") };
        let buf = pl.alloc(need + 0x20);
        let ok = if a.sap_init_struct {
            // parameter words: archive, data manager, setup buffer and size, stream buffer and size
            let param = pl.alloc(0x40);
            let mut words = vec![arc, dm, buf, need, linear + 0x280_0000, strm];
            words.resize(16, 0);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            pl.p.write(param, &bytes)?;
            pl.p.call(h, a.sap_init, &[sap, param], 400_000_000)?
        } else {
            pl.p.call(h, a.sap_init, &[sap, arc, dm, buf, need, linear + 0x280_0000, strm, 0], 400_000_000)?
        };
        if ok.unwrap_or(0) == 0 {
            return fail("archive player init");
        }
        Ok(pl)
    }

    /// Returns the address of a new block of size bytes in device memory.
    pub fn alloc(&mut self, size: u32) -> u32 {
        let at = self.cursor;
        self.cursor = (self.cursor + size + 0xFF) & !0xFF;
        at
    }

    /// Runs one frame of the archive player and waits a sixtieth of a second.
    pub fn update(&mut self, h: &mut dyn Hooks) -> Result<(), String> {
        self.p.call(h, self.a.sap_update, &[self.sap], 50_000_000)?;
        self.p.wait(h, UPDATE_SECONDS)?;
        Ok(())
    }

    /// Returns the sound object of a prepared sound, or 0 when there is none.
    pub fn setup(&mut self, h: &mut dyn Hooks, index: u32) -> Result<u32, String> {
        let handle = self.alloc(0x10);
        self.handle = handle;
        self.p.call(h, self.a.setup_sound, &[self.sap, handle, 0x0100_0000 | index, 0, 0], 400_000_000)?;
        Ok(self.p.word(handle))
    }
}
