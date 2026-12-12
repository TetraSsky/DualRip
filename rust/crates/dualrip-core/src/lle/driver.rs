//! Runs the ROM's ARM7 sound driver frame by frame on the interpreter.

use super::cpu::{Bus, Cpu, CpuError, CpuResult};
use super::locate::Entry;
use crate::sdat::tables::{GETPITCHTBL, GETVOLTBL};

/// Base of main RAM.
pub const MAIN: u32 = 0x0200_0000;
/// Size of main RAM.
const MAIN_SIZE: u32 = 0x0100_0000;
/// Base of the work RAM window.
const WRAM: u32 = 0x037F_8000;
/// Size of the work RAM window.
const WRAM_SIZE: u32 = 0x0001_8000;
/// Base of the I/O registers.
const IO: u32 = 0x0400_0000;
/// Base of VRAM.
const VRAM: u32 = 0x0600_0000;
/// Size of VRAM.
const VRAM_SIZE: u32 = 0x0004_0000;
/// Base of the sound channel registers.
pub const SOUND_REGS: u32 = 0x0400_0400;
/// Return address that ends a driver call.
pub(crate) const RET: u32 = 0x0F00_0000;
/// Return address of a sequence draw.
const DRAWN: u32 = RET + 0x10;
/// Initial stack pointer of a driver call.
pub(crate) const STACK_TOP: u32 = 0x0380_FF00;
/// Base of the sequence and bank data area.
pub const DATA: u32 = 0x0220_0000;
/// Base of the shared work area.
pub const SHARED: u32 = 0x0218_0000;
/// Instruction budget of one driver call.
pub(crate) const BUDGET: u64 = 5_000_000;
/// Page table entry of an unallocated page.
const NO_PAGE: u32 = u32::MAX;
/// Page table entry of the I/O page.
const IO_PAGE: u32 = u32::MAX - 1;

/// Pages of 64 KiB made on first use inside the mapped ranges.
#[derive(Clone)]
pub struct Mem {
    table: Vec<u32>,
    store: Vec<Box<[u8]>>,
    allowed: Vec<(u32, u32)>,
    alias: Vec<(u32, u32)>,
}

impl Mem {
    /// Returns an empty memory with no mapped range.
    pub(crate) fn new() -> Mem {
        Mem { table: vec![NO_PAGE; 0x1_0000], store: Vec::new(), allowed: Vec::new(), alias: Vec::new() }
    }

    /// Allows accesses to the pages covering base and size.
    pub(crate) fn map(&mut self, base: u32, size: u32) {
        self.allowed.push((base >> 16, (base + size + 0xFFFF) >> 16));
    }

    /// Maps the range at base to the memory at target.
    fn mirror(&mut self, base: u32, size: u32, target: u32) {
        let mut k = 0;
        while k < size {
            self.alias.push(((base + k) >> 16, (target + k) >> 16));
            k += 0x1_0000;
        }
    }

    /// Returns the index of page p, allocating it inside a mapped range, or an error when it is unmapped.
    fn page(&mut self, p: u32) -> CpuResult<usize> {
        let slot = self.table[p as usize];
        if slot != NO_PAGE && slot != IO_PAGE {
            return Ok(slot as usize);
        }
        if let Some(&(_, t)) = self.alias.iter().find(|&&(a, _)| a == p) {
            let s = self.page(t)?;
            self.table[p as usize] = s as u32;
            return Ok(s);
        }
        if self.allowed.iter().any(|&(f, e)| f <= p && p < e) {
            self.store.push(vec![0u8; 0x1_0000].into_boxed_slice());
            let s = self.store.len() - 1;
            self.table[p as usize] = s as u32;
            return Ok(s);
        }
        Err(CpuError(format!("unmapped access at {:#x}", p << 16)))
    }

    /// Writes data at address a, or returns an error when the range is unmapped.
    pub fn write(&mut self, mut a: u32, data: &[u8]) -> CpuResult<()> {
        let mut data = data;
        while !data.is_empty() {
            let s = self.page(a >> 16)?;
            let off = (a & 0xFFFF) as usize;
            let k = data.len().min(0x1_0000 - off);
            self.store[s][off..off + k].copy_from_slice(&data[..k]);
            data = &data[k..];
            a = a.wrapping_add(k as u32);
        }
        Ok(())
    }

    /// Returns n bytes from address a, or an error when the range is unmapped.
    pub fn read(&mut self, mut a: u32, n: usize) -> CpuResult<Vec<u8>> {
        let mut out = Vec::with_capacity(n);
        while out.len() < n {
            let s = self.page(a >> 16)?;
            let off = (a & 0xFFFF) as usize;
            let k = (n - out.len()).min(0x1_0000 - off);
            out.extend_from_slice(&self.store[s][off..off + k]);
            a = a.wrapping_add(k as u32);
        }
        Ok(out)
    }

    /// Returns the byte at address a.
    pub fn r8(&mut self, a: u32) -> CpuResult<u32> {
        let s = self.page(a >> 16)?;
        Ok(u32::from(self.store[s][(a & 0xFFFF) as usize]))
    }

    /// Returns the halfword at address a.
    pub fn r16(&mut self, a: u32) -> CpuResult<u32> {
        let o = (a & 0xFFFF) as usize;
        if o > 0xFFFE {
            let b = self.read(a, 2)?;
            return Ok(u32::from(u16::from_le_bytes([b[0], b[1]])));
        }
        let s = self.page(a >> 16)?;
        let b = &self.store[s];
        Ok(u32::from(u16::from_le_bytes([b[o], b[o + 1]])))
    }

    /// Returns the word at address a.
    pub fn r32(&mut self, a: u32) -> CpuResult<u32> {
        let o = (a & 0xFFFF) as usize;
        if o > 0xFFFC {
            let b = self.read(a, 4)?;
            return Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        let s = self.page(a >> 16)?;
        let b = &self.store[s];
        Ok(u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]))
    }

    /// Stores the low byte of v at address a.
    pub fn w8(&mut self, a: u32, v: u32) -> CpuResult<()> {
        let s = self.page(a >> 16)?;
        self.store[s][(a & 0xFFFF) as usize] = v as u8;
        Ok(())
    }

    /// Stores the low halfword of v at address a.
    pub fn w16(&mut self, a: u32, v: u32) -> CpuResult<()> {
        let o = (a & 0xFFFF) as usize;
        if o > 0xFFFE {
            return self.write(a, &(v as u16).to_le_bytes());
        }
        let s = self.page(a >> 16)?;
        self.store[s][o..o + 2].copy_from_slice(&(v as u16).to_le_bytes());
        Ok(())
    }

    /// Stores the word v at address a.
    pub fn w32(&mut self, a: u32, v: u32) -> CpuResult<()> {
        let o = (a & 0xFFFF) as usize;
        if o > 0xFFFC {
            return self.write(a, &v.to_le_bytes());
        }
        let s = self.page(a >> 16)?;
        self.store[s][o..o + 4].copy_from_slice(&v.to_le_bytes());
        Ok(())
    }
}

/// Receives the stores the driver makes in the watched range.
pub trait Watch {
    /// Handles a store of size bytes of value at addr.
    fn store(&mut self, mem: &mut Mem, addr: u32, value: u32, size: u32);
    /// What a draw of the sequence gives instead of value.
    fn random(&mut self, _mem: &mut Mem, value: u32) -> u32 {
        value
    }
}

/// Memory and hardware state seen by the processor.
#[derive(Clone)]
pub struct Hw<W: Watch> {
    /// Memory seen by the driver.
    pub mem: Mem,
    io: Vec<u8>,
    /// Sound channel register bytes.
    pub regs: [u8; 0x120],
    /// True for each channel that has been started.
    pub active: [bool; 16],
    /// Channel index and register block of each start, in order.
    pub started: Vec<(usize, [u8; 16])>,
    /// Start and end of the address range whose stores go to the watcher.
    pub watch_range: (u32, u32),
    /// Watcher of the stores in the watched range.
    pub watch: Option<W>,
    /// Address of the random draw.
    draw_at: u32,
    /// Return address of the frame's own draw.
    back: u32,
}

impl<W: Watch> Hw<W> {
    /// Returns n bytes of the sound registers at off as a little-endian value, after updating each channel's busy flag.
    fn sound_read(&mut self, off: usize, n: usize) -> u32 {
        for ch in 0..16 {
            let b = &mut self.regs[ch * 0x10 + 3];
            *b = if self.active[ch] { *b | 0x80 } else { *b & 0x7F };
        }
        let mut v = 0u32;
        for i in 0..n {
            v |= u32::from(self.regs[off + i]) << (8 * i);
        }
        v
    }

    /// Stores n bytes of v at address a, and starts or stops a channel when its control byte is written.
    fn io_write(&mut self, a: u32, n: usize, v: u32) {
        let o = (a - IO) as usize;
        for i in 0..n {
            self.io[o + i] = (v >> (8 * i)) as u8;
        }
        if (SOUND_REGS..SOUND_REGS + 0x120).contains(&a) {
            let off = (a - SOUND_REGS) as usize;
            for i in 0..n {
                if off + i < 0x120 {
                    self.regs[off + i] = (v >> (8 * i)) as u8;
                }
            }
            if off < 0x100 {
                let (ch, r) = (off / 0x10, off % 0x10);
                if r <= 3 && 3 < r + n {
                    let started = self.regs[ch * 0x10 + 3] & 0x80 != 0;
                    if started && !self.active[ch] {
                        self.active[ch] = true;
                        let mut block = [0u8; 16];
                        block.copy_from_slice(&self.regs[ch * 0x10..ch * 0x10 + 0x10]);
                        self.started.push((ch, block));
                    } else if !started {
                        self.active[ch] = false;
                    }
                }
            }
        }
    }

    /// Returns n bytes at address a as a little-endian value.
    fn io_read(&mut self, a: u32, n: usize) -> u32 {
        if (SOUND_REGS..SOUND_REGS + 0x120).contains(&a) {
            return self.sound_read((a - SOUND_REGS) as usize, n);
        }
        let o = (a - IO) as usize;
        (0..n).fold(0u32, |v, i| v | (u32::from(self.io[o + i]) << (8 * i)))
    }

    /// Returns true when a is in the I/O page.
    fn is_io(&self, a: u32) -> bool {
        a >> 16 == IO >> 16
    }

    /// Passes a store inside the watched range to the watcher.
    fn watched(&mut self, a: u32, v: u32, size: u32) {
        if a >= self.watch_range.0 && a < self.watch_range.1 {
            if let Some(mut w) = self.watch.take() {
                w.store(&mut self.mem, a, v, size);
                self.watch = Some(w);
            }
        }
    }
}

impl<W: Watch> Bus for Hw<W> {
    fn ld32(&mut self, a: u32) -> CpuResult<u32> {
        if self.is_io(a) {
            return Ok(self.io_read(a, 4));
        }
        self.mem.r32(a)
    }

    fn ld16(&mut self, a: u32) -> CpuResult<u32> {
        if self.is_io(a) {
            return Ok(self.io_read(a, 2));
        }
        self.mem.r16(a)
    }

    fn ld8(&mut self, a: u32) -> CpuResult<u32> {
        if self.is_io(a) {
            return Ok(self.io_read(a, 1));
        }
        self.mem.r8(a)
    }

    fn st32(&mut self, a: u32, v: u32) -> CpuResult<()> {
        if self.is_io(a) {
            self.io_write(a, 4, v);
            return Ok(());
        }
        self.mem.w32(a, v)?;
        self.watched(a, v, 4);
        Ok(())
    }

    fn st16(&mut self, a: u32, v: u32) -> CpuResult<()> {
        if self.is_io(a) {
            self.io_write(a, 2, v & 0xFFFF);
            return Ok(());
        }
        self.mem.w16(a, v)?;
        self.watched(a, v & 0xFFFF, 2);
        Ok(())
    }

    fn st8(&mut self, a: u32, v: u32) -> CpuResult<()> {
        if self.is_io(a) {
            self.io_write(a, 1, v & 0xFF);
            return Ok(());
        }
        self.mem.w8(a, v)?;
        self.watched(a, v & 0xFF, 1);
        Ok(())
    }

    fn swi(&mut self, n: u32, r: &mut [u32; 16]) -> CpuResult<()> {
        match n {
            0x1B => r[0] = u32::from(*GETPITCHTBL.get(r[0] as usize).unwrap_or(&0)),
            0x1C => r[0] = u32::from(*GETVOLTBL.get(r[0] as usize).unwrap_or(&0)),
            0x08 | 0x0A => {}
            _ => return Err(CpuError(format!("BIOS call {n:#x}"))),
        }
        Ok(())
    }

    fn hook(&mut self, pc: u32, r: &mut [u32; 16], thumb: &mut bool) -> Option<u32> {
        // the frame's own draw returns to its caller, sequence draws return through DRAWN
        if pc == self.draw_at && r[14] != RET {
            self.back = r[14];
            r[14] = DRAWN;
        } else if pc == DRAWN {
            if let Some(w) = self.watch.as_mut() {
                r[0] = w.random(&mut self.mem, r[0]);
            }
            *thumb = self.back & 1 != 0;
            return Some(self.back & !1);
        }
        None
    }
}

/// Sound driver state, with its entry points, processor and hardware.
#[derive(Clone)]
pub struct Driver<W: Watch> {
    /// Entry points of the driver.
    pub e: Entry,
    /// Processor state.
    pub cpu: Cpu,
    /// Hardware state seen by the processor.
    pub hw: Hw<W>,
}

/// Returns the ARM7 memory map with the program sections loaded, or an error when one does not fit.
pub(crate) fn arm7_memory(sections: &[(u32, Vec<u8>)]) -> CpuResult<Mem> {
    let mut mem = Mem::new();
    for (base, size) in [(MAIN, MAIN_SIZE), (WRAM, WRAM_SIZE), (RET, 0x1000), (VRAM, VRAM_SIZE)] {
        mem.map(base, size);
    }
    let mut alias = 0x0381_0000u32;
    while alias < 0x0400_0000 {
        mem.mirror(alias, 0x1_0000, 0x0380_0000);
        alias += 0x1_0000;
    }
    mem.table[(IO >> 16) as usize] = IO_PAGE;
    for (base, data) in sections {
        if !data.is_empty() {
            mem.write(*base, data)?;
        }
    }
    Ok(mem)
}

impl<W: Watch> Hw<W> {
    /// Returns the hardware around a memory, with no draw hook when draw_at is 0.
    pub(crate) fn new(mem: Mem, draw_at: u32) -> Hw<W> {
        Hw {
            mem,
            io: vec![0; 0x1_0000],
            regs: [0; 0x120],
            active: [false; 16],
            started: Vec::new(),
            watch_range: (0, 0),
            watch: None,
            draw_at,
            back: 0,
        }
    }
}

impl<W: Watch> Driver<W> {
    /// Returns a driver with the sections loaded into memory, or an error when one does not fit.
    pub fn new(sections: &[(u32, Vec<u8>)], e: Entry) -> CpuResult<Driver<W>> {
        let hw = Hw::new(arm7_memory(sections)?, e.calc_random & !1);
        Ok(Driver { e, cpu: Cpu::default(), hw })
    }

    /// Runs the routine at addr with args and returns its r0 value.
    pub fn call(&mut self, addr: u32, args: &[u32]) -> CpuResult<u32> {
        for (i, &v) in args.iter().enumerate() {
            self.cpu.r[i] = v;
        }
        self.cpu.r[13] = STACK_TOP;
        self.cpu.r[14] = RET;
        self.cpu.thumb = false;
        self.cpu.run(&mut self.hw, addr, RET, BUDGET)?;
        Ok(self.cpu.r[0])
    }

    /// Runs the sound thread's setup up to its first frame wait, and sets up the shared work area.
    pub fn init(&mut self) -> CpuResult<()> {
        self.cpu.r[13] = STACK_TOP;
        self.cpu.r[14] = RET;
        self.cpu.run(&mut self.hw, self.e.snd_thread, self.e.init_until, BUDGET)?;
        self.cpu.thumb = false;
        let mut shared = vec![0u8; 0x280];
        let mut at = 0x20;
        while at < 0x280 {
            if !(at < 0x260 && (at - 0x20) % 0x24 >= 0x20) {
                shared[at] = 0xFF;
                shared[at + 1] = 0xFF;
            }
            at += 2;
        }
        self.hw.mem.write(SHARED, &shared)?;
        self.hw.mem.w32(self.e.shared_ptr, SHARED)
    }

    /// Returns the addresses of the sequence and bank placed in memory.
    pub fn load(&mut self, blob: &[u8], bank: &[u8], swars: &[Option<Vec<u8>>]) -> CpuResult<(u32, u32)> {
        let mut at = DATA;
        let mut place = |mem: &mut Mem, data: &[u8]| -> CpuResult<u32> {
            let here = at;
            mem.write(here, data)?;
            at = (at + data.len() as u32 + 0x1F) & !0x1F;
            Ok(here)
        };
        let seq = place(&mut self.hw.mem, blob)?;
        let bank_at = place(&mut self.hw.mem, bank)?;
        for i in 0..4 {
            let w = match swars.get(i).and_then(|s| s.as_ref()) {
                Some(data) => place(&mut self.hw.mem, data)?,
                None => 0,
            };
            self.hw.mem.w32(bank_at + 0x18 + 8 * i as u32, w)?;
            self.hw.mem.w32(bank_at + 0x1C + 8 * i as u32, 0)?;
        }
        Ok((seq, bank_at))
    }

    /// Starts the sequence at seq and offset with the bank, volume in dB and priority prio.
    pub fn start(&mut self, seq: u32, offset: u32, bank: u32, volume_db: i32, prio: u8) -> CpuResult<()> {
        self.call(self.e.update_ex_channel, &[])?;
        self.call(self.e.start_seq, &[0, seq, offset, bank])?;
        let player = self.e.players;
        self.hw.mem.w8(player + 4, u32::from(prio))?;
        self.hw.mem.w16(player + 6, volume_db as u32 & 0xFFFF)
    }

    /// Runs one driver frame.
    pub fn step(&mut self, first: bool) -> CpuResult<()> {
        if !first {
            self.call(self.e.update_ex_channel, &[])?;
        }
        self.call(self.e.seq_main, &[1])?;
        self.call(self.e.ex_channel_main, &[1])?;
        self.call(self.e.calc_random, &[])?;
        Ok(())
    }
}
