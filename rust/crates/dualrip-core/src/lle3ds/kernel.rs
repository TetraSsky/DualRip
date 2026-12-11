//! A cooperative kernel running the ARM11 code of a game: threads, events, mutexes, arbiters and services.

use std::collections::HashMap;

use super::dsp::{HleDsp, DSP_RAM, LINEAR, LINEAR_SIZE, STRUCTURES};
use super::image::Image;
use crate::lle::cpu::{Bus, Cpu, CpuResult};
use crate::lle::driver::Mem;

/// Load address of the program code.
pub const BASE: u32 = 0x10_0000;
/// Top of the main stack.
pub const STACK_TOP: u32 = 0x1000_0000;
/// Base of the guest thread stacks.
const THREAD_STACKS: u32 = 0x3000_0000;
/// Base of the guest heap.
pub const HEAP: u32 = 0x0800_0000;
/// Size of the guest heap.
const HEAP_SIZE: u32 = 0x0700_0000;
/// Base of the thread local storage area.
const TLS: u32 = 0x1FF8_2000;
/// Base of the configuration area.
const CONFIG: u32 = 0x1FF8_0000;
/// Address of the trap that returns control to the host.
const RETURN_TRAP: u32 = 0x0F00_0000;
/// Address of the stub that sleeps for the nanoseconds in r0 and r1.
const SLEEP_STUB: u32 = RETURN_TRAP + 0x10;
/// Kernel ticks per second.
const TICKS_PER_SECOND: u64 = 268_111_856;
/// ARM11 instructions run between two looks at the other threads.
const QUANTUM: u64 = 20_000;
/// DSP cycles advanced per step.
const DSP_SLICE: u64 = 20_000;
/// DSP cycles per output sample at 32728 Hz.
const CYCLES_PER_SAMPLE: u64 = 4096;
/// Result code of a wait that timed out.
const TIMEOUT: u32 = 0x0940_1BFE;
/// Configuration block id of the sound output mode.
pub const CONFIG_SOUND_MODE: u32 = 0x0007_0001;
/// Number of idle steps after which a host call gives up.
const IDLE_LIMIT: u32 = 100_000;

/// The output position of the kernel, as the hooks see it.
#[derive(Clone, Copy, Debug)]
pub struct View {
    /// Output sample at the next DSP frame.
    pub now: u64,
    /// Samples output so far.
    pub frames: u64,
    /// Whether the code runs on a guest thread.
    pub guest: bool,
}

/// Callbacks a renderer receives while the game runs.
pub trait Hooks {
    /// True when code() must run before the instruction at pc.
    fn hooked(&self, _pc: u32) -> bool {
        false
    }
    /// Runs before the hooked instruction at pc, with the registers and memory.
    fn code(&mut self, _view: View, _r: &mut [u32; 16], _mem: &mut Mem, _pc: u32) {}
    /// True while every guest store is also passed to store().
    fn watch_all(&self) -> bool {
        false
    }
    /// A guest store into the watched range, before it lands.
    fn store(&mut self, _view: View, _mem: &mut Mem, _a: u32, _size: u32, _v: u32) {}
    /// A DSP frame was computed.
    fn frame(&mut self, _view: View, _mem: &mut Mem, _dsp: &mut HleDsp) {}
    /// Words to store once the instruction in progress is done.
    fn writes(&mut self) -> Vec<(u32, u32)> {
        Vec::new()
    }
}

/// Hooks that observe nothing.
pub struct NoHooks;

impl Hooks for NoHooks {}

/// Returns the application memory size from the memory fields of the ExHeader.
fn app_memory(ex: &[u8]) -> u32 {
    let (new, old) = (ex[0x1CD] & 15, ex[0x1CE] >> 4);
    if new != 0 {
        return match new {
            2 => 0xB20_0000,
            _ => 0x7C0_0000,
        };
    }
    match old {
        2 => 0x600_0000,
        3 => 0x500_0000,
        4 => 0x480_0000,
        5 => 0x200_0000,
        _ => 0x400_0000,
    }
}

/// Scheduling state of a thread.
#[derive(Clone, Debug, PartialEq)]
enum State {
    Ready,
    Wait,
    Done,
}

/// What a waiting thread waits for.
#[derive(Clone, Debug, PartialEq)]
enum Wait {
    Sync(Vec<u32>, bool),
    Sleep,
    Arbiter(u32),
}

/// Record of a guest thread.
#[derive(Clone, Debug)]
struct Thread {
    tls: u32,
    priority: u32,
    ctx: (Cpu, u32),
    state: State,
    wait: Option<Wait>,
    wake_tick: Option<u64>,
    result: Option<Vec<u32>>,
    handle: u32,
}

/// Kernel object behind a handle.
#[derive(Clone, Debug)]
enum Obj {
    Event { signaled: bool, reset: u32 },
    Timer { signaled: bool, reset: u32 },
    Mutex { owner: Option<usize>, count: i64 },
    Semaphore { count: i64, max: i64 },
    Thread(usize),
    Arbiter,
    Service(String),
    Limit,
}

/// Machine state apart from the processor.
#[derive(Clone)]
pub struct Kernel {
    /// Memory of the machine.
    pub mem: Mem,
    /// DSP state.
    pub dsp: HleDsp,
    threads: Vec<Thread>,
    handles: HashMap<u32, Obj>,
    next_handle: u32,
    /// Kernel tick counter.
    pub tick: u64,
    /// Index of the running thread, when there is one.
    pub current: Option<usize>,
    /// Index of the host thread.
    pub host_tid: Option<usize>,
    host_done: bool,
    stopped: bool,
    /// Configuration block ids read so far.
    pub config_reads: Vec<u32>,
    heap_next: u32,
    linear_next: u32,
    footprint: u32,
    app_memory: u32,
    /// Whether the DSP structures have been announced.
    pub structures: bool,
    interrupts: HashMap<(u32, u32), Option<u32>>,
    semaphore_event: Option<u32>,
    loaded: bool,
    pipes: HashMap<u32, Vec<u8>>,
    sample_debt: u64,
    dsp_debt: u64,
    /// Address range whose guest stores go to the hooks first.
    pub watch: Option<(u32, u32)>,
    /// Whether every guest store goes to the hooks.
    pub watch_all: bool,
    /// A thread made by CreateThread, waiting for the registers of its maker.
    made: Option<(usize, [u32; 16])>,
}

/// A process image under the cooperative kernel, with its processor state.
#[derive(Clone)]
pub struct Console {
    /// Processor state of the running code.
    pub cpu: Cpu,
    /// Address of the next instruction.
    pub pc: u32,
    /// Kernel state.
    pub k: Kernel,
}

/// Bus that routes the processor's memory and calls to the kernel.
struct Core<'a> {
    k: &'a mut Kernel,
    h: &'a mut dyn Hooks,
}

impl Bus for Core<'_> {
    fn ld32(&mut self, a: u32) -> CpuResult<u32> {
        self.k.mem.r32(a)
    }

    fn ld16(&mut self, a: u32) -> CpuResult<u32> {
        self.k.mem.r16(a)
    }

    fn ld8(&mut self, a: u32) -> CpuResult<u32> {
        self.k.mem.r8(a)
    }

    fn st32(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.watched(a, 4, v);
        self.k.mem.w32(a, v)
    }

    fn st16(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.watched(a, 2, v & 0xFFFF);
        self.k.mem.w16(a, v)
    }

    fn st8(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.watched(a, 1, v & 0xFF);
        self.k.mem.w8(a, v)
    }

    fn swi(&mut self, _n: u32, r: &mut [u32; 16]) -> CpuResult<()> {
        self.k.svc(r, self.h)
    }
}

impl Core<'_> {
    /// Passes a store inside the watched range to the hooks.
    fn watched(&mut self, a: u32, size: u32, v: u32) {
        if let Some((lo, hi)) = self.k.watch {
            if self.k.watch_all || (lo <= a && a <= hi) {
                let view = self.k.view();
                self.h.store(view, &mut self.k.mem, a, size, v);
            }
        }
    }
}

/// Stores values in the first registers of r.
fn set(r: &mut [u32; 16], values: &[u32]) {
    r[..values.len()].copy_from_slice(values);
}

impl Kernel {
    /// Returns the output position of the kernel.
    pub fn view(&self) -> View {
        let frames = (self.dsp.pcm.len() / 2) as u64;
        View { now: frames + self.dsp.pending_len() as u64, frames, guest: self.current != self.host_tid }
    }

    /// Returns the word at address a, or 0 when it is unmapped.
    pub fn word(&mut self, a: u32) -> u32 {
        self.mem.r32(a).unwrap_or(0)
    }

    /// Stores obj under a new handle and returns the handle.
    fn handle(&mut self, obj: Obj) -> u32 {
        let h = self.next_handle;
        self.next_handle += 1;
        self.handles.insert(h, obj);
        h
    }

    /// Returns the object behind handle h, or None when there is none.
    fn obj(&self, h: u32) -> Option<Obj> {
        if h == 0xFFFF_8000 {
            return self.current.map(Obj::Thread);
        }
        self.handles.get(&h).cloned()
    }

    /// Whether the wait of thread t on h completes now, consuming the object when it does.
    fn signaled(&mut self, h: u32, t: usize) -> bool {
        let key = if h == 0xFFFF_8000 { None } else { Some(h) };
        let Some(key) = key else {
            return self.current.is_none_or(|c| self.threads[c].state == State::Done);
        };
        let threads = &self.threads;
        match self.handles.get_mut(&key) {
            Some(Obj::Event { signaled, reset }) | Some(Obj::Timer { signaled, reset }) => {
                if *signaled {
                    if *reset == 0 {
                        *signaled = false;
                    }
                    return true;
                }
                false
            }
            Some(Obj::Mutex { owner, count }) => {
                if owner.is_none() || *owner == Some(t) {
                    *owner = Some(t);
                    *count += 1;
                    return true;
                }
                false
            }
            Some(Obj::Semaphore { count, .. }) => {
                if *count > 0 {
                    *count -= 1;
                    return true;
                }
                false
            }
            Some(Obj::Thread(o)) => threads[*o].state == State::Done,
            _ => true,
        }
    }

    /// Returns true when a wait on h would complete now, without consuming the object.
    fn peek(&self, h: u32) -> bool {
        match self.obj(h) {
            Some(Obj::Event { signaled, .. }) | Some(Obj::Timer { signaled, .. }) => signaled,
            Some(Obj::Mutex { owner, .. }) => owner.is_none(),
            Some(Obj::Semaphore { count, .. }) => count > 0,
            Some(Obj::Thread(o)) => self.threads[o].state == State::Done,
            _ => true,
        }
    }

    /// Makes thread t ready, with regs as its result registers.
    fn wake(&mut self, t: usize, regs: &[u32]) {
        let th = &mut self.threads[t];
        th.state = State::Ready;
        th.wait = None;
        th.wake_tick = None;
        th.result = Some(regs.to_vec());
    }

    /// Puts the running thread to wait, with a timeout in nanoseconds or -1 for none.
    fn block(&mut self, wait: Wait, timeout_ns: i64) {
        let tick = self.tick;
        let t = &mut self.threads[self.current.expect("a running thread")];
        t.state = State::Wait;
        t.wait = Some(wait);
        t.wake_tick = if timeout_ns < 0 { None } else { Some(tick + (timeout_ns as u128 * u128::from(TICKS_PER_SECOND) / 1_000_000_000) as u64) };
        self.stopped = true;
    }

    /// Wakes the waiting threads whose condition holds or whose timeout passed.
    fn recheck(&mut self) {
        for t in 0..self.threads.len() {
            if self.threads[t].state != State::Wait {
                continue;
            }
            let wait = self.threads[t].wait.clone();
            if let Some(Wait::Sync(handles, all)) = &wait {
                if *all {
                    if handles.iter().all(|&h| self.peek(h)) {
                        for &h in handles {
                            self.signaled(h, t);
                        }
                        self.wake(t, &[0, 0]);
                        continue;
                    }
                } else {
                    let mut woke = false;
                    for (i, &h) in handles.iter().enumerate() {
                        if self.signaled(h, t) {
                            self.wake(t, &[0, i as u32]);
                            woke = true;
                            break;
                        }
                    }
                    if woke {
                        continue;
                    }
                }
            }
            if let Some(w) = self.threads[t].wake_tick {
                if self.tick >= w {
                    let code = if matches!(wait, Some(Wait::Sync(..))) { TIMEOUT } else { 0 };
                    self.wake(t, &[code, 0]);
                }
            }
        }
    }

    /// Signals the event bound to an interrupt, when one is bound.
    fn signal_interrupt(&mut self, kind: u32, channel: u32) {
        if let Some(Some(h)) = self.interrupts.get(&(kind, channel)).copied() {
            if let Some(Obj::Event { signaled, .. }) | Some(Obj::Timer { signaled, .. }) = self.handles.get_mut(&h) {
                *signaled = true;
            }
        }
    }

    /// Runs a slice of DSP time, with a frame computed every 160 samples.
    fn pump(&mut self, h: &mut dyn Hooks) -> CpuResult<()> {
        self.tick += DSP_SLICE * 2;
        if !self.loaded {
            return Ok(());
        }
        self.sample_debt += DSP_SLICE;
        while self.sample_debt >= CYCLES_PER_SAMPLE {
            self.sample_debt -= CYCLES_PER_SAMPLE;
            if self.dsp.pending_len() == 0 && self.dsp.on {
                self.dsp.frame(&mut self.mem)?;
                self.signal_interrupt(2, 2);
                let view = self.view();
                h.frame(view, &mut self.mem, &mut self.dsp);
            }
            if self.dsp.pending_len() > 0 {
                self.dsp.play_one();
            } else {
                self.dsp.pcm.extend([0, 0]);
            }
        }
        Ok(())
    }

    // kernel calls

    /// Runs the supervisor call named in the instruction, writing its results to r.
    fn svc(&mut self, r: &mut [u32; 16], h: &mut dyn Hooks) -> CpuResult<()> {
        let num = self.mem.r32(r[15].wrapping_sub(4))? & 0xFF;
        if num == 0xFF {
            if self.current.is_some() && self.current == self.host_tid {
                self.host_done = true;
            } else if let Some(c) = self.current {
                self.threads[c].state = State::Done;
            }
            self.stopped = true;
            return Ok(());
        }
        let a: [u32; 6] = [r[0], r[1], r[2], r[3], r[4], r[5]];
        match num {
            0x01 => {
                // ControlMemory
                let (op, addr0, size) = (a[0], a[1], a[3]);
                let out = if op & 0x1_0000 != 0 {
                    let out = self.linear_next;
                    self.linear_next = self.linear_next.wrapping_add((size + 0xFFF) & !0xFFF);
                    out
                } else {
                    let out = if addr0 != 0 { addr0 } else { self.heap_next };
                    self.heap_next = self.heap_next.max(out.wrapping_add((size + 0xFFF) & !0xFFF));
                    out
                };
                set(r, &[0, out]);
            }
            0x02 => set(r, &[0, a[2] & !0xFFF, 0x1000, 3, 5, 0]),
            0x08 => {
                // CreateThread: the new thread starts from its maker's registers
                let (priority, entry, arg, stack_top) = (a[0], a[1], a[2], a[3]);
                let tid = self.threads.len();
                let mut regs = *r;
                regs[0] = arg;
                regs[13] = stack_top;
                regs[14] = RETURN_TRAP;
                regs[15] = entry;
                let handle = self.add_thread(priority, (Cpu::arm11(), 0));
                self.made = Some((tid, regs));
                set(r, &[0, handle]);
            }
            0x09 => {
                if let Some(c) = self.current {
                    self.threads[c].state = State::Done;
                }
                self.stopped = true;
            }
            0x0A => {
                let ns = u64::from(a[0]) | (u64::from(a[1]) << 32);
                let ns = if ns >= 1 << 63 { 0 } else { ns };
                set(r, &[0]);
                self.block(Wait::Sleep, ns.max(1) as i64);
            }
            0x0B => {
                let p = self.threads[self.current.expect("a running thread")].priority;
                set(r, &[0, p]);
            }
            0x0C | 0x1B | 0x1C | 0x23 => set(r, &[0]),
            0x13 => {
                let owner = if a[1] != 0 { self.current } else { None };
                let h = self.handle(Obj::Mutex { owner, count: i64::from(a[1] != 0) });
                set(r, &[0, h]);
            }
            0x14 => {
                let cur = self.current;
                if let Some(Obj::Mutex { owner, count }) = self.handles.get_mut(&a[0]) {
                    if *owner == cur && cur.is_some() {
                        *count -= 1;
                        if *count <= 0 {
                            *owner = None;
                            *count = 0;
                        }
                    }
                }
                set(r, &[0]);
            }
            0x15 => {
                let h = self.handle(Obj::Semaphore { count: i64::from(a[1] as i32), max: i64::from(a[2] as i32) });
                set(r, &[0, h]);
            }
            0x16 => {
                let mut before = 0;
                if let Some(Obj::Semaphore { count, max }) = self.handles.get_mut(&a[1]) {
                    before = *count;
                    *count = (*count + i64::from(a[2] as i32)).min(*max);
                }
                set(r, &[0, before as u32]);
            }
            0x17 => {
                let h = self.handle(Obj::Event { signaled: false, reset: a[1] });
                set(r, &[0, h]);
            }
            0x18 => {
                // SignalEvent, the DSP semaphore needs no signal
                if self.semaphore_event != Some(a[0]) {
                    if let Some(Obj::Event { signaled, .. }) = self.handles.get_mut(&a[0]) {
                        *signaled = true;
                    }
                }
                set(r, &[0]);
            }
            0x19 | 0x1D => {
                if let Some(Obj::Event { signaled, .. }) = self.handles.get_mut(&a[0]) {
                    *signaled = false;
                }
                set(r, &[0]);
            }
            0x1A => {
                let h = self.handle(Obj::Timer { signaled: false, reset: a[1] });
                set(r, &[0, h]);
            }
            0x21 => {
                let h = self.handle(Obj::Arbiter);
                set(r, &[0, h]);
            }
            0x22 => self.arbitrate(r, a)?,
            0x24 => {
                // WaitSynchronization1
                let hd = a[0];
                let timeout = u64::from(a[2]) | (u64::from(a[3]) << 32);
                let timeout = if timeout >= 1 << 63 { -1 } else { timeout as i64 };
                let cur = self.current.expect("a running thread");
                if self.signaled(hd, cur) {
                    set(r, &[0]);
                } else if timeout == 0 {
                    set(r, &[TIMEOUT]);
                } else {
                    set(r, &[0]);
                    self.block(Wait::Sync(vec![hd], false), timeout);
                }
            }
            0x25 => {
                // WaitSynchronizationN
                let timeout = u64::from(a[0]) | (u64::from(a[4]) << 32);
                let timeout = if timeout >= 1 << 63 { -1 } else { timeout as i64 };
                let mut handles = Vec::new();
                for k in 0..a[2] {
                    handles.push(self.mem.r32(a[1].wrapping_add(4 * k))?);
                }
                let all = a[3] != 0;
                let t = self.current.expect("a running thread");
                if all {
                    if handles.iter().all(|&h| self.peek(h)) {
                        for &h in &handles {
                            self.signaled(h, t);
                        }
                        set(r, &[0, 0]);
                        return Ok(());
                    }
                } else {
                    for (i, &h) in handles.iter().enumerate() {
                        if self.signaled(h, t) {
                            set(r, &[0, i as u32]);
                            return Ok(());
                        }
                    }
                }
                if timeout == 0 {
                    set(r, &[TIMEOUT, 0]);
                } else {
                    set(r, &[0, 0]);
                    self.block(Wait::Sync(handles, all), timeout);
                }
            }
            0x27 => set(r, &[0, a[1]]),
            0x28 => {
                self.tick += 64;
                set(r, &[self.tick as u32, (self.tick >> 32) as u32]);
            }
            0x2D => {
                // ConnectToPort
                let raw = self.mem.read(a[1], 12)?;
                let name = String::from_utf8_lossy(raw.split(|&b| b == 0).next().unwrap_or(&[])).into_owned();
                let h = self.handle(Obj::Service(name));
                set(r, &[0, h]);
            }
            0x32 => self.sync_request(r, a, h)?,
            0x35 => set(r, &[0, 0x28]),
            0x37 => set(r, &[0, self.current.unwrap_or(0) as u32]),
            0x38 => {
                let h = self.handle(Obj::Limit);
                set(r, &[0, h]);
            }
            0x39 | 0x3A => {
                // resource limits, the first is committed memory, the rest object counts
                let current = num == 0x3A;
                for k in 0..a[3] {
                    let name = self.mem.r32(a[2].wrapping_add(4 * k))?;
                    let v: i64 = if name == 1 {
                        if current {
                            i64::from(self.footprint) + i64::from(self.heap_next) - i64::from(HEAP)
                        } else {
                            i64::from(self.app_memory)
                        }
                    } else if current {
                        0
                    } else {
                        64
                    };
                    self.mem.write(a[0].wrapping_add(8 * k), &v.to_le_bytes())?;
                }
                set(r, &[0]);
            }
            0x3C => {
                if let Some(c) = self.current {
                    self.threads[c].state = State::Done;
                }
                self.stopped = true;
            }
            _ => set(r, &[0]),
        }
        Ok(())
    }

    /// Runs an arbiter operation on the address in the arguments, writing its results to r.
    fn arbitrate(&mut self, r: &mut [u32; 16], a: [u32; 6]) -> CpuResult<()> {
        let (addr, kind, value) = (a[1], a[2], a[3] as i32);
        let mem = self.mem.r32(addr)? as i32;
        let timeout = || (u64::from(a[4]) | (u64::from(a[5]) << 32)) as i64;
        match kind {
            0 => {
                // signal
                let mut waiting: Vec<usize> = (0..self.threads.len())
                    .filter(|&t| self.threads[t].state == State::Wait && self.threads[t].wait == Some(Wait::Arbiter(addr)))
                    .collect();
                waiting.sort_by_key(|&t| (self.threads[t].priority, t));
                let n = if value < 0 { waiting.len() } else { (value as usize).min(waiting.len()) };
                for &t in &waiting[..n] {
                    self.wake(t, &[0]);
                }
                set(r, &[0]);
            }
            1 | 3 => {
                set(r, &[0]);
                if mem < value {
                    self.block(Wait::Arbiter(addr), if kind == 3 { timeout() } else { -1 });
                }
            }
            2 | 4 => {
                set(r, &[0]);
                if mem < value {
                    self.mem.w32(addr, mem.wrapping_sub(1) as u32)?;
                    self.block(Wait::Arbiter(addr), if kind == 4 { timeout() } else { -1 });
                }
            }
            _ => set(r, &[0]),
        }
        Ok(())
    }

    // services

    /// Runs the service request in the running thread's command buffer.
    fn sync_request(&mut self, r: &mut [u32; 16], a: [u32; 6], h: &mut dyn Hooks) -> CpuResult<()> {
        let service = match self.obj(a[0]) {
            Some(Obj::Service(s)) => s,
            _ => String::new(),
        };
        let tls = self.threads[self.current.expect("a running thread")].tls;
        let cmd = tls + 0x80;
        let header = self.mem.r32(cmd)?;
        let mut w = [0u32; 16];
        for (i, x) in w.iter_mut().enumerate() {
            *x = self.mem.r32(cmd + 4 + 4 * i as u32)?;
        }
        let out = match service.as_str() {
            "srv:" => self.ipc_srv(header, &w),
            "cfg:u" => self.ipc_cfg(header, &w)?,
            "dsp::DSP" => self.ipc_dsp(header, &w, tls, h)?,
            _ => None,
        }
        .unwrap_or_else(|| vec![0]);
        let mut bytes = ((header & 0xFFFF_0000) | ((out.len() as u32) << 6)).to_le_bytes().to_vec();
        for v in &out {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.mem.write(cmd, &bytes)?;
        set(r, &[0]);
        Ok(())
    }

    /// Returns the reply words of a srv request, or None when it is not supported.
    fn ipc_srv(&mut self, header: u32, w: &[u32; 16]) -> Option<Vec<u32>> {
        match header >> 16 {
            1 => Some(vec![0]),
            2 => Some(vec![0, 0, 0]),
            5 => {
                let mut raw = w[0].to_le_bytes().to_vec();
                raw.extend_from_slice(&w[1].to_le_bytes());
                raw.truncate((w[2] as usize).min(8));
                let name = String::from_utf8_lossy(&raw).into_owned();
                let h = self.handle(Obj::Service(name));
                Some(vec![0, 0, h])
            }
            _ => None,
        }
    }

    /// Returns the reply words of a cfg request, or None when it is not supported.
    fn ipc_cfg(&mut self, header: u32, w: &[u32; 16]) -> CpuResult<Option<Vec<u32>>> {
        if header >> 16 != 1 {
            return Ok(None);
        }
        // GetConfigInfoBlk2, the sound output mode is stereo
        let (size, block, addr) = (w[0] as usize, w[1], w[3]);
        self.config_reads.push(block);
        let mut value = vec![0u8; size];
        if block == CONFIG_SOUND_MODE && size > 0 {
            value[0] = 1;
        }
        self.mem.write(addr, &value)?;
        Ok(Some(vec![0, w[2], addr]))
    }

    /// Returns the reply words of a DSP request, or None when it is not supported.
    fn ipc_dsp(&mut self, header: u32, w: &[u32; 16], tls: u32, h: &mut dyn Hooks) -> CpuResult<Option<Vec<u32>>> {
        // a request to the DSP service takes time while the DSP keeps running
        for _ in 0..2 {
            self.pump(h)?;
        }
        Ok(match header >> 16 {
            0x11 => {
                // LoadComponent, the firmware is left unrun and the DSP answers
                self.loaded = true;
                Some(vec![0, 1, (w[0] << 4) | 0xA, w[4]])
            }
            0x15 => {
                self.interrupts.insert((w[0], w[1]), if w[3] != 0 { Some(w[3]) } else { None });
                Some(vec![0])
            }
            0x16 => {
                let e = match self.semaphore_event {
                    Some(e) => e,
                    None => {
                        let e = self.handle(Obj::Event { signaled: false, reset: 0 });
                        self.semaphore_event = Some(e);
                        e
                    }
                };
                Some(vec![0, 0, e])
            }
            0x17 | 0x07 | 0x13 | 0x14 => Some(vec![0]),
            0x0C => Some(vec![0, DSP_RAM + 0x4_0000 + w[0] * 2]),
            0x1F => Some(vec![0, 0]),
            0x02 | 0x01 => Some(vec![0, 1]),
            0x0F => Some(vec![0, self.pipes.get(&w[0]).map_or(0, |p| p.len() as u32)]),
            0x0D => {
                let (channel, size, addr) = (w[0], w[1] as usize, w[3]);
                let data = self.mem.read(addr, size)?;
                if channel == 2 && size >= 4 {
                    match data[0] {
                        0 | 2 => {
                            // initialize and wake up, structure addresses go back on the pipe
                            let p = self.pipes.entry(2).or_default();
                            p.extend_from_slice(&(STRUCTURES.len() as u16).to_le_bytes());
                            for s in STRUCTURES {
                                p.extend_from_slice(&s.to_le_bytes());
                            }
                            self.structures = true;
                            self.dsp.on = true;
                            self.signal_interrupt(2, 2);
                        }
                        1 | 3 => self.dsp.on = false,
                        _ => {}
                    }
                }
                Some(vec![0])
            }
            0x10 => {
                let (channel, size) = (w[0], (w[2] & 0xFFFF) as usize);
                let data = self.pipes.remove(&channel).unwrap_or_default();
                let k = size.min(data.len());
                self.pipes.insert(channel, data[k..].to_vec());
                let buf = self.mem.r32(tls + 0x180 + 4)?;
                self.mem.write(buf, &data[..k])?;
                Some(vec![0, k as u32, ((k as u32) << 14) | 2, buf])
            }
            _ => None,
        })
    }

    /// Adds a thread with the given context and returns its handle.
    fn add_thread(&mut self, priority: u32, ctx: (Cpu, u32)) -> u32 {
        let tid = self.threads.len();
        self.threads.push(Thread {
            tls: TLS + 0x200 * tid as u32,
            priority,
            ctx,
            state: State::Ready,
            wait: None,
            wake_tick: None,
            result: None,
            handle: 0,
        });
        let h = self.handle(Obj::Thread(tid));
        self.threads[tid].handle = h;
        h
    }
}

/// The initial register context of a new thread.
fn thread_ctx(base: &Cpu, regs: &[u32; 16]) -> (Cpu, u32) {
    let mut cpu = base.clone();
    cpu.set_cpsr(0x10);
    cpu.r = *regs;
    let entry = regs[15];
    cpu.r[15] = base.r[15];
    if entry & 1 != 0 {
        cpu.thumb = true;
    }
    cpu.excl = None;
    (cpu, entry & !1)
}

impl Console {
    /// Returns a console with the image mapped in memory and the kernel set up.
    pub fn new(image: &Image) -> CpuResult<Console> {
        let (_ta, _ts, _ra, _rs, da, ds, bss) = image.layout;
        let ex = &image.exheader;
        let stack = u32::from_le_bytes([ex[0x1C], ex[0x1D], ex[0x1E], ex[0x1F]]);
        let footprint = ((da + ds + bss + 0xFFF) & !0xFFF) - BASE + stack;
        let mut mem = Mem::new();
        let size = (da + ds + bss - BASE + 0xFFF) & !0xFFF;
        mem.map(BASE, size);
        mem.write(BASE, &image.code[..image.code.len().min(size as usize)])?;
        mem.map(STACK_TOP - 0x10_0000, 0x10_0000);
        mem.map(THREAD_STACKS, 0x100_0000);
        mem.map(HEAP, HEAP_SIZE);
        mem.map(LINEAR, LINEAR_SIZE);
        mem.map(CONFIG, 0x3000);
        let app = app_memory(ex);
        mem.w32(CONFIG + 0x40, app)?; // APPMEMALLOC
        mem.map(TLS + 0x1000, 0x1000 * 15);
        mem.map(RETURN_TRAP, 0x1000);
        mem.w32(RETURN_TRAP, 0xEF00_00FF)?; // svc 0xff: back to the host
        mem.w32(SLEEP_STUB, 0xEF00_000A)?; // sleep r0:r1 ns
        mem.w32(SLEEP_STUB + 4, 0xEF00_00FF)?; // then back to the host
        mem.map(DSP_RAM, 0x8_0000);
        let k = Kernel {
            mem,
            dsp: HleDsp::default(),
            threads: Vec::new(),
            handles: HashMap::new(),
            next_handle: 0x100,
            tick: 0,
            current: None,
            host_tid: None,
            host_done: false,
            stopped: false,
            config_reads: Vec::new(),
            heap_next: HEAP,
            linear_next: LINEAR,
            footprint,
            app_memory: app,
            structures: false,
            interrupts: HashMap::new(),
            semaphore_event: None,
            loaded: false,
            pipes: HashMap::new(),
            sample_debt: 0,
            dsp_debt: 0,
            watch: None,
            watch_all: false,
            made: None,
        };
        Ok(Console { cpu: Cpu::arm11(), pc: 0, k })
    }

    /// Maps size bytes at base.
    pub fn map(&mut self, base: u32, size: u32) {
        self.k.mem.map(base, size);
    }

    /// Returns the processor state and pc.
    fn save(&self) -> (Cpu, u32) {
        (self.cpu.clone(), self.pc)
    }

    /// Restores the processor state and pc from ctx.
    fn restore(&mut self, ctx: &(Cpu, u32)) {
        self.cpu = ctx.0.clone();
        self.cpu.excl = None;
        self.pc = ctx.1;
    }

    /// Creates a thread from the machine's registers and returns its index.
    fn new_thread(&mut self, entry: u32, arg: u32, stack_top: u32, priority: u32) -> usize {
        let mut regs = self.cpu.r;
        regs[0] = arg;
        regs[13] = stack_top;
        regs[14] = RETURN_TRAP;
        regs[15] = entry;
        let ctx = thread_ctx(&self.cpu, &regs);
        let tid = self.k.threads.len();
        if self.k.current.is_none() {
            // nothing ran yet: the machine keeps the new thread's registers
            self.restore(&ctx);
        }
        self.k.add_thread(priority, ctx);
        tid
    }

    /// Runs from begin until the pc reaches until, the instruction count runs out or the kernel stops.
    fn run(&mut self, h: &mut dyn Hooks, begin: u32, until: u32, count: u64) -> CpuResult<()> {
        if begin & 1 != 0 {
            self.cpu.thumb = true;
        }
        let mut pc = begin & !1;
        self.k.stopped = false;
        let mut left = count;
        while pc != until && left > 0 {
            self.pc = pc;
            if h.hooked(pc) {
                let view = self.k.view();
                h.code(view, &mut self.cpu.r, &mut self.k.mem, pc);
                self.k.watch_all = h.watch_all();
            }
            let writes = h.writes();
            if !writes.is_empty() {
                for (a, v) in writes {
                    self.k.mem.w32(a, v)?;
                }
            }
            if self.k.stopped {
                break;
            }
            let step = {
                let mut bus = Core { k: &mut self.k, h };
                self.cpu.step(&mut bus, pc)
            };
            pc = match step {
                Ok(next) => next,
                Err(e) => {
                    self.pc = pc;
                    return Err(e);
                }
            };
            left -= 1;
            if let Some((tid, regs)) = self.k.made.take() {
                let ctx = thread_ctx(&self.cpu, &regs);
                self.k.threads[tid].ctx = ctx;
            }
            if self.k.stopped {
                break;
            }
        }
        self.pc = pc;
        Ok(())
    }

    /// Runs guest threads until the host call returns, or returns false when the budget or the idle limit runs out.
    fn run_until_host_returns(&mut self, h: &mut dyn Hooks, budget: u64) -> CpuResult<bool> {
        let mut idles = 0;
        let mut spent = 0;
        while !self.k.host_done {
            self.k.recheck();
            let ready =
                (0..self.k.threads.len()).filter(|&t| self.k.threads[t].state == State::Ready).min_by_key(|&t| (self.k.threads[t].priority, t));
            let Some(t) = ready else {
                // nothing can run: time passes for the DSP
                self.k.pump(h)?;
                idles += 1;
                if idles > IDLE_LIMIT {
                    return Ok(false);
                }
                continue;
            };
            idles = 0;
            self.k.current = Some(t);
            let ctx = self.k.threads[t].ctx.clone();
            self.restore(&ctx);
            self.cpu.tls = self.k.threads[t].tls;
            if let Some(res) = self.k.threads[t].result.take() {
                for (i, v) in res.iter().enumerate() {
                    self.cpu.r[i] = *v;
                }
            }
            let begin = self.pc | u32::from(self.cpu.thumb);
            match self.run(h, begin, RETURN_TRAP + 8, QUANTUM) {
                Ok(()) => {}
                Err(_) => {
                    self.k.threads[t].state = State::Done;
                    if Some(t) == self.k.host_tid {
                        return Ok(false);
                    }
                    continue;
                }
            }
            self.k.threads[t].ctx = self.save();
            // the DSP runs at half the ARM11 clock
            self.k.dsp_debt += QUANTUM / 2;
            while self.k.dsp_debt >= DSP_SLICE {
                self.k.dsp_debt -= DSP_SLICE;
                self.k.pump(h)?;
            }
            spent += QUANTUM;
            if spent > budget {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Runs one function on a fresh host thread and returns r0, or None when it fails.
    pub fn call(&mut self, h: &mut dyn Hooks, addr: u32, args: &[u32], limit: u64) -> CpuResult<Option<u32>> {
        let t = self.new_thread(addr, args.first().copied().unwrap_or(0), STACK_TOP - 0x100, 0x30);
        let saved = self.save();
        let ctx = self.k.threads[t].ctx.clone();
        self.restore(&ctx);
        for (i, &a) in args.iter().take(4).enumerate() {
            self.cpu.r[i] = a;
        }
        // arguments past the fourth go on the stack
        for (i, &a) in args.iter().skip(4).enumerate() {
            self.k.mem.w32(STACK_TOP - 0x100 + 4 * i as u32, a)?;
        }
        self.k.threads[t].ctx = self.save();
        self.restore(&saved);
        self.k.host_tid = Some(t);
        self.k.host_done = false;
        let ok = self.run_until_host_returns(h, limit)?;
        let result = self.cpu.r[0];
        self.k.threads[t].state = State::Done;
        Ok(if ok { Some(result) } else { None })
    }

    /// Runs every guest thread for a while, as the host sleeps.
    pub fn wait(&mut self, h: &mut dyn Hooks, seconds: f64) -> CpuResult<Option<u32>> {
        let ns = (seconds * 1e9) as u64;
        self.call(h, SLEEP_STUB, &[ns as u32, (ns >> 32) as u32], 10_000_000_000)
    }

    /// Returns the word at address a of the console memory.
    pub fn word(&mut self, a: u32) -> u32 {
        self.k.word(a)
    }

    /// Writes data at address a.
    pub fn write(&mut self, a: u32, data: &[u8]) -> CpuResult<()> {
        self.k.mem.write(a, data)
    }

    /// Returns n bytes at address a.
    pub fn read(&mut self, a: u32, n: usize) -> CpuResult<Vec<u8>> {
        self.k.mem.read(a, n)
    }
}

/// Boots an image with its memory, heap, kernel objects and constructors set up.
pub fn boot(image: &Image) -> CpuResult<Console> {
    let mut p = Console::new(image)?;
    for i in 0..6u32 {
        let o = 4 * i as usize;
        let w = u32::from_le_bytes([image.code[o], image.code[o + 1], image.code[o + 2], image.code[o + 3]]);
        let imm = ((w & 0xFF_FFFF) << 8) as i32 >> 8;
        let mut target = (BASE + i * 4 + 8).wrapping_add((imm * 4) as u32);
        if w >> 28 == 0xF {
            // blx: Thumb target, half-word bit in H
            target = (target + ((w >> 24) & 1) * 2) | 1;
        }
        p.call(&mut NoHooks, target, &[], 150_000_000)?;
    }
    Ok(p)
}
