//! The ARM7 sound driver of SDFD sound data, located in the program by the shape of its code, run tick by tick with its loops dated by the sequence's own marks.

use super::cpu::{Bus, Cpu, CpuError, CpuResult};
use super::decode::{decode_table, Insn, Kind, Mode};
use super::driver::{arm7_memory, Hw, Mem, Watch, BUDGET, RET, STACK_TOP};
use super::locate::Code;
use super::mixer::{Voice, Waves};
use crate::cancel::Cancel;
use crate::channels::{Channels, Owner, Recorded};
use crate::period::{digest, loop_end};
use crate::sdat::cprims::ARM7_CLOCK;
use std::collections::HashMap;

/// Signature at the start of SDFD sound data.
pub const MAGIC: &[u8; 6] = b"SDFDAT";
/// Seconds of one driver tick: 4096 ticks of the system's clock divided by 64.
pub const SECONDS_PER_TICK: f64 = 4096.0 * 64.0 / ARM7_CLOCK;
/// Interprocessor channel of the sound commands in the system's library.
const SOUND_TAG: u32 = 7;
/// Flag that marks an argument word on the interprocessor channel.
const ARGUMENT: u32 = 0x1_0000;
/// Main RAM address the sound data is placed at, its bit 16 set as every argument word must have it.
const DATA_AT: u32 = 0x0221_0000;
/// Main RAM address of the command lists, its bit 16 set as well.
const LIST_AT: u32 = 0x0231_0000;
/// Bytes of a command list.
const LIST_SIZE: usize = 0x100;
/// Command that gives the data base.
const COMMAND_BASE: u32 = 1;
/// Command that sets the driver up from the header.
const COMMAND_INIT: u32 = 2;
/// Command that announces a loaded level block.
const COMMAND_BLOCK: u32 = 3;
/// Command that hands over a command list.
const COMMAND_LIST: u32 = 4;
/// Command that sets the music branch variable.
const COMMAND_BRANCH: u32 = 10;
/// List opcode that plays a sound.
const LIST_PLAY: u32 = 2;
/// Players of the driver.
const PLAYERS: u32 = 16;
/// Bytes of a player.
const PLAYER_SIZE: u32 = 0x1C;
/// Offset of a player's state, its low four bits 0 at rest.
const PLAYER_STATE: u32 = 4;
/// Offset of a player's number of tracks.
const PLAYER_TRACK_COUNT: u32 = 0x11;
/// Offset of a player's track pool.
const PLAYER_TRACKS: u32 = 0x14;
/// Bytes of a track.
const TRACK_SIZE: u32 = 0x18;
/// First command code of a track.
const FIRST_COMMAND: i64 = 0xF0;
/// Command that stores a track's loop mark, counted from the first command.
const MARK_COMMAND: usize = 8;
/// Command that jumps back to a track's loop mark, counted from the first command.
const JUMP_COMMAND: usize = 9;
/// Sound master control register and the enable bit the driver sets.
const SOUND_CONTROL: (u32, u32) = (0x0400_0500, 0x8000);
/// Base of the ARM7 BIOS area.
const BIOS: u32 = 0;
/// Size of the ARM7 BIOS area.
const BIOS_SIZE: u32 = 0x4000;
/// Number of hardware channels.
const CHANNELS: usize = 16;
/// Bytes searched for the thread and the loop of the sound setup.
const SEARCH: u32 = 0x200;
/// Bytes searched for the command table of the sequencer.
const SEQUENCER_SPAN: u32 = 0x1000;

/// Where the driver's entry points and hooks lie in one program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DriverMap {
    /// Interprocessor callback of the sound channel, called once per word.
    pub callback: u32,
    /// The driver's tick.
    pub tick: u32,
    /// The 16 players.
    pub players: u32,
    /// Instruction storing a track's loop mark.
    pub mark: u32,
    /// Instruction reading a track's loop mark to jump back.
    pub jump: u32,
    /// Register holding the track at both hook instructions.
    pub track_register: usize,
}

/// Ignores the stores of the driver.
#[derive(Clone, Default)]
struct Quiet;

impl Watch for Quiet {
    fn store(&mut self, _mem: &mut Mem, _addr: u32, _value: u32, _size: u32) {}
}

/// Returns the code of the program sections.
fn code(sections: &[(u32, Vec<u8>)]) -> Code<'_> {
    Code { secs: sections.iter().filter(|(_, data)| !data.is_empty()).map(|(base, data)| (*base, data.as_slice())).collect() }
}

/// Returns the functions registered on the sound channel: calls whose arguments were set to the channel and a code address just before.
fn sound_callbacks(code: &Code) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    for sites in code.calls().values() {
        for &(mode, site) in sites {
            if mode != Mode::Arm {
                continue;
            }
            let before = code.run(mode, site.saturating_sub(16), site);
            let channel = before.iter().any(|x| x.kind == Kind::Mov && x.rd == 0 && x.imm == Some(i64::from(SOUND_TAG)) && x.always());
            let function = before.iter().filter(|x| x.rd == 1).find_map(|x| code.literal(mode, x)).filter(|&value| code.section(value).is_some());
            if let (true, Some(function)) = (channel, function) {
                out.push((site, function));
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// Returns the call targets of a function's main loop: the calls between a backward branch's target and the branch.
fn loop_calls(code: &Code, start: u32) -> Vec<u32> {
    let insns = code.run(Mode::Arm, start, start + SEARCH);
    for branch in &insns {
        let Some(target) = branch.target else { continue };
        if branch.kind == Kind::Branch && branch.always() && target >= i64::from(start) && target < branch.addr {
            return insns
                .iter()
                .filter(|x| x.kind == Kind::Call && x.addr >= target && x.addr < branch.addr)
                .filter_map(|x| x.target)
                .map(|t| t as u32)
                .collect();
        }
    }
    Vec::new()
}

/// Returns the targets of the command table a function dispatches track commands through, F0 to FF.
fn command_table(code: &Code, start: u32) -> Option<Vec<u32>> {
    let insns = code.run(Mode::Arm, start, start + SEQUENCER_SPAN);
    for (i, x) in insns.iter().enumerate() {
        // the command is turned into an index from the first command code and compared to the last index
        if x.kind != Kind::Sub || x.imm != Some(FIRST_COMMAND) {
            continue;
        }
        let Some(compare) = insns.get(i + 1).filter(|y| y.kind == Kind::Cmp && y.imm == Some(15)) else { continue };
        let (base, data) = code.section(compare.addr as u32)?;
        let window: Vec<Insn> =
            insns[i + 2..insns.len().min(i + 6)].iter().filter_map(|y| super::decode::decode(data, Mode::Arm, y.addr - i64::from(base))).collect();
        if let Some((targets, _)) = decode_table(data, Mode::Arm, &window, 15) {
            return Some(targets.into_iter().map(|t| (t + i64::from(base)) as u32).collect());
        }
    }
    None
}

/// Returns the first store or load of a handler that addresses a track field, as (address, track register, offset).
fn track_access(code: &Code, handler: u32, kind: Kind) -> Option<(u32, usize, i64)> {
    code.run(Mode::Arm, handler, handler + 0x20)
        .into_iter()
        .find(|x| x.kind == kind && x.width == 4 && x.rn >= 0 && x.rn != 13 && x.rn != 15)
        .map(|x| (x.addr as u32, x.rn as usize, x.imm.unwrap_or(0)))
}

/// Returns where the hooks of the loop commands lie, from the sequencer a tick calls.
fn loop_hooks(code: &Code, tick: u32) -> Option<(u32, u32, usize)> {
    let calls: Vec<u32> =
        code.run(Mode::Arm, tick, tick + SEARCH).iter().filter(|x| x.kind == Kind::Call).filter_map(|x| x.target).map(|t| t as u32).collect();
    for sequencer in calls {
        let Some(table) = command_table(code, sequencer) else { continue };
        let (mark, track, field) = track_access(code, table[MARK_COMMAND], Kind::Store)?;
        let (jump, jump_track, jump_field) = track_access(code, table[JUMP_COMMAND], Kind::Load)?;
        // the jump reads back the field the mark wrote, from the same track register
        if track == jump_track && field == jump_field {
            return Some((mark, jump, track));
        }
    }
    None
}

/// Returns the players' address, the start of a 16-player range between two addresses the tick loads.
fn players(code: &Code, tick: u32) -> Option<u32> {
    let literals: Vec<u32> = code.run(Mode::Arm, tick, tick + SEARCH).iter().filter_map(|x| code.literal(Mode::Arm, x)).collect();
    literals.iter().copied().find(|&start| literals.contains(&(start + PLAYERS * PLAYER_SIZE)))
}

/// The hardware of the driver with the hooks that date its loop marks and jumps.
struct LoopBus {
    /// Memory and sound registers.
    hw: Hw<Quiet>,
    /// Instruction storing a loop mark.
    mark: u32,
    /// Instruction jumping back to a loop mark.
    jump: u32,
    /// Register holding the track at both hooks.
    track_register: usize,
    /// Tracks that stored their mark this tick.
    marked: Vec<u32>,
    /// Tracks that jumped back this tick.
    jumped: Vec<u32>,
}

impl Bus for LoopBus {
    fn ld32(&mut self, a: u32) -> CpuResult<u32> {
        self.hw.ld32(a)
    }

    fn ld16(&mut self, a: u32) -> CpuResult<u32> {
        self.hw.ld16(a)
    }

    fn ld8(&mut self, a: u32) -> CpuResult<u32> {
        self.hw.ld8(a)
    }

    fn st32(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.hw.st32(a, v)
    }

    fn st16(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.hw.st16(a, v)
    }

    fn st8(&mut self, a: u32, v: u32) -> CpuResult<()> {
        self.hw.st8(a, v)
    }

    fn swi(&mut self, n: u32, r: &mut [u32; 16]) -> CpuResult<()> {
        self.hw.swi(n, r)
    }

    fn hook(&mut self, pc: u32, r: &mut [u32; 16], _thumb: &mut bool) -> Option<u32> {
        if pc == self.mark {
            self.marked.push(r[self.track_register]);
        } else if pc == self.jump {
            self.jumped.push(r[self.track_register]);
        }
        None
    }
}

/// The driver loaded with sound data, ready to play one sound.
pub struct SdfdDriver {
    /// Processor state.
    cpu: Cpu,
    /// Hardware with the loop hooks.
    bus: LoopBus,
    /// Entry points of the driver.
    map: DriverMap,
    /// Start of the driver's working memory, right after its code.
    state_from: u32,
}

/// Returns the offset and size of a block of the sound data.
pub fn block_range(data: &[u8], block: usize) -> Option<(usize, usize)> {
    let at = 0x14 + 8 * block;
    let offset = u32::from_le_bytes(data.get(at..at + 4)?.try_into().ok()?) as usize;
    let size = u32::from_le_bytes(data.get(at + 4..at + 8)?.try_into().ok()?) as usize;
    (size > 0 && offset + size <= data.len()).then_some((offset, size))
}

/// Returns an error naming what is missing.
fn missing(what: &str) -> CpuError {
    CpuError(format!("SDFD sound driver: {what}"))
}

impl SdfdDriver {
    /// Returns the driver's entry points in a program, checked by setting the sound hardware up from the data.
    pub fn locate(sections: &[(u32, Vec<u8>)], data: &[u8]) -> CpuResult<DriverMap> {
        let code = code(sections);
        for (site, callback) in sound_callbacks(&code) {
            // the setup creates the sound thread, whose loop ends on the tick
            let threads: Vec<u32> = code
                .run(Mode::Arm, site, site + SEARCH)
                .iter()
                .filter_map(|x| code.literal(Mode::Arm, x))
                .filter(|&value| value != callback && code.section(value).is_some())
                .collect();
            for thread in threads {
                let Some(&tick) = loop_calls(&code, thread).last() else { continue };
                let (Some((mark, jump, track_register)), Some(players)) = (loop_hooks(&code, tick), players(&code, tick)) else { continue };
                let map = DriverMap { callback, tick, players, mark, jump, track_register };
                if Self::new(sections, map, data, 0).is_ok_and(|mut driver| driver.sound_on()) {
                    return Ok(map);
                }
            }
        }
        Err(missing("no sound driver in the ARM7 program"))
    }

    /// Loads the ARM7 program and the sound data with one level block, and sets the driver up.
    pub fn new(sections: &[(u32, Vec<u8>)], map: DriverMap, data: &[u8], block: usize) -> CpuResult<SdfdDriver> {
        if data.get(..MAGIC.len()) != Some(&MAGIC[..]) {
            return Err(missing("not SDFD sound data"));
        }
        let mut mem = arm7_memory(sections)?;
        // the driver reads through a track's empty pointer into the BIOS area, which the hardware lets it read
        mem.map(BIOS, BIOS_SIZE);
        let (common_at, common_size) = block_range(data, 0).ok_or_else(|| missing("no common block"))?;
        // the header and the common block go in as the file holds them, the level block right after
        mem.write(DATA_AT, &data[..common_at + common_size])?;
        if block > 0 {
            let (level_at, level_size) = block_range(data, block).ok_or_else(|| missing("no such block"))?;
            mem.write(DATA_AT + (common_at + common_size) as u32, &data[level_at..level_at + level_size])?;
        }
        let bus = LoopBus {
            hw: Hw::new(mem, 0),
            mark: map.mark,
            jump: map.jump,
            track_register: map.track_register,
            marked: Vec::new(),
            jumped: Vec::new(),
        };
        let state_from = sections
            .iter()
            .find(|(base, code)| map.tick >= *base && ((map.tick - base) as usize) < code.len())
            .map_or(map.players, |(base, code)| base + code.len() as u32);
        let mut driver = SdfdDriver { cpu: Cpu::default(), bus, map, state_from };
        driver.command(COMMAND_BASE, DATA_AT)?;
        driver.command(COMMAND_INIT, ARGUMENT)?;
        if block > 0 {
            driver.command(COMMAND_BLOCK, ARGUMENT | block as u32)?;
        }
        Ok(driver)
    }

    /// Returns whether the driver has turned the sound hardware on.
    fn sound_on(&mut self) -> bool {
        self.bus.ld16(SOUND_CONTROL.0).is_ok_and(|value| value & SOUND_CONTROL.1 != 0)
    }

    /// Runs the routine at addr with args.
    fn call(&mut self, addr: u32, args: &[u32]) -> CpuResult<()> {
        for (i, &v) in args.iter().enumerate() {
            self.cpu.r[i] = v;
        }
        self.cpu.r[13] = STACK_TOP;
        self.cpu.r[14] = RET;
        self.cpu.thumb = false;
        self.cpu.run(&mut self.bus, addr, RET, BUDGET).map(|_| ())
    }

    /// Sends a command and its argument word, one callback per word.
    fn command(&mut self, command: u32, argument: u32) -> CpuResult<()> {
        self.call(self.map.callback, &[SOUND_TAG, command, 0])?;
        self.call(self.map.callback, &[SOUND_TAG, argument, 0])
    }

    /// Sets the variable the music's conditional jumps read.
    pub fn set_branch(&mut self, value: u32) -> CpuResult<()> {
        self.command(COMMAND_BRANCH, ARGUMENT | (value & 0xFFFF))
    }

    /// Asks the driver to play a sound of a block.
    pub fn play(&mut self, block: usize, sound: u32) -> CpuResult<()> {
        let mut list = vec![0u8; LIST_SIZE];
        let word = (sound << 22) | ((block as u32 & 0x3F) << 16) | LIST_PLAY;
        list[..4].copy_from_slice(&word.to_le_bytes());
        self.bus.hw.mem.write(LIST_AT, &list)?;
        self.command(COMMAND_LIST, LIST_AT)?;
        // a list is copied into the free buffer and read from the other one, so the next list makes it the one the tick reads
        let empty = LIST_AT + LIST_SIZE as u32;
        self.bus.hw.mem.write(empty, &[0u8; LIST_SIZE])?;
        self.command(COMMAND_LIST, empty)
    }

    /// Runs one tick.
    fn tick(&mut self) -> CpuResult<()> {
        self.call(self.map.tick, &[])
    }

    /// Returns whether a player still plays: the sound asked for, or a sound its events chained to it.
    fn playing(&mut self) -> CpuResult<bool> {
        for player in 0..PLAYERS {
            if self.bus.hw.mem.r32(self.map.players + player * PLAYER_SIZE + PLAYER_STATE)? & 0xF != 0 {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Returns a digest of everything the driver's next ticks depend on: its working memory, the sound registers and the playing channels.
    fn state(&mut self) -> CpuResult<u128> {
        let mut bytes = self.bus.hw.mem.read(self.state_from, (STACK_TOP - self.state_from) as usize)?;
        bytes.extend_from_slice(&self.bus.hw.regs);
        bytes.extend(self.bus.hw.active.iter().map(|&active| u8::from(active)));
        Ok(digest(&bytes))
    }

    /// Returns whether a track belongs to a player.
    fn owns(&mut self, track: u32) -> CpuResult<bool> {
        for player in 0..PLAYERS {
            let at = self.map.players + player * PLAYER_SIZE;
            let pool = self.bus.hw.mem.r32(at + PLAYER_TRACKS)?;
            let count = self.bus.hw.mem.r8(at + PLAYER_TRACK_COUNT)?;
            if pool != 0 && track >= pool && track < pool + count * TRACK_SIZE && (track - pool).is_multiple_of(TRACK_SIZE) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Plays the sound to its end, or through its longest loop, and mixes the hardware channels at rate, tapped and muted by the view when given, or returns None when cancelled.
    pub fn render(self, rate: f64, view: Option<Channels>, cancel: Option<&Cancel>) -> CpuResult<Option<Rendered>> {
        let mut render = SdfdRender::new(self, rate);
        render.channels = view;
        while !render.step()? {
            if cancel.is_some_and(Cancel::is_set) {
                return Ok(None);
            }
        }
        Ok(Some(render.finish()))
    }
}

/// Where a track's loop lies: the tick its mark was stored and the first tick it jumped back.
#[derive(Debug, Clone, Copy)]
struct TrackLoop {
    /// Tick the mark was stored.
    mark: u64,
    /// First tick the track jumped back.
    jump: Option<u64>,
}

/// One sound rendered by the driver: stereo samples and the loop in samples.
#[derive(Debug, Clone, Default)]
pub struct Rendered {
    /// Left channel.
    pub left: Vec<i16>,
    /// Right channel.
    pub right: Vec<i16>,
    /// Start and end of the loop in samples.
    pub loop_points: Option<(u32, u32)>,
    /// Taps of each hardware channel over the render, when a recording channel view was given.
    pub taps: Option<Recorded>,
}

/// A sound being rendered tick by tick, ended only by the driver: its player at rest and its channels silent, its longest loop closed, or its state repeating.
pub struct SdfdRender {
    /// Channel view of the mix by hardware channel: taps and the channels muted, None for the plain mix.
    pub channels: Option<Channels>,
    /// The driver playing the sound.
    driver: SdfdDriver,
    /// Output rate.
    rate: f64,
    /// Output samples of one tick.
    tick_samples: f64,
    /// Hardware channels.
    voices: Vec<Voice>,
    /// Decoded waves.
    waves: Waves,
    /// Loop of each track that played.
    loops: HashMap<u32, TrackLoop>,
    /// Left samples so far.
    left: Vec<i64>,
    /// Right samples so far.
    right: Vec<i64>,
    /// Seconds rendered.
    clock: f64,
    /// Ticks run.
    ticks: u64,
    /// Output sample each tick starts at.
    tick_start: Vec<i64>,
    /// Whether a channel played during each tick.
    voiced: Vec<bool>,
    /// Tick each driver state was first seen at.
    states: HashMap<u128, u64>,
    /// First tick and length in ticks of the repeating driver state.
    period: Option<(u64, u64)>,
    /// Whether the player has started.
    started_playing: bool,
    /// Start and end of the loop in output samples.
    loop_samples: Option<(i64, i64)>,
    /// Output sample the sound ends at when it falls silent for good.
    cut: Option<i64>,
}

impl SdfdRender {
    /// Returns a render of what a driver was asked to play.
    pub fn new(driver: SdfdDriver, rate: f64) -> SdfdRender {
        SdfdRender {
            channels: None,
            driver,
            rate,
            tick_samples: SECONDS_PER_TICK * rate,
            voices: (0..CHANNELS).map(Voice::new).collect(),
            waves: Waves::default(),
            loops: HashMap::new(),
            left: Vec::new(),
            right: Vec::new(),
            clock: 0.0,
            ticks: 0,
            tick_start: Vec::new(),
            voiced: Vec::new(),
            states: HashMap::new(),
            period: None,
            started_playing: false,
            loop_samples: None,
            cut: None,
        }
    }

    /// Returns the seconds rendered so far.
    pub fn seconds(&self) -> f64 {
        self.clock
    }

    /// Returns the output sample a tick starts at.
    fn at(&self, tick: u64) -> i64 {
        self.tick_start.get(tick as usize).copied().unwrap_or(self.left.len() as i64)
    }

    /// Places the loop of a driver whose state repeats from tick first every period ticks, or ends the sound when nothing plays in it.
    fn place(&mut self, first: u64, period: u64) {
        let now = self.ticks;
        // a repetition no channel plays in is the end of the sound, not a loop
        if !self.voiced[first as usize..now as usize].iter().any(|&voiced| voiced) {
            let last = self.voiced.iter().rposition(|&voiced| voiced).map_or(0, |tick| tick as u64 + 1);
            self.cut = Some(self.at(last));
            return;
        }
        let start = self.at(first);
        let held: Vec<usize> =
            (0..CHANNELS).filter(|&ch| self.driver.bus.hw.active[ch] && self.voices[ch].starts.since.is_none_or(|since| since < start)).collect();
        if held.is_empty() {
            // every channel starts again each period, so the output repeats with the driver
            self.loop_samples = Some((start, self.at(first + period)));
            return;
        }
        // channels held across the period repeat with their own waves, the longest of them decides
        let mut from = start;
        for &ch in &held {
            let Some(since) = self.voices[ch].loop_since() else { return };
            from = from.max(since);
        }
        let lead = held.iter().copied().max_by(|&a, &b| self.voices[a].period().total_cmp(&self.voices[b].period())).unwrap_or(held[0]);
        let voice = &self.voices[lead];
        let emitted = self.left.len() as i64;
        let Some(begin) = voice.first_start(from, emitted) else { return };
        if let Some(end) = loop_end(begin, voice.period(), period as usize, &self.tick_start, self.tick_samples, emitted, |t, tol| {
            voice.nearest_start(t, tol, emitted)
        }) {
            self.loop_samples = Some((begin, end));
        }
    }

    /// Runs one tick and mixes it, returning whether the sound has ended.
    pub fn step(&mut self) -> CpuResult<bool> {
        if let Some((_, end)) = self.loop_samples {
            if self.left.len() as i64 >= end {
                return Ok(true);
            }
        }
        let driver = &mut self.driver;
        driver.bus.hw.started.clear();
        driver.bus.marked.clear();
        driver.bus.jumped.clear();
        driver.tick()?;
        self.tick_start.push(self.left.len() as i64);
        let now = self.left.len() as i64;
        let ticks = self.ticks;
        for track in std::mem::take(&mut driver.bus.marked) {
            if driver.owns(track)? {
                self.loops.entry(track).or_insert(TrackLoop { mark: ticks, jump: None });
            }
        }
        for track in std::mem::take(&mut driver.bus.jumped) {
            if let Some(entry) = self.loops.get_mut(&track) {
                entry.jump.get_or_insert(ticks);
            }
        }
        for (ch, regs) in std::mem::take(&mut driver.bus.hw.started) {
            self.voices[ch].start(&regs, &mut driver.bus.hw.mem, &mut self.waves, now);
        }
        for (ch, voice) in self.voices.iter_mut().enumerate() {
            if driver.bus.hw.active[ch] {
                voice.apply(&driver.bus.hw.regs[ch * 0x10..ch * 0x10 + 0x10], self.rate);
            }
        }
        let playing = driver.playing()?;
        self.started_playing |= playing;
        let silent = !driver.bus.hw.active.iter().any(|&active| active);
        if self.started_playing && !playing && silent {
            return Ok(true);
        }
        // the sequence's own marks close the loop once every looping track has come back to its mark, the longest deciding
        if self.loop_samples.is_none() && !self.loops.is_empty() && self.loops.values().all(|entry| entry.jump.is_some()) {
            if let Some(entry) = self.loops.values().max_by_key(|entry| entry.jump.unwrap_or(0) - entry.mark).copied() {
                let emitted = self.left.len() as i64;
                let at = |tick: u64| self.tick_start.get(tick as usize).copied().unwrap_or(emitted);
                self.loop_samples = Some((at(entry.mark), at(entry.jump.unwrap_or(entry.mark))));
            }
        }
        // a driver state seen before repeats forever, the driver taking no other input
        if self.loop_samples.is_none() && self.cut.is_none() {
            if self.period.is_none() {
                let state = driver.state()?;
                match self.states.get(&state) {
                    Some(&first) => self.period = Some((first, ticks - first)),
                    None => {
                        self.states.insert(state, ticks);
                    }
                }
            }
            if let Some((first, period)) = self.period {
                self.place(first, period);
                if self.cut.is_some() {
                    return Ok(true);
                }
            }
        }
        self.voiced.push(!silent);
        self.clock += SECONDS_PER_TICK;
        let n = ((self.clock * self.rate).round() as usize).saturating_sub(self.left.len());
        let mut block_left = vec![0i64; n];
        let mut block_right = vec![0i64; n];
        let driver = &mut self.driver;
        if let Some(view) = self.channels.as_mut() {
            view.begin(n);
        }
        for ch in 0..CHANNELS {
            if !driver.bus.hw.active[ch] {
                continue;
            }
            let Some(played) = self.voices[ch].block(n, true, &self.waves, now) else { continue };
            if played.stopped {
                driver.bus.hw.active[ch] = false;
                driver.bus.hw.regs[ch * 0x10 + 3] &= 0x7F;
            }
            // the driver's channels take no known track, so its view is by channel
            if self.channels.as_mut().is_some_and(|view| !view.take(ch, Owner::default(), &played.left, &played.right)) {
                continue;
            }
            for k in 0..n {
                block_left[k] += played.left[k];
                block_right[k] += played.right[k];
            }
        }
        self.left.extend(block_left);
        self.right.extend(block_right);
        self.ticks += 1;
        Ok(false)
    }

    /// Returns the samples rendered, cut at the loop's end or where the sound fell silent, with the loop in samples.
    pub fn finish(mut self) -> Rendered {
        let clip = |values: &[i64]| -> Vec<i16> { values.iter().map(|&value| value.clamp(-32768, 32767) as i16).collect() };
        let end = self.loop_samples.map(|(_, end)| end).or(self.cut);
        if let Some(end) = end {
            self.left.truncate(end.max(0) as usize);
            self.right.truncate(end.max(0) as usize);
        }
        let loop_points = self.loop_samples.map(|(start, end)| (start.max(0) as u32, end.max(0) as u32));
        let length = self.left.len();
        let taps = self.channels.as_mut().and_then(Channels::recorded).map(|mut found| {
            let kept = length.div_ceil(found.step);
            for tap in found.taps.iter_mut() {
                tap.resize(kept, 0);
            }
            found
        });
        Rendered { left: clip(&self.left), right: clip(&self.right), loop_points, taps }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_range_is_read_from_the_header_table() {
        let mut data = vec![0u8; 0x40];
        data[..6].copy_from_slice(MAGIC);
        data[0x14..0x18].copy_from_slice(&0x30u32.to_le_bytes());
        data[0x18..0x1C].copy_from_slice(&0x10u32.to_le_bytes());
        assert_eq!(block_range(&data, 0), Some((0x30, 0x10)));
        // an empty slot and a block past the data are absent
        assert_eq!(block_range(&data, 1), None);
        data[0x1C..0x20].copy_from_slice(&0x38u32.to_le_bytes());
        data[0x20..0x24].copy_from_slice(&0x10u32.to_le_bytes());
        assert_eq!(block_range(&data, 1), None);
    }

    #[test]
    fn a_program_without_a_driver_is_refused() {
        let data = MAGIC.to_vec();
        assert!(SdfdDriver::locate(&[(0x0380_0000, vec![0u8; 0x100])], &data).is_err());
    }
}
