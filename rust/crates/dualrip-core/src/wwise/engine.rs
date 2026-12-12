//! Plans what a Wwise event plays: the voices it starts, when, how loud and at what pitch, and where its loop lies.

use crate::dse::Error;
use crate::wwise::bank::{prop, Action, ActionParams, Bank, Fade, Object, PlaylistItem, Rtpc, Source, TransitionRule, STREAM_FILE, STREAM_PREFETCH};
use crate::wwise::pck::PackedFile;
use crate::wwise::wem::Layout;
use std::collections::HashMap;

/// Marker id of a segment's entry.
pub const ENTRY_MARKER: u32 = 43_573_010;
/// Marker id of a segment's exit.
pub const EXIT_MARKER: u32 = 1_539_036_744;
/// Id meaning any node in a transition rule.
const ANY: u32 = u32::MAX;
/// Weight of a random range at its middle, the value a render uses for every random parameter.
const RANDOM_MIDDLE: f64 = 0.5;
/// Plugin id of the tone generator source.
const PLUGIN_TONE: u32 = 0x0066_0002;
/// Plugin id of the silence source.
const PLUGIN_SILENCE: u32 = 0x0065_0002;
/// Shortest silence the silence source makes, in milliseconds.
const MIN_SILENCE: f64 = 1.0;
/// Deepest node chain a plan follows, against cycles in the data.
const MAX_DEPTH: usize = 64;

/// Where the bytes of one media file lie.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaRef {
    /// A file a bank holds, by bank index.
    Bank {
        /// Index of the bank in the project.
        bank: usize,
        /// Offset of the file in the bank.
        offset: usize,
        /// Size of the file.
        size: usize,
    },
    /// A file of the package.
    Stream {
        /// Offset of the file in the package.
        offset: u64,
        /// Size of the file.
        size: u32,
    },
    /// The signal of the tone generator, made from a settings object.
    Tone {
        /// Id of the settings object.
        settings: u32,
        /// Times the tone plays, 0 for one pass of an endless tone.
        plays: u32,
    },
}

impl MediaRef {
    /// Returns how the channels of the file share its data.
    pub fn layout(&self) -> Layout {
        match self {
            MediaRef::Bank { .. } => Layout::Whole,
            MediaRef::Stream { .. } | MediaRef::Tone { .. } => Layout::Frames,
        }
    }
}

/// Length and rate of a media file, all a plan needs before mixing.
#[derive(Debug, Clone, Copy)]
pub struct MediaInfo {
    /// Samples of each channel.
    pub samples: usize,
    /// Sample rate in Hz.
    pub rate: u32,
}

impl MediaInfo {
    /// Returns the duration in milliseconds at the native rate.
    pub fn millis(&self) -> f64 {
        if self.rate == 0 {
            0.0
        } else {
            self.samples as f64 * 1000.0 / f64::from(self.rate)
        }
    }
}

/// A gain envelope over the timeline: points of time in milliseconds, linear gain and the curve to the next point.
#[derive(Debug, Clone, PartialEq)]
pub struct Envelope {
    /// Points in time order.
    pub points: Vec<(f64, f64, u32)>,
    /// Whether the gain holds for each voice frame, the way the engine steps its fades.
    pub held: bool,
}

/// Milliseconds of one voice frame of 160 samples at the engine's output rate.
pub const FRAME_MS: f64 = 160.0 * 1000.0 / 32728.0;
/// Shortest crossfade the engine makes, in milliseconds.
const MIN_CROSSFADE: f64 = 50.0;

/// Returns a fade between two gains over a span, held per frame.
fn fade(start: f64, length: f64, from: f64, to: f64, curve: u32) -> Envelope {
    Envelope { points: vec![(start, from, curve), (start + length, to, curve)], held: true }
}

/// One voice of a plan: a media file placed on the timeline and heard over a window.
#[derive(Debug, Clone, PartialEq)]
pub struct Voice {
    /// The media file.
    pub media: MediaRef,
    /// Timeline position of the file's first sample in milliseconds, the file repeating whole around it.
    pub origin: f64,
    /// Start of the heard window in milliseconds.
    pub from: f64,
    /// End of the heard window in milliseconds, infinite for an endless voice.
    pub to: f64,
    /// Gain in dB.
    pub volume: f64,
    /// Pitch in cents.
    pub cents: f64,
    /// Left-right pan from -100 to 100.
    pub pan: f64,
    /// Front-rear pan from -100 to 100.
    pub pan_front: f64,
    /// Whether the 2D panner moves the channels of a stereo file.
    pub panner: bool,
    /// Low-pass filter amount from 0 to 100.
    pub lpf: f64,
    /// Gain envelopes applied over the window.
    pub envelopes: Vec<Envelope>,
}

/// Where the timeline of a node ends, and how it repeats when it never ends.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Span {
    /// End in milliseconds, infinite when the node never ends.
    end: f64,
    /// Start and period of the repeating part of a node that never ends.
    cycle: Option<(f64, f64)>,
}

impl Span {
    /// Returns the span of a node that ends at a time.
    fn ends(end: f64) -> Span {
        Span { end, cycle: None }
    }

    /// Returns the span of a node that repeats forever from start with a period.
    fn repeats(start: f64, period: f64) -> Span {
        Span { end: f64::INFINITY, cycle: Some((start, period)) }
    }
}

/// The voices an event plays and where its output loops.
#[derive(Debug, Clone, Default)]
pub struct Plan {
    /// Voices in start order.
    pub voices: Vec<Voice>,
    /// Length of the output in milliseconds.
    pub length: f64,
    /// Start and end of the output's loop in milliseconds.
    pub loop_region: Option<(f64, f64)>,
}

/// Every bank of a game merged: objects and media by id, with the package's streams.
#[derive(Debug, Default)]
pub struct Project {
    /// Banks in load order.
    pub banks: Vec<Bank>,
    /// Bank and position of each object, the first copy kept.
    objects: HashMap<u32, (usize, usize)>,
    /// Bank and position of each media file a bank holds, by bank id and media id.
    media: HashMap<(u32, u32), (usize, usize)>,
    /// Streamed files of the package by id.
    streams: HashMap<u32, PackedFile>,
    /// Default value of each game parameter, from the initialization bank.
    parameters: HashMap<u32, f32>,
}

/// State of one plan: the game variables the event sets and the voices so far.
struct Context<'a> {
    /// Values of the state and switch groups the event sets.
    fixed: HashMap<u32, u32>,
    /// Voices planned so far.
    voices: Vec<Voice>,
    /// Time up to which endless parts are planned, in milliseconds.
    horizon: f64,
    /// Returns the length and rate of a media file.
    info: &'a mut dyn FnMut(&MediaRef) -> Result<MediaInfo, Error>,
}

/// Returns the value a random range takes in a render.
fn middle(low: f64, high: f64) -> f64 {
    low + RANDOM_MIDDLE * (high - low)
}

/// Returns the delay of an action in milliseconds, its random range at the middle.
fn action_delay(action: &Action) -> f64 {
    let base = f64::from(action.props.integer(prop::DELAY).unwrap_or(0));
    let range = action.ranges.integer(prop::DELAY).map_or(0.0, |(low, high)| middle(f64::from(low), f64::from(high)));
    (base + range).max(0.0)
}

/// Returns the voices heard in a window, clipped to it and moved by a shift, in a comparable order.
fn heard(voices: &[Voice], start: f64, end: f64, shift: f64) -> Vec<(MediaRef, i64, i64, i64, i64, i64)> {
    let key = |value: f64| (value * 1000.0).round() as i64;
    let mut out: Vec<_> = voices
        .iter()
        .filter(|voice| voice.to.is_finite() && voice.from < end && voice.to > start)
        .map(|voice| {
            (
                voice.media,
                key(voice.origin + shift),
                key(voice.from.max(start) + shift),
                key(voice.to.min(end) + shift),
                key(voice.volume),
                key(voice.cents),
            )
        })
        .collect();
    out.sort_by_key(|item| (item.1, item.2, item.3, item.4, item.5));
    out
}

/// Returns whether the voices of the cycle from start repeat exactly in the next cycle.
fn periodic(voices: &[Voice], start: f64, period: f64) -> bool {
    heard(voices, start, start + period, period) == heard(voices, start + period, start + 2.0 * period, 0.0)
}

/// Returns the next free time after a span ends, or the span's end when it is the latest.
fn later(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

impl Project {
    /// Merges banks and a package into a project.
    pub fn new(banks: Vec<Bank>, streams: &[PackedFile]) -> Project {
        let mut objects = HashMap::new();
        let mut media = HashMap::new();
        for (bank_index, bank) in banks.iter().enumerate() {
            for (position, (_, id, _)) in bank.objects.iter().enumerate() {
                objects.entry(*id).or_insert((bank_index, position));
            }
            for (position, file) in bank.media.iter().enumerate() {
                media.entry((bank.id, file.id)).or_insert((bank_index, position));
            }
        }
        let streams = streams.iter().map(|file| (file.id, *file)).collect();
        let parameters = banks.iter().filter_map(|bank| bank.settings.as_ref()).flat_map(|settings| settings.parameters.iter().copied()).collect();
        Project { banks, objects, media, streams, parameters }
    }

    /// Returns the samples the tone generator makes from a settings object.
    pub fn tone(&self, settings: u32, plays: u32) -> Vec<i16> {
        let parsed = match self.object(settings) {
            Some(Object::Effect { params, .. }) => crate::wwise::tone::ToneSettings::parse(params),
            _ => crate::wwise::tone::ToneSettings::default(),
        };
        crate::wwise::tone::generate(&parsed, plays)
    }

    /// Returns an object by id.
    pub fn object(&self, id: u32) -> Option<&Object> {
        let (bank, position) = *self.objects.get(&id)?;
        Some(&self.banks[bank].objects[position].2)
    }

    /// Returns the index of the bank holding the first copy of an object.
    pub fn bank_of(&self, id: u32) -> Option<usize> {
        self.objects.get(&id).map(|(bank, _)| *bank)
    }

    /// Returns the events of a bank, each listed in the first bank holding it.
    pub fn events_of(&self, bank: usize) -> Vec<u32> {
        self.banks[bank].objects.iter().filter(|(kind, id, _)| *kind == 4 && self.bank_of(*id) == Some(bank)).map(|(_, id, _)| *id).collect()
    }

    /// Returns the actions of an event that exist in the project.
    fn actions(&self, event: u32) -> Vec<&Action> {
        let Some(Object::Event(ids)) = self.object(event) else { return Vec::new() };
        ids.iter()
            .filter_map(|id| match self.object(*id) {
                Some(Object::Action(action)) => Some(action),
                _ => None,
            })
            .collect()
    }

    /// Returns the state and switch values the actions run before one action set: earlier delays, or the same delay earlier in the bank.
    fn values_before(actions: &[&Action], position: usize) -> HashMap<u32, u32> {
        let at = action_delay(actions[position]);
        let mut out = HashMap::new();
        for (index, action) in actions.iter().enumerate() {
            let delay = action_delay(action);
            if index != position && (delay < at || (delay == at && index < position)) {
                if let ActionParams::Set { group, value } = action.params {
                    out.insert(group, value);
                }
            }
        }
        out
    }

    /// Returns where a source's media lies, a prefetched start replaced by its whole stream.
    pub fn media_of(&self, source: &Source) -> Option<MediaRef> {
        let stream = |id: u32| self.streams.get(&id).map(|file| MediaRef::Stream { offset: file.offset, size: file.size });
        match source.stream_type {
            STREAM_FILE | STREAM_PREFETCH => stream(source.file),
            _ => {
                // media in memory is the source id in the index of the bank the file id names
                let (bank, position) = *self.media.get(&(source.file, source.source))?;
                let file = self.banks[bank].media[position];
                Some(MediaRef::Bank { bank, offset: file.offset, size: file.size })
            }
        }
    }

    /// Returns what the curves driving one property add, each read at its game parameter's default value.
    fn driven(&self, rtpcs: &[Rtpc], target: u32) -> f64 {
        rtpcs
            .iter()
            .filter(|rtpc| rtpc.target == target && !rtpc.points.is_empty())
            .map(|rtpc| {
                let x = self.parameters.get(&rtpc.parameter).copied().unwrap_or(0.0);
                let points = &rtpc.points;
                let y = if x <= points[0].from {
                    f64::from(points[0].to)
                } else if x >= points[points.len() - 1].from {
                    f64::from(points[points.len() - 1].to)
                } else {
                    points
                        .windows(2)
                        .find(|pair| x < pair[1].from)
                        .map(|pair| {
                            let t = f64::from((x - pair[0].from) / (pair[1].from - pair[0].from));
                            crate::wwise::mix::curve(pair[0].interp, f64::from(pair[0].to), f64::from(pair[1].to), t)
                        })
                        .unwrap_or(0.0)
                };
                // a dB-scaled curve holds a linear gain offset around 1
                if rtpc.scaling == 2 {
                    if y + 1.0 > 0.0 {
                        20.0 * (y + 1.0).log10()
                    } else {
                        -96.0
                    }
                } else {
                    y
                }
            })
            .sum()
    }

    /// Returns the sum of a float property over a node and every parent above it, random ranges at the middle and driven curves at their defaults.
    fn summed(&self, id: u32, key: u8) -> f64 {
        let mut total = 0.0;
        let mut current = id;
        let mut bus = 0;
        for _ in 0..MAX_DEPTH {
            let Some(base) = self.object(current).and_then(Object::base) else { break };
            total += f64::from(base.props.float(key).unwrap_or(0.0));
            total += base.ranges.float(key).map_or(0.0, |(low, high)| middle(f64::from(low), f64::from(high)));
            total += self.driven(&base.rtpcs, u32::from(key));
            if bus == 0 {
                bus = base.bus;
            }
            if base.parent == 0 {
                break;
            }
            current = base.parent;
        }
        if key == prop::VOLUME {
            total += self.bus_volume(bus);
        }
        total
    }

    /// Returns the volume a bus and the buses above it add, in dB.
    fn bus_volume(&self, mut bus: u32) -> f64 {
        let mut total = 0.0;
        for _ in 0..MAX_DEPTH {
            let Some(Object::Bus { parent, props, rtpcs, .. }) = self.object(bus) else { break };
            total += f64::from(props.float(prop::VOLUME).unwrap_or(0.0)) + f64::from(props.float(prop::BUS_VOLUME).unwrap_or(0.0));
            total += self.driven(rtpcs, u32::from(prop::VOLUME)) + self.driven(rtpcs, u32::from(prop::BUS_VOLUME));
            if *parent == 0 {
                break;
            }
            bus = *parent;
        }
        total
    }

    /// Returns the first value of a float property met going up from a node, or zero.
    fn nearest(&self, id: u32, key: u8) -> f64 {
        let mut current = id;
        for _ in 0..MAX_DEPTH {
            let Some(base) = self.object(current).and_then(Object::base) else { break };
            if let Some(value) = base.props.float(key) {
                return f64::from(value);
            }
            if base.parent == 0 {
                break;
            }
            current = base.parent;
        }
        0.0
    }

    /// Returns whether a node can make a sound, a switch value bound to nothing or an empty playlist being silent in the game.
    fn plays(&self, id: u32) -> bool {
        self.can_play(id, 0)
    }

    /// Returns whether a node can make a sound, following its children.
    fn can_play(&self, id: u32, depth: usize) -> bool {
        if id == 0 || depth > MAX_DEPTH {
            return false;
        }
        let any = |ids: &mut dyn Iterator<Item = u32>| {
            for child in ids {
                if self.can_play(child, depth + 1) {
                    return true;
                }
            }
            false
        };
        match self.object(id) {
            Some(Object::Sound { .. }) => true,
            Some(Object::RandomSequence(node)) => any(&mut node.playlist.iter().map(|(child, _)| *child)),
            Some(Object::Switch(node)) => node.switches.iter().any(|(_, ids)| any(&mut ids.iter().copied())),
            Some(Object::Layer { children, .. }) => any(&mut children.iter().copied()),
            Some(Object::MusicSwitch(node)) => any(&mut node.assocs.iter().map(|(_, child)| *child)),
            Some(Object::Playlist(node)) => any(&mut node.items.iter().map(|item| item.segment)),
            Some(Object::Segment(node)) => any(&mut node.music.children.iter().copied()),
            Some(Object::Track(node)) => !node.clips.is_empty(),
            _ => false,
        }
    }

    /// Returns whether the nearest node setting its own positioning turns the 2D panner on.
    fn panner(&self, id: u32) -> bool {
        let mut current = id;
        for _ in 0..MAX_DEPTH {
            let Some(base) = self.object(current).and_then(Object::base) else { break };
            if base.positioning.override_parent {
                return base.positioning.panner;
            }
            if base.parent == 0 {
                break;
            }
            current = base.parent;
        }
        false
    }

    /// Returns the number of variants of a node: choices add up, parts played together share one index.
    fn node_variants(&self, id: u32, fixed: &HashMap<u32, u32>, depth: usize) -> usize {
        if depth > MAX_DEPTH {
            return 1;
        }
        let shared = |ids: &mut dyn Iterator<Item = u32>| ids.map(|child| self.node_variants(child, fixed, depth + 1)).max().unwrap_or(1).max(1);
        match self.object(id) {
            Some(Object::RandomSequence(node)) if node.continuous => shared(&mut node.playlist.iter().map(|(child, _)| *child)),
            Some(Object::RandomSequence(node)) => {
                node.playlist.iter().map(|(child, _)| self.node_variants(*child, fixed, depth + 1)).sum::<usize>().max(1)
            }
            Some(Object::Switch(node)) => match fixed.get(&node.group) {
                Some(value) => node.switches.iter().find(|(key, _)| key == value).map_or(1, |(_, ids)| shared(&mut ids.iter().copied())),
                None => node
                    .switches
                    .iter()
                    .filter(|(_, ids)| ids.iter().any(|id| self.plays(*id)))
                    .map(|(_, ids)| shared(&mut ids.iter().copied()))
                    .sum::<usize>()
                    .max(1),
            },
            Some(Object::Layer { children, .. }) => shared(&mut children.iter().copied()),
            Some(Object::MusicSwitch(node)) => match fixed.get(&node.group) {
                Some(value) => node.assocs.iter().find(|(key, _)| key == value).map_or(1, |(_, child)| self.node_variants(*child, fixed, depth + 1)),
                None => node
                    .assocs
                    .iter()
                    .filter(|(_, child)| self.plays(*child))
                    .map(|(_, child)| self.node_variants(*child, fixed, depth + 1))
                    .sum::<usize>()
                    .max(1),
            },
            Some(Object::Playlist(node)) => {
                // a step group starts where the game's previous call left it, each start a variant
                let steps = node
                    .items
                    .iter()
                    .filter(|item| matches!(item.mode, 1 | 3) && item.children > 0)
                    .map(|item| item.children as usize)
                    .max()
                    .unwrap_or(1);
                shared(&mut node.items.iter().filter(|item| item.segment != 0).map(|item| item.segment)).max(steps)
            }
            Some(Object::Segment(node)) => shared(&mut node.music.children.iter().copied()),
            Some(Object::Track(node)) if node.mode != 0 => node.subtracks.max(1) as usize,
            _ => 1,
        }
    }

    /// Returns the actions of an event as (action, target id, target kind, delay in milliseconds).
    pub fn describe(&self, event: u32) -> Vec<(&'static str, u32, &'static str, f64)> {
        self.actions(event)
            .iter()
            .map(|action| {
                let name = match action.class() {
                    0x01 => "Stop",
                    0x02 => "Pause",
                    0x03 => "Resume",
                    0x04 => "Play",
                    0x05 => "Play and continue",
                    0x06 | 0x07 => "Mute",
                    0x08..=0x0F | 0x20 => "Set property",
                    0x12 => "Set state",
                    0x13 | 0x14 => "Set game parameter",
                    0x19 => "Set switch",
                    _ => "Other",
                };
                let target = match self.object(action.target) {
                    Some(Object::Sound { .. }) => "sound",
                    Some(Object::RandomSequence(node)) if node.mode == 1 => "sequence container",
                    Some(Object::RandomSequence(_)) => "random container",
                    Some(Object::Switch(_)) => "switch container",
                    Some(Object::Layer { .. }) => "layer container",
                    Some(Object::ActorMixer { .. }) => "actor-mixer",
                    Some(Object::Segment(_)) => "music segment",
                    Some(Object::Track(_)) => "music track",
                    Some(Object::MusicSwitch(_)) => "music switch",
                    Some(Object::Playlist(_)) => "music playlist",
                    Some(Object::Bus { .. }) => "bus",
                    Some(_) => "object",
                    None if action.class() == crate::wwise::bank::ACTION_PLAY => "missing",
                    None => "",
                };
                (name, action.target, target, action_delay(action))
            })
            .collect()
    }

    /// Returns what one variant of an event chooses: the switch and state values, container children and sub-tracks it plays.
    pub fn variant_label(&self, event: u32, variant: usize) -> String {
        let actions = self.actions(event);
        let mut no_media = |_: &MediaRef| -> Result<MediaInfo, Error> { Err(Error::Truncated) };
        let mut context = Context { fixed: HashMap::new(), voices: Vec::new(), horizon: 0.0, info: &mut no_media };
        let mut parts: Vec<String> = Vec::new();
        for (position, action) in actions.iter().enumerate() {
            if action.class() == crate::wwise::bank::ACTION_PLAY {
                context.fixed = Self::values_before(&actions, position);
                self.choices(action.target, variant, &context, 0, &mut parts);
            }
        }
        let mut seen = std::collections::HashSet::new();
        parts.retain(|part| seen.insert(part.clone()));
        parts.join("; ")
    }

    /// Appends the choices a variant makes under a node, following the planner's picks.
    fn choices(&self, id: u32, variant: usize, context: &Context, depth: usize, out: &mut Vec<String>) {
        if depth > MAX_DEPTH {
            return;
        }
        let shared = |child: u32| {
            let count = self.node_variants(child, &context.fixed, depth + 1);
            if variant < count {
                variant
            } else {
                0
            }
        };
        match self.object(id) {
            Some(Object::RandomSequence(node)) if !node.continuous && node.playlist.len() > 1 => {
                let (child, inner) = self.pick(node.playlist.iter().map(|(child, _)| *child), variant, context, depth);
                if let Some(child) = child {
                    out.push(format!("{} {id}: {child}", if node.mode == 1 { "sequence" } else { "random" }));
                    self.choices(child, inner, context, depth + 1, out);
                }
            }
            Some(Object::RandomSequence(node)) => {
                for (child, _) in &node.playlist {
                    self.choices(*child, shared(*child), context, depth + 1, out);
                }
            }
            Some(Object::Switch(node)) => {
                let branches = self.switch_branches(node.group, node.default, &node.switches, context);
                let (chosen, inner) = self.pick_branch(&branches, variant, context, depth);
                if let Some(ids) = chosen {
                    if let Some((value, _)) = branches.iter().find(|(_, candidate)| std::ptr::eq(*candidate, ids)) {
                        out.push(format!("{} {} = {value}", if node.group_type == 1 { "state" } else { "switch" }, node.group));
                    }
                    for child in ids {
                        let count = self.node_variants(*child, &context.fixed, depth + 1);
                        self.choices(*child, if inner < count { inner } else { 0 }, context, depth + 1, out);
                    }
                }
            }
            Some(Object::Layer { children, .. }) => {
                for child in children {
                    self.choices(*child, shared(*child), context, depth + 1, out);
                }
            }
            Some(Object::MusicSwitch(node)) => {
                let mut ordered: Vec<(u32, u32)> = node.assocs.clone();
                if let Some(value) = context.fixed.get(&node.group) {
                    ordered.retain(|(key, _)| key == value);
                } else {
                    ordered.retain(|(_, child)| self.plays(*child));
                    ordered.sort_by_key(|(key, _)| *key != node.default);
                }
                let (child, inner) = self.pick(ordered.iter().map(|(_, child)| *child), variant, context, depth);
                if let Some(child) = child {
                    if let Some((value, _)) = ordered.iter().find(|(_, candidate)| *candidate == child) {
                        out.push(format!("{} {} = {value}", if node.group_type == 1 { "state" } else { "switch" }, node.group));
                    }
                    self.choices(child, inner, context, depth + 1, out);
                }
            }
            Some(Object::Playlist(node)) => {
                // a step group starts where the game's previous call left it
                for item in node.items.iter().filter(|item| matches!(item.mode, 1 | 3) && item.children > 1) {
                    let first = if variant < item.children as usize { variant } else { 0 };
                    out.push(format!("playlist {id}: step group {} from child {}", item.id, first + 1));
                }
                for item in node.items.iter().filter(|item| item.segment != 0) {
                    self.choices(item.segment, shared(item.segment), context, depth + 1, out);
                }
            }
            Some(Object::Segment(node)) => {
                for child in &node.music.children {
                    self.choices(*child, shared(*child), context, depth + 1, out);
                }
            }
            Some(Object::Track(node)) if node.mode != 0 && node.subtracks > 1 => {
                out.push(format!("track {id}: sub-track {}", if variant < node.subtracks as usize { variant } else { 0 } + 1));
            }
            _ => {}
        }
    }

    /// Returns whether an event runs a Play action.
    pub fn plays_anything(&self, event: u32) -> bool {
        self.actions(event).iter().any(|action| action.class() == crate::wwise::bank::ACTION_PLAY)
    }

    /// Returns the number of variants of an event.
    pub fn variants(&self, event: u32) -> usize {
        let actions = self.actions(event);
        actions
            .iter()
            .enumerate()
            .filter(|(_, action)| action.class() == crate::wwise::bank::ACTION_PLAY)
            .map(|(position, action)| self.node_variants(action.target, &Self::values_before(&actions, position), 0))
            .max()
            .unwrap_or(1)
            .max(1)
    }

    /// Plans one variant of an event, asking info for the length of each media file.
    pub fn plan(&self, event: u32, variant: usize, info: &mut dyn FnMut(&MediaRef) -> Result<MediaInfo, Error>) -> Result<Plan, Error> {
        let actions = self.actions(event);
        if !actions.iter().any(|action| action.class() == crate::wwise::bank::ACTION_PLAY) {
            return Err(Error::Text("event plays nothing".into()));
        }
        let mut horizon = 0.0;
        // endless parts are planned up to the end of the loop, found by a first pass
        for _ in 0..3 {
            let mut context = Context { fixed: HashMap::new(), voices: Vec::new(), horizon, info: &mut *info };
            let mut end: f64 = 0.0;
            let mut cycles: Vec<(f64, f64)> = Vec::new();
            for (position, action) in actions.iter().enumerate() {
                if action.class() != crate::wwise::bank::ACTION_PLAY {
                    continue;
                }
                if self.object(action.target).is_none() {
                    return Err(Error::Text(format!("event plays object {} missing from every bank", action.target)));
                }
                let at = action_delay(action);
                context.fixed = Self::values_before(&actions, position);
                let first_voice = context.voices.len();
                let span = self.node(action.target, variant, at, &mut context, 0)?;
                // the action fades its voices in from silence over whole frames, a quarter of its time in frames
                let time = f64::from(action.props.integer(prop::TRANSITION).unwrap_or(0))
                    + action.ranges.integer(prop::TRANSITION).map_or(0.0, |(low, high)| middle(f64::from(low), f64::from(high)));
                if time > 0.0 {
                    let curve = match action.params {
                        ActionParams::Play { curve, .. } => u32::from(curve & 0x1F),
                        _ => 4,
                    };
                    let length = (time / 4.0).ceil() * FRAME_MS;
                    for voice in &mut context.voices[first_voice..] {
                        voice.envelopes.push(fade(at, length, 0.0, 1.0, curve));
                    }
                }
                if let Some(cycle) = span.cycle {
                    cycles.push(cycle);
                } else {
                    end = later(end, span.end);
                }
            }
            // the longest loop decides where the output loops
            let longest = cycles.iter().copied().fold(None, |best: Option<(f64, f64)>, cycle| match best {
                Some(best) if best.1 >= cycle.1 => Some(best),
                _ => Some(cycle),
            });
            let (length, loop_region) = match longest {
                Some((start, period)) => {
                    let mut start = later(start, cycles.iter().map(|cycle| cycle.0).fold(0.0, later));
                    // the loop starts one cycle earlier when that cycle already repeats exactly
                    if start - period >= 0.0 && context.horizon >= start + period && periodic(&context.voices, start - period, period) {
                        start -= period;
                    }
                    (later(start + period, end), Some((start, start + period)))
                }
                None => (end, None),
            };
            if loop_region.is_none() || length <= horizon {
                let mut voices = context.voices;
                voices.sort_by(|a, b| a.from.total_cmp(&b.from));
                return Ok(Plan { voices, length, loop_region });
            }
            horizon = length;
        }
        Err(Error::Text("event loop did not settle".into()))
    }

    /// Plans a node starting at a time and returns its span.
    fn node(&self, id: u32, variant: usize, at: f64, context: &mut Context, depth: usize) -> Result<Span, Error> {
        if depth > MAX_DEPTH {
            return Err(Error::Text("Wwise node chain too deep".into()));
        }
        let Some(object) = self.object(id) else { return Ok(Span::ends(at)) };
        match object {
            Object::Sound { source, base } => self.sound(id, source, base.props.integer(prop::LOOP), at, context),
            Object::RandomSequence(node) if !node.continuous => {
                let (child, inner) = self.pick(node.playlist.iter().map(|(child, _)| *child), variant, context, depth);
                match child {
                    Some(child) => self.node(child, inner, at, context, depth + 1),
                    None => Ok(Span::ends(at)),
                }
            }
            Object::RandomSequence(node) => self.continuous(node, variant, at, context, depth),
            Object::Switch(node) => {
                let branches: Vec<(u32, &Vec<u32>)> = self.switch_branches(node.group, node.default, &node.switches, context);
                let (branch, inner) = self.pick_branch(&branches, variant, context, depth);
                let Some(ids) = branch else { return Ok(Span::ends(at)) };
                self.together(ids.iter().copied(), inner, at, context, depth)
            }
            Object::Layer { children, .. } => self.together(children.iter().copied(), variant, at, context, depth),
            Object::ActorMixer { .. } => Ok(Span::ends(at)),
            Object::Segment(_) => self.segment_alone(id, variant, at, context, depth),
            Object::Track(_) => self.track(id, variant, at, (0.0, f64::INFINITY), context),
            Object::MusicSwitch(node) => {
                let mut ordered: Vec<(u32, u32)> = node.assocs.clone();
                if let Some(value) = context.fixed.get(&node.group) {
                    ordered.retain(|(key, _)| key == value);
                } else {
                    // the default value comes first, so the first variant is what plays when the game sets nothing
                    ordered.retain(|(_, child)| self.plays(*child));
                    ordered.sort_by_key(|(key, _)| *key != node.default);
                }
                let (child, inner) = self.pick(ordered.iter().map(|(_, child)| *child), variant, context, depth);
                match child {
                    Some(child) => self.node(child, inner, at, context, depth + 1),
                    None => Ok(Span::ends(at)),
                }
            }
            Object::Playlist(_) => self.playlist(id, variant, at, context, depth),
            _ => Ok(Span::ends(at)),
        }
    }

    /// Returns the branches of a switch, only the value the event sets when it sets one, the default first otherwise.
    fn switch_branches<'b>(&self, group: u32, default: u32, switches: &'b [(u32, Vec<u32>)], context: &Context) -> Vec<(u32, &'b Vec<u32>)> {
        let mut out: Vec<(u32, &Vec<u32>)> = switches.iter().map(|(key, ids)| (*key, ids)).collect();
        match context.fixed.get(&group) {
            Some(value) => out.retain(|(key, _)| key == value),
            None => {
                out.retain(|(_, ids)| ids.iter().any(|id| self.plays(*id)));
                out.sort_by_key(|(key, _)| *key != default);
            }
        }
        out
    }

    /// Picks the child a variant index falls in, the index counted through each child's own variants.
    fn pick(&self, children: impl Iterator<Item = u32>, variant: usize, context: &Context, depth: usize) -> (Option<u32>, usize) {
        let children: Vec<u32> = children.collect();
        let total: usize = children.iter().map(|child| self.node_variants(*child, &context.fixed, depth + 1)).sum();
        let mut index = if variant < total { variant } else { 0 };
        for child in &children {
            let count = self.node_variants(*child, &context.fixed, depth + 1);
            if index < count {
                return (Some(*child), index);
            }
            index -= count;
        }
        (children.first().copied(), 0)
    }

    /// Picks the switch branch a variant index falls in.
    fn pick_branch<'b>(&self, branches: &[(u32, &'b Vec<u32>)], variant: usize, context: &Context, depth: usize) -> (Option<&'b Vec<u32>>, usize) {
        let counts: Vec<usize> = branches
            .iter()
            .map(|(_, ids)| ids.iter().map(|child| self.node_variants(*child, &context.fixed, depth + 1)).max().unwrap_or(1).max(1))
            .collect();
        let total: usize = counts.iter().sum();
        let mut index = if variant < total { variant } else { 0 };
        for ((_, ids), count) in branches.iter().zip(counts) {
            if index < count {
                return (Some(*ids), index);
            }
            index -= count;
        }
        (branches.first().map(|(_, ids)| *ids), 0)
    }

    /// Plans children that start together and returns the latest span.
    fn together(&self, children: impl Iterator<Item = u32>, variant: usize, at: f64, context: &mut Context, depth: usize) -> Result<Span, Error> {
        let mut end = at;
        let mut cycle: Option<(f64, f64)> = None;
        for child in children {
            let count = self.node_variants(child, &context.fixed, depth + 1);
            let span = self.node(child, if variant < count { variant } else { 0 }, at, context, depth + 1)?;
            match span.cycle {
                Some(found) if cycle.is_none_or(|best| found.1 > best.1) => cycle = Some(found),
                Some(_) => {}
                None => end = later(end, span.end),
            }
        }
        Ok(match cycle {
            Some((start, period)) => Span::repeats(start, period),
            None => Span::ends(end),
        })
    }

    /// Plans a sound played a number of times, endless for 0.
    fn sound(&self, id: u32, source: &Source, loop_count: Option<i32>, at: f64, context: &mut Context) -> Result<Span, Error> {
        let plays = loop_count.unwrap_or(1);
        if source.plugin == PLUGIN_TONE {
            // the tone generator makes every pass itself, so its voice plays the made signal once, or repeats one pass forever
            let media = MediaRef::Tone { settings: source.source, plays: plays.max(0) as u32 };
            return self.voice(id, media, if plays <= 0 { 0 } else { 1 }, at, context);
        }
        if source.is_generator() {
            if source.plugin != PLUGIN_SILENCE {
                return Err(Error::Text(format!("sound {id} uses an unknown source plugin {:#010x}", source.plugin)));
            }
            // the silence source reads its duration in seconds with a random range from the settings object of its source id
            let (duration, low, high) = match self.object(source.source) {
                Some(Object::Effect { params, .. }) if params.len() >= 12 => {
                    let value = |at: usize| f64::from(f32::from_le_bytes([params[at], params[at + 1], params[at + 2], params[at + 3]]));
                    (value(0), value(4), value(8))
                }
                _ => (1.0, 0.0, 0.0),
            };
            let length = ((duration + middle(low, high)) * 1000.0).max(MIN_SILENCE);
            return Ok(if plays <= 0 { Span::repeats(at, length) } else { Span::ends(at + length * f64::from(plays)) });
        }
        let Some(media) = self.media_of(source) else {
            return Err(Error::Text(format!("media {} of sound {id} missing", source.file)));
        };
        self.voice(id, media, plays, at, context)
    }

    /// Plans the voice of a sound playing a media file a number of times, endless for 0.
    fn voice(&self, id: u32, media: MediaRef, plays: i32, at: f64, context: &mut Context) -> Result<Span, Error> {
        let info = (context.info)(&media)?;
        let cents = self.summed(id, prop::PITCH);
        let length = info.millis() / 2f64.powf(cents / 1200.0);
        let to = if plays <= 0 { f64::INFINITY } else { at + length * f64::from(plays) };
        context.voices.push(Voice {
            media,
            origin: at,
            from: at,
            to,
            volume: self.summed(id, prop::VOLUME),
            cents,
            pan: self.nearest(id, prop::PAN_LR),
            pan_front: self.nearest(id, prop::PAN_FR),
            panner: self.panner(id),
            lpf: self.summed(id, prop::LPF),
            envelopes: Vec::new(),
        });
        Ok(if plays <= 0 { Span::repeats(at, length) } else { Span::ends(to) })
    }

    /// Plans a continuous random or sequence container: its playlist in order, looped.
    fn continuous(
        &self,
        node: &crate::wwise::bank::RandomSequence,
        variant: usize,
        at: f64,
        context: &mut Context,
        depth: usize,
    ) -> Result<Span, Error> {
        let mut order: Vec<u32> = node.playlist.iter().map(|(child, _)| *child).collect();
        if node.restart_backward && order.len() > 2 {
            let back: Vec<u32> = order[1..order.len() - 1].iter().rev().copied().collect();
            order.extend(back);
        }
        if order.is_empty() {
            return Ok(Span::ends(at));
        }
        let (time, low, high) = node.transition;
        let transition = (f64::from(time) + middle(f64::from(low), f64::from(high))).max(0.0);
        let power = node.transition_mode == 2;
        let endless = node.loop_count == 0;
        let passes = if endless { usize::MAX } else { usize::from(node.loop_count) };
        let mut start = at;
        let mut first_cycle: Option<f64> = None;
        let mut pending_in: Option<(f64, f64)> = None;
        let mut pass = 0;
        while pass < passes {
            if endless {
                if pass == 1 {
                    first_cycle = Some(start - at);
                }
                if pass >= 2 && start > context.horizon {
                    break;
                }
            }
            for child in &order {
                let count = self.node_variants(*child, &context.fixed, depth + 1);
                let begin = start;
                let first_voice = context.voices.len();
                let span = self.node(*child, if variant < count { variant } else { 0 }, begin, context, depth + 1)?;
                if span.cycle.is_some() {
                    // an endless child traps the container on it
                    return Ok(span);
                }
                if let Some((fade_start, length)) = pending_in.take() {
                    for voice in &mut context.voices[first_voice..] {
                        voice.envelopes.push(fade(fade_start, length, 0.0, 1.0, if power { 1 } else { 4 }));
                    }
                }
                start = match node.transition_mode {
                    3 => span.end + transition,
                    1 | 2 => {
                        // a crossfade takes at most half the element, and none under the shortest the engine makes
                        let length = transition.min((span.end - begin) / 2.0);
                        if length < MIN_CROSSFADE {
                            span.end
                        } else {
                            for voice in &mut context.voices[first_voice..] {
                                voice.envelopes.push(fade(span.end - length, length, 1.0, 0.0, if power { 7 } else { 4 }));
                            }
                            pending_in = Some((span.end - length, length));
                            span.end - length
                        }
                    }
                    // trigger rate: each child starts a fixed time after the previous one, one frame at least
                    5 => begin + transition.max(FRAME_MS),
                    _ => span.end,
                };
            }
            pass += 1;
        }
        Ok(match (endless, first_cycle) {
            (true, Some(period)) if period > 0.0 => Span::repeats(at + period, period),
            (true, _) => Span::ends(start),
            _ => Span::ends(start),
        })
    }

    /// Plans a segment played alone, from its start to its end.
    fn segment_alone(&self, id: u32, variant: usize, at: f64, context: &mut Context, depth: usize) -> Result<Span, Error> {
        let Some(Object::Segment(segment)) = self.object(id) else { return Ok(Span::ends(at)) };
        self.segment_part(id, variant, at, (0.0, segment.duration), context, depth)?;
        Ok(Span::ends(at + segment.duration))
    }

    /// Plans the part of a segment between two segment times, the segment's start placed at a time.
    fn segment_part(&self, id: u32, variant: usize, origin: f64, part: (f64, f64), context: &mut Context, depth: usize) -> Result<(), Error> {
        let Some(Object::Segment(segment)) = self.object(id) else { return Ok(()) };
        for track in &segment.music.children {
            let count = self.node_variants(*track, &context.fixed, depth + 1);
            self.track(*track, if variant < count { variant } else { 0 }, origin, (origin + part.0, origin + part.1), context)?;
        }
        Ok(())
    }

    /// Plans the clips of a track placed in a segment starting at a time, heard within a window.
    fn track(&self, id: u32, variant: usize, origin: f64, window: (f64, f64), context: &mut Context) -> Result<Span, Error> {
        let Some(Object::Track(track)) = self.object(id) else { return Ok(Span::ends(origin)) };
        let subtrack = if track.mode == 0 { None } else { Some(if variant < track.subtracks as usize { variant as u32 } else { 0 }) };
        let volume = self.summed(id, prop::VOLUME);
        let cents = self.summed(id, prop::PITCH);
        let pan = self.nearest(id, prop::PAN_LR);
        let pan_front = self.nearest(id, prop::PAN_FR);
        let panner = self.panner(id);
        let lpf = self.summed(id, prop::LPF);
        let mut end = origin;
        for (index, clip) in track.clips.iter().enumerate() {
            if subtrack.is_some_and(|wanted| clip.subtrack != wanted) {
                continue;
            }
            let Some(source) = track.sources.iter().find(|source| source.source == clip.source) else { continue };
            let Some(media) = self.media_of(source) else {
                return Err(Error::Text(format!("media {} of track {id} missing", source.file)));
            };
            let start = origin + clip.play_at;
            let from = later(start + clip.begin_trim, window.0);
            let to = (start + clip.duration + clip.end_trim).min(window.1);
            if to <= from {
                continue;
            }
            // automation times count from the clip's start, a volume curve holding a gain offset around 1
            let clip_start = start + clip.begin_trim;
            let envelopes = track
                .automations
                .iter()
                .filter(|automation| automation.clip as usize == index && automation.kind != 1 && !automation.points.is_empty())
                .map(|automation| Envelope {
                    points: automation
                        .points
                        .iter()
                        .map(|point| {
                            let gain = if automation.kind == 0 { f64::from(point.to) + 1.0 } else { f64::from(point.to) };
                            (clip_start + f64::from(point.from), gain, point.interp)
                        })
                        .collect(),
                    held: false,
                })
                .collect();
            context.voices.push(Voice { media, origin: start, from, to, volume, cents, pan, pan_front, panner, lpf, envelopes });
            end = later(end, to);
        }
        Ok(Span::ends(end))
    }

    /// Returns whether a rule's node id names a node: any, the node itself or one of its parents.
    fn names(&self, wanted: u32, node: u32) -> bool {
        if wanted == ANY || wanted == node {
            return true;
        }
        let mut current = node;
        for _ in 0..MAX_DEPTH {
            let Some(base) = self.object(current).and_then(Object::base) else { return false };
            if base.parent == 0 {
                return false;
            }
            if base.parent == wanted {
                return true;
            }
            current = base.parent;
        }
        false
    }

    /// Returns the rule used between two segments: the last rule naming both, the first rule when none does.
    fn rule<'b>(&self, rules: &'b [TransitionRule], source: u32, destination: u32) -> Option<&'b TransitionRule> {
        rules.iter().rev().find(|rule| self.names(rule.source, source) && self.names(rule.destination, destination)).or(rules.first())
    }

    /// Plans part of a segment and fades the voices it adds.
    #[allow(clippy::too_many_arguments)]
    fn faded_part(
        &self,
        id: u32,
        variant: usize,
        origin: f64,
        part: (f64, f64),
        fades: &[Envelope],
        context: &mut Context,
        depth: usize,
    ) -> Result<(), Error> {
        let first_voice = context.voices.len();
        let count = self.node_variants(id, &context.fixed, depth + 1);
        self.segment_part(id, if variant < count { variant } else { 0 }, origin, part, context, depth)?;
        for voice in &mut context.voices[first_voice..] {
            voice.envelopes.extend(fades.iter().cloned());
        }
        Ok(())
    }

    /// Ends a playing segment at a transition: its fade out, or its part after the exit when the rule keeps it sounding.
    #[allow(clippy::too_many_arguments)]
    fn leave(
        &self,
        id: u32,
        variant: usize,
        origin: f64,
        exit: f64,
        first_voice: usize,
        fade_out: Fade,
        post_exit: bool,
        context: &mut Context,
        depth: usize,
    ) -> Result<(), Error> {
        let Some(Object::Segment(segment)) = self.object(id) else { return Ok(()) };
        if fade_out.time > 0 {
            // the fade out starts its time before the exit, moved later by its offset, never before the segment starts
            let length = f64::from(fade_out.time);
            let start = later(origin, origin + exit - length + f64::from(fade_out.offset));
            let envelope = fade(start, length, 1.0, 0.0, fade_out.curve);
            for voice in &mut context.voices[first_voice..] {
                voice.envelopes.push(envelope.clone());
            }
            let end = (start + length - origin).min(segment.duration);
            if end > exit {
                self.faded_part(id, variant, origin, (exit, end), &[envelope], context, depth)?;
            }
            for voice in &mut context.voices[first_voice..] {
                voice.to = voice.to.min(start + length);
            }
        } else if post_exit {
            self.faded_part(id, variant, origin, (exit, segment.duration), &[], context, depth)?;
        }
        Ok(())
    }

    /// Plans a music playlist: its segments chained exit to entry, loops followed.
    fn playlist(&self, id: u32, variant: usize, at: f64, context: &mut Context, depth: usize) -> Result<Span, Error> {
        let Some(Object::Playlist(list)) = self.object(id) else { return Ok(Span::ends(at)) };
        let mut sequence: Vec<u32> = Vec::new();
        let mut cycle_index: Option<usize> = None;
        let limit = 4096;
        Self::walk(&list.items, 0, &mut sequence, &mut cycle_index, limit, variant);
        if sequence.is_empty() {
            return Ok(Span::ends(at));
        }
        // an endless item repeats its part of the sequence, laid out until the horizon
        let mut time = at;
        // the segment playing: id, origin, exit and its first voice
        let mut previous: Option<(u32, f64, f64, usize)> = None;
        let mut first_pass_start: Option<f64> = None;
        let mut period: Option<f64> = None;
        let mut position = 0usize;
        let mut laps = 0usize;
        loop {
            if position == sequence.len() {
                let Some(back) = cycle_index else { break };
                laps += 1;
                if laps == 1 {
                    period = first_pass_start.map(|start| time - start);
                }
                if laps >= 2 && time > context.horizon {
                    break;
                }
                position = back;
            }
            let segment_id = sequence[position];
            if cycle_index == Some(position) && first_pass_start.is_none() {
                first_pass_start = Some(time);
            }
            let Some(Object::Segment(segment)) = self.object(segment_id) else {
                position += 1;
                continue;
            };
            let marker = |wanted: u32, fallback: f64| segment.markers.iter().find(|(id, _)| *id == wanted).map_or(fallback, |(_, at)| *at);
            let entry = marker(ENTRY_MARKER, 0.0);
            let exit = marker(EXIT_MARKER, segment.duration);
            let rule = previous.and_then(|(source, _, _, _)| self.rule(&list.trans.rules, source, segment_id)).cloned();
            let pre_entry = previous.is_none() || rule.as_ref().is_some_and(|rule| rule.play_pre_entry);
            let mut fade_in: Vec<Envelope> = Vec::new();
            if let (Some((source, source_origin, source_exit, first_voice)), Some(rule)) = (previous, rule.as_ref()) {
                // the source sounds past its exit only without a fade out
                let post_exit = rule.play_post_exit && rule.source_fade.time <= 0;
                self.leave(source, variant, source_origin, source_exit, first_voice, rule.source_fade, post_exit, context, depth)?;
                if rule.use_segment {
                    if let Some(Object::Segment(bridge)) = self.object(rule.segment) {
                        // a transition segment plays from the source's exit to its own exit, with its own fades
                        let bridge_marker =
                            |wanted: u32, fallback: f64| bridge.markers.iter().find(|(id, _)| *id == wanted).map_or(fallback, |(_, at)| *at);
                        let (bridge_entry, bridge_exit) = (bridge_marker(ENTRY_MARKER, 0.0), bridge_marker(EXIT_MARKER, bridge.duration));
                        let bridge_origin = time - bridge_entry;
                        let mut fades = Vec::new();
                        if rule.segment_fade_in.time > 0 {
                            let start = time + f64::from(rule.segment_fade_in.offset);
                            fades.push(fade(start, f64::from(rule.segment_fade_in.time), 0.0, 1.0, rule.segment_fade_in.curve));
                        }
                        let bridge_voice = context.voices.len();
                        let bridge_start = if rule.segment_pre_entry { 0.0 } else { bridge_entry };
                        self.faded_part(rule.segment, variant, bridge_origin, (bridge_start, bridge_exit), &fades, context, depth)?;
                        let post = rule.segment_post_exit && rule.segment_fade_out.time <= 0;
                        self.leave(rule.segment, variant, bridge_origin, bridge_exit, bridge_voice, rule.segment_fade_out, post, context, depth)?;
                        time = bridge_origin + bridge_exit;
                    }
                }
                if rule.destination_fade.time > 0 {
                    let start = time + f64::from(rule.destination_fade.offset);
                    fade_in.push(fade(start, f64::from(rule.destination_fade.time), 0.0, 1.0, rule.destination_fade.curve));
                }
            }
            let origin = time - entry;
            let start_part = if pre_entry { 0.0 } else { entry };
            let first_voice = context.voices.len();
            self.faded_part(segment_id, variant, origin, (start_part, exit), &fade_in, context, depth)?;
            previous = Some((segment_id, origin, exit, first_voice));
            time = origin + exit;
            position += 1;
        }
        if let (Some(start), Some(period)) = (first_pass_start, period) {
            if period > 0.0 {
                return Ok(Span::repeats(start + period, period));
            }
        }
        if let Some((source, origin, exit, _)) = previous {
            if let Some(Object::Segment(old)) = self.object(source) {
                let count = self.node_variants(source, &context.fixed, depth + 1);
                self.segment_part(source, if variant < count { variant } else { 0 }, origin, (exit, old.duration), context, depth)?;
                return Ok(Span::ends(origin + old.duration));
            }
        }
        Ok(Span::ends(time))
    }

    /// Lays out the segments of a playlist item and its children, each step group starting at the variant's child, marking where an endless item starts.
    fn walk(items: &[PlaylistItem], index: usize, out: &mut Vec<u32>, cycle: &mut Option<usize>, limit: usize, variant: usize) -> usize {
        let Some(item) = items.get(index) else { return index + 1 };
        let start = out.len();
        let mut next = index + 1;
        let mut child_starts = Vec::new();
        for _ in 0..item.children {
            child_starts.push(next);
            next = Self::subtree_end(items, next);
        }
        let mut body: Vec<u32> = Vec::new();
        let mut inner_cycle: Option<usize> = None;
        if item.children == 0 {
            if item.segment != 0 {
                body.push(item.segment);
            }
        } else {
            let picks: Vec<usize> = match item.mode {
                // step modes play one child per pass of the group, an endless group turning through all of them
                1 | 3 => {
                    let passes = if item.loop_count <= 0 { child_starts.len() } else { item.loop_count as usize };
                    let first = if variant < child_starts.len() { variant } else { 0 };
                    (0..passes).map(|pass| child_starts[(first + pass) % child_starts.len()]).collect()
                }
                _ => child_starts.clone(),
            };
            for child in picks {
                let mut child_out = Vec::new();
                let mut child_cycle = None;
                Self::walk(items, child, &mut child_out, &mut child_cycle, limit, variant);
                if let Some(at) = child_cycle {
                    inner_cycle = Some(body.len() + at);
                    body.extend(child_out);
                    break;
                }
                body.extend(child_out);
            }
        }
        let step = matches!(item.mode, 1 | 3) && item.children > 0;
        if inner_cycle.is_none() && item.loop_count <= 0 && !body.is_empty() {
            *cycle = Some(start);
            out.extend(body);
        } else {
            let repeats = if step || inner_cycle.is_some() { 1 } else { item.loop_count.max(1) as usize };
            for lap in 0..repeats {
                if out.len() + body.len() > limit {
                    break;
                }
                if lap == 0 {
                    if let Some(at) = inner_cycle {
                        *cycle = Some(start + at);
                    }
                }
                out.extend(body.iter().copied());
            }
        }
        next
    }

    /// Returns the index after a playlist item and all its descendants.
    fn subtree_end(items: &[PlaylistItem], index: usize) -> usize {
        let Some(item) = items.get(index) else { return index + 1 };
        let mut next = index + 1;
        for _ in 0..item.children {
            next = Self::subtree_end(items, next);
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wwise::bank::{Media, NodeBase, Props};

    /// Returns a project of one bank whose event plays a sound held in the bank, looping endlessly when asked.
    fn project(endless: bool) -> Project {
        let mut props = Props::default();
        if endless {
            props.values.push((prop::LOOP, 0i32.to_le_bytes()));
        }
        props.values.push((prop::VOLUME, (-6.0f32).to_le_bytes()));
        let source = Source { plugin: 0x0005_0001, stream_type: 0, source: 7, file: 1, in_memory: Some((0, 4)), bits: 0, params: Vec::new() };
        let sound = Object::Sound { source, base: NodeBase { props, ..NodeBase::default() } };
        let mut play = Props::default();
        play.values.push((prop::DELAY, 100i32.to_le_bytes()));
        let action = Object::Action(Action {
            kind: 0x0403,
            target: 3,
            is_bus: false,
            props: play,
            ranges: Default::default(),
            params: ActionParams::Play { curve: 4, bank: 1 },
        });
        let bank = Bank {
            id: 1,
            media: vec![Media { id: 7, offset: 0, size: 4 }],
            objects: vec![(2, 3, sound), (3, 2, action), (4, 1, Object::Event(vec![2]))],
            settings: None,
        };
        Project::new(vec![bank], &[])
    }

    /// Returns one second of media at 1000 Hz for any file.
    fn second(_: &MediaRef) -> Result<MediaInfo, Error> {
        Ok(MediaInfo { samples: 1000, rate: 1000 })
    }

    #[test]
    fn an_event_plays_its_sound_after_the_action_delay() {
        let plan = project(false).plan(1, 0, &mut second).unwrap();
        assert_eq!(plan.voices.len(), 1);
        let voice = &plan.voices[0];
        assert_eq!((voice.from, voice.to, voice.volume), (100.0, 1100.0, -6.0));
        assert_eq!(voice.media, MediaRef::Bank { bank: 0, offset: 0, size: 4 });
        assert_eq!((plan.length, plan.loop_region), (1100.0, None));
    }

    #[test]
    fn an_endless_sound_loops_over_its_whole_file() {
        let plan = project(true).plan(1, 0, &mut second).unwrap();
        assert_eq!(plan.loop_region, Some((100.0, 1100.0)));
        assert_eq!(plan.length, 1100.0);
        assert!(plan.voices[0].to.is_infinite());
    }

    #[test]
    fn a_play_fade_rises_from_silence_over_a_quarter_of_its_time_in_frames() {
        let mut banks = project(false).banks;
        if let (_, _, Object::Action(action)) = &mut banks[0].objects[1] {
            action.props.values.push((prop::TRANSITION, 41i32.to_le_bytes()));
        }
        let plan = Project::new(banks, &[]).plan(1, 0, &mut second).unwrap();
        let envelope = &plan.voices[0].envelopes[0];
        assert!(envelope.held);
        assert_eq!(envelope.points[0].0, 100.0);
        assert_eq!((envelope.points[0].1, envelope.points[1].1), (0.0, 1.0));
        assert!((envelope.points[1].0 - (100.0 + 11.0 * FRAME_MS)).abs() < 1e-9);
    }

    #[test]
    fn a_state_set_after_a_play_does_not_change_it() {
        let set = |delay: i32| {
            let mut props = Props::default();
            props.values.push((prop::DELAY, delay.to_le_bytes()));
            Action { kind: 0x1204, target: 0, is_bus: false, props, ranges: Default::default(), params: ActionParams::Set { group: 9, value: 5 } }
        };
        let mut play_props = Props::default();
        play_props.values.push((prop::DELAY, 100i32.to_le_bytes()));
        let play = Action {
            kind: 0x0403,
            target: 3,
            is_bus: false,
            props: play_props,
            ranges: Default::default(),
            params: ActionParams::Play { curve: 4, bank: 1 },
        };
        let (early, late, same_after) = (set(0), set(200), set(100));
        assert_eq!(Project::values_before(&[&early, &play], 1).get(&9), Some(&5));
        assert_eq!(Project::values_before(&[&late, &play], 1).get(&9), None);
        assert_eq!(Project::values_before(&[&play, &same_after], 0).get(&9), None);
    }

    /// Returns a transition rule between two node ids with no fade.
    fn rule_between(source: u32, destination: u32) -> TransitionRule {
        TransitionRule {
            source,
            destination,
            source_fade: Fade::default(),
            sync: 0,
            source_marker: 0,
            play_post_exit: false,
            destination_fade: Fade::default(),
            destination_marker: 0,
            jump_to: 0,
            entry_type: 0,
            play_pre_entry: false,
            use_segment: false,
            segment: 0,
            segment_fade_in: Fade::default(),
            segment_fade_out: Fade::default(),
            segment_pre_entry: false,
            segment_post_exit: false,
        }
    }

    #[test]
    fn the_last_rule_naming_both_nodes_or_a_parent_wins() {
        // the sound 3 has the actor-mixer 8 as parent
        let mut banks = project(false).banks;
        if let (_, _, Object::Sound { base, .. }) = &mut banks[0].objects[0] {
            base.parent = 8;
        }
        banks[0].objects.push((7, 8, Object::ActorMixer { base: NodeBase::default(), children: vec![3] }));
        let project = Project::new(banks, &[]);
        let rules = vec![rule_between(ANY, ANY), rule_between(8, ANY), rule_between(4, ANY)];
        assert_eq!(project.rule(&rules, 3, 1).map(|rule| rule.source), Some(8));
        assert_eq!(project.rule(&rules, 5, 1).map(|rule| rule.source), Some(ANY));
        let strict = vec![rule_between(4, 4), rule_between(6, 6)];
        assert_eq!(project.rule(&strict, 3, 1).map(|rule| rule.source), Some(4));
    }

    #[test]
    fn a_silence_source_lasts_the_time_its_settings_give() {
        let mut banks = project(false).banks;
        if let (_, _, Object::Sound { source, .. }) = &mut banks[0].objects[0] {
            source.plugin = PLUGIN_SILENCE;
            source.source = 20;
        }
        let params = [0.5f32, -0.25, 0.25].iter().flat_map(|value| value.to_le_bytes()).collect();
        banks[0].objects.push((19, 20, Object::Effect { plugin: PLUGIN_SILENCE, params }));
        let plan = Project::new(banks, &[]).plan(1, 0, &mut second).unwrap();
        assert!(plan.voices.is_empty());
        assert_eq!(plan.length, 600.0);
    }

    #[test]
    fn an_event_without_play_is_refused() {
        let mut banks = project(false).banks;
        banks[0].objects.retain(|(kind, _, _)| *kind != 3);
        assert!(Project::new(banks, &[]).plan(1, 0, &mut second).is_err());
    }
}
