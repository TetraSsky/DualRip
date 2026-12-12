//! Wwise soundbanks of bank version 72: sections, media index and the HIRC object hierarchy.

use crate::dse::Error;

/// Bank version the parser reads.
pub const VERSION: u32 = 72;

/// Reads little-endian values in order from a slice, failing past its end.
struct Reader<'a> {
    /// The bytes being read.
    data: &'a [u8],
    /// Offset of the next value.
    at: usize,
}

impl<'a> Reader<'a> {
    /// Returns a reader at the start of data.
    fn new(data: &'a [u8]) -> Reader<'a> {
        Reader { data, at: 0 }
    }

    /// Returns the next count bytes.
    fn bytes(&mut self, count: usize) -> Result<&'a [u8], Error> {
        let out = self.data.get(self.at..self.at + count).ok_or(Error::Truncated)?;
        self.at += count;
        Ok(out)
    }

    /// Skips count bytes.
    fn skip(&mut self, count: usize) -> Result<(), Error> {
        self.bytes(count).map(|_| ())
    }

    /// Returns the next four bytes.
    fn quad(&mut self) -> Result<[u8; 4], Error> {
        let bytes = self.bytes(4)?;
        Ok([bytes[0], bytes[1], bytes[2], bytes[3]])
    }

    /// Returns the next u8.
    fn u8(&mut self) -> Result<u8, Error> {
        Ok(self.bytes(1)?[0])
    }

    /// Returns the next s8.
    fn s8(&mut self) -> Result<i8, Error> {
        Ok(self.u8()? as i8)
    }

    /// Returns the next u16.
    fn u16(&mut self) -> Result<u16, Error> {
        let bytes = self.bytes(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    /// Returns the next s16.
    fn s16(&mut self) -> Result<i16, Error> {
        Ok(self.u16()? as i16)
    }

    /// Returns the next u32.
    fn u32(&mut self) -> Result<u32, Error> {
        Ok(u32::from_le_bytes(self.quad()?))
    }

    /// Returns the next u32 as a count.
    fn count(&mut self) -> Result<usize, Error> {
        Ok(self.u32()? as usize)
    }

    /// Returns the next s32.
    fn s32(&mut self) -> Result<i32, Error> {
        Ok(self.u32()? as i32)
    }

    /// Returns the next f32.
    fn f32(&mut self) -> Result<f32, Error> {
        Ok(f32::from_bits(self.u32()?))
    }

    /// Returns the next f64.
    fn f64(&mut self) -> Result<f64, Error> {
        let bytes = self.bytes(8)?;
        let mut raw = [0u8; 8];
        raw.copy_from_slice(bytes);
        Ok(f64::from_le_bytes(raw))
    }

    /// Returns count values read by one function.
    fn list<T>(&mut self, count: usize, mut read: impl FnMut(&mut Reader<'a>) -> Result<T, Error>) -> Result<Vec<T>, Error> {
        // a count can not exceed the bytes left, which bounds the allocation
        let mut out = Vec::with_capacity(count.min(self.data.len().saturating_sub(self.at)));
        for _ in 0..count {
            out.push(read(self)?);
        }
        Ok(out)
    }

    /// Skips count records of size bytes.
    fn skip_records(&mut self, count: usize, size: usize) -> Result<(), Error> {
        self.skip(count.checked_mul(size).ok_or(Error::Truncated)?)
    }
}

/// Property ids of bank version 72.
pub mod prop {
    /// Volume in dB.
    pub const VOLUME: u8 = 0x00;
    /// Low-frequency effect send in dB.
    pub const LFE: u8 = 0x01;
    /// Pitch in cents.
    pub const PITCH: u8 = 0x02;
    /// Low-pass filter amount from 0 to 100.
    pub const LPF: u8 = 0x03;
    /// Bus volume in dB.
    pub const BUS_VOLUME: u8 = 0x04;
    /// Loop count, 0 for endless.
    pub const LOOP: u8 = 0x07;
    /// Left-right pan from -100 to 100.
    pub const PAN_LR: u8 = 0x0B;
    /// Front-rear pan from -100 to 100.
    pub const PAN_FR: u8 = 0x0C;
    /// Share sent to the center speaker in percent.
    pub const CENTER: u8 = 0x0D;
    /// Delay of an action in milliseconds.
    pub const DELAY: u8 = 0x0E;
    /// Fade time of an action in milliseconds.
    pub const TRANSITION: u8 = 0x0F;
    /// Chance an action runs, in percent.
    pub const PROBABILITY: u8 = 0x10;
    /// Output bus volume in dB.
    pub const OUTPUT_BUS_VOLUME: u8 = 0x17;

    /// Returns whether a property holds an integer rather than a float.
    pub fn is_integer(id: u8) -> bool {
        matches!(id, 0x05 | 0x06 | LOOP | DELAY | TRANSITION | 0x11)
    }
}

/// A bundle of property values, each four bytes read as a float or an integer by its id.
#[derive(Debug, Clone, Default)]
pub struct Props {
    /// Property ids with their raw values.
    pub values: Vec<(u8, [u8; 4])>,
}

impl Props {
    /// Reads ids first, then their values.
    fn read(reader: &mut Reader) -> Result<Props, Error> {
        let count = usize::from(reader.u8()?);
        let ids = reader.list(count, Reader::u8)?;
        let values = ids.into_iter().map(|id| Ok((id, reader.quad()?))).collect::<Result<_, Error>>()?;
        Ok(Props { values })
    }

    /// Returns the raw value of a property.
    fn raw(&self, id: u8) -> Option<[u8; 4]> {
        self.values.iter().find(|(key, _)| *key == id).map(|(_, value)| *value)
    }

    /// Returns a float property.
    pub fn float(&self, id: u8) -> Option<f32> {
        self.raw(id).map(f32::from_le_bytes)
    }

    /// Returns an integer property.
    pub fn integer(&self, id: u8) -> Option<i32> {
        self.raw(id).map(i32::from_le_bytes)
    }
}

/// Random ranges added to properties, each a minimum and a maximum.
#[derive(Debug, Clone, Default)]
pub struct Ranges {
    /// Property ids with their raw minimum and maximum.
    pub values: Vec<(u8, [u8; 4], [u8; 4])>,
}

impl Ranges {
    /// Reads ids first, then their ranges.
    fn read(reader: &mut Reader) -> Result<Ranges, Error> {
        let count = usize::from(reader.u8()?);
        let ids = reader.list(count, Reader::u8)?;
        let values = ids.into_iter().map(|id| Ok((id, reader.quad()?, reader.quad()?))).collect::<Result<_, Error>>()?;
        Ok(Ranges { values })
    }

    /// Returns the raw range of a property.
    fn raw(&self, id: u8) -> Option<([u8; 4], [u8; 4])> {
        self.values.iter().find(|(key, _, _)| *key == id).map(|(_, low, high)| (*low, *high))
    }

    /// Returns the range of a float property.
    pub fn float(&self, id: u8) -> Option<(f32, f32)> {
        self.raw(id).map(|(low, high)| (f32::from_le_bytes(low), f32::from_le_bytes(high)))
    }

    /// Returns the range of an integer property.
    pub fn integer(&self, id: u8) -> Option<(i32, i32)> {
        self.raw(id).map(|(low, high)| (i32::from_le_bytes(low), i32::from_le_bytes(high)))
    }
}

/// One point of a curve: x, y and the interpolation to the next point.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GraphPoint {
    /// Abscissa.
    pub from: f32,
    /// Ordinate.
    pub to: f32,
    /// Interpolation toward the next point.
    pub interp: u32,
}

/// Reads count curve points.
fn graph(reader: &mut Reader, count: usize) -> Result<Vec<GraphPoint>, Error> {
    reader.list(count, |reader| Ok(GraphPoint { from: reader.f32()?, to: reader.f32()?, interp: reader.u32()? }))
}

/// A property driven by a game parameter through a curve.
#[derive(Debug, Clone)]
pub struct Rtpc {
    /// Game parameter id.
    pub parameter: u32,
    /// Driven property, an RTPC parameter id.
    pub target: u32,
    /// Curve id.
    pub curve: u32,
    /// Scaling of the curve's ordinate.
    pub scaling: u8,
    /// Curve points.
    pub points: Vec<GraphPoint>,
}

/// Reads a list of driven properties.
fn rtpcs(reader: &mut Reader) -> Result<Vec<Rtpc>, Error> {
    let count = usize::from(reader.u16()?);
    reader.list(count, |reader| {
        let parameter = reader.u32()?;
        let target = reader.u32()?;
        let curve = reader.u32()?;
        let scaling = reader.u8()?;
        let size = usize::from(reader.u16()?);
        Ok(Rtpc { parameter, target, curve, scaling, points: graph(reader, size)? })
    })
}

/// Stream type of media held in a bank.
pub const STREAM_BANK: u32 = 0;
/// Stream type of a streamed file.
pub const STREAM_FILE: u32 = 1;
/// Stream type of a streamed file whose start a bank holds.
pub const STREAM_PREFETCH: u32 = 2;

/// Where a sound's samples come from.
#[derive(Debug, Clone)]
pub struct Source {
    /// Codec or source plugin id.
    pub plugin: u32,
    /// Where the media lies, one of the stream types.
    pub stream_type: u32,
    /// Source id.
    pub source: u32,
    /// Media id in a bank index or file id in a package.
    pub file: u32,
    /// Offset and size of the media in memory, absent for a stream.
    pub in_memory: Option<(u32, u32)>,
    /// Flags of the source.
    pub bits: u8,
    /// Parameters of a source plugin.
    pub params: Vec<u8>,
}

impl Source {
    /// Reads a source.
    fn read(reader: &mut Reader) -> Result<Source, Error> {
        let plugin = reader.u32()?;
        let stream_type = reader.u32()?;
        let source = reader.u32()?;
        let file = reader.u32()?;
        let in_memory = if stream_type != STREAM_FILE { Some((reader.u32()?, reader.u32()?)) } else { None };
        let bits = reader.u8()?;
        let params = if matches!(plugin & 0x0F, 2 | 5) {
            let size = reader.count()?;
            reader.bytes(size)?.to_vec()
        } else {
            Vec::new()
        };
        Ok(Source { plugin, stream_type, source, file, in_memory, bits, params })
    }

    /// Returns whether the source is a plugin that makes its own signal rather than a codec.
    pub fn is_generator(&self) -> bool {
        self.plugin & 0x0F == 2
    }
}

/// Positioning of a node: 2D panning or 3D placement.
#[derive(Debug, Clone, Default)]
pub struct Positioning {
    /// Whether the node sets its own positioning rather than its parent's.
    pub override_parent: bool,
    /// Whether 3D positioning is on.
    pub three_d: bool,
    /// Whether the 2D panner is on.
    pub panner: bool,
    /// 3D type: 1 2D, 2 user-defined path, 3 game-defined.
    pub kind: u32,
    /// Attenuation id of a 3D node.
    pub attenuation: u32,
    /// Whether a 3D node is spatialized.
    pub spatialized: bool,
}

impl Positioning {
    /// Reads positioning, skipping the path of a user-defined 3D node.
    fn read(reader: &mut Reader) -> Result<Positioning, Error> {
        let mut out = Positioning { override_parent: reader.u8()? & 1 != 0, ..Positioning::default() };
        if !out.override_parent {
            return Ok(out);
        }
        out.three_d = reader.u8()? != 0;
        if !out.three_d {
            out.panner = reader.u8()? != 0;
            return Ok(out);
        }
        out.kind = reader.u32()?;
        out.attenuation = reader.u32()?;
        out.spatialized = reader.u8()? != 0;
        if out.kind == 3 {
            reader.u8()?;
        }
        if out.kind == 2 {
            // path mode, looping, transition time and orientation
            reader.skip(10)?;
            let vertices = reader.count()?;
            reader.skip_records(vertices, 16)?;
            let items = reader.count()?;
            reader.skip_records(items, 16)?;
        }
        Ok(out)
    }
}

/// Values a node takes in each state of one state group.
#[derive(Debug, Clone)]
pub struct StateGroup {
    /// State group id.
    pub group: u32,
    /// When a state change applies.
    pub sync: u8,
    /// State ids with the id of the State object holding their values.
    pub states: Vec<(u32, u32)>,
}

/// Reads the state groups of a node.
fn state_groups(reader: &mut Reader) -> Result<Vec<StateGroup>, Error> {
    let count = reader.count()?;
    reader.list(count, |reader| {
        let group = reader.u32()?;
        let sync = reader.u8()?;
        let size = usize::from(reader.u16()?);
        Ok(StateGroup { group, sync, states: reader.list(size, |reader| Ok((reader.u32()?, reader.u32()?)))? })
    })
}

/// Reads the effects of a node and drops them.
fn node_effects(reader: &mut Reader) -> Result<(), Error> {
    reader.u8()?;
    let count = usize::from(reader.u8()?);
    if count > 0 {
        reader.u8()?;
        reader.skip_records(count, 7)?;
    }
    Ok(())
}

/// Parameters every node of the hierarchy shares.
#[derive(Debug, Clone, Default)]
pub struct NodeBase {
    /// Output bus the node overrides, 0 when it keeps its parent's.
    pub bus: u32,
    /// Parent node id, 0 at the top.
    pub parent: u32,
    /// Property values.
    pub props: Props,
    /// Random ranges of properties.
    pub ranges: Ranges,
    /// Positioning.
    pub positioning: Positioning,
    /// Auxiliary bus ids.
    pub aux: Vec<u32>,
    /// Values per state.
    pub states: Vec<StateGroup>,
    /// Properties driven by game parameters.
    pub rtpcs: Vec<Rtpc>,
}

impl NodeBase {
    /// Reads node parameters.
    fn read(reader: &mut Reader) -> Result<NodeBase, Error> {
        node_effects(reader)?;
        let bus = reader.u32()?;
        let parent = reader.u32()?;
        // priority overrides
        reader.skip(2)?;
        let props = Props::read(reader)?;
        let ranges = Ranges::read(reader)?;
        let positioning = Positioning::read(reader)?;
        // game and user auxiliary send overrides
        reader.skip(3)?;
        let aux = if reader.u8()? != 0 { reader.list(4, Reader::u32)? } else { Vec::new() };
        // virtual voice and instance limit settings
        reader.skip(9)?;
        let states = state_groups(reader)?;
        let rtpcs = rtpcs(reader)?;
        Ok(NodeBase { bus, parent, props, ranges, positioning, aux, states, rtpcs })
    }
}

/// Reads a list of child ids.
fn children(reader: &mut Reader) -> Result<Vec<u32>, Error> {
    let count = reader.count()?;
    reader.list(count, Reader::u32)
}

/// Tempo and grid of a music node.
#[derive(Debug, Clone, Copy, Default)]
pub struct Meter {
    /// Grid period in milliseconds.
    pub grid_period: f64,
    /// Grid offset in milliseconds.
    pub grid_offset: f64,
    /// Beats per minute.
    pub tempo: f32,
    /// Beats in a bar.
    pub beats: u8,
    /// Beat value.
    pub beat_value: u8,
}

/// Parameters every music node shares.
#[derive(Debug, Clone, Default)]
pub struct MusicNode {
    /// Node parameters.
    pub base: NodeBase,
    /// Child ids.
    pub children: Vec<u32>,
    /// Tempo and grid.
    pub meter: Meter,
}

impl MusicNode {
    /// Reads music node parameters, stingers dropped.
    fn read(reader: &mut Reader) -> Result<MusicNode, Error> {
        let base = NodeBase::read(reader)?;
        let children = children(reader)?;
        let meter =
            Meter { grid_period: reader.f64()?, grid_offset: reader.f64()?, tempo: reader.f32()?, beats: reader.u8()?, beat_value: reader.u8()? };
        reader.u8()?;
        let stingers = reader.count()?;
        reader.skip_records(stingers, 24)?;
        Ok(MusicNode { base, children, meter })
    }
}

/// A fade: its time, curve and offset in milliseconds.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fade {
    /// Duration in milliseconds.
    pub time: i32,
    /// Curve.
    pub curve: u32,
    /// Offset in milliseconds.
    pub offset: i32,
}

impl Fade {
    /// Reads a fade.
    fn read(reader: &mut Reader) -> Result<Fade, Error> {
        Ok(Fade { time: reader.s32()?, curve: reader.u32()?, offset: reader.s32()? })
    }
}

/// How music moves from one node to another.
#[derive(Debug, Clone)]
pub struct TransitionRule {
    /// Source node id, u32::MAX for any.
    pub source: u32,
    /// Destination node id, u32::MAX for any.
    pub destination: u32,
    /// Fade out of the source.
    pub source_fade: Fade,
    /// When the source is left.
    pub sync: u32,
    /// Marker the source is left at.
    pub source_marker: u32,
    /// Whether the source keeps playing after its exit.
    pub play_post_exit: bool,
    /// Fade in of the destination.
    pub destination_fade: Fade,
    /// Marker the destination starts at.
    pub destination_marker: u32,
    /// Node the destination jumps to.
    pub jump_to: u32,
    /// Where the destination starts.
    pub entry_type: u16,
    /// Whether the destination plays before its entry.
    pub play_pre_entry: bool,
    /// Whether a transition segment plays between them.
    pub use_segment: bool,
    /// Transition segment id.
    pub segment: u32,
    /// Fade in of the transition segment.
    pub segment_fade_in: Fade,
    /// Fade out of the transition segment.
    pub segment_fade_out: Fade,
    /// Whether the transition segment plays before its entry.
    pub segment_pre_entry: bool,
    /// Whether the transition segment keeps playing after its exit.
    pub segment_post_exit: bool,
}

impl TransitionRule {
    /// Reads a transition rule.
    fn read(reader: &mut Reader) -> Result<TransitionRule, Error> {
        let source = reader.u32()?;
        let destination = reader.u32()?;
        let source_fade = Fade::read(reader)?;
        let sync = reader.u32()?;
        let source_marker = reader.u32()?;
        let play_post_exit = reader.u8()? != 0;
        let destination_fade = Fade::read(reader)?;
        let destination_marker = reader.u32()?;
        let jump_to = reader.u32()?;
        let entry_type = reader.u16()?;
        let play_pre_entry = reader.u8()? != 0;
        // match of the source cue name
        reader.u8()?;
        let use_segment = reader.u8()? != 0;
        let segment = reader.u32()?;
        let segment_fade_in = Fade::read(reader)?;
        let segment_fade_out = Fade::read(reader)?;
        let segment_pre_entry = reader.u8()? != 0;
        let segment_post_exit = reader.u8()? != 0;
        Ok(TransitionRule {
            source,
            destination,
            source_fade,
            sync,
            source_marker,
            play_post_exit,
            destination_fade,
            destination_marker,
            jump_to,
            entry_type,
            play_pre_entry,
            use_segment,
            segment,
            segment_fade_in,
            segment_fade_out,
            segment_pre_entry,
            segment_post_exit,
        })
    }
}

/// Parameters of music nodes that switch or chain children.
#[derive(Debug, Clone, Default)]
pub struct MusicTransNode {
    /// Music node parameters.
    pub music: MusicNode,
    /// Transition rules.
    pub rules: Vec<TransitionRule>,
}

impl MusicTransNode {
    /// Reads music node parameters with transition rules.
    fn read(reader: &mut Reader) -> Result<MusicTransNode, Error> {
        let music = MusicNode::read(reader)?;
        let count = reader.count()?;
        let rules = reader.list(count, TransitionRule::read)?;
        Ok(MusicTransNode { music, rules })
    }
}

/// One clip of a music track.
#[derive(Debug, Clone, Copy)]
pub struct Clip {
    /// Sub-track the clip belongs to.
    pub subtrack: u32,
    /// Source id the clip plays.
    pub source: u32,
    /// Position of the clip in the segment in milliseconds.
    pub play_at: f64,
    /// Milliseconds cut from the start, negative to repeat the end before it.
    pub begin_trim: f64,
    /// Milliseconds added at the end, negative to cut it.
    pub end_trim: f64,
    /// Duration of the source in milliseconds.
    pub duration: f64,
}

/// An automation curve of one clip.
#[derive(Debug, Clone)]
pub struct ClipAutomation {
    /// Index of the clip.
    pub clip: u32,
    /// 0 volume, 1 low-pass filter, 2 fade in, 3 fade out.
    pub kind: u32,
    /// Curve points, x in milliseconds from the clip's start.
    pub points: Vec<GraphPoint>,
}

/// One item of a music playlist, a segment or a group of items.
#[derive(Debug, Clone, Copy)]
pub struct PlaylistItem {
    /// Segment id, 0 for a group.
    pub segment: u32,
    /// Item id.
    pub id: u32,
    /// Number of child items.
    pub children: u32,
    /// Group mode: 0 continuous sequence, 1 step sequence, 2 continuous random, 3 step random.
    pub mode: u32,
    /// Loop count, 0 for endless.
    pub loop_count: i16,
    /// Random weight.
    pub weight: u32,
    /// Number of recent items a random pick avoids.
    pub avoid_repeat: u16,
    /// Whether the random pick uses the weights.
    pub use_weight: bool,
    /// Whether the random pick shuffles.
    pub shuffle: bool,
}

/// One effect of an action, by its class.
#[derive(Debug, Clone)]
pub enum ActionParams {
    /// Play the target from a bank.
    Play {
        /// Fade curve.
        curve: u8,
        /// Bank id holding the target.
        bank: u32,
    },
    /// Stop, pause or resume the target.
    Stop {
        /// Fade curve.
        curve: u8,
    },
    /// Set a state or a switch.
    Set {
        /// Group id.
        group: u32,
        /// Value id.
        value: u32,
    },
    /// Set a property or game parameter.
    Value {
        /// Fade curve.
        curve: u8,
        /// 0 default, 1 independent, 2 offset.
        meaning: u8,
        /// Value.
        base: f32,
        /// Random range.
        range: (f32, f32),
    },
    /// An action without parameters a render uses.
    Other,
}

/// An action an event runs.
#[derive(Debug, Clone)]
pub struct Action {
    /// Action type, the class in the high byte and the scope in the low byte.
    pub kind: u16,
    /// Target id.
    pub target: u32,
    /// Whether the target is a bus.
    pub is_bus: bool,
    /// Property values.
    pub props: Props,
    /// Random ranges of properties.
    pub ranges: Ranges,
    /// Parameters of the action's class.
    pub params: ActionParams,
}

/// Class of the Play action.
pub const ACTION_PLAY: u8 = 0x04;
/// Class of the Stop action.
pub const ACTION_STOP: u8 = 0x01;
/// Class of the SetState action.
pub const ACTION_SET_STATE: u8 = 0x12;
/// Class of the SetSwitch action.
pub const ACTION_SET_SWITCH: u8 = 0x19;

/// Reads a list of exceptions and drops it.
fn exceptions(reader: &mut Reader) -> Result<(), Error> {
    let count = reader.count()?;
    reader.skip_records(count, 5)
}

impl Action {
    /// Reads an action after its id.
    fn read(reader: &mut Reader) -> Result<Action, Error> {
        let kind = reader.u16()?;
        let target = reader.u32()?;
        let is_bus = reader.u8()? & 1 != 0;
        let props = Props::read(reader)?;
        let ranges = Ranges::read(reader)?;
        let class = (kind >> 8) as u8;
        let params = match class {
            0x01 | 0x22 => {
                let curve = reader.u8()?;
                exceptions(reader)?;
                ActionParams::Stop { curve }
            }
            0x02 | 0x03 => {
                let curve = reader.u8()?;
                reader.u8()?;
                exceptions(reader)?;
                ActionParams::Stop { curve }
            }
            0x04 | 0x05 => ActionParams::Play { curve: reader.u8()?, bank: reader.u32()? },
            0x06 | 0x07 => {
                reader.u8()?;
                exceptions(reader)?;
                ActionParams::Other
            }
            0x08..=0x0F | 0x13 | 0x14 | 0x20 => {
                let curve = reader.u8()?;
                let meaning = reader.u8()?;
                let base = reader.f32()?;
                let range = (reader.f32()?, reader.f32()?);
                exceptions(reader)?;
                ActionParams::Value { curve, meaning, base, range }
            }
            0x12 | 0x19 => ActionParams::Set { group: reader.u32()?, value: reader.u32()? },
            0x1A | 0x1B => {
                reader.skip(2)?;
                exceptions(reader)?;
                ActionParams::Other
            }
            0x1E => {
                // relative flag, seek value with its range and the marker snap
                reader.skip(14)?;
                exceptions(reader)?;
                ActionParams::Other
            }
            0x10 | 0x11 | 0x15..=0x17 | 0x1C | 0x1D | 0x1F | 0x21 => ActionParams::Other,
            other => return Err(Error::Text(format!("unknown Wwise action class {other:#04x}"))),
        };
        Ok(Action { kind, target, is_bus, props, ranges, params })
    }

    /// Returns the class of the action, the high byte of its type.
    pub fn class(&self) -> u8 {
        (self.kind >> 8) as u8
    }
}

/// A random or sequence container.
#[derive(Debug, Clone)]
pub struct RandomSequence {
    /// Node parameters.
    pub base: NodeBase,
    /// Loop count, 0 for endless.
    pub loop_count: u16,
    /// Transition time in milliseconds with its random range.
    pub transition: (f32, f32, f32),
    /// Number of recent children a random pick avoids.
    pub avoid_repeat: u16,
    /// 0 none, 1 amplitude crossfade, 2 power crossfade, 3 delay, 4 sample accurate, 5 trigger rate.
    pub transition_mode: u8,
    /// 0 normal, 1 shuffle.
    pub random_mode: u8,
    /// 0 random, 1 sequence.
    pub mode: u8,
    /// Whether the playlist restarts on each play.
    pub reset_each_play: bool,
    /// Whether a sequence goes back at its end.
    pub restart_backward: bool,
    /// Whether the container plays its whole playlist rather than one child per play.
    pub continuous: bool,
    /// Child ids.
    pub children: Vec<u32>,
    /// Playlist of child ids with their weights.
    pub playlist: Vec<(u32, i32)>,
}

/// A switch container.
#[derive(Debug, Clone)]
pub struct SwitchContainer {
    /// Node parameters.
    pub base: NodeBase,
    /// 0 switch group, 1 state group.
    pub group_type: u32,
    /// Group id.
    pub group: u32,
    /// Value used when the game sets none.
    pub default: u32,
    /// Child ids.
    pub children: Vec<u32>,
    /// Child ids each value plays.
    pub switches: Vec<(u32, Vec<u32>)>,
}

/// A music segment.
#[derive(Debug, Clone)]
pub struct Segment {
    /// Music node parameters, tracks as children.
    pub music: MusicNode,
    /// Duration in milliseconds.
    pub duration: f64,
    /// Marker ids with their positions in milliseconds.
    pub markers: Vec<(u32, f64)>,
}

/// A music track.
#[derive(Debug, Clone)]
pub struct Track {
    /// Sources of the clips.
    pub sources: Vec<Source>,
    /// Clips.
    pub clips: Vec<Clip>,
    /// Number of sub-tracks.
    pub subtracks: u32,
    /// Automation curves of clips.
    pub automations: Vec<ClipAutomation>,
    /// Node parameters.
    pub base: NodeBase,
    /// 0 normal, 1 random, 2 sequence sub-track choice.
    pub mode: u32,
    /// Look-ahead time in milliseconds.
    pub look_ahead: i32,
}

/// A music switch container.
#[derive(Debug, Clone)]
pub struct MusicSwitch {
    /// Music node parameters with transitions.
    pub trans: MusicTransNode,
    /// 0 switch group, 1 state group.
    pub group_type: u32,
    /// Group id.
    pub group: u32,
    /// Value used when the game sets none.
    pub default: u32,
    /// Node each value plays.
    pub assocs: Vec<(u32, u32)>,
}

/// A music playlist container.
#[derive(Debug, Clone)]
pub struct Playlist {
    /// Music node parameters with transitions.
    pub trans: MusicTransNode,
    /// Items in pre-order, the first the root.
    pub items: Vec<PlaylistItem>,
}

/// One object of the hierarchy, by type.
#[derive(Debug, Clone)]
pub enum Object {
    /// Values a node takes in a state, by RTPC parameter id.
    State(Vec<(u8, f32)>),
    /// A sound and its source.
    Sound {
        /// Where the samples come from.
        source: Source,
        /// Node parameters.
        base: NodeBase,
    },
    /// An action.
    Action(Action),
    /// An event and the actions it runs.
    Event(Vec<u32>),
    /// A random or sequence container.
    RandomSequence(RandomSequence),
    /// A switch container.
    Switch(SwitchContainer),
    /// An actor-mixer, holding properties for its children.
    ActorMixer {
        /// Node parameters.
        base: NodeBase,
        /// Child ids.
        children: Vec<u32>,
    },
    /// A bus or auxiliary bus.
    Bus {
        /// Parent bus id.
        parent: u32,
        /// Property values.
        props: Props,
        /// Properties driven by game parameters.
        rtpcs: Vec<Rtpc>,
        /// Values per state.
        states: Vec<StateGroup>,
    },
    /// A layer container, playing every child at once.
    Layer {
        /// Node parameters.
        base: NodeBase,
        /// Child ids.
        children: Vec<u32>,
    },
    /// A music segment.
    Segment(Segment),
    /// A music track.
    Track(Track),
    /// A music switch container.
    MusicSwitch(MusicSwitch),
    /// A music playlist container.
    Playlist(Playlist),
    /// An attenuation.
    Attenuation {
        /// Curve index of each use, -1 for none.
        curve_to_use: [i8; 4],
        /// Curves with their scaling.
        curves: Vec<(u8, Vec<GraphPoint>)>,
    },
    /// An effect or a source plugin's settings, by plugin id.
    Effect {
        /// Plugin id.
        plugin: u32,
        /// Parameter block of the plugin.
        params: Vec<u8>,
    },
}

impl Object {
    /// Returns the node parameters of a node of the hierarchy.
    pub fn base(&self) -> Option<&NodeBase> {
        match self {
            Object::Sound { base, .. } | Object::ActorMixer { base, .. } | Object::Layer { base, .. } => Some(base),
            Object::RandomSequence(node) => Some(&node.base),
            Object::Switch(node) => Some(&node.base),
            Object::Segment(node) => Some(&node.music.base),
            Object::Track(node) => Some(&node.base),
            Object::MusicSwitch(node) => Some(&node.trans.music.base),
            Object::Playlist(node) => Some(&node.trans.music.base),
            _ => None,
        }
    }
}

/// Reads a playlist tree in pre-order.
fn playlist_items(reader: &mut Reader, count: u32, out: &mut Vec<PlaylistItem>, depth: usize) -> Result<(), Error> {
    if depth > 64 {
        return Err(Error::Text("Wwise playlist nested too deep".into()));
    }
    for _ in 0..count {
        let item = PlaylistItem {
            segment: reader.u32()?,
            id: reader.u32()?,
            children: reader.u32()?,
            mode: reader.u32()?,
            loop_count: reader.s16()?,
            weight: reader.u32()?,
            avoid_repeat: reader.u16()?,
            use_weight: reader.u8()? != 0,
            shuffle: reader.u8()? != 0,
        };
        out.push(item);
        playlist_items(reader, item.children, out, depth + 1)?;
    }
    Ok(())
}

/// Reads a random or sequence container.
fn random_sequence(reader: &mut Reader) -> Result<RandomSequence, Error> {
    let base = NodeBase::read(reader)?;
    let loop_count = reader.u16()?;
    let transition = (reader.f32()?, reader.f32()?, reader.f32()?);
    let avoid_repeat = reader.u16()?;
    let transition_mode = reader.u8()?;
    let random_mode = reader.u8()?;
    let mode = reader.u8()?;
    // weights in use
    reader.u8()?;
    let reset_each_play = reader.u8()? != 0;
    let restart_backward = reader.u8()? != 0;
    let continuous = reader.u8()? != 0;
    // global playlist
    reader.u8()?;
    let children = children(reader)?;
    let count = usize::from(reader.u16()?);
    let playlist = reader.list(count, |reader| Ok((reader.u32()?, reader.s32()?)))?;
    Ok(RandomSequence {
        base,
        loop_count,
        transition,
        avoid_repeat,
        transition_mode,
        random_mode,
        mode,
        reset_each_play,
        restart_backward,
        continuous,
        children,
        playlist,
    })
}

/// Reads a switch container.
fn switch_container(reader: &mut Reader) -> Result<SwitchContainer, Error> {
    let base = NodeBase::read(reader)?;
    let group_type = reader.u32()?;
    let group = reader.u32()?;
    let default = reader.u32()?;
    // continuous validation
    reader.u8()?;
    let children = children(reader)?;
    let count = reader.count()?;
    let switches = reader.list(count, |reader| {
        let value = reader.u32()?;
        let size = reader.count()?;
        Ok((value, reader.list(size, Reader::u32)?))
    })?;
    let params = reader.count()?;
    reader.skip_records(params, 18)?;
    Ok(SwitchContainer { base, group_type, group, default, children, switches })
}

/// Reads a bus.
fn bus(reader: &mut Reader) -> Result<Object, Error> {
    let parent = reader.u32()?;
    let props = Props::read(reader)?;
    // voice limits, channel configuration, recovery time and maximum duck volume
    reader.skip(9 + 4 + 4)?;
    let ducks = reader.count()?;
    reader.skip_records(ducks, 18)?;
    let effects = usize::from(reader.u8()?);
    if effects > 0 {
        reader.u8()?;
        reader.skip_records(effects, 7)?;
    }
    let rtpcs = rtpcs(reader)?;
    let states = state_groups(reader)?;
    Ok(Object::Bus { parent, props, rtpcs, states })
}

/// Reads a layer container, its crossfade curves dropped.
fn layer(reader: &mut Reader) -> Result<Object, Error> {
    let base = NodeBase::read(reader)?;
    let children = children(reader)?;
    let layers = reader.count()?;
    for _ in 0..layers {
        reader.u32()?;
        rtpcs(reader)?;
        reader.u32()?;
        let assocs = reader.count()?;
        for _ in 0..assocs {
            reader.u32()?;
            let size = reader.count()?;
            reader.skip_records(size, 12)?;
        }
    }
    Ok(Object::Layer { base, children })
}

/// Reads a music segment.
fn segment(reader: &mut Reader) -> Result<Segment, Error> {
    let music = MusicNode::read(reader)?;
    let duration = reader.f64()?;
    let count = reader.count()?;
    let markers = reader.list(count, |reader| {
        let id = reader.u32()?;
        let position = reader.f64()?;
        let size = reader.count()?;
        reader.skip(size)?;
        Ok((id, position))
    })?;
    Ok(Segment { music, duration, markers })
}

/// Reads a music track.
fn track(reader: &mut Reader) -> Result<Track, Error> {
    let count = reader.count()?;
    let sources = reader.list(count, Source::read)?;
    let count = reader.count()?;
    let clips = reader.list(count, |reader| {
        Ok(Clip {
            subtrack: reader.u32()?,
            source: reader.u32()?,
            play_at: reader.f64()?,
            begin_trim: reader.f64()?,
            end_trim: reader.f64()?,
            duration: reader.f64()?,
        })
    })?;
    let subtracks = if count > 0 { reader.u32()? } else { 0 };
    let count = reader.count()?;
    let automations = reader.list(count, |reader| {
        let clip = reader.u32()?;
        let kind = reader.u32()?;
        let size = reader.count()?;
        Ok(ClipAutomation { clip, kind, points: graph(reader, size)? })
    })?;
    let base = NodeBase::read(reader)?;
    let mode = reader.u32()?;
    let look_ahead = reader.s32()?;
    Ok(Track { sources, clips, subtracks, automations, base, mode, look_ahead })
}

/// Reads a music switch container.
fn music_switch(reader: &mut Reader) -> Result<MusicSwitch, Error> {
    let trans = MusicTransNode::read(reader)?;
    let group_type = reader.u32()?;
    let group = reader.u32()?;
    let default = reader.u32()?;
    // continuous validation
    reader.u8()?;
    let count = reader.count()?;
    let assocs = reader.list(count, |reader| Ok((reader.u32()?, reader.u32()?)))?;
    Ok(MusicSwitch { trans, group_type, group, default, assocs })
}

/// Reads a music playlist container.
fn playlist(reader: &mut Reader) -> Result<Playlist, Error> {
    let trans = MusicTransNode::read(reader)?;
    // total number of items
    reader.u32()?;
    let mut items = Vec::new();
    playlist_items(reader, 1, &mut items, 0)?;
    Ok(Playlist { trans, items })
}

/// Reads an attenuation, its cone and driven properties dropped.
fn attenuation(reader: &mut Reader) -> Result<Object, Error> {
    if reader.u8()? & 1 != 0 {
        reader.skip(16)?;
    }
    let curve_to_use = [reader.s8()?, reader.s8()?, reader.s8()?, reader.s8()?];
    let count = usize::from(reader.u8()?);
    let curves = reader.list(count, |reader| {
        let scaling = reader.u8()?;
        let size = usize::from(reader.u16()?);
        Ok((scaling, graph(reader, size)?))
    })?;
    rtpcs(reader)?;
    Ok(Object::Attenuation { curve_to_use, curves })
}

/// Reads an effect or source plugin settings, its media and driven properties dropped.
fn effect(reader: &mut Reader) -> Result<Object, Error> {
    let plugin = reader.u32()?;
    let params = if plugin != 0 && plugin != u32::MAX {
        let size = reader.count()?;
        reader.bytes(size)?.to_vec()
    } else {
        Vec::new()
    };
    let media = usize::from(reader.u8()?);
    reader.skip_records(media, 5)?;
    rtpcs(reader)?;
    Ok(Object::Effect { plugin, params })
}

/// Reads one HIRC object body of a type, after its id.
fn read_object(kind: u8, reader: &mut Reader) -> Result<Object, Error> {
    Ok(match kind {
        1 => {
            let count = usize::from(reader.u8()?);
            let ids = reader.list(count, Reader::u8)?;
            Object::State(ids.into_iter().map(|id| Ok((id, reader.f32()?))).collect::<Result<_, Error>>()?)
        }
        2 => {
            let source = Source::read(reader)?;
            Object::Sound { source, base: NodeBase::read(reader)? }
        }
        3 => Object::Action(Action::read(reader)?),
        4 => {
            let count = reader.count()?;
            Object::Event(reader.list(count, Reader::u32)?)
        }
        5 => Object::RandomSequence(random_sequence(reader)?),
        6 => Object::Switch(switch_container(reader)?),
        7 => {
            let base = NodeBase::read(reader)?;
            Object::ActorMixer { base, children: children(reader)? }
        }
        8 | 20 => bus(reader)?,
        9 => layer(reader)?,
        10 => Object::Segment(segment(reader)?),
        11 => Object::Track(track(reader)?),
        12 => Object::MusicSwitch(music_switch(reader)?),
        13 => Object::Playlist(playlist(reader)?),
        14 => attenuation(reader)?,
        18 | 19 => effect(reader)?,
        other => return Err(Error::Text(format!("unknown Wwise object type {other}"))),
    })
}

/// Settings of the initialization bank: state groups and default game parameter values.
#[derive(Debug, Clone, Default)]
pub struct GlobalSettings {
    /// State group ids with their default transition time in milliseconds.
    pub state_groups: Vec<(u32, u32)>,
    /// Game parameter ids with their default values.
    pub parameters: Vec<(u32, f32)>,
}

impl GlobalSettings {
    /// Reads the STMG section.
    fn read(data: &[u8]) -> Result<GlobalSettings, Error> {
        let mut reader = Reader::new(data);
        // volume threshold and voice limit
        reader.skip(6)?;
        let count = reader.count()?;
        let state_groups = reader.list(count, |reader| {
            let group = reader.u32()?;
            let time = reader.u32()?;
            let transitions = reader.count()?;
            reader.skip_records(transitions, 12)?;
            Ok((group, time))
        })?;
        let count = reader.count()?;
        for _ in 0..count {
            reader.skip(8)?;
            let size = reader.count()?;
            reader.skip_records(size, 12)?;
        }
        let count = reader.count()?;
        let parameters = reader.list(count, |reader| Ok((reader.u32()?, reader.f32()?)))?;
        Ok(GlobalSettings { state_groups, parameters })
    }
}

/// One media file a bank holds.
#[derive(Debug, Clone, Copy)]
pub struct Media {
    /// Media id.
    pub id: u32,
    /// Offset of the media in the bank file.
    pub offset: usize,
    /// Size of the media.
    pub size: usize,
}

/// A parsed soundbank.
#[derive(Debug, Clone, Default)]
pub struct Bank {
    /// Bank id.
    pub id: u32,
    /// Media the bank holds, in index order.
    pub media: Vec<Media>,
    /// Objects of the hierarchy as (type, id, object), in bank order.
    pub objects: Vec<(u8, u32, Object)>,
    /// Settings of the initialization bank.
    pub settings: Option<GlobalSettings>,
}

/// Returns the little-endian u32 at offset of a slice already bounded.
fn le32(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

impl Bank {
    /// Parses a soundbank of version 72.
    pub fn parse(data: &[u8]) -> Result<Bank, Error> {
        if data.get(0..4) != Some(b"BKHD") {
            return Err(Error::Text("not a Wwise soundbank".into()));
        }
        let mut bank = Bank::default();
        let mut media_index: &[u8] = &[];
        let mut data_start = None;
        let mut at = 0;
        while at + 8 <= data.len() {
            let size = le32(data, at + 4) as usize;
            let body = data.get(at + 8..at + 8 + size).ok_or(Error::Truncated)?;
            match &data[at..at + 4] {
                b"BKHD" => {
                    let mut reader = Reader::new(body);
                    let version = reader.u32()?;
                    if version != VERSION {
                        return Err(Error::Text(format!("unsupported Wwise bank version {version}")));
                    }
                    bank.id = reader.u32()?;
                    reader.u32()?;
                    if reader.u32()? & 1 != 0 {
                        return Err(Error::Text("Wwise bank with feedback data".into()));
                    }
                }
                b"DIDX" => media_index = body,
                b"DATA" => data_start = Some(at + 8),
                b"HIRC" => bank.objects = objects(body)?,
                b"STMG" => bank.settings = Some(GlobalSettings::read(body)?),
                _ => {}
            }
            at += 8 + size;
        }
        if let Some(start) = data_start {
            bank.media = media_index
                .chunks_exact(12)
                .map(|entry| Media { id: le32(entry, 0), offset: start + le32(entry, 4) as usize, size: le32(entry, 8) as usize })
                .collect();
        }
        Ok(bank)
    }

    /// Returns the bytes of a media file the bank holds.
    pub fn media_bytes<'a>(&self, data: &'a [u8], id: u32) -> Option<&'a [u8]> {
        let media = self.media.iter().find(|media| media.id == id)?;
        data.get(media.offset..media.offset + media.size)
    }
}

/// Reads every object of a HIRC section, each read exactly to its declared size.
fn objects(body: &[u8]) -> Result<Vec<(u8, u32, Object)>, Error> {
    let mut reader = Reader::new(body);
    let count = reader.count()?;
    reader.list(count, |reader| {
        let kind = reader.u8()?;
        let size = reader.count()?;
        let object_data = reader.bytes(size)?;
        let mut inner = Reader::new(object_data);
        let id = inner.u32()?;
        let object = read_object(kind, &mut inner)?;
        if inner.at != size {
            return Err(Error::Text(format!("Wwise object {id} of type {kind} read {} of {size} bytes", inner.at)));
        }
        Ok((kind, id, object))
    })
}
