//! Capcom sound tables: SNDB wave banks, SREQ request tables and STRQ stream tables.

use crate::ctr::arcfile::TYPE_MADP_WAVE;
use crate::dse::Error;

/// Version of the SNDB layout.
const BANK_VERSION: u32 = 11;
/// Bytes of one group record before the bank entries.
const BANK_GROUP_SIZE: usize = 12;
/// Bytes after the terminated wave path of a bank entry.
const BANK_ENTRY_TAIL: usize = 80;
/// Bytes of one tail record after the bank entries.
const BANK_TAIL_SIZE: usize = 8;
/// Version of the SREQ layout.
const REQUESTS_VERSION: u32 = 8;
/// Bytes of one request.
const REQUEST_SIZE: usize = 0x5C;
/// Version of the STRQ layout.
const STREAMS_VERSION: u32 = 0x22;
/// Bytes of one stream entry.
const STREAM_ENTRY_SIZE: usize = 0x24;

/// Request kind of a request that plays from a bank.
pub const REQUEST_SOUND: u32 = 1;

/// One key region of a SNDB program: the wave it plays, the keys and velocities it answers and its share of the program's draw.
#[derive(Debug, Clone, PartialEq)]
pub struct BankRegion {
    /// Path of the wave.
    pub wave: String,
    /// Key the wave plays at its own pitch.
    pub key_root: u8,
    /// Lowest key of the region.
    pub key_low: u8,
    /// Highest key of the region.
    pub key_high: u8,
    /// Weight of the region in the program's draw, 0 for a region that always plays.
    pub weight: u8,
    /// First value of the program's draw the region answers.
    pub draw_low: u16,
    /// Last value of the program's draw the region answers.
    pub draw_high: u16,
    /// The region's bytes after the wave path.
    pub raw: Vec<u8>,
}

impl BankRegion {
    /// Returns whether the region is a layer, played only along a linked region.
    pub fn is_layer(&self) -> bool {
        self.raw[0x06] & 1 != 0
    }

    /// Returns whether the region answers a key and a velocity, key 0xFF answering every range.
    pub fn answers(&self, key: u8, velocity: u8) -> bool {
        (key == 0xFF || (self.key_low..=self.key_high).contains(&key)) && (self.raw[0x1C]..=self.raw[0x1D]).contains(&velocity)
    }
}

/// One program of a SNDB bank: a run of consecutive regions.
#[derive(Debug, Clone, PartialEq)]
pub struct BankProgram {
    /// Program number the requests name.
    pub number: u16,
    /// Record word: program, region count, tail record and the no-repeat bit.
    pub word: u32,
    /// Index of the program's first region.
    pub first: usize,
    /// Index after the program's last region.
    pub end: usize,
    /// Number of values the program's draw spreads over its regions, 0 when it does not draw.
    pub draw_total: u32,
}

impl BankProgram {
    /// Returns the index of the tail record whose gain and pitch apply to the program's regions.
    pub fn tail(&self) -> usize {
        ((self.word & 0x7FFF_FFFF) >> 27) as usize
    }
}

/// A SNDB bank: its programs, their regions and the tail records the programs scale them by.
#[derive(Debug, Clone, PartialEq)]
pub struct WaveBank {
    /// Programs in record order.
    pub programs: Vec<BankProgram>,
    /// Regions in entry order.
    pub regions: Vec<BankRegion>,
    /// Tail records as (gain, cents).
    pub tails: Vec<(f32, i16)>,
}

impl WaveBank {
    /// Returns the wave paths of the bank, in entry order.
    pub fn waves(&self) -> Vec<String> {
        self.regions.iter().map(|region| region.wave.clone()).collect()
    }

    /// Returns the first program with this number.
    pub fn program(&self, number: u16) -> Option<&BankProgram> {
        self.programs.iter().find(|candidate| candidate.number == number)
    }

    /// Returns the indices of the regions of a program that answer a key and a velocity, layers left out.
    pub fn regions_for(&self, program: u16, key: u8, velocity: u8) -> Vec<usize> {
        let Some(program) = self.program(program) else { return Vec::new() };
        (program.first..program.end)
            .filter(|&index| self.regions.get(index).is_some_and(|region| !region.is_layer() && region.answers(key, velocity)))
            .collect()
    }
}

/// One request of a SREQ table.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// Number the game plays the request by.
    pub id: u16,
    /// Key asked of the program.
    pub key: u8,
    /// Velocity of the request.
    pub velocity: u8,
    /// Kind of the request, REQUEST_SOUND for one that plays from a bank.
    pub kind: u32,
    /// Program asked of the bank.
    pub program: u16,
    /// Index of the bank in the table's bank list.
    pub bank: u32,
    /// Request that follows this one, 0xFFFF for none.
    pub next: u16,
    /// The request's bytes.
    pub raw: Vec<u8>,
}

/// A SREQ table: its requests and the banks they play from.
#[derive(Debug, Clone, PartialEq)]
pub struct RequestTable {
    /// Requests in record order.
    pub requests: Vec<Request>,
    /// Paths of the banks the requests play from.
    pub banks: Vec<String>,
}

/// Version of the SCST layout.
const CURVES_VERSION: u32 = 0x11;
/// Version of the SDST layout.
const DIRECTIONS_VERSION: u32 = 7;

/// One distance curve of a SCST set: its range and its gains at the near and far ends, front and back.
#[derive(Debug, Clone, PartialEq)]
pub struct DistanceCurve {
    /// Distance the curve reaches its far gain at.
    pub distance: f32,
    /// Gain at distance 0, front then back.
    pub near: [f32; 2],
    /// Gain at the far end, front then back.
    pub far: [f32; 2],
    /// Points between the ends as (distance over the range, gain), front then back.
    pub points: [Vec<(f32, f32)>; 2],
}

/// A SCST curve set: the main and send curve of each curve id.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CurveSet {
    /// Main and send curve indices by curve id, negative for none.
    pub ids: Vec<(i16, i16)>,
    /// Curves by index.
    pub curves: Vec<DistanceCurve>,
}

/// A SDST set: the direction curves by id, each as (gain ahead, gain behind, points by angle over half a turn).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct DirectionSet {
    /// Curves as (id, gain ahead, gain behind, points).
    pub curves: Vec<(u32, f32, f32, Vec<(f32, f32)>)>,
}

/// Returns the gain of a line through (0, start), the points and (1, end) at x, the ends held outside.
pub fn curve_gain(start: f32, points: &[(f32, f32)], end: f32, x: f32) -> f32 {
    if x <= 0.0 {
        return start;
    }
    let mut previous = (0.0f32, start);
    for &(px, py) in points.iter().chain(std::iter::once(&(1.0, end))) {
        if x < px {
            let span = px - previous.0;
            return if span > 0.0 { previous.1 + (x - previous.0) / span * (py - previous.1) } else { py };
        }
        previous = (px, py);
    }
    end
}

/// Returns the curve set of a SCST file.
pub fn curve_set(data: &[u8]) -> Result<CurveSet, Error> {
    check(data, b"SCST", CURVES_VERSION)?;
    let id_count = word(data, 0x08)? as usize;
    let curve_count = word(data, 0x0C)? as usize;
    let mut ids = Vec::with_capacity(id_count);
    for index in 0..id_count {
        let at = 0x10 + index * 8;
        ids.push((half(data, at + 2)? as i16, half(data, at + 4)? as i16));
    }
    let offsets = 0x10 + id_count * 8;
    let mut curves = Vec::with_capacity(curve_count);
    for index in 0..curve_count {
        let at = word(data, offsets + index * 4)? as usize;
        let float = |offset: usize| -> Result<f32, Error> { Ok(f32::from_bits(word(data, at + offset)?)) };
        let front = word(data, at)? as usize;
        let back = word(data, at + 4)? as usize;
        let mut points = [Vec::with_capacity(front), Vec::with_capacity(back)];
        for point in 0..front + back {
            let side = usize::from(point >= front);
            points[side].push((float(0x1C + point * 8)?, float(0x20 + point * 8)?));
        }
        curves.push(DistanceCurve { distance: float(8)?, near: [float(0x0C)?, float(0x10)?], far: [float(0x14)?, float(0x18)?], points });
    }
    Ok(CurveSet { ids, curves })
}

impl CurveSet {
    /// Returns the main and send gains of a curve id at distance 0, on the front or back side, 1.0 for an id without a curve.
    pub fn near_gains(&self, id: i32, back: bool) -> (f32, f32) {
        let side = usize::from(back);
        let gain = |curve: i16| -> f32 {
            let Some(curve) = usize::try_from(curve).ok().and_then(|index| self.curves.get(index)) else { return 1.0 };
            // the curve applies below its distance, the far gain from there on
            if 0.0 < curve.distance {
                curve_gain(curve.near[side], &curve.points[side], curve.far[side], 0.0)
            } else {
                curve.far[side]
            }
        };
        match usize::try_from(id).ok().and_then(|index| self.ids.get(index)) {
            Some(&(main, send)) => (gain(main), gain(send)),
            None => (1.0, 1.0),
        }
    }
}

/// Returns the direction curves of a SDST file.
pub fn direction_set(data: &[u8]) -> Result<DirectionSet, Error> {
    check(data, b"SDST", DIRECTIONS_VERSION)?;
    let count = word(data, 0x08)? as usize;
    let mut curves = Vec::with_capacity(count);
    for index in 0..count {
        let at = 0x10 + index * 8;
        let id = word(data, at)?;
        let curve = word(data, at + 4)? as usize;
        let points_at = word(data, curve + 0x0C)? as usize;
        let mut points = Vec::new();
        for point in 0..word(data, curve)? as usize {
            points.push((f32::from_bits(word(data, points_at + point * 8)?), f32::from_bits(word(data, points_at + point * 8 + 4)?)));
        }
        curves.push((id, f32::from_bits(word(data, curve + 4)?), f32::from_bits(word(data, curve + 8)?), points));
    }
    Ok(DirectionSet { curves })
}

impl DirectionSet {
    /// Returns the gain of a direction id for an angle in 1/4096 turns, 0x400 straight ahead, 1.0 for an id without a curve.
    pub fn gain(&self, id: u32, angle: u32) -> f32 {
        let Some((_, ahead, behind, points)) = self.curves.iter().find(|curve| curve.0 == id) else { return 1.0 };
        // the angle away from straight ahead, folded to half a turn
        let away = (i64::from(angle & 0xFFF) - 0x400).unsigned_abs();
        let away = if away > 0x800 { 0x1000 - away } else { away };
        curve_gain(*ahead, points, *behind, away as f32 / 2048.0)
    }
}

/// Returns the little-endian u16 at offset.
fn half(data: &[u8], offset: usize) -> Result<u16, Error> {
    let bytes = data.get(offset..offset + 2).ok_or(Error::Truncated)?;
    Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

/// Returns the little-endian u32 at offset.
fn word(data: &[u8], offset: usize) -> Result<u32, Error> {
    let bytes = data.get(offset..offset + 4).ok_or(Error::Truncated)?;
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Returns the zero-terminated text at offset and the offset after its terminator.
fn text(data: &[u8], offset: usize) -> Result<(String, usize), Error> {
    let rest = data.get(offset..).ok_or(Error::Truncated)?;
    let end = rest.iter().position(|&b| b == 0).ok_or(Error::Truncated)?;
    Ok((rest[..end].iter().map(|&b| char::from(b)).collect(), offset + end + 1))
}

/// Checks the magic and version that open a table.
fn check(data: &[u8], magic: &[u8; 4], version: u32) -> Result<(), Error> {
    if data.get(0..4) != Some(magic) {
        return Err(Error::Text(format!("not a {} table", String::from_utf8_lossy(magic))));
    }
    let found = word(data, 4)?;
    if found != version {
        return Err(Error::Text(format!("unsupported {} version {found}", String::from_utf8_lossy(magic))));
    }
    Ok(())
}

/// Returns the programs and regions of a SNDB bank.
pub fn wave_bank(data: &[u8]) -> Result<WaveBank, Error> {
    check(data, b"SNDB", BANK_VERSION)?;
    let groups = word(data, 0x08)? as usize;
    let count = word(data, 0x0C)? as usize;
    let tail_count = word(data, 0x10)? as usize;
    let mut programs = Vec::with_capacity(groups);
    for index in 0..groups {
        let at = 0x14 + index * BANK_GROUP_SIZE;
        let record = word(data, at)?;
        let first = word(data, at + 4)? as usize;
        let end = first + ((record & 0x07FF_FFFF) >> 17) as usize;
        if end > count {
            return Err(Error::Text(format!("bank program {index} runs past the regions")));
        }
        programs.push(BankProgram { number: (record & 0xFFFF) as u16, word: record, first, end, draw_total: word(data, at + 8)? });
    }
    let mut at = 0x14 + groups * BANK_GROUP_SIZE;
    let mut regions = Vec::with_capacity(count);
    for _ in 0..count {
        let (wave, next) = text(data, at)?;
        if word(data, next)? != TYPE_MADP_WAVE {
            return Err(Error::Text(format!("bank entry {wave} is not a wave")));
        }
        let raw = data.get(next..next + BANK_ENTRY_TAIL).ok_or(Error::Truncated)?.to_vec();
        regions.push(BankRegion {
            wave,
            key_root: raw[0x10],
            key_low: raw[0x11],
            key_high: raw[0x12],
            weight: raw[0x08],
            draw_low: half(&raw, 0x42)?,
            draw_high: half(&raw, 0x44)?,
            raw,
        });
        at = next + BANK_ENTRY_TAIL;
    }
    let mut tails = Vec::with_capacity(tail_count);
    for index in 0..tail_count {
        let record = at + index * BANK_TAIL_SIZE;
        tails.push((f32::from_bits(word(data, record)?), half(data, record + 6)? as i16));
    }
    Ok(WaveBank { programs, regions, tails })
}

/// Returns the requests and bank list of a SREQ table.
pub fn request_table(data: &[u8]) -> Result<RequestTable, Error> {
    check(data, b"SREQ", REQUESTS_VERSION)?;
    let requests = word(data, 0x08)? as usize;
    let names_at = word(data, 0x0C)? as usize;
    if names_at != 0x10 + requests * REQUEST_SIZE {
        return Err(Error::Truncated);
    }
    // the bank names follow a list of their offsets
    let first = word(data, names_at)? as usize;
    let count = first.checked_sub(names_at).ok_or(Error::Truncated)? / 4;
    let mut banks = Vec::with_capacity(count);
    for index in 0..count {
        banks.push(text(data, word(data, names_at + index * 4)? as usize)?.0);
    }
    let mut list = Vec::with_capacity(requests);
    for index in 0..requests {
        let raw = data[0x10 + index * REQUEST_SIZE..0x10 + (index + 1) * REQUEST_SIZE].to_vec();
        list.push(Request {
            id: half(&raw, 0)?,
            key: raw[2],
            velocity: raw[3],
            kind: word(&raw, 0x08)?,
            program: half(&raw, 0x1E)?,
            bank: word(&raw, 0x54)?,
            next: half(&raw, 0x1C)?,
            raw,
        });
    }
    Ok(RequestTable { requests: list, banks })
}

/// Returns the stream names of a STRQ table, in entry order.
pub fn stream_table(data: &[u8]) -> Result<Vec<String>, Error> {
    check(data, b"STRQ", STREAMS_VERSION)?;
    let count = word(data, 0x08)? as usize;
    let table = word(data, 0x10)? as usize;
    let mut names = Vec::with_capacity(count);
    for index in 0..count {
        let at = table + index * STREAM_ENTRY_SIZE;
        if word(data, at + 0x1C)? != TYPE_MADP_WAVE {
            return Err(Error::Text(format!("stream entry {index} is not a MADP stream")));
        }
        names.push(text(data, word(data, at)? as usize)?.0);
    }
    Ok(names)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn put(data: &mut [u8], at: usize, value: u32) {
        data[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }

    /// Returns a SNDB with one group record and two waves.
    fn bank() -> Vec<u8> {
        let mut data = vec![0u8; 0x14 + BANK_GROUP_SIZE];
        data[0..4].copy_from_slice(b"SNDB");
        put(&mut data, 4, BANK_VERSION);
        put(&mut data, 8, 1);
        put(&mut data, 12, 2);
        // the program record holds the region count from bit 17
        put(&mut data, 0x14, 2 << 17);
        for path in ["se\\wave\\a", "se\\wave\\bb"] {
            data.extend_from_slice(path.as_bytes());
            data.push(0);
            let at = data.len();
            data.resize(at + BANK_ENTRY_TAIL, 0);
            put(&mut data, at, TYPE_MADP_WAVE);
        }
        data
    }

    #[test]
    fn a_bank_lists_its_waves_after_the_group_records() {
        assert_eq!(wave_bank(&bank()).unwrap().waves(), vec!["se\\wave\\a".to_string(), "se\\wave\\bb".to_string()]);
    }

    #[test]
    fn a_program_plays_the_regions_whose_key_range_holds_the_key() {
        let mut data = bank();
        put(&mut data, 8, 2);
        // a second program record makes room before the waves
        data.splice(0x14 + BANK_GROUP_SIZE..0x14 + BANK_GROUP_SIZE, [0u8; BANK_GROUP_SIZE]);
        put(&mut data, 0x14, 1 << 17);
        let second = 0x14 + BANK_GROUP_SIZE;
        put(&mut data, second, 7 | (1 << 17));
        put(&mut data, second + 4, 1);
        let first_tail = 0x14 + 2 * BANK_GROUP_SIZE + "se\\wave\\a".len() + 1;
        data[first_tail + 0x11..first_tail + 0x13].copy_from_slice(&[3, 5]);
        data[first_tail + 0x1D] = 127;
        let second_tail = first_tail + BANK_ENTRY_TAIL + "se\\wave\\bb".len() + 1;
        data[second_tail + 0x11..second_tail + 0x13].copy_from_slice(&[3, 5]);
        data[second_tail + 0x1D] = 127;
        let bank = wave_bank(&data).unwrap();
        assert_eq!((bank.programs[0].end, bank.programs[1].first), (1, 1));
        assert_eq!(bank.regions_for(0, 4, 127), vec![0]);
        assert_eq!(bank.regions_for(7, 5, 127), vec![1]);
        assert_eq!(bank.regions_for(7, 0xFF, 127), vec![1]);
        assert!(bank.regions_for(7, 6, 127).is_empty());
    }

    #[test]
    fn a_bank_entry_that_is_not_a_wave_is_refused() {
        let mut data = bank();
        let at = 0x14 + BANK_GROUP_SIZE + "se\\wave\\a".len() + 1;
        put(&mut data, at, 7);
        assert!(wave_bank(&data).is_err());
    }

    #[test]
    fn a_request_table_names_its_banks() {
        let names_at = 0x10 + 2 * REQUEST_SIZE;
        let mut data = vec![0u8; names_at + 8];
        data[0..4].copy_from_slice(b"SREQ");
        put(&mut data, 4, REQUESTS_VERSION);
        put(&mut data, 8, 2);
        put(&mut data, 12, names_at as u32);
        put(&mut data, names_at, (names_at + 8) as u32);
        put(&mut data, names_at + 4, (names_at + 11) as u32);
        data.extend_from_slice(b"b1\0b22\0");
        let first = 0x10;
        data[first..first + 4].copy_from_slice(&[0x34, 0x12, 9, 0x7F]);
        put(&mut data, first + 0x08, REQUEST_SOUND);
        data[first + 0x1C..first + 0x20].copy_from_slice(&[0xFF, 0xFF, 2, 0]);
        put(&mut data, first + 0x54, 1);
        let table = request_table(&data).unwrap();
        assert_eq!(table.banks, vec!["b1".to_string(), "b22".to_string()]);
        let request = &table.requests[0];
        assert_eq!((request.id, request.key, request.velocity, request.kind), (0x1234, 9, 0x7F, REQUEST_SOUND));
        assert_eq!((request.program, request.bank, request.next), (2, 1, 0xFFFF));
        assert_eq!(table.requests.len(), 2);
    }

    #[test]
    fn a_stream_table_names_its_streams() {
        let table = 0x18;
        let mut data = vec![0u8; table + 2 * STREAM_ENTRY_SIZE];
        data[0..4].copy_from_slice(b"STRQ");
        put(&mut data, 4, STREAMS_VERSION);
        put(&mut data, 8, 2);
        put(&mut data, 0x10, table as u32);
        let names = data.len();
        data.extend_from_slice(b"bgm\\one\0bgm\\two\0");
        for (index, offset) in [names, names + 8].into_iter().enumerate() {
            let at = table + index * STREAM_ENTRY_SIZE;
            put(&mut data, at, offset as u32);
            put(&mut data, at + 0x1C, TYPE_MADP_WAVE);
        }
        assert_eq!(stream_table(&data).unwrap(), vec!["bgm\\one".to_string(), "bgm\\two".to_string()]);
    }

    #[test]
    fn a_curve_line_runs_through_its_points_and_holds_its_ends() {
        let points = [(0.25, 0.5)];
        assert_eq!(curve_gain(1.0, &points, 0.0, 0.0), 1.0);
        assert!((curve_gain(1.0, &points, 0.0, 0.125) - 0.75).abs() < 1e-6);
        assert!((curve_gain(1.0, &points, 0.0, 0.625) - 0.25).abs() < 1e-6);
        assert_eq!(curve_gain(1.0, &points, 0.0, 2.0), 0.0);
    }

    #[test]
    fn a_direction_gain_folds_the_angle_around_straight_ahead() {
        let set = DirectionSet { curves: vec![(0, 1.0, 0.5, vec![(0.5, 0.75)])] };
        assert_eq!(set.gain(0, 0x400), 1.0);
        assert_eq!(set.gain(0, 0x000), set.gain(0, 0x800));
        assert!((set.gain(0, 0x000) - 0.75).abs() < 1e-6);
        assert_eq!(set.gain(3, 0), 1.0);
    }

    #[test]
    fn a_table_of_another_version_is_refused() {
        let mut data = bank();
        put(&mut data, 4, 12);
        assert!(wave_bank(&data).is_err());
    }
}
