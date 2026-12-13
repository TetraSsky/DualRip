//! 3DS CWSD wave tables and wave-sound items.

use crate::ctr::cprims::*;
use crate::ctr::csar::{read_ref, sections, u32_at};
use crate::dse::Error;

/// One note of a wave-sound item.
#[derive(Debug, Clone, Default)]
pub struct WsdNote {
    pub wave_index: u32,
    pub org_key: u8,
    pub volume: u8,
    pub pan: u8,
    pub pitch: f32,
    pub attack: u8,
    pub decay: u8,
    pub sustain: u8,
    pub hold: u8,
    pub release: u8,
}

/// One wave-sound item.
#[derive(Debug, Clone, Default)]
pub struct WsdItem {
    pub pan: u8,
    pub pitch: f32,
    pub events: Vec<(f32, f32, u32)>,
    pub notes: Vec<Option<WsdNote>>,
}

/// A parsed CWSD archive.
pub struct Cwsd<'a> {
    data: &'a [u8],
    pub waves: Vec<(u32, u32)>,
    pub items: Vec<Option<WsdItem>>,
}

impl<'a> Cwsd<'a> {
    /// Returns an archive with its wave table and sound items, from raw CWSD bytes.
    pub fn parse(data: &'a [u8]) -> Result<Cwsd<'a>, Error> {
        if data.get(0..4) != Some(b"CWSD") {
            return Err(Error::NotCtr);
        }
        let all = sections(data)?;
        let info = all
            .iter()
            .find(|(_, offset, _)| data.get(*offset..*offset + 4) == Some(b"INFO"))
            .map(|(_, offset, _)| *offset)
            .ok_or(Error::Truncated)?;
        let base = info + 8;
        let (_, wave_offset) = read_ref(data, base).ok_or(Error::Truncated)?;
        let (_, item_offset) = read_ref(data, base + 8).ok_or(Error::Truncated)?;
        let mut archive = Cwsd { data, waves: Vec::new(), items: Vec::new() };
        if wave_offset != -1 {
            let table = (base as i64 + i64::from(wave_offset)) as usize;
            let count = u32_at(data, table).ok_or(Error::Truncated)? as usize;
            for index in 0..count {
                let at = table + 4 + index * 8;
                let war = u32_at(data, at).ok_or(Error::Truncated)? & 0x00FF_FFFF;
                let wav = u32_at(data, at + 4).ok_or(Error::Truncated)?;
                archive.waves.push((war, wav));
            }
        }
        if item_offset != -1 {
            let table = (base as i64 + i64::from(item_offset)) as usize;
            let count = u32_at(data, table).ok_or(Error::Truncated)? as usize;
            for index in 0..count {
                let (_, offset) = read_ref(data, table + 4 + index * 8).ok_or(Error::Truncated)?;
                let item = if offset == -1 { None } else { Some(archive.read_item((table as i64 + i64::from(offset)) as usize)?) };
                archive.items.push(item);
            }
        }
        Ok(archive)
    }

    /// Returns the values of the flags word at one offset, in ascending bit order.
    fn flag_values(&self, off: usize) -> Vec<(usize, u32)> {
        let Ok(flags) = u32_at(self.data, off).ok_or(Error::Truncated) else { return Vec::new() };
        let mut out = Vec::new();
        let mut position = off + 4;
        for bit in 0..32 {
            if flags & (1 << bit) != 0 {
                if let Some(value) = u32_at(self.data, position) {
                    out.push((bit, value));
                }
                position += 4;
            }
        }
        out
    }

    /// Reads the sound item at offset off.
    fn read_item(&self, off: usize) -> Result<WsdItem, Error> {
        let mut item = WsdItem { pan: 64, pitch: 1.0, ..WsdItem::default() };
        let (_, info_offset) = read_ref(self.data, off).ok_or(Error::Truncated)?;
        let (_, track_offset) = read_ref(self.data, off + 8).ok_or(Error::Truncated)?;
        let (_, note_offset) = read_ref(self.data, off + 16).ok_or(Error::Truncated)?;
        if info_offset != -1 {
            let values = self.flag_values((off as i64 + i64::from(info_offset)) as usize);
            let value = |bit: usize| values.iter().find(|(index, _)| *index == bit).map(|(_, v)| *v);
            item.pan = (value(0).unwrap_or(64) & 0xFF) as u8;
            if let Some(bits) = value(1) {
                item.pitch = f32::from_bits(bits);
            }
        }
        if track_offset != -1 {
            let table = (off as i64 + i64::from(track_offset)) as usize;
            let count = u32_at(self.data, table).ok_or(Error::Truncated)? as usize;
            for index in 0..count {
                let (_, offset) = read_ref(self.data, table + 4 + index * 8).ok_or(Error::Truncated)?;
                if offset == -1 {
                    continue;
                }
                let track = (table as i64 + i64::from(offset)) as usize;
                let (_, event_offset) = read_ref(self.data, track).ok_or(Error::Truncated)?;
                if event_offset == -1 {
                    continue;
                }
                let events = (track as i64 + i64::from(event_offset)) as usize;
                let event_count = u32_at(self.data, events).ok_or(Error::Truncated)? as usize;
                for slot in 0..event_count {
                    let (_, offset) = read_ref(self.data, events + 4 + slot * 8).ok_or(Error::Truncated)?;
                    if offset == -1 {
                        continue;
                    }
                    let at = (events as i64 + i64::from(offset)) as usize;
                    let bytes = self.data.get(at..at + 12).ok_or(Error::Truncated)?;
                    let position = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                    let length = f32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
                    let index = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
                    item.events.push((position, length, index));
                }
            }
        }
        if note_offset != -1 {
            let table = (off as i64 + i64::from(note_offset)) as usize;
            let count = u32_at(self.data, table).ok_or(Error::Truncated)? as usize;
            for index in 0..count {
                let (_, offset) = read_ref(self.data, table + 4 + index * 8).ok_or(Error::Truncated)?;
                if offset == -1 {
                    item.notes.push(None);
                    continue;
                }
                let at = (table as i64 + i64::from(offset)) as usize;
                let wave_index = u32_at(self.data, at).ok_or(Error::Truncated)?;
                let values = self.flag_values(at + 4);
                let value = |bit: usize| values.iter().find(|(i, _)| *i == bit).map(|(_, v)| *v);
                let mut note = WsdNote {
                    wave_index,
                    org_key: (value(0).unwrap_or(60) & 0xFF) as u8,
                    volume: (value(1).unwrap_or(127) & 0xFF) as u8,
                    pan: (value(2).unwrap_or(64) & 0xFF) as u8,
                    pitch: f32::from_bits(value(3).unwrap_or(0x3F80_0000)),
                    attack: 127,
                    decay: 127,
                    sustain: 127,
                    hold: 127,
                    release: 127,
                };
                if let Some(envelope) = value(9) {
                    if envelope != 0xFFFF_FFFF {
                        let at = at + envelope as usize;
                        let (_, offset) = read_ref(self.data, at).ok_or(Error::Truncated)?;
                        if offset != -1 {
                            let start = (at as i64 + i64::from(offset)) as usize;
                            let bytes = self.data.get(start..start + 5).ok_or(Error::Truncated)?;
                            note.attack = bytes[0];
                            note.decay = bytes[1];
                            note.sustain = bytes[2];
                            note.hold = bytes[3];
                            note.release = bytes[4];
                        }
                    }
                }
                item.notes.push(Some(note));
            }
        }
        Ok(item)
    }
}

/// One rendered event: its position in seconds, its samples and its left and right gains.
type Layer = (f64, Vec<f64>, f64, f64);

/// Renders one wave-sound item to stereo i16 at the given rate.
pub fn render_wsd<F>(item: &WsdItem, rate: f64, base_vol: i32, mut wave_of: F) -> Result<(Vec<i16>, Vec<i16>), Error>
where
    F: FnMut(u32) -> Option<(Vec<i16>, f64, bool, f64)>,
{
    let events: Vec<(f32, f32, u32)> =
        if item.events.is_empty() { (0..item.notes.len()).map(|index| (0.0, 0.0, index as u32)).collect() } else { item.events.clone() };
    let mut rendered: Vec<Layer> = Vec::new();
    let clock_samples = rate / DRIVER_HZ;
    for (position, _length, index) in events {
        let Some(Some(note)) = item.notes.get(index as usize) else { continue };
        let Some((samples, wave_rate, _, _)) = wave_of(note.wave_index) else {
            continue;
        };
        let ratio = f64::from(note.pitch) * f64::from(item.pitch);
        let inc = wave_rate * ratio / rate;
        if inc <= 0.0 {
            continue;
        }
        let len = samples.len();
        let total = (len as f64 / inc) as usize;
        let volume_db = cnv_sust(base_vol) + cnv_sust(i32::from(note.volume)) + cnv_sust(127);
        let attack_level = cnv_attack(i32::from(note.attack));
        let decay_rate = cnv_fall(i32::from(note.decay));
        let sustain_level = cnv_sust(i32::from(note.sustain)) << 7;
        let mut ampl = AMPL_THRESHOLD;
        let mut state = 0u8;
        let pan = (i32::from(note.pan) - 64 + i32::from(item.pan) - 64 + 64).clamp(0, 127);
        let mut out: Vec<f64> = Vec::with_capacity(total);
        let mut next_clock = 0.0f64;
        let mut amp = 0.0f64;
        let mut pointer = 0.0f64;
        for step in 0..total {
            if step as f64 >= next_clock {
                if state == 0 {
                    let mut new_ampl = ampl;
                    let old_ampl = ampl >> 7;
                    loop {
                        new_ampl = cdiv(new_ampl * attack_level, 256);
                        if (new_ampl >> 7) != old_ampl {
                            break;
                        }
                    }
                    ampl = new_ampl;
                    if ampl == 0 {
                        state = 1;
                    }
                } else if state == 1 {
                    ampl -= decay_rate;
                    if ampl <= sustain_level {
                        ampl = sustain_level;
                        state = 2;
                    }
                }
                let total_db = ((ampl >> 7) + volume_db).clamp(-AMPL_K, 0);
                amp = 10.0f64.powf(f64::from(total_db) / 160.0);
                next_clock += clock_samples;
            }
            let index = pointer as usize;
            if index >= len {
                break;
            }
            let frac = pointer - index as f64;
            let s0 = f64::from(samples[index]);
            let s1 = if index + 1 < len { f64::from(samples[index + 1]) } else { 0.0 };
            out.push((s0 + (s1 - s0) * frac) * amp);
            pointer += inc;
        }
        let pan = pan as f64;
        let vol_l = if pan <= 64.0 { 1.0 } else { (127.0 - pan) / 63.0 };
        let vol_r = if pan >= 64.0 { 1.0 } else { pan / 64.0 };
        rendered.push((f64::from(position), out, vol_l, vol_r));
    }

    let mut end = 0usize;
    for (position, samples, _, _) in &rendered {
        end = end.max((position * rate) as usize + samples.len());
    }
    let mut left = vec![0.0; end];
    let mut right = vec![0.0; end];
    for (position, samples, vol_l, vol_r) in &rendered {
        let offset = (position * rate) as usize;
        for (index, value) in samples.iter().enumerate() {
            if offset + index < end {
                left[offset + index] += value * vol_l;
                right[offset + index] += value * vol_r;
            }
        }
    }
    let clip = |values: &[f64]| -> Vec<i16> { values.iter().map(|&value| value.max(-32768.0).min(32767.0) as i16).collect() };
    Ok((clip(&left), clip(&right)))
}
