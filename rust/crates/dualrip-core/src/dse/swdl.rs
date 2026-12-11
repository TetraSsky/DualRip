//! SWDL bank parsing, with its wavi samples and prgi programs.

use super::adpcm;
use super::Error;

/// Reads a little-endian u16 at offset at, None when out of range.
fn u16_at(data: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*data.get(at)?, *data.get(at + 1)?]))
}

/// Reads a little-endian u32 at offset at, None when out of range.
fn u32_at(data: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes([*data.get(at)?, *data.get(at + 1)?, *data.get(at + 2)?, *data.get(at + 3)?]))
}

/// Reads a signed byte at offset at, None when out of range.
fn i8_at(data: &[u8], at: usize) -> Option<i8> {
    Some(*data.get(at)? as i8)
}

/// One wavi sample entry, with its format and its place in the pcmd block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sample {
    pub id: u16,
    pub format: u16,
    pub root_key: i8,
    pub fine_tune: i8,
    pub coarse_tune: i8,
    pub volume: i8,
    pub pan: i8,
    pub loop_enabled: bool,
    pub sample_rate: u32,
    pub loop_beg: u32,
    pub loop_len: u32,
    pub raw_pos: u32,
    pub raw_len: usize,
}

/// One prgi split: a key and velocity range mapped to a sample with an envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Split {
    pub sample_id: u16,
    pub bend_range: u8,
    pub low_key: i8,
    pub high_key: i8,
    pub low_vel: i8,
    pub high_vel: i8,
    pub fine_tune: i8,
    pub coarse_tune: i8,
    pub root_key: i8,
    pub volume: i8,
    pub pan: i8,
    pub env_on: bool,
    pub env_mult: u8,
    pub atk_vol: i8,
    pub attack: i8,
    pub decay: i8,
    pub sustain: i8,
    pub hold: i8,
    pub decay2: i8,
    pub release: i8,
}

/// One prgi program and its splits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub id: u16,
    pub volume: i8,
    pub pan: i8,
    pub splits: Vec<Split>,
}

/// A parsed SWDL bank, samples and programs sorted by identifier.
#[derive(Debug, Clone, Default)]
pub struct Swdl {
    pub is_sample_bank: bool,
    pub nb_wavi: u16,
    pub nb_prgi: u16,
    pub samples: Vec<Sample>,
    pub programs: Vec<Program>,
    pub pcmd: Vec<u8>,
}

/// Returns the wavi, prgi, kgrp, pcmd and eod chunks as (label, payload offset, length), walking the sixteen-aligned chain.
fn chunks(data: &[u8]) -> Vec<([u8; 4], usize, usize)> {
    let mut out = Vec::new();
    let mut at = 0x50usize;
    while at + 16 < data.len() {
        let label: [u8; 4] = match data.get(at..at + 4) {
            Some(label) => [label[0], label[1], label[2], label[3]],
            None => break,
        };
        if matches!(&label, b"wavi" | b"prgi" | b"kgrp" | b"pcmd" | b"eod ") {
            let len = u32_at(data, at + 0x0C).unwrap_or(0) as usize;
            out.push((label, at + 0x10, len));
            if &label == b"eod " {
                break;
            }
            at = (at + 0x10 + len + 15) & !15;
        } else {
            at += 4;
        }
    }
    out
}

impl Swdl {
    /// Returns the bank parsed from a SWDL file, or an error when it is not one or is truncated.
    pub fn parse(data: &[u8]) -> Result<Swdl, Error> {
        if data.get(0..4) != Some(b"swdl") {
            return Err(Error::NotSwdl);
        }
        let mut bank = Swdl {
            is_sample_bank: data.get(0x0E).copied().unwrap_or(0) != 0,
            nb_wavi: u16_at(data, 0x46).ok_or(Error::Truncated)?,
            nb_prgi: u16_at(data, 0x48).ok_or(Error::Truncated)?,
            ..Swdl::default()
        };
        let found = chunks(data);
        let pcmd = found.iter().find(|(label, _, _)| label == b"pcmd");
        if let Some((_, at, len)) = pcmd {
            bank.pcmd = crate::slice(data, *at, *at + *len).to_vec();
        }
        for (label, base, _len) in &found {
            if label == b"wavi" {
                bank.parse_wavi(data, *base, pcmd.map(|(_, at, len)| (*at, *len)))?;
            } else if label == b"prgi" {
                bank.parse_prgi(data, *base)?;
            }
        }
        bank.samples.sort_by_key(|sample| sample.id);
        bank.programs.sort_by_key(|program| program.id);
        Ok(bank)
    }

    /// Fills the samples from the wavi table, with their raw PCM ranges taken from the pcmd chunk.
    fn parse_wavi(&mut self, data: &[u8], base: usize, pcmd: Option<(usize, usize)>) -> Result<(), Error> {
        for index in 0..self.nb_wavi as usize {
            let pointer = u16_at(data, base + index * 2).ok_or(Error::Truncated)?;
            if pointer == 0 {
                continue;
            }
            let at = base + pointer as usize;
            let format = u16_at(data, at + 0x12).ok_or(Error::Truncated)?;
            let sample_rate = u32_at(data, at + 0x20).ok_or(Error::Truncated)?;
            let position = u32_at(data, at + 0x24).ok_or(Error::Truncated)?;
            let loop_beg_raw = u32_at(data, at + 0x28).ok_or(Error::Truncated)?;
            let loop_len_raw = u32_at(data, at + 0x2C).ok_or(Error::Truncated)?;
            let (loop_beg, loop_len) = match format {
                0x200 => ((loop_beg_raw.saturating_sub(1)) * 8, loop_len_raw * 8),
                0x100 => (loop_beg_raw * 2, loop_len_raw * 2),
                _ => (loop_beg_raw * 4, loop_len_raw * 4),
            };
            let wanted = ((loop_beg_raw as usize) + (loop_len_raw as usize)) * 4;
            let raw_len = match pcmd {
                Some((_, len)) => wanted.min(len.saturating_sub(position as usize)),
                None => 0,
            };
            self.samples.push(Sample {
                id: u16_at(data, at + 0x02).ok_or(Error::Truncated)?,
                format,
                fine_tune: i8_at(data, at + 0x04).ok_or(Error::Truncated)?,
                coarse_tune: i8_at(data, at + 0x05).ok_or(Error::Truncated)?,
                root_key: i8_at(data, at + 0x06).ok_or(Error::Truncated)?,
                volume: i8_at(data, at + 0x08).ok_or(Error::Truncated)?,
                pan: i8_at(data, at + 0x09).ok_or(Error::Truncated)?,
                loop_enabled: data.get(at + 0x15).copied().unwrap_or(0) != 0,
                sample_rate,
                loop_beg,
                loop_len,
                raw_pos: position,
                raw_len,
            });
        }
        Ok(())
    }

    /// Fills the programs from the prgi table, with their splits.
    fn parse_prgi(&mut self, data: &[u8], base: usize) -> Result<(), Error> {
        for index in 0..self.nb_prgi as usize {
            let pointer = u16_at(data, base + index * 2).ok_or(Error::Truncated)?;
            if pointer == 0 {
                continue;
            }
            let at = base + pointer as usize;
            let id = u16_at(data, at).ok_or(Error::Truncated)?;
            let split_count = u16_at(data, at + 2).ok_or(Error::Truncated)?;
            let lfo_count = data.get(at + 0x0B).copied().ok_or(Error::Truncated)? as usize;
            let mut program = Program {
                id,
                volume: i8_at(data, at + 0x04).ok_or(Error::Truncated)?,
                pan: i8_at(data, at + 0x05).ok_or(Error::Truncated)?,
                splits: Vec::new(),
            };
            let first = at + 0x10 + lfo_count * 0x10 + 0x10;
            for k in 0..split_count as usize {
                let s = first + k * 0x30;
                program.splits.push(Split {
                    sample_id: u16_at(data, s + 0x12).ok_or(Error::Truncated)?,
                    bend_range: data.get(s + 0x02).copied().ok_or(Error::Truncated)?,
                    low_key: i8_at(data, s + 0x04).ok_or(Error::Truncated)?,
                    high_key: i8_at(data, s + 0x05).ok_or(Error::Truncated)?,
                    low_vel: i8_at(data, s + 0x08).ok_or(Error::Truncated)?,
                    high_vel: i8_at(data, s + 0x09).ok_or(Error::Truncated)?,
                    fine_tune: i8_at(data, s + 0x14).ok_or(Error::Truncated)?,
                    coarse_tune: i8_at(data, s + 0x15).ok_or(Error::Truncated)?,
                    root_key: i8_at(data, s + 0x16).ok_or(Error::Truncated)?,
                    volume: i8_at(data, s + 0x18).ok_or(Error::Truncated)?,
                    pan: i8_at(data, s + 0x19).ok_or(Error::Truncated)?,
                    env_on: data.get(s + 0x20).copied().unwrap_or(0) != 0,
                    env_mult: data.get(s + 0x21).copied().ok_or(Error::Truncated)?,
                    atk_vol: i8_at(data, s + 0x28).ok_or(Error::Truncated)?,
                    attack: i8_at(data, s + 0x29).ok_or(Error::Truncated)?,
                    decay: i8_at(data, s + 0x2A).ok_or(Error::Truncated)?,
                    sustain: i8_at(data, s + 0x2B).ok_or(Error::Truncated)?,
                    hold: i8_at(data, s + 0x2C).ok_or(Error::Truncated)?,
                    decay2: i8_at(data, s + 0x2D).ok_or(Error::Truncated)?,
                    release: i8_at(data, s + 0x2E).ok_or(Error::Truncated)?,
                });
            }
            self.programs.push(program);
        }
        Ok(())
    }

    /// Returns the decoded samples of one wavi entry, empty for formats other than ADPCM and linear 16-bit.
    pub fn sample_pcm(&self, sample: &Sample) -> Vec<i16> {
        let start = (sample.raw_pos as usize).min(self.pcmd.len());
        let end = (start + sample.raw_len).min(self.pcmd.len());
        let raw = &self.pcmd[start..end];
        match sample.format {
            0x200 => adpcm::decode(raw),
            0x100 => raw.chunks_exact(2).map(|pair| i16::from_le_bytes([pair[0], pair[1]])).collect(),
            _ => Vec::new(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_chunk(data: &mut Vec<u8>, label: &[u8; 4], payload: &[u8]) {
        while data.len() % 16 != 0 {
            data.push(0);
        }
        data.extend_from_slice(label);
        data.extend_from_slice(&[0u8; 8]);
        data.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        data.extend_from_slice(payload);
    }

    fn bank() -> Vec<u8> {
        let mut data = vec![0u8; 0x50];
        data[0..4].copy_from_slice(b"swdl");
        data[0x0E] = 1;
        data[0x40..0x44].copy_from_slice(&0x40u32.to_le_bytes());
        data[0x46..0x48].copy_from_slice(&1u16.to_le_bytes());
        data[0x48..0x4A].copy_from_slice(&1u16.to_le_bytes());

        let mut wavi = vec![0u8; 4 + 0x30];
        wavi[0..2].copy_from_slice(&4u16.to_le_bytes());
        let s = 4;
        wavi[s + 0x02..s + 0x04].copy_from_slice(&7u16.to_le_bytes());
        wavi[s + 0x04] = 3;
        wavi[s + 0x06] = 60;
        wavi[s + 0x08] = 100;
        wavi[s + 0x12..s + 0x14].copy_from_slice(&0x100u16.to_le_bytes());
        wavi[s + 0x15] = 1;
        wavi[s + 0x20..s + 0x24].copy_from_slice(&32000u32.to_le_bytes());
        wavi[s + 0x28..s + 0x2C].copy_from_slice(&2u32.to_le_bytes());
        wavi[s + 0x2C..s + 0x30].copy_from_slice(&2u32.to_le_bytes());
        push_chunk(&mut data, b"wavi", &wavi);

        let mut prgi = vec![0u8; 4 + 0x20 + 0x30];
        prgi[0..2].copy_from_slice(&4u16.to_le_bytes());
        let p = 4;
        prgi[p..p + 2].copy_from_slice(&9u16.to_le_bytes());
        prgi[p + 2..p + 4].copy_from_slice(&1u16.to_le_bytes());
        prgi[p + 4] = 90;
        let sp = p + 0x20;
        prgi[sp + 0x02] = 2;
        prgi[sp + 0x04] = 10;
        prgi[sp + 0x05] = 110;
        prgi[sp + 0x12..sp + 0x14].copy_from_slice(&7u16.to_le_bytes());
        prgi[sp + 0x16] = 60;
        prgi[sp + 0x20] = 1;
        prgi[sp + 0x21] = 1;
        push_chunk(&mut data, b"prgi", &prgi);

        push_chunk(&mut data, b"pcmd", &vec![0x5Au8; 0x40]);
        push_chunk(&mut data, b"eod ", &[]);
        data
    }

    #[test]
    fn rejects_a_file_without_the_magic() {
        assert_eq!(Swdl::parse(b"nope").unwrap_err(), Error::NotSwdl);
    }

    #[test]
    fn reads_header_sample_and_program() {
        let bank = Swdl::parse(&bank()).unwrap();
        assert!(bank.is_sample_bank);
        assert_eq!(bank.samples.len(), 1);
        let sample = &bank.samples[0];
        assert_eq!(sample.id, 7);
        assert_eq!(sample.format, 0x100);
        assert_eq!(sample.sample_rate, 32000);
        assert!(sample.loop_enabled);
        assert_eq!(sample.root_key, 60);
        assert_eq!(sample.loop_beg, 4);
        assert_eq!(sample.loop_len, 4);
        assert_eq!(sample.raw_len, 16);

        assert_eq!(bank.programs.len(), 1);
        let program = &bank.programs[0];
        assert_eq!(program.id, 9);
        assert_eq!(program.splits.len(), 1);
        let split = &program.splits[0];
        assert_eq!(split.sample_id, 7);
        assert_eq!(split.low_key, 10);
        assert_eq!(split.high_key, 110);
        assert_eq!(split.bend_range, 2);
        assert!(split.env_on);
        assert_eq!(split.env_mult, 1);
        assert_eq!(split.root_key, 60);
    }
}
