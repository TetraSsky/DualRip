//! 3DS console crypto: AES-128, the key scrambler and the ARM9 boot ROM keys.

use crate::sha256;

/// Multiplies one byte by two in the AES field.
const fn xtime(b: u8) -> u8 {
    (b << 1) ^ if b & 0x80 != 0 { 0x1B } else { 0 }
}

/// Multiplies two bytes in the AES field.
const fn gmul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0;
    while b != 0 {
        if b & 1 != 0 {
            p ^= a;
        }
        a = xtime(a);
        b >>= 1;
    }
    p
}

/// Builds the AES substitution box at compile time.
const fn sbox() -> [u8; 256] {
    let mut s = [0u8; 256];
    let mut x = 0;
    while x < 256 {
        let mut inv = if x == 0 { 0 } else { 1u8 };
        let mut k = 0;
        while x != 0 && k < 254 {
            inv = gmul(inv, x as u8);
            k += 1;
        }
        s[x] = inv ^ inv.rotate_left(1) ^ inv.rotate_left(2) ^ inv.rotate_left(3) ^ inv.rotate_left(4) ^ 0x63;
        x += 1;
    }
    s
}

/// Inverts a substitution box.
const fn inverse_of(s: &[u8; 256]) -> [u8; 256] {
    let mut out = [0u8; 256];
    let mut x = 0;
    while x < 256 {
        out[s[x] as usize] = x as u8;
        x += 1;
    }
    out
}

/// Builds the combined SubBytes and MixColumns table of a substitution box.
const fn table(s: &[u8; 256]) -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut x = 0;
    while x < 256 {
        let v = s[x];
        t[x] = u32::from_be_bytes([gmul(v, 2), v, v, gmul(v, 3)]);
        x += 1;
    }
    t
}

/// Builds the multiplication table of one constant.
const fn times(k: u8) -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut x = 0;
    while x < 256 {
        t[x] = gmul(x as u8, k);
        x += 1;
    }
    t
}

/// AES substitution box.
const SBOX: [u8; 256] = sbox();
/// Multiplication table by 9, used by the inverse MixColumns.
const MUL9: [u8; 256] = times(9);
/// Multiplication table by 11, used by the inverse MixColumns.
const MUL11: [u8; 256] = times(11);
/// Multiplication table by 13, used by the inverse MixColumns.
const MUL13: [u8; 256] = times(13);
/// Multiplication table by 14, used by the inverse MixColumns.
const MUL14: [u8; 256] = times(14);
/// Inverse AES substitution box.
const INV_SBOX: [u8; 256] = inverse_of(&SBOX);
/// Combined SubBytes and MixColumns table of the forward cipher.
const TE: [u32; 256] = table(&SBOX);
/// Round constants of the AES key schedule.
const RCON: [u8; 10] = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36];

/// AES-128 with an expanded key.
#[derive(Clone)]
pub struct Aes128 {
    w: [u32; 44],
}

impl Aes128 {
    /// Expands a 128-bit key into the round key schedule.
    pub fn new(key: &[u8; 16]) -> Aes128 {
        let mut w = [0u32; 44];
        for i in 0..4 {
            w[i] = u32::from_be_bytes([key[4 * i], key[4 * i + 1], key[4 * i + 2], key[4 * i + 3]]);
        }
        for i in 4..44 {
            let mut t = w[i - 1];
            if i % 4 == 0 {
                let b = t.rotate_left(8).to_be_bytes();
                t = u32::from_be_bytes([SBOX[b[0] as usize], SBOX[b[1] as usize], SBOX[b[2] as usize], SBOX[b[3] as usize]])
                    ^ (u32::from(RCON[i / 4 - 1]) << 24);
            }
            w[i] = w[i - 4] ^ t;
        }
        Aes128 { w }
    }

    /// Encrypts one 16-byte block in place.
    pub fn encrypt(&self, block: &mut [u8; 16]) {
        let w = &self.w;
        let word = |b: &[u8; 16], i: usize| u32::from_be_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]);
        let mut s = [word(block, 0) ^ w[0], word(block, 1) ^ w[1], word(block, 2) ^ w[2], word(block, 3) ^ w[3]];
        let te = |x: u32, shift: u32| TE[((x >> (24 - shift)) & 0xFF) as usize].rotate_right(shift);
        for round in 1..10 {
            let mut t = [0u32; 4];
            for (c, out) in t.iter_mut().enumerate() {
                *out = te(s[c], 0) ^ te(s[(c + 1) % 4], 8) ^ te(s[(c + 2) % 4], 16) ^ te(s[(c + 3) % 4], 24) ^ w[4 * round + c];
            }
            s = t;
        }
        for c in 0..4 {
            let b = |x: u32, shift: u32| u32::from(SBOX[((x >> shift) & 0xFF) as usize]) << shift;
            let v = b(s[c], 24) | b(s[(c + 1) % 4], 16) | b(s[(c + 2) % 4], 8) | b(s[(c + 3) % 4], 0);
            block[4 * c..4 * c + 4].copy_from_slice(&(v ^ w[40 + c]).to_be_bytes());
        }
    }

    /// Decrypts one 16-byte block in place.
    pub fn decrypt(&self, block: &mut [u8; 16]) {
        let key = |round: usize, i: usize| (self.w[4 * round + i / 4] >> (24 - 8 * (i % 4))) as u8;
        let add = |state: &mut [u8; 16], round: usize| {
            for (i, v) in state.iter_mut().enumerate() {
                *v ^= key(round, i);
            }
        };
        let unshift_unsub = |state: &mut [u8; 16]| {
            let old = *state;
            for c in 0..4 {
                for r in 0..4 {
                    state[4 * c + r] = INV_SBOX[old[4 * ((c + 4 - r) % 4) + r] as usize];
                }
            }
        };
        let mut state = *block;
        add(&mut state, 10);
        for round in (1..10).rev() {
            unshift_unsub(&mut state);
            add(&mut state, round);
            for c in 0..4 {
                let a = [state[4 * c], state[4 * c + 1], state[4 * c + 2], state[4 * c + 3]];
                for r in 0..4 {
                    state[4 * c + r] =
                        MUL14[a[r] as usize] ^ MUL11[a[(r + 1) % 4] as usize] ^ MUL13[a[(r + 2) % 4] as usize] ^ MUL9[a[(r + 3) % 4] as usize];
                }
            }
        }
        unshift_unsub(&mut state);
        add(&mut state, 0);
        *block = state;
    }
}

/// Returns the normal key of a keyslot from its KeyX and KeyY.
pub fn scramble(key_x: u128, key_y: u128) -> [u8; 16] {
    (key_x.rotate_left(2) ^ key_y).wrapping_add(0x1FF9_E9AA_C5FE_0408_0245_91DC_5D52_768A).rotate_left(87).to_be_bytes()
}

/// SHA-256 hex digest of the protected half of a retail ARM9 boot ROM.
const BOOT9_PROTECTED: &str = "7331f7edece3dd33f2ab4bd0b3a5d607229fd19212c10b734cedcaf78c1a7b98";

/// KeyX of the NCCH keyslots, by slot number.
const NCCH_KEY_X: [(u8, u128); 3] = [
    (0x25, 0xCEE7_D8AB_30C0_0DAE_850E_F5E3_82AC_5AF3),
    (0x18, 0x82E9_C9BE_BFB8_BDB8_75EC_C0A0_7D47_4374),
    (0x1B, 0x45AD_0495_3992_C7C8_9372_4A9A_7BCE_6182),
];

/// Common key Y values, by common key index.
const COMMON_KEY_Y: [u128; 6] = [
    0xD07B_337F_9CA4_3859_32A2_E257_2323_2EB9,
    0x0C76_7230_F099_8F1C_4682_8202_FAAC_BE4C,
    0xC475_CB3A_B8C7_88BB_575E_12A1_0907_B8A4,
    0xE486_EEE3_D0C0_9C90_2F66_86D4_C06F_649F,
    0xED31_BA9C_04B0_6750_6C44_97A3_5B78_04FC,
    0x5E66_998A_B4E8_9316_0685_0FD7_A16D_D755,
];

/// Key of NCCH images flagged with the fixed system key.
pub const FIXED_SYSTEM_KEY: [u8; 16] = [0x52, 0x7C, 0xE6, 0x30, 0xA9, 0xCA, 0x30, 0x5F, 0x36, 0x96, 0xF3, 0xCD, 0xE9, 0x54, 0x19, 0x4B];

/// The keys of a retail ARM9 boot ROM that an encrypted image needs.
#[derive(Debug, Clone, Copy)]
pub struct Boot9 {
    ncch_x: u128,
    common_x: u128,
}

impl Boot9 {
    /// Returns the keys from a 64 KiB or 32 KiB boot ROM dump, or an error when it is not a retail one.
    pub fn parse(dump: &[u8]) -> Result<Boot9, String> {
        let protected = match dump.len() {
            0x10000 => &dump[0x8000..],
            0x8000 => dump,
            n => return Err(format!("wrong length: {n}")),
        };
        if sha256::hex(&sha256::digest(protected)) != BOOT9_PROTECTED {
            return Err("not a retail ARM9 boot ROM (checksum mismatch)".into());
        }
        let blob = &protected[0x5860..0x5C60];
        let at = |o: usize| u128::from_be_bytes(blob[o..o + 16].try_into().unwrap_or([0; 16]));
        Ok(Boot9 { ncch_x: at(0x170), common_x: at(0x1C0) })
    }

    /// Returns the KeyX of an NCCH keyslot, None for one this reader does not know.
    pub fn ncch_key_x(&self, slot: u8) -> Option<u128> {
        if slot == 0x2C {
            return Some(self.ncch_x);
        }
        NCCH_KEY_X.iter().find(|(s, _)| *s == slot).map(|(_, x)| *x)
    }

    /// Returns a ticket's title key, decrypted with its common key.
    pub fn title_key(&self, encrypted: &[u8; 16], common_index: usize, title_id: &[u8; 8]) -> Option<[u8; 16]> {
        let key_y = *COMMON_KEY_Y.get(common_index)?;
        let aes = Aes128::new(&scramble(self.common_x, key_y));
        let mut iv = [0u8; 16];
        iv[..8].copy_from_slice(title_id);
        let mut block = *encrypted;
        aes.decrypt(&mut block);
        for (b, v) in block.iter_mut().zip(iv) {
            *b ^= v;
        }
        Some(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex16(text: &str) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (i, b) in out.iter_mut().enumerate() {
            *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap();
        }
        out
    }

    #[test]
    fn aes_matches_the_fips_197_example() {
        let aes = Aes128::new(&hex16("000102030405060708090a0b0c0d0e0f"));
        let mut block = hex16("00112233445566778899aabbccddeeff");
        aes.encrypt(&mut block);
        assert_eq!(block, hex16("69c4e0d86a7b0430d8cdb78070b4c55a"));
        aes.decrypt(&mut block);
        assert_eq!(block, hex16("00112233445566778899aabbccddeeff"));
    }

    #[test]
    fn aes_matches_the_fips_197_key_expansion_example() {
        let aes = Aes128::new(&hex16("2b7e151628aed2a6abf7158809cf4f3c"));
        assert_eq!(aes.w[43], 0xb6630ca6);
        let mut block = hex16("3243f6a8885a308d313198a2e0370734");
        aes.encrypt(&mut block);
        assert_eq!(block, hex16("3925841d02dc09fbdc118597196a0b32"));
    }

    #[test]
    fn a_wrong_boot_rom_is_refused() {
        assert!(Boot9::parse(&[0u8; 0x8000]).is_err());
        assert!(Boot9::parse(&[0u8; 0x100]).is_err());
    }
}
