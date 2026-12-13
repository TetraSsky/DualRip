//! Python-compatible text: reprs, int parsing and exception messages.

/// Returns the repr of a str, as Python prints it.
pub fn repr_str(text: &str) -> String {
    let quote = if text.contains('\'') && !text.contains('"') { '"' } else { '\'' };
    let mut out = String::from(quote);
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Returns the repr of bytes, as Python prints it.
pub fn repr_bytes(bytes: &[u8]) -> String {
    let quote = if bytes.contains(&b'\'') && !bytes.contains(&b'"') { b'"' } else { b'\'' };
    let mut out = String::from("b");
    out.push(quote as char);
    for &byte in bytes {
        match byte {
            b'\\' => out.push_str("\\\\"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            b'\t' => out.push_str("\\t"),
            b if b == quote => {
                out.push('\\');
                out.push(quote as char);
            }
            0x20..=0x7e => out.push(byte as char),
            other => out.push_str(&format!("\\x{other:02x}")),
        }
    }
    out.push(quote as char);
    out
}

/// Returns the value of decimal text as Python's int() parses it, or the ValueError message when invalid.
pub fn parse_int(text: &str) -> Result<i64, String> {
    let invalid = || format!("invalid literal for int() with base 10: {}", repr_str(text));
    let body = text.trim();
    let digits = body.strip_prefix(['+', '-']).unwrap_or(body);
    let well_formed = !digits.is_empty()
        && !digits.starts_with('_')
        && !digits.ends_with('_')
        && !digits.contains("__")
        && digits.chars().all(|c| c.is_ascii_digit() || c == '_');
    if !well_formed {
        return Err(invalid());
    }
    body.replace('_', "").parse().map_err(|_| invalid())
}

/// Returns the struct.unpack_from error message, or None when the buffer holds the read.
pub fn unpack_short(len: usize, at: usize, size: usize) -> Option<String> {
    (len < at + size).then(|| {
        format!(
            "unpack_from requires a buffer of at least {} bytes for unpacking {size} bytes at offset {at} (actual buffer size is {len})",
            at + size
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strings_repr_like_python() {
        assert_eq!(repr_str("abc"), "'abc'");
        assert_eq!(repr_str("it's"), "\"it's\"");
        assert_eq!(repr_str("a\\b\n"), "'a\\\\b\\n'");
        assert_eq!(repr_str("\u{1}"), "'\\x01'");
    }

    #[test]
    fn bytes_repr_like_python() {
        assert_eq!(repr_bytes(b"nope"), "b'nope'");
        assert_eq!(repr_bytes(&[0, 1, b'A', 0xff]), "b'\\x00\\x01A\\xff'");
    }

    #[test]
    fn ints_parse_like_python() {
        assert_eq!(parse_int(" 12 "), Ok(12));
        assert_eq!(parse_int("-3"), Ok(-3));
        assert_eq!(parse_int("+4"), Ok(4));
        assert_eq!(parse_int("1_000"), Ok(1000));
        assert_eq!(parse_int("abc"), Err("invalid literal for int() with base 10: 'abc'".to_string()));
        assert_eq!(parse_int(""), Err("invalid literal for int() with base 10: ''".to_string()));
        assert!(parse_int("1__0").is_err());
        assert!(parse_int("-").is_err());
    }

    #[test]
    fn short_buffers_name_the_read() {
        assert_eq!(unpack_short(24, 20, 4), None);
        assert_eq!(
            unpack_short(21, 20, 4).unwrap(),
            "unpack_from requires a buffer of at least 24 bytes for unpacking 4 bytes at offset 20 (actual buffer size is 21)"
        );
    }
}
