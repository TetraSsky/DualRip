"""ARM11 program image of a 3DS game, from its .code section and ExHeader."""

import struct

from ...formats.ctr.rom import MEDIA_UNIT, _cia_content0

class Image:
    """A program image with its code and memory layout."""

    def __init__(self, code, exheader):
        self.code = bytes(code)
        self.exheader = bytes(exheader)
        ta, _, ts = struct.unpack_from('<III', exheader, 0x10)
        ra, _, rs = struct.unpack_from('<III', exheader, 0x20)
        da, _, ds = struct.unpack_from('<III', exheader, 0x30)
        bss = struct.unpack_from('<I', exheader, 0x3C)[0]
        self.layout = (ta, ts, ra, rs, da, ds, bss)
        self.text_size = ts

def blz_decompress(src):
    """Decompressed bytes of BLZ-packed .code."""
    top_bottom, grow = struct.unpack_from('<II', src, len(src) - 8)
    out = bytearray(len(src) + grow)
    out[:len(src)] = src
    i = len(src) - (top_bottom >> 24)
    stop = len(src) - (top_bottom & 0xFFFFFF)
    o = len(out)
    while i > stop:
        i -= 1
        control = src[i]
        for _ in range(8):
            if i <= stop or o <= 0:
                break
            if control & 0x80:
                i -= 2
                seg = src[i] | (src[i + 1] << 8)
                size, seg = ((seg >> 12) & 15) + 3, (seg & 0x0FFF) + 2
                for _ in range(size):
                    data = out[o + seg]
                    o -= 1
                    out[o] = data
            else:
                i -= 1
                o -= 1
                out[o] = src[i]
            control = (control << 1) & 0xFF
    return bytes(out)

def _ncch_offset(rom_path):
    """Offset of the NCCH in a decrypted image, or None."""
    if rom_path.lower().endswith('.cia'):
        return _cia_content0(rom_path)
    with open(rom_path, 'rb') as f:
        header = f.read(0x200)
    if header[0x100:0x104] != b'NCSD':
        return None
    return struct.unpack_from('<I', header, 0x120)[0] * MEDIA_UNIT

def _plain(rom_path):
    at = _ncch_offset(rom_path)
    if at is None:
        return None
    with open(rom_path, 'rb') as f:
        f.seek(at)
        ncch = f.read(0x200)
        if ncch[0x100:0x104] != b'NCCH' or not ncch[0x18F] & 0x4:
            return None # NoCrypto flag not set, the program is encrypted
        exheader = f.read(0x800)
        exefs, = struct.unpack_from('<I', ncch, 0x1A0)
        f.seek(at + exefs * MEDIA_UNIT)
        header = f.read(0x200)
        for k in range(10):
            name, offset, size = struct.unpack_from('<8sII', header, 16 * k)
            if name.rstrip(b'\0') == b'.code':
                f.seek(at + exefs * MEDIA_UNIT + 0x200 + offset)
                code = f.read(size)
                break
        else:
            return None
    return Image(blz_decompress(code) if exheader[0x0D] & 1 else code, exheader)

def _encrypted(reader):
    from pyctr.type.ncch import NCCHSection
    ncch = reader.contents[0]
    exefs = ncch.exefs
    exefs.decompress_code()
    code = exefs._code_dec
    if code is None:
        with exefs.open('.code') as f:
            code = f.read()
    with ncch.open_raw_section(NCCHSection.ExtendedHeader) as f:
        exheader = f.read(0x800)
    return Image(code, exheader)

def rom_image(rom_path, reader=None):
    """Program image of a ROM, or None when it cannot be read."""
    try:
        found = _plain(rom_path)
        if found is None and reader is not None and hasattr(reader, 'contents'):
            found = _encrypted(reader)
        return found
    except (OSError, struct.error, ValueError, IndexError, KeyError, AttributeError):
        return None
