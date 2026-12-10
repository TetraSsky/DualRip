"""ARM7 program of a .nds ROM, its main part and the sections copied at boot."""
import struct

MAGIC = struct.pack('<II', 0xDEC00621, 0x2106C0DE) # marks the end of the code settings in SDK 5 programs

def _settings(code, ram, pointer):
    """Offset of the code settings (copy table begin and end, data begin), or None."""
    end = ram + len(code)
    found = []
    m = code.find(MAGIC)
    if m >= 0x1C:
        found.append(m - 0x1C)
    if ram < pointer <= end:
        at = struct.unpack_from('<I', code, pointer - ram - 4)[0] - ram if pointer - ram >= 4 else -1
        if 0 <= at <= len(code) - 12:
            found.append(at)
    i = code.find(struct.pack('<I', end))
    while i != -1:
        if i >= 4:
            found.append(i - 4) # copy table is the last item of the program
        i = code.find(struct.pack('<I', end), i + 4)
    for at in found:
        begin, stop, data = struct.unpack_from('<3I', code, at)
        if not (ram <= data <= begin < stop <= end):
            continue
        for size in (12, 16): # 16-byte entries in TWL programs
            if (stop - begin) % size:
                continue
            total = sum(struct.unpack_from('<2I', code, begin - ram + k)[1] for k in range(0, stop - begin, size))
            if data + total == begin:
                return begin - ram, stop - ram, data - ram, size
    return None

def arm7_sections(rom):
    """[(ram address, bytes)] of the ARM7 program in a ROM image."""
    off, _entry, ram, size = struct.unpack_from('<IIII', rom, 0x30)
    code = bytes(rom[off:off + size])
    pointer = struct.unpack_from('<I', rom, 0x6C)[0]
    s = _settings(code, ram, pointer)
    if s is None:
        return [(ram, code)]
    begin, stop, data, entry = s
    out = [(ram, code[:data])]
    for k in range(begin, stop, entry):
        addr, length = struct.unpack_from('<2I', code, k)
        out.append((addr, code[data:data + length]))
        data += length
    return out
