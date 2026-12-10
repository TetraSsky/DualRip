"""Extract SDAT files from a .nds ROM."""

from __future__ import annotations

import ndspy.rom
import ndspy.soundArchive

from ...engine.lle import SoundProgram

def _quick_stats(sdat_data: bytes) -> dict:
    """Record counts per type from an SDAT header."""
    sdat = ndspy.soundArchive.SDAT(sdat_data)
    return {
        'seqarcs': sum(1 for _, a in sdat.sequenceArchives if a is not None),
        'sseqs': sum(1 for _, s in sdat.sequences if s is not None),
        'strms': sum(1 for _, s in sdat.streams if s is not None),
        'banks': sum(1 for _, b in sdat.banks if b is not None),
        'swars': sum(1 for _, w in sdat.waveArchives if w is not None),
    }

def find_sdats_in_rom(nds_path: str) -> list[dict]:
    """SDAT descriptors found in a .nds ROM, one per SDAT file."""
    with open(nds_path, 'rb') as f:
        image = f.read()
    rom = ndspy.rom.NintendoDSRom(image)
    found = []
    program = None
    for idx, data in enumerate(rom.files):
        if len(data) >= 4 and bytes(data[:4]) == b'SDAT':
            raw = bytes(data)
            stats = _quick_stats(raw)
            if not found:
                program = SoundProgram.from_rom(image)
            found.append({
                'index': idx,
                'size': len(raw),
                'data': raw,
                'program': program, # ARM7 sound driver of the ROM
                **stats,
            })
    if not found:
        raise ValueError(f'No SDAT file found in {nds_path!r}')
    return found
