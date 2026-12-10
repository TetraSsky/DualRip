"""Renders sequences of a 3DS game's own nw::snd sound library on the DSP."""
import struct

import numpy as np

from ...formats.ctr.csar import nw4c_sections, read_ref, read_sized_ref, CGRP_INFO, CGRP_FILE
from ...formats.ctr.cseq import Cbnk
from ..lle.cpu import CpuError
from .image import rom_image
from .kernel import boot
from .locate import LocateError, locate
from .player import PlayerError
from .render import CtrLleRenderer, RATE

def cgrp_entries(data):
    """Map of file id to (offset, size) inside a CGRP blob."""
    secs = nw4c_sections(data, b'CGRP')
    info_off, _ = secs[CGRP_INFO]
    file_off, _ = secs[CGRP_FILE]
    base = info_off + 8
    count, = struct.unpack_from('<I', data, base)
    out = {}
    for i in range(count):
        _, roff = read_ref(data, base + 4 + i * 8)
        entry = base + roff
        fid, = struct.unpack_from('<I', data, entry)
        _, foff, fsize = read_sized_ref(data, entry + 4)
        if foff != 0xFFFFFFFF:
            out[fid] = (file_off + 8 + foff, fsize)
    return out

class CtrProgram:
    """A game's program with its sound library entry points and driver fields."""

    def __init__(self, image):
        self.image = image
        self._addresses = None
        self.start_candidate = None # start function that works
        self.release_field = None # channel field of a note's remaining length
        self.tick_field = None # track field and tick counter offset in it
        self.lfo_fields = None # channel fields of the LFO phase counters
        self._starts = (None, {}) # archive and sequence start offset by sound index

    @classmethod
    def from_rom(cls, rom_path, reader=None):
        """The ROM's program, or None when it cannot be read."""
        image = rom_image(rom_path, reader)
        return cls(image) if image is not None else None

    @property
    def addresses(self):
        """Entry points of the sound library, located on first access."""
        if self._addresses is None:
            self._addresses = locate(self.image, lambda: boot(self.image))
        return self._addresses

    def sequence_start(self, archive, index):
        """Start offset of a sound's sequence in its CSEQ data, or None."""
        if self._starts[0] is not archive:
            from ...formats.ctr.csar import Csar
            self._starts = (archive, {e.index: e.start_offset for e in Csar(archive).sounds})
        return self._starts[1].get(index)

    def knows_driver(self):
        """True when the tick, release and LFO fields are all known."""
        return self.tick_field is not None and self.release_field is not None and self.lfo_fields is not None

    def render(self, sound_index, archive, groups, files, hold_seconds=2.0, learn=False):
        """Int16 stereo audio, loop marks or None, and the loop flag of one sequence."""
        try:
            r = CtrLleRenderer(self, sound_index, archive, groups, files, hold_seconds, learn)
            parts = []
            while not r.finished:
                block = r.step()
                if block is not None:
                    parts.append(block)
        except (PlayerError, CpuError) as exc:
            raise RuntimeError(str(exc)) from exc
        audio = np.concatenate(parts) if parts else np.zeros((0, 2), dtype=np.int16)
        return audio, r.loop_marks, r.loop_detected

class SoundFiles:
    """Locations of an archive's grouped files, inside the archive or loose."""

    def __init__(self, archive, groups):
        self.archive = archive
        self.groups = groups # [(label, blob)]
        self.where = {} # file id -> {bytes: (group, offset, size)}
        for gi, (_label, blob) in enumerate(groups):
            for fid, (off, size) in cgrp_entries(blob).items():
                self.where.setdefault(fid, {}).setdefault(bytes(blob[off:off + size]), (gi, off, size))

    def data_of(self, fid, label):
        """Bytes of a file, from the archive or from the group variant matching the label."""
        csar = self.archive.csar
        internal = csar.file_data(fid)
        if internal:
            return internal
        variants = self.archive.group_variants.get(fid) or {}
        if len(variants) == 1:
            return next(iter(variants))
        if label:
            for fdata, labels in variants.items():
                if any(label in lb for lb in labels):
                    return fdata
        return None

    def plan(self, s):
        """Groups and file placements of a sequence, or None."""
        csar = self.archive.csar
        label = self.archive.ctx.prefer_group
        fids = [s.file_id]
        for b in s.bank_ids:
            if b == 0xFFFFFF:
                continue
            bfid = csar.banks[b][0]
            fids.append(bfid)
            bank = self.data_of(bfid, label)
            if bank is None:
                return None
            for war, _w in Cbnk(bank).waves:
                fids.append(csar.wars[war])
        fids = sorted(set(fids))
        if any(self.data_of(f, label) is None for f in fids):
            return None
        files, groups = [], {}
        for fid in fids:
            if csar.file_data(fid):
                continue
            gi, off, size = self.where[fid][bytes(self.data_of(fid, label))]
            groups[gi] = self.groups[gi][1]
            kind = csar.files[fid]
            # the in-memory archive answers with a file's declared offset first
            files.append((fid, gi, off, size, kind[1] if kind[0] == 'internal' else None))
        return groups, files

class RomProgram:
    """A ROM's program, loaded on first use and shared by its archives."""

    def __init__(self, rom_path, reader):
        self.rom_path = rom_path
        self.reader = reader
        self.done = False
        self.program = None

    def get(self):
        """The program with located entry points, or None when unavailable."""
        if not self.done:
            self.done = True
            image = rom_image(self.rom_path, self.reader)
            if image is None:
                return None
            program = CtrProgram(image)
            try:
                program.addresses
                self.program = program
            except (LocateError, CpuError):
                self.program = None
        return self.program
