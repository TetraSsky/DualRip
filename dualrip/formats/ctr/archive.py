"""Access to 3DS sound archives in a ROM or as loose .bcsar files."""

from __future__ import annotations
import os
import struct
from collections import OrderedDict
from . import cseq, cstm, cwsd
from .csar import Csar, CtrSoundEntry, safe
from .rom import open_romfs, romfs_walk
from ...engine.ctr import render_entry, render_wsd

# short label per detail kind
KIND_LABEL = {'sequence': 'seq', 'wave': 'wsd', 'stream': 'strm'}
KIND_TITLE = {'seq': 'Sequence sound (CSEQ)', 'wsd': 'Wave sound (CWSD)', 'strm': 'Stream (BCSTM)'}

def _csar_archives(reader, romfs, csar_paths, rom_path):
    rom_name = os.path.basename(rom_path)
    from ...engine.lle3ds import RomProgram
    program = RomProgram(rom_path, reader) # one program shared by all archives of the ROM
    ext_groups = []
    for p in romfs_walk(romfs):
        if p.lower().endswith('.bcgrp'):
            with romfs.open(p) as f:
                ext_groups.append((os.path.splitext(os.path.basename(p))[0], f.read()))
    archives = []
    for p in csar_paths:
        with romfs.open(p) as f:
            data = f.read()
        label = rom_name if len(csar_paths) == 1 else f'{rom_name} [{os.path.basename(p)}]'
        archives.append(CtrArchive(data, ext_groups, label, romfs=romfs, reader=reader, csar_dir=os.path.dirname(p), program=program))
    return archives

def find_csars_in_rom(rom_path, boot9=None):
    """List of CtrArchive objects for the .bcsar files of a ROM."""
    reader, romfs = open_romfs(rom_path, boot9=boot9)
    csar_paths = [p for p in romfs_walk(romfs) if p.lower().endswith('.bcsar')]
    if not csar_paths:
        raise ValueError(f'No .bcsar sound archive found in {rom_path!r}')
    return _csar_archives(reader, romfs, csar_paths, rom_path)

def open_ctr_rom(rom_path, boot9=None):
    """List of CtrArchive objects for a ROM, from its .bcsar files or loose streams."""
    reader, romfs = open_romfs(rom_path, boot9=boot9)
    csar_paths = [p for p in romfs_walk(romfs) if p.lower().endswith('.bcsar')]
    if csar_paths:
        return _csar_archives(reader, romfs, csar_paths, rom_path)
    streams = [p for p in romfs_walk(romfs) if p.lower().endswith('.bcstm')]
    if not streams:
        raise ValueError(f'No .bcsar archive or .bcstm stream found in {rom_path!r}')
    return [CtrArchive.from_streams(streams, os.path.basename(rom_path), romfs, reader)]

def open_bcsar(path):
    """CtrArchive of a loose .bcsar file, with .bcgrp groups from its extData folder."""
    with open(path, 'rb') as f:
        data = f.read()
    csar_dir = os.path.dirname(os.path.abspath(path))
    ext_groups = []
    extdata = os.path.join(csar_dir, 'extData')
    if os.path.isdir(extdata):
        for nm in sorted(os.listdir(extdata)):
            if nm.lower().endswith('.bcgrp'):
                with open(os.path.join(extdata, nm), 'rb') as f:
                    ext_groups.append((os.path.splitext(nm)[0], f.read()))
    return CtrArchive(data, ext_groups, os.path.basename(path), csar_dir=csar_dir)

def _counting_lookup(lookup, stats):
    """Bank lookup wrapper counting note requests and rejections."""
    def counted(bank_no, program, key, vel):
        region = lookup(bank_no, program, key, vel)
        stats['notes'] = stats.get('notes', 0) + 1
        if region is None:
            stats['rejected'] = stats.get('rejected', 0) + 1
        return region
    return counted

class CtrArchive:
    """Parsed CSAR with group variants and a render context."""

    def __init__(self, csar_data, ext_groups, label, romfs=None, reader=None, csar_dir=None, program=None):
        self.label = label
        self._program = program
        self._ext_groups = ext_groups
        self._files = None
        self._learnt = False # set after the driver has played the sequences
        self._romfs = romfs
        self._reader = reader # keeps the reader's file handles alive
        self._csar_dir = csar_dir or ''
        self.csar = Csar(csar_data)
        self.group_variants = cseq.build_group_variants(self.csar, ext_groups)
        self.ctx = cseq.SoundContext(self.csar, self.group_variants)
        self.unapplied = {} # counts of commands parsed but not applied

        group_of = {}
        for gi, (first, last, gname) in enumerate(self.csar.sound_groups):
            for idx in range(first, last + 1):
                group_of[idx] = (gi, gname or 'group_%d' % gi)
        self.sounds = [s for s in self.csar.sounds if s.name]
        grouped = {}
        streams = []
        ungrouped = []
        for s in self.sounds:
            if KIND_LABEL[s.kind] == 'strm':
                streams.append(s)
            elif s.index in group_of:
                gi, gname = group_of[s.index]
                grouped.setdefault((gi, gname), []).append(s)
            else:
                ungrouped.append(s)
        self.folders = OrderedDict()
        self.folder_ids = {} # sound-set ordinal behind each folder key
        for (gi, gname), members in sorted(grouped.items()):
            key = '%03d_%s' % (gi, safe(gname))
            self.folders[key] = sorted(members, key=lambda s: s.name)
            self.folder_ids[key] = gi
        if streams:
            self.folders['STRM'] = sorted(streams, key=lambda s: s.name)
            self.folder_ids['STRM'] = None
        if ungrouped:
            self.folders['_ungrouped'] = sorted(ungrouped, key=lambda s: s.name)
            self.folder_ids['_ungrouped'] = None
        self._by_index = {s.index: s for s in self.sounds}
        self.banks = self.csar.banks
        self.wars = self.csar.wars
        self._stream_paths = {}

    @classmethod
    def from_streams(cls, stream_paths, label, romfs, reader):
        """CtrArchive over loose .bcstm streams without a CSAR index."""
        self = cls.__new__(cls)
        self.label = label
        self._program = None
        self._romfs = romfs
        self._reader = reader
        self._csar_dir = ''
        self.csar = None
        self.group_variants = {}
        self.ctx = None
        self.unapplied = {}
        self.banks = []
        self.wars = []
        self.sounds = []
        self._stream_paths = {}
        ordered = sorted(stream_paths, key=lambda p: (os.path.basename(p).lower(), p.lower()))
        for i, path in enumerate(ordered):
            s = CtrSoundEntry()
            s.index = i
            s.name = os.path.splitext(os.path.basename(path))[0]
            s.kind = 'stream'
            s.file_id = -1
            s.player_id = -1
            s.volume = None # loose streams have no volume field
            self.sounds.append(s)
            self._stream_paths[i] = path
        self.folders = OrderedDict()
        self.folder_ids = {}
        if self.sounds:
            self.folders['STRM'] = list(self.sounds)
            self.folder_ids['STRM'] = None
        self._by_index = {s.index: s for s in self.sounds}
        return self

    def sound(self, index):
        return self._by_index[index]

    def kind_label(self, s):
        return KIND_LABEL[s.kind]

    def counts(self):
        c = {'seq': 0, 'wsd': 0, 'strm': 0}
        for s in self.sounds:
            c[KIND_LABEL[s.kind]] += 1
        return c

    def bank_wave_archives(self, bank_index):
        """Sorted unique wave-archive indices used by a bank's wave table."""
        bank = self.ctx.bank(bank_index)
        return sorted({war for war, _wav_idx in bank.waves})

    def war_wave_count(self, war_index):
        """Wave count of one CWAR without decoding samples."""
        fid = self.csar.wars[war_index]
        blob = self.ctx.file_bytes(fid, 'war %d' % war_index)
        return len(cseq.parse_cwar(blob))

    def bank_name(self, bank_id):
        """CSAR name of a bank id, or None when the id is out of range."""
        if 0 <= bank_id < len(self.banks):
            return self.banks[bank_id][1]
        return None

    def stream_dir(self, index):
        """RomFS folder of a loose stream, empty for CSAR-backed archives."""
        path = self._stream_paths.get(index)
        return os.path.dirname(path) if path else ''

    def _stream_bytes(self, s):
        """Raw bytes of a stream sound."""
        if self.csar is None:
            return self._read_stream_file(self._stream_paths[s.index])
        entry = self.csar.files[s.file_id]
        if entry[0] != 'external':
            raise LookupError('stream file %d not external' % s.file_id)
        return self._read_stream_file(entry[1])

    def stream_format(self, s):
        """Codec, channel count and native rate of a stream, or None when unreadable."""
        try:
            info = cstm.StreamInfo(self._stream_bytes(s))
        except (LookupError, ValueError, OSError, IndexError, struct.error):
            return None
        return (cstm.CODEC_NAMES.get(info.codec, str(info.codec)), info.num_channels, info.sample_rate)

    def _read_stream_file(self, rel):
        """Bytes of an external stream file, given as a path relative to the CSAR."""
        path = (self._csar_dir + '/' + rel) if self._csar_dir else rel
        if self._romfs is not None:
            with self._romfs.open(path) as f:
                return f.read()
        with open(os.path.join(self._csar_dir, rel.replace('/', os.sep)), 'rb') as f:
            return f.read()

    def count_unused(self, members):
        """Number of sequence sounds whose body holds only the terminator."""
        blobs = {}
        unused = 0
        for s in members:
            if KIND_LABEL[s.kind] != 'seq':
                continue
            try:
                if s.file_id not in blobs:
                    blobs[s.file_id] = cseq.parse_cseq(self.ctx.file_bytes(s.file_id, 'seq'))[0]
            except (LookupError, ValueError):
                continue # ambiguous file, not counted
            blob = blobs[s.file_id]
            if blob[s.start_offset:s.start_offset + 1] == bytes((cseq.CSEQ_FIN,)):
                unused += 1
        return unused

    def may_use_driver(self):
        """Whether the archive may use the game's own driver."""
        p = self._program
        return p is not None and not (p.done and p.program is None)

    def driver(self):
        """The game's own driver program, or None."""
        return self._program.get() if self._program is not None else None

    def _render_lle(self, s):
        """Sequence rendered by the game's driver as (rate, chans, loop), or None."""
        program = self.driver()
        if program is None:
            return None
        self._learn_driver(program)
        return self._render_with(program, s)

    def _learn_driver(self, program):
        """Plays the sequences in index order until the driver knows what it needs."""
        if self._learnt:
            return
        self._learnt = True
        seqs = sorted({s.index: s for s in self.sounds if KIND_LABEL[s.kind] == 'seq'}.items())
        for _index, s in seqs:
            if program.knows_driver():
                return
            self._render_with(program, s, learn=True)

    def _render_with(self, program, s, learn=False):
        from ...engine.lle3ds import RATE, SoundFiles
        if self._files is None:
            groups = []
            for gfid, gname in self.csar.groups:
                blob = self.csar.file_data(gfid)
                if blob:
                    groups.append((gname or 'group_%d' % gfid, blob))
            self._files = SoundFiles(self, groups + list(self._ext_groups))
        plan = self._files.plan(s)
        if plan is None:
            return None # ambiguous or missing file
        try:
            audio, loop, _looped = program.render(s.index, self.csar.data, *plan, learn=learn)
        except RuntimeError:
            return None
        return RATE, [audio[:, 0].tolist(), audio[:, 1].tolist()], loop

    def sequence_blob(self, s):
        """Parsed CSEQ events blob of one sequenced sound."""
        return cseq.parse_cseq(self.ctx.file_bytes(s.file_id, 'seq'))[0]

    def set_prefer_group(self, name):
        """Sets the group whose label contains name as preferred for ambiguous variants."""
        self.ctx = cseq.SoundContext(self.csar, self.group_variants, name or None)

    def sequence_lookup(self, s):
        """Bank lookup callback of one sequenced sound."""
        return self.ctx.make_lookup(s.bank_ids)

    def stream_info(self, s):
        """Parsed header of a streamed sound."""
        return cstm.StreamInfo(self._stream_bytes(s))

    def stream_channels(self, s):
        """Channel count of a streamed sound."""
        return cstm.StreamInfo(self._stream_bytes(s)).num_channels

    def stream_layers(self, s):
        """Number of stereo layers of a streamed sound, one when its file cannot be read."""
        try:
            return max(1, self.stream_channels(s) // 2)
        except (LookupError, ValueError, OSError):
            return 1

    def _render_engine(self, s, rate, stats=None, counted=True):
        """Sound rendered by the engine renderer as (native_rate, chans, loop)."""
        blob, _labels = cseq.parse_cseq(self.ctx.file_bytes(s.file_id, 'seq'))
        lookup = self.ctx.make_lookup(s.bank_ids)
        if stats is not None:
            # start offset may point at a bare terminator
            stats['body empty'] = 1 if blob[s.start_offset:s.start_offset + 1] == bytes((cseq.CSEQ_FIN,)) else 0
            lookup = _counting_lookup(lookup, stats)
        chans, loop, unapplied = render_entry(blob, s.start_offset, lookup, rate, s.channel_prio or 64, base_vol=s.volume)
        for k, v in unapplied.items() if counted else ():
            self.unapplied[k] = self.unapplied.get(k, 0) + v
        return rate, chans, loop

    def render(self, s, rate, stats=None, layer=None):
        """Sound rendered as (native_rate, chans, loop)."""
        kind = KIND_LABEL[s.kind]
        if kind == 'strm':
            data = self._stream_bytes(s)
            info, chans = cstm.decode_cstm(data)
            loop = (info.loop_start, info.sample_count) if info.loop_flag else None
            if layer is not None:
                # one stereo layer of a multi-channel stream
                chans = chans[2 * layer:2 * layer + 2]
            return info.sample_rate, chans, loop
        if kind == 'seq':
            lle = self._render_lle(s)
            if lle is not None:
                if stats is not None and not any(any(c) for c in lle[1]):
                    # silent render, the engine renderer records the reason
                    self._render_engine(s, rate, stats, counted=False)
                return lle
            return self._render_engine(s, rate, stats)
        item = cwsd.Cwsd(self.ctx.file_bytes(s.file_id, 'wsd'))
        chans = render_wsd(self.ctx, item, s.wsd_index, rate, s.volume)
        return rate, chans, None
