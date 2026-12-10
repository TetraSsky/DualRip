"""SDAT container access."""

import struct
import ndspy.soundArchive
from .common import (
    BANK_WAVE_ARCHIVE_SLOTS,
    NNS_RECORD_COUNT_OFF,
    NO_WAVE_ARCHIVE,
)
from .sbnk import parse_sbnk
from .strm import Strm
from .swar import parse_swar

def _swar_wave_count(war):
    """Wave count of a wave archive without decoding samples."""
    raw = bytes(war.save()[0][: NNS_RECORD_COUNT_OFF + 4])
    return struct.unpack_from('<I', raw, NNS_RECORD_COUNT_OFF)[0]

class SeqArcEntry:
    """One entry of a sequence archive."""

    __slots__ = ('index', 'name', 'bank_id', 'volume', 'cpr', 'offset')

    def __init__(self, index, name, bank_id, volume, cpr, offset):
        self.index = index
        self.name = name
        self.bank_id = bank_id
        self.volume = volume
        self.cpr = cpr # channel priority base passed at runtime
        self.offset = offset # None for null/placeholder slots

class SeqArc:
    """Sequence archive with a shared event blob and its entry table."""

    __slots__ = ('arc_id', 'name', 'blob', 'entries')

    def __init__(self, arc_id, name, blob, entries):
        self.arc_id = arc_id
        self.name = name
        self.blob = blob
        self.entries = entries

# SSEQ header: 16 bytes, then DATA block. Offset at 0x18 points to events
# s sequence entry starts at offset 0 of the blob
SSEQ_EVENTS_PTR_OFF = 0x18

class SdatFile:
    """Read-only view over an SDAT file with cached parsing."""

    def __init__(self, path):
        self.path = path
        self._sdat = ndspy.soundArchive.SDAT.fromFile(path)
        self.program = None # s SDAT carries no driver code
        self._raw = None
        self._seqarc_cache = {}
        self._seq_cache = {}
        self._strm_cache = {}
        self._bank_cache = {}
        self._meta_cache = {}
        self._swar_cache = {}

    @classmethod
    def from_bytes(cls, data: bytes, label: str = '<ROM>', program=None) -> 'SdatFile':
        """SdatFile built from raw SDAT bytes and an optional ROM sound program."""
        inst = cls.__new__(cls)
        inst.path = label
        inst._sdat = ndspy.soundArchive.SDAT(data)
        inst.program = program
        inst._raw = bytes(data)
        inst._seqarc_cache = {}
        inst._seq_cache = {}
        inst._strm_cache = {}
        inst._bank_cache = {}
        inst._meta_cache = {}
        inst._swar_cache = {}
        return inst

    @property
    def seqarc_list(self):
        """[(arc_id, name, entry_count)] for every non-null archive."""
        out = []
        for i, (name, arc) in enumerate(self._sdat.sequenceArchives):
            if arc is not None:
                out.append((i, name or f'SEQARC_{i}', len(arc.sequences)))
        return out

    def seqarc(self, arc_id):
        if arc_id not in self._seqarc_cache:
            name, arc = self._sdat.sequenceArchives[arc_id]
            if arc is None:
                raise ValueError(f'sequence archive {arc_id} is null')
            entries = []
            for idx, (sname, seq) in enumerate(arc.sequences):
                if seq is None or seq.firstEventOffset is None:
                    entries.append(SeqArcEntry(idx, sname or f'SEQ_{idx}', None, None, None, None))
                else:
                    entries.append(SeqArcEntry(idx, sname or f'SEQ_{idx}', seq.bankID, seq.volume, seq.channelPressure, seq.firstEventOffset))
            self._seqarc_cache[arc_id] = SeqArc(arc_id, name or f'SEQARC_{arc_id}', bytes(arc.eventsData), entries)
        return self._seqarc_cache[arc_id]

    @property
    def sequence_list(self):
        """[(seq_id, name, bank_id)] for every non-null SSEQ."""
        out = []
        for i, (name, seq) in enumerate(self._sdat.sequences):
            if seq is not None:
                out.append((i, name or f'SSEQ_{i}', getattr(seq, 'bankID', None)))
        return out

    def sequence(self, seq_id):
        """Standalone SSEQ wrapped as a one-entry SeqArc."""
        if seq_id not in self._seq_cache:
            name, seq = self._sdat.sequences[seq_id]
            if seq is None:
                raise ValueError(f'sequence {seq_id} is null')
            raw = bytes(seq.save()[0])
            ev_off = struct.unpack_from('<I', raw, SSEQ_EVENTS_PTR_OFF)[0]
            blob = raw[ev_off:]
            sname = name or f'SSEQ_{seq_id}'
            entry = SeqArcEntry(seq_id, sname, seq.bankID, seq.volume, seq.channelPressure, 0)
            self._seq_cache[seq_id] = SeqArc(('SSEQ', seq_id), sname, blob, [entry])
        return self._seq_cache[seq_id]

    @property
    def stream_list(self):
        """[(stream_id, name, volume)] for every non-null STRM."""
        out = []
        for i, (name, st) in enumerate(self._sdat.streams):
            if st is not None:
                out.append((i, name or f'STRM_{i}', st.volume))
        return out

    def stream(self, stream_id):
        """Parsed STRM for one stream."""
        if stream_id not in self._strm_cache:
            name, st = self._sdat.streams[stream_id]
            if st is None:
                raise ValueError(f'stream {stream_id} is null')
            self._strm_cache[stream_id] = Strm(bytes(st.save()[0]))
        return self._strm_cache[stream_id]

    @property
    def bank_list(self):
        """[(bank_id, name or None, wave archive ids or None)] for every bank."""
        out = []
        for i, (name, bnk) in enumerate(self._sdat.banks):
            if bnk is None:
                out.append((i, name, None))
            else:
                out.append((i, name or f'BANK_{i}', list(bnk.waveArchiveIDs)[:BANK_WAVE_ARCHIVE_SLOTS]))
        return out

    @property
    def wave_archive_list(self):
        """[(war_id, name, wave_count)] for every non-null wave archive."""
        out = []
        for i, (name, war) in enumerate(self._sdat.waveArchives):
            if war is not None:
                out.append((i, name or f'SWAR_{i}', _swar_wave_count(war)))
        return out

    @property
    def num_banks(self):
        return len(self._sdat.banks)

    def bank_name(self, bid):
        if 0 <= bid < len(self._sdat.banks):
            return self._sdat.banks[bid][0]
        return None

    def bank_is_null(self, bid):
        return not 0 <= bid < len(self._sdat.banks) or self._sdat.banks[bid][1] is None

    def _bank_slot_ids(self, bnk):
        """Bank's wave-archive ids padded to the slot count, None for empty slots."""
        wids = []
        for wid in list(bnk.waveArchiveIDs)[:BANK_WAVE_ARCHIVE_SLOTS]:
            if wid is None or wid == NO_WAVE_ARCHIVE or self._sdat.waveArchives[wid][1] is None:
                wids.append(None)
            else:
                wids.append(wid)
        while len(wids) < BANK_WAVE_ARCHIVE_SLOTS:
            wids.append(None)
        return wids

    def bank_meta(self, bid):
        """Patch entries, per-slot wave counts and wave-archive ids of a bank, or None for null banks."""
        if bid not in self._meta_cache:
            if self.bank_is_null(bid):
                self._meta_cache[bid] = None
            else:
                bnk = self._sdat.banks[bid][1]
                entries = parse_sbnk(bytes(bnk.save()[0]))
                wids = self._bank_slot_ids(bnk)
                counts = [0 if w is None else _swar_wave_count(self._sdat.waveArchives[w][1]) for w in wids]
                self._meta_cache[bid] = (entries, counts, wids)
        return self._meta_cache[bid]

    def _swar(self, wid):
        if wid not in self._swar_cache:
            war = self._sdat.waveArchives[wid][1]
            self._swar_cache[wid] = parse_swar(bytes(war.save()[0]))
        return self._swar_cache[wid]

    def _raw_file(self, record, index):
        """Bytes and record offset of the file an INFO record points to."""
        raw = self._raw
        info, fat = struct.unpack_from('<I', raw, 0x18)[0], struct.unpack_from('<I', raw, 0x20)[0] # SDAT header: INFO and FAT offsets
        table = info + struct.unpack_from('<I', raw, info + 8 + 4 * record)[0] # INFO record table: 8-byte header, u32 offsets
        if not 0 <= index < struct.unpack_from('<I', raw, table)[0]:
            return None, None
        rec = info + struct.unpack_from('<I', raw, table + 4 + 4 * index)[0]
        if rec == info:
            return None, None
        file_id = struct.unpack_from('<H', raw, rec)[0]
        off, size = struct.unpack_from('<II', raw, fat + 0x0C + 0x10 * file_id) # FAT entries: 0x0C header, 0x10 bytes each
        return raw[off:off + size], rec

    def raw_bank(self, bid):
        """Raw bank file and its four raw wave archive files, None for unused slots."""
        bank, rec = self._raw_file(2, bid)
        if not bank:
            raise ValueError(f'bank {bid} is a NULL/dynamic slot filled at runtime by the game')
        wids = struct.unpack_from('<4H', self._raw, rec + 4)
        return bank, [None if w == NO_WAVE_ARCHIVE else self._raw_file(3, w)[0] for w in wids]

    def bank(self, bid):
        """Patch entries and decoded wave archives per bank slot, None for empty slots."""
        if bid not in self._bank_cache:
            if self.bank_is_null(bid):
                raise ValueError(f'bank {bid} is a NULL/dynamic slot filled at runtime by the game, substitute a real bank with the bank map')
            bnk = self._sdat.banks[bid][1]
            entries = parse_sbnk(bytes(bnk.save()[0]))
            wave_arc = [None if wid is None else self._swar(wid) for wid in self._bank_slot_ids(bnk)]
            self._bank_cache[bid] = (entries, wave_arc)
        return self._bank_cache[bid]
