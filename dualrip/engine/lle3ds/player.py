"""Sound archive player of a booted game, driven by its nw::snd library."""
import struct

from .kernel import boot

REGION = 0x20000000 # allocation region, apart from the game heap
REGION_SIZE = 0x2000000
CONFIG_SOUND_MODE = 0x00070001
UPDATE_SECONDS = 1 / 60

class PlayerError(RuntimeError):
    pass

class Player:
    """Archive player of one sound's files, the archive in device memory followed by its groups."""

    def __init__(self, image, A, archive, groups, files):
        """Boots the image and sets up the archive player for the given sound files."""
        self.A = A
        self.p = p = boot(image)
        w = p.m.write
        p.call(A['set_device_memory'], (0x3000000,))
        linear = p.call(A['linear_base'])
        # nn::snd is up once the sound output mode has been read
        for f in A['snd_start']:
            p.call(f, limit=50_000_000)
            if CONFIG_SOUND_MODE in p.config_reads:
                break
        if CONFIG_SOUND_MODE not in p.config_reads:
            raise PlayerError('nn::snd start-up')
        p.m.map(REGION, REGION_SIZE)
        self.cursor = REGION
        param = self.alloc(0x40)
        w(param, struct.pack('<7I2B2x', 0x20, 0, 0x4000, 0x20000, 0x21, 0x4000, 0x2000, 1, 1))
        if not p.call(A['system_init'], (param, self.alloc(0x100000)), limit=200_000_000):
            raise PlayerError('sound system init')
        archive_data = linear + 0x400000
        w(archive_data, archive)
        end = max([len(archive)] + [at + size for _fid, _g, _off, size, at in files if at is not None])
        top = (archive_data + end + 0xFFFF) & ~0xFFFF
        group_at = {}
        for _fid, g, off, size, at in files:
            if g not in group_at:
                group_at[g] = top
                w(top, groups[g])
                top = (top + len(groups[g]) + 0xFFFF) & ~0xFFFF
            if at is not None:
                # file declared inside the archive past its image, the group copy is written there
                w(archive_data + at, groups[g][off:off + size])
        if top >= linear + 0x2800000:
            raise PlayerError('archive and groups exceed device memory')
        self.data_lo, self.data_hi = archive_data, top
        arc = self.alloc(0x2000)
        p.call(A['mem_archive_ctor'], (arc,))
        p.call(A['mem_archive_init'], (arc, archive_data))
        dm = self.alloc(0x2000)
        p.call(A['dm_ctor'], (dm,))
        dm_buf = self.alloc(0x10000)
        p.call(A['dm_init'], (dm, arc, dm_buf, 0x10000))
        # data manager buffer used as the file table, a count then one address per file
        for fid, g, off, _size, _at in files:
            w(dm_buf + 4 + 4 * fid, struct.pack('<I', group_at[g] + off))
        self.sap = sap = self.alloc(0x2000)
        p.call(A['sap_ctor'], (sap,))
        # user parameter size 0, only newer library versions take it
        need = p.call(A['sap_mem'], (sap, arc, 0))
        strm = p.call(A['sap_strm'], (sap, arc, 0))
        if need is None or strm is None:
            raise PlayerError('archive player sizes')
        buf = self.alloc(need + 0x20)
        if A['sap_init_struct']:
            # archive, data manager, setup buffer and size, stream buffer and size, then zeroed fields
            param = self.alloc(0x40)
            w(param, struct.pack('<16I', arc, dm, buf, need, linear + 0x2800000, strm, *[0] * 10))
            ok = p.call(A['sap_init'], (sap, param), limit=400_000_000)
        else:
            ok = p.call(A['sap_init'], (sap, arc, dm, buf, need, linear + 0x2800000, strm, 0), limit=400_000_000)
        if not ok:
            raise PlayerError('archive player init')

    def alloc(self, size):
        at = self.cursor
        self.cursor = (self.cursor + size + 0xFF) & ~0xFF
        return at

    def update(self):
        """Runs one frame of the archive player and waits a sixtieth of a second."""
        self.p.call(self.A['sap_update'], (self.sap,), limit=50_000_000)
        self.p.wait(UPDATE_SECONDS)

    def setup(self, index):
        """The sound object of a prepared sound, or 0."""
        handle = self.handle = self.alloc(0x10)
        self.p.call(self.A['setup_sound'], (self.sap, handle, 0x01000000 | index, 0, 0), limit=400_000_000)
        return self.p.word(handle)
