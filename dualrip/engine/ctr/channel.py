"""3DS voice synthesis."""

from .cprims import CS_NONE, CS_RELEASE

class Voice:
    """One CSEQ software voice."""
    __slots__ = ('state', 'trackId', 'prio', 'key', 'org_key', 'velocity',
        'pan', 'ampl', 'ext_ampl', 'ext_pan', 'ext_tune',
        'attackLvl', 'decayRate', 'sustainLvl', 'releaseRate',
        'noteLength', 'samples', 'base_rate', 'pitch_mul', 'loop',
        'loop_start', 'pos', 'inc', 'vol_l', 'vol_r', 'vol',
        'modType', 'modSpeed', 'modDepth', 'modRange', 'modDelay',
        'modDelayCnt', 'modCounter', 'sweepPitch', 'sweepLen',
        'sweepCnt', 'manualSweep', 'flags', 'region_vol', 'dead_wrap')

    def __init__(self):
        self.state = CS_NONE
        self.trackId = -1
        self.prio = 0
        self.vol = 0
        self.noteLength = -1

    def release(self):
        self.noteLength = -1
        self.prio = 1
        self.state = CS_RELEASE

    def kill(self):
        self.state = CS_NONE
        self.trackId = -1
        self.prio = 0
        self.vol = 0
        self.noteLength = -1
