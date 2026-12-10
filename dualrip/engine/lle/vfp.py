"""VFPv2 arithmetic with FPSCR rounding, flush to zero and default NaN."""
import ctypes
import math
import struct

_F = struct.Struct('<f')
_I = struct.Struct('<I')
_D = struct.Struct('<d')
_Q = struct.Struct('<Q')
MAX32 = 3.4028234663852886e38
TINY32 = 2.0 ** -126
TINY64 = 2.0 ** -1022
NAN32 = 0x7FC00000
NAN64 = 0x7FF8000000000000
FZ, DN = 1 << 24, 1 << 25

class Regs(ctypes.Union):
    _fields_ = [('s', ctypes.c_float * 32), ('d', ctypes.c_double * 16), ('w', ctypes.c_uint32 * 32)]

def bits32(x):
    return _I.unpack(_F.pack(x))[0]

def float32(b):
    return _F.unpack(_I.pack(b))[0]

def _step32(f, up):
    """Next single-precision value above f if up, else below f."""
    if f == 0:
        return float32(1) if up else -float32(1)
    b = bits32(f)
    return float32(b + 1 if (f > 0) == up else b - 1)

def _sign(x):
    return (x > 0) - (x < 0)

class Vfp:
    def __init__(self):
        self.r = Regs()
        self.fpscr = 0
        self.fpexc = 0x40000000

    # rounding of an exact result r plus an error of sign e

    def _round64(self, r, e, finite):
        mode = (self.fpscr >> 22) & 3
        if math.isinf(r) and finite:
            # overflow under a directed mode gives the largest finite value
            big = math.copysign(1.7976931348623157e308, r)
            if mode == 3 or (mode == 1 and r < 0) or (mode == 2 and r > 0):
                return big
            return r
        if mode and e:
            if mode == 3:
                if (r > 0 and e < 0) or (r < 0 and e > 0):
                    r = math.nextafter(r, 0.0)
            elif mode == 1 and e > 0:
                r = math.nextafter(r, math.inf)
            elif mode == 2 and e < 0:
                r = math.nextafter(r, -math.inf)
        if self.fpscr & FZ and r != 0 and abs(r) < TINY64:
            r = math.copysign(0.0, r)
        return r

    def _round32(self, r, e):
        """Single-precision value nearest the exact result r with error sign e, in the FPSCR mode."""
        mode = (self.fpscr >> 22) & 3
        if math.isinf(r) or math.isnan(r):
            return r
        if abs(r) > MAX32:
            big = math.copysign(MAX32, r)
            hi = math.copysign(math.inf, r)
            if mode == 0:
                f = ctypes.c_float(r).value
                return f if not math.isinf(f) else hi
            if mode == 3 or (mode == 1 and r < 0) or (mode == 2 and r > 0):
                return big
            return hi
        f = ctypes.c_float(r).value
        if f == r:
            if e and mode:
                if mode == 3 and ((r > 0 and e < 0) or (r < 0 and e > 0)):
                    f = _step32(f, r < 0)
                elif mode == 1 and e > 0:
                    f = _step32(f, True)
                elif mode == 2 and e < 0:
                    f = _step32(f, False)
        else:
            lo, hi = (f, _step32(f, True)) if f < r else (_step32(f, False), f)
            if mode == 3:
                f = lo if r > 0 else hi
            elif mode == 1:
                f = hi
            elif mode == 2:
                f = lo
            elif r == (lo + hi) / 2 and e:
                # a tie in double is not a tie in the exact result
                f = hi if e > 0 else lo
        if self.fpscr & FZ and f != 0 and abs(f) < TINY32:
            f = math.copysign(0.0, f)
        return f

    # register access

    def get(self, i, dbl):
        if dbl:
            x = self.r.d[i]
            if self.fpscr & FZ and x != 0 and abs(x) < TINY64 and not math.isnan(x):
                x = math.copysign(0.0, x)
            return x
        x = self.r.s[i]
        if self.fpscr & FZ and x != 0 and abs(x) < TINY32 and not math.isnan(x):
            x = math.copysign(0.0, x)
        return x

    def put(self, i, dbl, x):
        if math.isnan(x):
            self.put_nan(i, dbl, None)
        elif dbl:
            self.r.d[i] = x
        else:
            self.r.w[i] = bits32(x)

    def put_nan(self, i, dbl, src):
        """NaN result, the default NaN or the first NaN operand made quiet."""
        if dbl:
            b = NAN64 if src is None or self.fpscr & DN else src | (1 << 51)
            self.r.w[2 * i], self.r.w[2 * i + 1] = b & 0xFFFFFFFF, b >> 32
        else:
            self.r.w[i] = NAN32 if src is None or self.fpscr & DN else src | 0x400000

    def _nan_src(self, dbl, *regs):
        """Bits of the first NaN among the operand registers, signalling NaNs first."""
        vals = []
        for i in regs:
            if dbl:
                b = self.r.w[2 * i] | (self.r.w[2 * i + 1] << 32)
                if (b >> 52) & 0x7FF == 0x7FF and b & ((1 << 52) - 1):
                    vals.append((not (b >> 51) & 1, b))
            else:
                b = self.r.w[i]
                if (b >> 23) & 0xFF == 0xFF and b & 0x7FFFFF:
                    vals.append((not (b >> 22) & 1, b))
        if not vals:
            return None
        signalling = [b for s, b in vals if s]
        return signalling[0] if signalling else vals[0][1]

    # arithmetic

    def _arith(self, op, a, b):
        """Result, error sign and operand finiteness of a op b."""
        finite = not (math.isinf(a) or math.isinf(b))
        if op == 'add':
            r = a + b
            if math.isinf(r) or not finite:
                return r, 0, finite
            bb = r - a
            return r, _sign((a - (r - bb)) + (b - bb)), finite
        if op == 'mul':
            r = a * b
            if math.isinf(r) or not finite or r == 0:
                return r, 0 if r != 0 or a == 0 or b == 0 else _sign(a) * _sign(b), finite
            try:
                return r, _sign(math.fma(a, b, -r)), finite
            except (OverflowError, ValueError):
                return r, 0, finite
        if op == 'div':
            if b == 0:
                if a == 0 or math.isnan(a):
                    return math.nan, 0, finite
                return math.copysign(math.inf, a) * math.copysign(1.0, b), 0, False
            if math.isinf(a) and math.isinf(b):
                return math.nan, 0, finite
            r = a / b
            if math.isinf(r) or not finite or r == 0 and a == 0:
                return r, 0, finite
            try:
                rem = math.fma(-r, b, a)
            except (OverflowError, ValueError):
                return r, 0, finite
            return r, _sign(rem) * _sign(b), finite
        raise ValueError(op)

    def dp(self, op, dbl, d, n, m):
        """Data processing on registers: mla mls nmla nmls mul nmul add sub div."""
        if self.fpscr & 0x370000:
            raise ValueError('VFP short vectors')
        a, b = self.get(n, dbl), self.get(m, dbl)
        if math.isnan(a) or math.isnan(b):
            src = self._nan_src(dbl, n, m)
            if op in ('mla', 'mls', 'nmla', 'nmls'):
                src = self._nan_src(dbl, d, n, m)
            self.put_nan(d, dbl, src)
            return
        if op in ('add', 'sub', 'mul', 'nmul', 'div'):
            r, e, fin = self._arith({'add': 'add', 'sub': 'add', 'mul': 'mul', 'nmul': 'mul', 'div': 'div'}[op], a, -b if op == 'sub' else b)
            if math.isnan(r) or (op in ('mul', 'nmul') and (math.isinf(a) and b == 0 or math.isinf(b) and a == 0)):
                self.put_nan(d, dbl, None)
                return
            if op == 'add' or op == 'sub':
                if math.isinf(a) and math.isinf(b) and math.isnan(a + (-b if op == 'sub' else b)):
                    self.put_nan(d, dbl, None)
                    return
            v = self._round64(r, e, fin) if dbl else self._round32(r, e)
            if op == 'nmul':
                v = -v
            self.put(d, dbl, v)
            return
        # multiply-accumulate, product rounded before the sum
        if (math.isinf(a) and b == 0) or (math.isinf(b) and a == 0):
            self.put_nan(d, dbl, None)
            return
        r, e, fin = self._arith('mul', a, b)
        p = self._round64(r, e, fin) if dbl else self._round32(r, e)
        acc = self.get(d, dbl)
        if math.isnan(acc):
            self.put_nan(d, dbl, self._nan_src(dbl, d))
            return
        if op in ('mls', 'nmla'):
            p = -p
        if op in ('nmla', 'nmls'):
            acc = -acc
        if math.isinf(acc) and math.isinf(p) and acc != p:
            self.put_nan(d, dbl, None)
            return
        r, e, fin = self._arith('add', acc, p)
        self.put(d, dbl, self._round64(r, e, fin) if dbl else self._round32(r, e))

    def un(self, op, dbl, d, m):
        """mov abs neg act on the bits, sqrt on the value."""
        if dbl:
            lo, hi = self.r.w[2 * m], self.r.w[2 * m + 1]
            if op == 'abs':
                hi &= 0x7FFFFFFF
            elif op == 'neg':
                hi ^= 0x80000000
            if op != 'sqrt':
                self.r.w[2 * d], self.r.w[2 * d + 1] = lo, hi
                return
        elif op != 'sqrt':
            b = self.r.w[m]
            self.r.w[d] = b & 0x7FFFFFFF if op == 'abs' else b ^ 0x80000000 if op == 'neg' else b
            return
        x = self.get(m, dbl)
        if math.isnan(x):
            self.put_nan(d, dbl, self._nan_src(dbl, m))
            return
        if x < 0:
            self.put_nan(d, dbl, None)
            return
        if math.isinf(x) or x == 0:
            self.put(d, dbl, x)
            return
        r = math.sqrt(x)
        e = _sign(math.fma(-r, r, x))
        self.put(d, dbl, self._round64(r, e, True) if dbl else self._round32(r, e))

    def cmp(self, dbl, d, m):
        """Compares d with m, None for zero, and sets the FPSCR flags."""
        a = self.get(d, dbl)
        b = 0.0 if m is None else self.get(m, dbl)
        if math.isnan(a) or math.isnan(b):
            nzcv = 0b0011
        elif a == b:
            nzcv = 0b0110
        elif a < b:
            nzcv = 0b1000
        else:
            nzcv = 0b0010
        self.fpscr = (self.fpscr & 0x0FFFFFFF) | (nzcv << 28)

    def cvt_sd(self, d, m, to_double):
        """Single to double, or double to single."""
        if to_double:
            x = self.get(m, False)
            if math.isnan(x):
                src = self._nan_src(False, m)
                self.put_nan(d, True, None if src is None else ((src & 0x80000000) << 32) | 0x7FF0000000000000 | ((src & 0x7FFFFF) << 29))
                return
            self.r.d[d] = x
            return
        x = self.get(m, True)
        if math.isnan(x):
            src = self._nan_src(True, m)
            self.put_nan(d, False, None if src is None else ((src >> 32) & 0x80000000) | 0x7F800000 | ((src >> 29) & 0x7FFFFF))
            return
        self.put(d, False, self._round32(x, 0))

    def cvt_from_int(self, d, dbl, m, signed):
        v = self.r.w[m]
        if signed and v & 0x80000000:
            v -= 1 << 32
        x = float(v)
        self.put(d, dbl, x if dbl else self._round32(x, 0))

    def cvt_to_int(self, d, dbl, m, signed, toward_zero):
        x = self.get(m, dbl)
        if math.isnan(x):
            v = 0
        else:
            mode = 3 if toward_zero else (self.fpscr >> 22) & 3
            if math.isinf(x):
                v = x
            elif mode == 3:
                v = math.trunc(x)
            elif mode == 1:
                v = math.ceil(x)
            elif mode == 2:
                v = math.floor(x)
            else:
                v = round(x)
            lo, hi = (-(1 << 31), (1 << 31) - 1) if signed else (0, (1 << 32) - 1)
            v = lo if v < lo else hi if v > hi else int(v)
        self.r.w[d] = v & 0xFFFFFFFF
