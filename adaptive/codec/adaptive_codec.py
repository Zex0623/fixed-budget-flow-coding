"""Four-lead velocity packet coding. No training, test labels or side-channel decisions."""
from __future__ import annotations

from hashlib import sha256
from math import prod
from struct import Struct
from operator import index
import numpy as np

BUDGETS = (160, 288, 544)
MODES = ('mean16', 'joint16', 'm1', 'm2', 'm3', 'm4', 'adaptive', 'subset')
# Same 32-byte framing budget as WCC1. WAC1 is an alternative packet syntax.
_HEADER = Struct('<4sBBHHHII12x')
_ENTRY = np.dtype([('index', '<u2'), ('value', '<f2')])
_MASKS = {x: tuple(i for i in range(4) if x & (1 << i)) for x in range(1, 16, 2)}
_PREFIX = (1, 3, 7, 15)
_SEARCH = {**{f'm{i}': (x,) for i, x in enumerate(_PREFIX, 1)},
           'adaptive': _PREFIX, 'subset': tuple(_MASKS)}
assert _HEADER.size == 32


def _basis(n):
    a = np.cos((np.pi / n) * np.arange(n)[:, None] *
               (np.arange(n) + 0.5)[None, :]) * np.sqrt(2.0 / n)
    a[0] /= np.sqrt(2.0)
    return a.astype('f4')


def _apply(x, d, m):
    return np.moveaxis(np.moveaxis(x, d, -1) @ m, -1, d)


def _tag(name, shape, arrays):
    digest = sha256(repr((name, shape, True)).encode())
    for a in arrays:
        digest.update(a.tobytes())
    return int(digest.hexdigest()[:8], 16)


def _finite_half(x):
    with np.errstate(over='ignore', invalid='ignore'):
        q = x.astype('<f2')
    if not np.isfinite(q).all():
        raise FloatingPointError("Nonfinite quantized coefficient.")
    return q


def _top(g, k):
    """Local support in ascending index order. Resolve ties on the selection boundary."""
    threshold = np.partition(g, g.size-k)[g.size-k]
    better = np.flatnonzero(g > threshold)
    tied = np.flatnonzero(g == threshold)[:k-better.size]
    return np.sort(np.concatenate((better, tied)))


class AdaptiveCodec:
    """Memoryless, weighted orthogonal transform of normalized forecast fields.

    shape = (4, number of velocity components, *spatial_shape).
    root_weight is sqrt(W), a positive 2-D or 3-D array. Model normalization and
    physical output units are common to every arm and outside the codec.
    """

    def __init__(self, shape, root_weight):
        self.shape = tuple(index(x) for x in shape)
        if len(self.shape) not in (4, 5) or self.shape[0] != 4 or min(self.shape) < 1:
            raise ValueError("Expected four leads, channels and 2 or 3 spatial axes.")
        self.n = prod(self.shape[1:])
        if not (256 <= self.n <= 2**30):
            raise ValueError("This format supports 256 to 2**30 values per frame.")
        self.w = np.array(root_weight, dtype='f4', order='C', copy=True)
        if self.w.shape != self.shape[2:] or not np.isfinite(self.w).all() or np.any(self.w <= 0):
            raise ValueError("A positive finite spatial root weight is required.")
        self.w.flags.writeable = False
        self.axes = tuple((i, _basis(self.shape[i])) for i in (0, *range(2, len(self.shape))))
        self.tag = _tag('compact1', self.shape, [self.w])
        self.legacy = {
            1: _tag('temporal_mean', self.shape, [self.w, *(b for _, b in self.axes[1:]), np.float32(2.)]),
            15: _tag('joint_roi_dct', self.shape, [self.w, *(b for _, b in self.axes)])}
        self.params = {}
        self.labels = {}
        self.shift = {b: np.arange(b, dtype=np.int64) for b in range(1, 33)}
        for mask, active in _MASKS.items():
            b = (self.n * len(active) - 1).bit_length()
            self.labels[mask] = np.asarray(active, dtype=np.int64)
            for budget in BUDGETS:
                k = (budget - 32)*8//(16+b)
                ni = (b*k+7)//8
                size = ni+2*k
                head = _HEADER.pack(b'WAC1', 1, b, 4, k, mask, size, self.tag)
                self.params[budget, mask] = (b, k, ni, size, head)

    def _forward(self, x, nt, legacy_mean=False):
        if legacy_mean:
            c = 2 * x.mean(axis=0, keepdims=True, dtype='f8').astype('f4') * self.w
        else:
            c = _apply(x * self.w, 0, self.axes[0][1].T)[:nt]
        for axis, mat in self.axes[1:]:
            c = _apply(c, axis, mat.T)
        return c.reshape(-1)

    def _legacy_packet(self, flat, budget, mask):
        if len(flat) > 65536:
            raise ValueError("Legacy index space exceeds uint16.")
        q16 = _finite_half(flat)
        q = q16.astype('f4')
        gain = 2 * flat * q - q*q
        k = (budget-32)//4
        support = np.sort(np.argpartition(gain, -k)[-k:])
        out = np.empty(k, dtype=_ENTRY)
        out['index'], out['value'] = support, q16[support]
        return _HEADER.pack(b'WCC1', 1, 32, 4, k, 0, k*4, self.legacy[mask]) + out.tobytes()

    def _packet(self, budget, mask, support, amp):
        b, k, ni, size, head = self.params[budget, mask]
        packed = np.packbits(((support[:, None] >> self.shift[b]) & 1).astype('u1'),
                             bitorder='little').tobytes()
        return head + packed + amp.tobytes() + bytes(budget-32-size)

    def encode_all(self, field, budgets=BUDGETS, modes=MODES):
        """Compute several experiments on the same input. Per-arm timing uses encode()."""
        budgets = tuple(index(b) for b in budgets)
        modes = tuple(modes)
        if not budgets or not modes or set(budgets).difference(BUDGETS) or set(modes).difference(MODES):
            raise ValueError("Unknown or empty budget or mode list.")
        x = np.asarray(field, dtype='f4')
        if x.shape != self.shape:
            raise ValueError("Unexpected input shape.")
        out = {}
        if 'mean16' in modes:
            flat = self._forward(x, 1, legacy_mean=True)
            for budget in budgets:
                out[budget, 'mean16'] = self._legacy_packet(flat, budget, 1)
        more = [m for m in modes if m in _SEARCH]
        masks = sorted({v for m in more for v in _SEARCH[m]})
        if not masks and 'joint16' not in modes:
            return out
        nt = 4 if 'joint16' in modes else max(masks).bit_length()
        flat = self._forward(x, nt)
        if 'joint16' in modes:
            for budget in budgets:
                out[budget, 'joint16'] = self._legacy_packet(flat, budget, 15)
        if not masks:
            return out
        q16 = _finite_half(flat)
        q = q16.astype('f8')
        gain = 2. * flat.astype('f8') * q - q*q
        # Only the best K_max entries per temporal mode can enter any top-K.
        # Global indices sorted here imply increasing local indices in every subset.
        if len(masks) > 1:
            kmax = max(self.params[b, mask][1] for b in budgets for mask in masks)
            shortlist = [_top(g, kmax) for g in gain.reshape(nt, self.n)]
        candidates = {b: {} for b in budgets}
        for mask in masks:
            active = _MASKS[mask]
            if len(masks) == 1:
                # One prescribed prefix requires no shortlist or adaptive search.
                view = gain[:len(active)*self.n]
                for budget in budgets:
                    k = self.params[budget, mask][1]
                    idx = _top(view, k)
                    out[budget, more[0]] = self._packet(budget, mask, idx, q16[idx])
                continue
            glob = np.concatenate([shortlist[t]+t*self.n for t in active])
            values = gain[glob]
            for budget in budgets:
                k = self.params[budget, mask][1]
                take = _top(values, k)
                score = float(values[take].sum(dtype='f8'))
                candidates[budget][mask] = (score, glob[take])
        if len(masks) == 1:
            return out
        for budget in budgets:
            assembled = {}
            for mode in more:
                mask = max(_SEARCH[mode], key=lambda h: (candidates[budget][h][0], len(_MASKS[h]), -h))
                if mask not in assembled:
                    glob = candidates[budget][mask][1]
                    if mask in _PREFIX:
                        local = glob
                    else:
                        locs = np.searchsorted(self.labels[mask], glob//self.n)
                        local = locs*self.n + glob % self.n
                    assembled[mask] = self._packet(budget, mask, local, q16[glob])
                out[budget, mode] = assembled[mask]
        return out

    def encode(self, field, budget, mode='adaptive'):
        """One self-contained packet, including the cost of choosing its representation."""
        return self.encode_all(field, (budget,), (mode,))[budget, mode]

    def info(self, packet):
        budget = len(packet)
        if budget not in BUDGETS:
            raise ValueError("Unknown packet length.")
        magic, version, bits, h, k, mask, size, tag = _HEADER.unpack_from(packet)
        if version != 1 or h != 4 or any(packet[20:32]):
            raise ValueError("Incorrect header or reserved bytes.")
        if magic == b'WAC1':
            if mask not in _MASKS or self.params[budget, mask][-1] != packet[:32]:
                raise ValueError("Invalid mask, budget, codec identifier or width.")
        elif magic == b'WCC1':
            if (tag not in self.legacy.values() or bits != 32 or mask != 0
                    or size != 4*k or size+32 != budget):
                raise ValueError("Invalid legacy header.")
            bits = 16
            mask = 1 if tag == self.legacy[1] else 15
        else:
            raise ValueError("Unsupported packet marker.")
        return dict(magic=magic.decode('ascii'), budget=budget, m=len(_MASKS[mask]),
                    bits=bits, k=k, mask=mask, modes=_MASKS[mask],
                    payload=size, padding_bits=(budget-32)*8-k*(16+bits))

    def decode(self, packet):
        info = self.info(packet)
        k, b, mask = info['k'], info['bits'], info['mask']
        if info['magic'] == 'WCC1':
            records = np.frombuffer(packet, _ENTRY, offset=32)
            idx = records['index'].astype(np.int64)
            q = records['value']
        else:
            nbytes = (b*k+7)//8
            code = np.frombuffer(packet, 'u1', count=nbytes, offset=32)
            words = np.unpackbits(code, bitorder='little')
            if np.any(words[b*k:]) or any(packet[32+info['payload']:]):
                raise ValueError("Nonzero padding.")
            idx = words[:b*k].reshape(k, b).astype('i8') @ (1 << self.shift[b])
            q = np.frombuffer(packet, '<f2', count=k, offset=32+nbytes)
        if idx[-1] >= info['m']*self.n or np.any(np.diff(idx) <= 0) or not np.isfinite(q).all():
            raise ValueError("Invalid index or amplitude.")
        if mask not in _PREFIX:
            idx = self.labels[mask][idx//self.n]*self.n+idx%self.n
        # Skip inverse spatial transforms for known zero temporal planes.
        if mask in _PREFIX:
            nt = info['m']
        else:
            nt = 4
        vals = np.zeros(nt*self.n, dtype='f4')
        vals[idx] = q
        y = vals.reshape((nt, *self.shape[1:]))
        for axis, mat in self.axes[:0:-1]:
            y = _apply(y, axis, mat)
        if nt == 1:
            return np.broadcast_to((y / self.w) * np.float32(.5), self.shape)
        return _apply(y, 0, self.axes[0][1][:nt]) / self.w
