"""Memory-mapped regular grids with explicit group/time split boundaries.

Canonical case arrays: [time, component(x,y,z), spatial(z,y,x)].
Each split consists of half-open intervals in complete case arrays. No window
crosses a split. Normalization is estimated from training frames only.
"""
from . import runtime
from pathlib import Path
import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset


class WindData:
    def __init__(self, manifest_path):
        self.path = runtime.resolve(manifest_path)
        self.root = self.path.parent
        self.spec = runtime.read_json(self.path)
        if self.spec.get('schema_version') != 1:
            raise ValueError('Unsupported manifest schema; use prepare-demo or prepare-jhtdb.')
        self.shape = tuple(int(x) for x in self.spec['spatial_shape'])
        self.channels = int(self.spec['channels'])
        self.spacing = tuple(float(x) for x in self.spec['spacing'])
        self.dt = float(self.spec['dt'])
        self.geometry = self.spec.get('geometry', 'volume')
        if len(self.shape) not in (2, 3) or len(self.spacing) != len(self.shape):
            raise ValueError('Expected two or three regular spatial axes.')
        if min(self.shape) < 4 or min(self.spacing) <= 0 or self.dt <= 0:
            raise ValueError('Grid extents >=4 and spacings/time step >0 required.')
        if self.geometry == 'volume' and self.channels != len(self.shape):
            raise ValueError('Volume incompressibility requires all vector components.')
        self.mask = np.ones(self.shape, dtype=bool)
        if self.spec.get('fluid_mask'):
            raw_mask = np.load(self.root / self.spec['fluid_mask'], allow_pickle=False)
            if not np.isfinite(raw_mask).all() or not np.isin(raw_mask, [0, 1]).all():
                raise ValueError('Fluid mask must contain only finite 0/1 values.')
            self.mask = raw_mask.astype(bool)
        if self.mask.shape != self.shape or not self.mask.any():
            raise ValueError('Invalid or empty fluid mask.')
        self.arrays = {}
        self.segments = []
        for item in self.spec['segments']:
            p = (self.root / item['path']).resolve()
            if p not in self.arrays:
                if not item.get('sha256') or runtime.sha256(p) != item['sha256']:
                    raise ValueError(f'{p}: missing or mismatched input SHA256. Preserve the original data manifest.')
                self.arrays[p] = np.load(p, mmap_mode='r', allow_pickle=False)
            elif runtime.sha256(p) != item.get('sha256'):
                raise ValueError(f'{p}: inconsistent source hashes across segments.')
            a = self.arrays[p]
            if a.shape[1:] != (self.channels, *self.shape) or a.dtype != np.float32:
                raise ValueError(f'{p}: expected float32 [T,{self.channels},{self.shape}], got {a.shape}/{a.dtype}')
            start, stop = int(item.get('start', 0)), int(item.get('stop', len(a)))
            if not 0 <= start < stop <= len(a) or item['split'] not in ('train', 'val', 'test'):
                raise ValueError(f'Invalid split interval: {item}')
            self.segments.append({**item, 'resolved': p, 'start': start, 'stop': stop})
        if not all(any(x['split'] == s for x in self.segments) for s in ('train', 'val', 'test')):
            raise ValueError('Manifest must explicitly contain train, val and test segments.')
        self._check_leakage()

    def _check_leakage(self):
        policy = self.spec.get('split_policy')
        if policy not in ('independent_groups', 'chronological_blocks'):
            raise ValueError('Explicit split_policy required.')
        groups = {}
        for s in self.segments:
            groups.setdefault(s['group_id'], set()).add(s['split'])
        if policy == 'independent_groups' and any(len(v) > 1 for v in groups.values()):
            raise ValueError('Leakage: one independent group occurs in different splits.')
        for i, a in enumerate(self.segments):
            for b in self.segments[i+1:]:
                if a['resolved'] == b['resolved'] and max(a['start'], b['start']) < min(a['stop'], b['stop']):
                    raise ValueError('Overlapping source frames occur in multiple segments.')
                if a['group_id'] == b['group_id'] and a['split'] != b['split']:
                    if 'time_origin' not in a or 'time_origin' not in b:
                        raise ValueError('Chronological groups require absolute time_origin for each case.')
                    amin = a['time_origin'] + a['start'] * self.dt
                    amax = a['time_origin'] + (a['stop']-1) * self.dt
                    bmin = b['time_origin'] + b['start'] * self.dt
                    bmax = b['time_origin'] + (b['stop']-1) * self.dt
                    gap = max(bmin-amax, amin-bmax)
                    if gap < float(self.spec.get('minimum_split_gap_s', self.dt)) - 1e-9:
                        raise ValueError('Chronological splits overlap or lack the declared temporal gap.')
                    order = {'train': 0, 'val': 1, 'test': 2}
                    if (order[a['split']] < order[b['split']]) != (amin < bmin):
                        raise ValueError('Chronological splits must run train, then val, then test.')

    def normalization(self):
        total = np.zeros(self.channels, dtype=np.float64)
        square = np.zeros(self.channels, dtype=np.float64)
        count = 0
        for s in self.segments:
            if s['split'] != 'train':
                continue
            a = self.arrays[s['resolved']]
            for start in range(s['start'], s['stop'], 16):
                x = np.asarray(a[start:min(s['stop'], start+16)], dtype=np.float64)[..., self.mask]
                if not np.isfinite(x).all():
                    raise ValueError('Nonfinite training velocity; missing values need explicit preprocessing.')
                total += x.sum(axis=(0, 2))
                square += (x*x).sum(axis=(0, 2))
                count += x.shape[0] * x.shape[2]
        mean = total / count
        scale = max(float(np.sqrt(np.maximum(square/count - mean**2, 0).mean())), 1e-6)
        return {'mean': mean.tolist(), 'scale': scale, 'training_component_count': count,
                'fitted_split': 'train', 'manifest_sha256': runtime.sha256(self.path)}

    def roi(self, fractions=None):
        if self.spec.get('roi_mask'):
            raw_region = np.load(self.root / self.spec['roi_mask'], allow_pickle=False)
            if not np.isfinite(raw_region).all() or not np.isin(raw_region,[0,1]).all():
                raise ValueError('ROI mask must contain only finite 0/1 values.')
            region = raw_region.astype(bool)
            if region.shape != self.shape:
                raise ValueError('ROI mask shape mismatch.')
        else:
            fractions = fractions or [[0.25, 0.75] for _ in self.shape]
            if len(fractions) != len(self.shape):
                raise ValueError('ROI fractions must match spatial dimensions.')
            slices = []
            for n, (lo, hi) in zip(self.shape, fractions):
                if not 0 <= lo < hi <= 1:
                    raise ValueError('ROI fractions must be within [0,1].')
                slices.append(slice(int(np.floor(lo*n)), max(int(np.ceil(hi*n)), 1)))
            region = np.zeros(self.shape, bool)
            region[tuple(slices)] = True
        region &= self.mask
        if not region.any():
            raise ValueError('ROI contains no valid fluid points.')
        return region.astype(np.float32)


class Windows(Dataset):
    def __init__(self, data, split, history, horizon, normalizer, stride=1, limit=None):
        self.data, self.split = data, split
        self.history, self.horizon = int(history), int(horizon)
        if min(self.history, self.horizon, int(stride)) < 1:
            raise ValueError('Window lengths and stride must be positive.')
        self.normalizer = normalizer
        self.mean = np.asarray(normalizer['mean'], dtype=np.float32).reshape(-1, *([1]*len(data.shape)))
        self.scale = float(normalizer['scale'])
        self.indices = []
        for i, s in enumerate(data.segments):
            if s['split'] == split:
                for t in range(s['start'], s['stop'] - history - horizon + 1, int(stride)):
                    self.indices.append((i, t))
        if limit and len(self.indices) > int(limit):
            chosen = np.linspace(0, len(self.indices)-1, int(limit), dtype=int)
            self.indices = [self.indices[i] for i in chosen]
        if not self.indices:
            raise ValueError(f'No complete {split} windows of length {history+horizon}.')

    def __len__(self):
        return len(self.indices)

    def raw(self, index):
        si, t = self.indices[index]
        s = self.data.segments[si]
        a = self.data.arrays[s['resolved']]
        x = np.array(a[t:t+self.history], dtype=np.float32)
        y = np.array(a[t+self.history:t+self.history+self.horizon], dtype=np.float32)
        if not np.isfinite(x[..., self.data.mask]).all() or not np.isfinite(y[..., self.data.mask]).all():
            raise ValueError(f'Nonfinite values in {s["case_id"]}/{t}.')
        x[..., ~self.data.mask], y[..., ~self.data.mask] = 0, 0
        return x, y

    def __getitem__(self, index):
        x, y = self.raw(index)
        return torch.from_numpy((x-self.mean)/self.scale), torch.from_numpy((y-self.mean)/self.scale)

    def info(self, index):
        si, t = self.indices[index]
        s = self.data.segments[si]
        return {'case_id': s['case_id'], 'group_id': s['group_id'], 'start_index': t,
                'forecast_time': float(s.get('time_origin', 0) + (t+self.history-1)*self.data.dt)}

    def arrays(self, max_windows=None):
        indices = np.arange(len(self))
        if max_windows and len(indices) > max_windows:
            indices = np.linspace(0, len(self)-1, max_windows, dtype=int)
        pairs = [self[i] for i in indices]
        return np.stack([a.numpy() for a, b in pairs]), np.stack([b.numpy() for a, b in pairs])


def prepare_demo(output, seed=20261008, ndim=2, grid=16, train_cases=32, val_cases=8, test_cases=12):
    """Divergence-free Fourier solutions of linear advection-diffusion, not CFD."""
    output = runtime.resolve(output)
    manifest = output / 'manifest.json'
    if manifest.exists():
        WindData(manifest)
        return manifest
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    shape = [grid] * ndim
    domain, dt, frames = 64., .5, 16
    axes = [np.linspace(0, domain, grid) for _ in shape]
    coordinates = np.stack(np.meshgrid(*axes, indexing='ij')[::-1], -1)
    carrier = np.array([1.5, .5, .2][:ndim])
    segments = []
    for split, n in [('train', train_cases), ('val', val_cases), ('test', test_cases)]:
        for i in range(n):
            waves = rng.integers(-3, 4, size=(4, ndim)).astype(float)
            waves[np.all(waves == 0, axis=1), 0] = 1
            waves *= 2*np.pi/domain
            directions = rng.normal(size=(4, ndim))
            directions -= (directions*waves).sum(1)[:, None] / (waves*waves).sum(1)[:, None] * waves
            directions /= np.maximum(np.linalg.norm(directions, axis=1)[:, None], 1e-12)
            phases = rng.uniform(0, 2*np.pi, 4)
            amplitudes = rng.uniform(.12, .8, 4)
            base = rng.uniform(-.3, .6, ndim)
            velocity = []
            for t in np.arange(frames)*dt:
                phase = np.einsum('...d,md->...m', coordinates-carrier*t, waves) + phases
                factor = amplitudes*np.exp(-.08*(waves*waves).sum(1)*t)*np.cos(phase)
                field = base + np.einsum('...m,md->...d', factor, directions)
                velocity.append(np.moveaxis(field, -1, 0))
            name = f'{split}_{i:03d}.npy'
            path = output / name
            np.save(path, np.asarray(velocity, dtype=np.float32), allow_pickle=False)
            segments.append({'path': name, 'case_id': name[:-4], 'group_id': name[:-4],
                             'split': split, 'start': 0, 'stop': frames, 'time_origin': 0.,
                             'sha256': runtime.sha256(path)})
    runtime.write_json(manifest, {'schema_version': 1, 'dataset_id': f'demo_fourier_{ndim}d_seed{seed}',
        'source_kind': 'synthetic', 'source_description': 'Manufactured divergence-free advection-diffusion fields; NOT measured wind or Navier-Stokes CFD.',
        'spatial_shape': shape, 'channels': ndim, 'spacing': [domain/(grid-1)]*ndim, 'dt': dt,
        'geometry': 'volume', 'incompressible': True, 'units': {'length': 'm', 'time': 's', 'velocity': 'm/s'},
        'split_policy': 'independent_groups', 'minimum_split_gap_s': 0., 'segments': segments})
    return manifest
