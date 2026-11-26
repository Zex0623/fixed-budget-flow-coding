"""Training-only causal POD-ridge and full-frame persistence controls.

Inputs are already standardised using training-only statistics.  ``encode``
accepts only historical observations; future labels are used only in ``fit``.
The POD controls transmit exactly H*r float32 values with a 32-byte header.
Their shared receiver mean/basis and external normalisation are separate
deployment costs.  Persistence sends one full last-observed frame and repeats
it at the receiver; it is a forecasting control, not an equal-rate codec.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import struct

import numpy as np


_HEADER = struct.Struct('<4sBBHHHII12x')
assert _HEADER.size == 32


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return int(value)


def _array(value, name):
    result = np.asarray(value, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f'{name} must contain only finite values')
    return result


def _history_shape(histories, history):
    if histories.ndim not in (5, 6) or histories.shape[1] != history or not len(histories):
        raise ValueError('histories must be nonempty [N,L,C,H,W] or [N,L,C,D,H,W]')
    if min(histories.shape[2:]) < 1:
        raise ValueError('channels and grid axes must be nonempty')
    return tuple(histories.shape[2:])


def _signature(config, arrays=()):
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode('utf-8'))
    for array in arrays:
        digest.update(np.asarray(array, dtype='<f4').tobytes(order='C'))
    return int.from_bytes(digest.digest()[:4], 'little')


def _save_npz(path, metadata, **arrays):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # An explicit stream prevents np.savez from silently appending an extension.
    with target.open('wb') as handle:
        np.savez_compressed(handle, metadata=np.array(json.dumps(metadata, sort_keys=True)), **arrays)


def _bind_signature(base_signature, checkpoint_sha256):
    if not isinstance(checkpoint_sha256, str) or not re.fullmatch(r'[0-9a-fA-F]{64}', checkpoint_sha256):
        raise ValueError('checkpoint_sha256 must be a complete 64-character hexadecimal SHA-256')
    return _signature({'base_signature': base_signature, 'checkpoint_sha256': checkpoint_sha256.lower()})


class PODRidge:
    """Causal forecast in a training-only ordinary or ROI-weighted spatial POD.

    A maximum of 256 historical/target *training* frames builds the basis.
    Fixed-seed random sampling and randomized PCA have no validation/test input.
    A ridge regressor maps the L*r historical coefficients to H*r future codes.
    The objective is mean-over-windows squared error + alpha*||W||^2; the
    intercept is unpenalised.  Requested rank is never silently reduced.

    ``roi`` is a fixed nonnegative grid map with no time/channel axes.  The
    spatial metric is mean-normalised 1 + roi_weight*roi/mean(roi), repeated
    identically for each velocity component.  It genuinely affects both
    weighted PCA and encoder/decoder transforms.
    """
    def __init__(self, history, horizon, rank=16, roi_weight=0., ridge_alpha=.01,
                 quant_bits=32, seed=0):
        self.history = _positive_integer(history, 'history')
        self.horizon = _positive_integer(horizon, 'horizon')
        self.rank = _positive_integer(rank, 'rank')
        if self.horizon > 65535 or self.rank > 65535:
            raise ValueError('horizon and rank must fit uint16 wire fields')
        if not np.isfinite(roi_weight) or roi_weight < 0:
            raise ValueError('roi_weight must be finite and nonnegative')
        if not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
            raise ValueError('ridge_alpha must be finite and positive')
        if quant_bits != 32:
            raise ValueError('This baseline supports actual float32 wire values only; use quant_bits=32')
        self.roi_weight = float(roi_weight)
        self.ridge_alpha = float(ridge_alpha)
        self.quant_bits = 32
        self.seed = int(seed)
        self.fitted = False

    @property
    def latent_dim(self):
        return self.rank

    def config(self):
        return dict(history=self.history, horizon=self.horizon, rank=self.rank,
                    roi_weight=self.roi_weight, ridge_alpha=self.ridge_alpha,
                    quant_bits=self.quant_bits, seed=self.seed)

    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError('Fit or load the baseline before inference')

    def _check_histories(self, histories):
        self._check_fitted()
        values = _array(histories, 'histories')
        if _history_shape(values, self.history) != self.field_shape:
            raise ValueError(f'Expected historical field shape {self.field_shape}')
        return values

    def _frame_codes(self, frames):
        flat = np.asarray(frames, dtype=np.float64).reshape(-1, self.features)
        return (flat - self.mean.astype(np.float64)) @ self.analysis_basis.astype(np.float64).T

    def fit(self, histories, targets, roi=None):
        import torch

        histories = _array(histories, 'histories')
        targets = _array(targets, 'targets')
        self.field_shape = _history_shape(histories, self.history)
        self.features = math.prod(self.field_shape)
        self.channels, *shape = self.field_shape
        self.spatial_shape = tuple(shape)
        expected = (len(histories), self.horizon, *self.field_shape)
        if targets.shape != expected:
            raise ValueError(f'Expected targets shape {expected}, received {targets.shape}')
        if len(histories) < 2:
            raise ValueError('At least two training windows are required')

        weights = np.ones(self.spatial_shape, dtype=np.float64)
        if roi is not None:
            region = np.asarray(roi, dtype=np.float64)
            if region.shape != self.spatial_shape or not np.isfinite(region).all() or (region < 0).any():
                raise ValueError('roi must be a finite nonnegative map with exactly the spatial grid shape')
            if self.roi_weight > 0:
                if region.mean() <= 0:
                    raise ValueError('ROI-weighted POD requires a nonzero ROI map')
                weights += self.roi_weight * region / region.mean()
        elif self.roi_weight > 0:
            raise ValueError('roi must be supplied when roi_weight > 0')
        weights /= weights.mean()
        self.sqrt_weights = np.sqrt(np.broadcast_to(weights, self.field_shape)).reshape(-1).astype(np.float32)

        history_frames = histories.reshape(-1, self.features)
        target_frames = targets.reshape(-1, self.features)
        count = len(history_frames) + len(target_frames)
        rng = np.random.default_rng(self.seed)
        selected = np.sort(rng.choice(count, min(256, count), replace=False))
        maximum_rank = min(len(selected) - 1, self.features)
        if self.rank > maximum_rank:
            raise ValueError(f'Requested rank {self.rank} exceeds centered sampled-frame rank bound {maximum_rank}')
        frames = np.empty((len(selected), self.features), dtype=np.float64)
        in_history = selected < len(history_frames)
        frames[in_history] = history_frames[selected[in_history]]
        frames[~in_history] = target_frames[selected[~in_history] - len(history_frames)]
        self.mean = frames.mean(axis=0).astype(np.float32)
        weighted = (frames - self.mean.astype(np.float64)) * self.sqrt_weights.astype(np.float64)
        # fork_rng preserves the caller's training seed/initialisation stream.
        torch.set_num_threads(2)
        q = min(self.rank + 8, maximum_rank)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            _, singular, vectors = torch.pca_lowrank(
                torch.from_numpy(weighted), q=q, center=False, niter=4)
        singular = singular.numpy()
        tolerance = np.finfo(np.float64).eps * max(weighted.shape) * max(float(singular[0]), 1.)
        numerical_rank = int(np.count_nonzero(singular > tolerance))
        if numerical_rank < self.rank:
            raise ValueError(f'Requested rank {self.rank} exceeds observed numerical rank {numerical_rank}; no silent rank reduction')
        orthogonal = vectors[:, :self.rank].numpy().T
        self.analysis_basis = (orthogonal * self.sqrt_weights.astype(np.float64)).astype(np.float32)
        self.basis = (orthogonal / self.sqrt_weights.astype(np.float64)).astype(np.float32)

        x = self._frame_codes(histories).reshape(len(histories), self.history * self.rank)
        y = self._frame_codes(targets).reshape(len(histories), self.horizon * self.rank)
        x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
        centered_x, centered_y = x - x_mean, y - y_mean
        regularization = self.ridge_alpha * len(x)
        if len(x) <= x.shape[1]:
            gram = centered_x @ centered_x.T
            gram.flat[::len(gram) + 1] += regularization
            coefficients = centered_x.T @ np.linalg.solve(gram, centered_y)
            solver = 'dual'
        else:
            gram = centered_x.T @ centered_x
            gram.flat[::len(gram) + 1] += regularization
            coefficients = np.linalg.solve(gram, centered_x.T @ centered_y)
            solver = 'primal'
        self.ridge_coef = coefficients.astype(np.float32)
        self.intercept = (y_mean - x_mean @ coefficients).astype(np.float32)
        self.training_info = {
            'training_windows': len(histories), 'pca_frames': len(selected),
            'pca_frame_cap': 256, 'pca_selected_frame_indices': selected.tolist(),
            'pca_frames_definition': 'all training history frames followed by all training target frames',
            'pca_seed': self.seed, 'pca_q': q, 'pca_power_iterations': 4,
            'observed_rank_within_randomized_subspace': numerical_rank,
            'ridge_solver': solver, 'ridge_objective': 'sum_squared_error/N + alpha*weight_squared; intercept unpenalized',
            'fit_scope': 'caller-supplied training windows only; no validation/test access',
            'roi_scope': 'fixed supplied spatial map, same weight for each velocity component',
        }
        self.fitted = True
        self._wire_signature = _signature(
            {'method': 'pod_ridge', 'field_shape': self.field_shape, **self.config()}, (self.mean, self.basis))
        self._base_wire_signature = self._wire_signature
        return self

    def bind_codec_id(self, checkpoint_sha256):
        """Bind wire identity to an external checkpoint SHA; full hash stays in manifest.

        This binding is runtime metadata, intentionally excluded from the file
        whose SHA it references.  Sender and receiver must bind the same file.
        """
        self._check_fitted()
        self._wire_signature = _bind_signature(self._base_wire_signature, checkpoint_sha256)
        return self

    def encode(self, histories):
        histories = self._check_histories(histories)
        x = self._frame_codes(histories).reshape(len(histories), self.history * self.rank)
        result = x @ self.ridge_coef.astype(np.float64) + self.intercept.astype(np.float64)
        result = result.reshape(len(histories), self.horizon, self.rank).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Forecast code overflowed float32')
        return result

    def decode(self, code):
        self._check_fitted()
        values = _array(code, 'code')
        if values.ndim == 2:
            values = values[None]
        if values.ndim != 3 or values.shape[1:] != (self.horizon, self.rank) or not len(values):
            raise ValueError(f'code must be [N,{self.horizon},{self.rank}] or [{self.horizon},{self.rank}]')
        frames = values.astype(np.float64).reshape(-1, self.rank) @ self.basis.astype(np.float64)
        frames += self.mean.astype(np.float64)
        return frames.reshape(len(values), self.horizon, *self.field_shape).astype(np.float32)

    def predict(self, histories):
        code = self.encode(histories)
        return self.decode(code), code

    @property
    def wire_bytes(self):
        return _HEADER.size + self.horizon * self.rank * 4

    def decoder_parameter_bytes(self):
        self._check_fitted()
        return self.mean.nbytes + self.basis.nbytes

    def pack(self, code):
        self._check_fitted()
        values = _array(code, 'code')
        if values.ndim == 3 and len(values) == 1:
            values = values[0]
        if values.shape != (self.horizon, self.rank):
            raise ValueError('pack accepts exactly one [H,r] code')
        payload = values.astype('<f4').tobytes(order='C')
        header = _HEADER.pack(b'WLP3', 1, 32, self.horizon, self.rank, 0, len(payload), self._wire_signature)
        result = header + payload
        assert len(result) == self.wire_bytes
        return result

    def unpack(self, message):
        self._check_fitted()
        if len(message) < _HEADER.size:
            raise ValueError('Truncated code header')
        expected = (b'WLP3', 1, 32, self.horizon, self.rank, 0, self.wire_bytes - 32, self._wire_signature)
        if _HEADER.unpack_from(message) != expected or len(message) != self.wire_bytes:
            raise ValueError('Wrong decoder, malformed header, truncated or trailing payload')
        values = np.frombuffer(message, dtype='<f4', offset=32).reshape(self.horizon, self.rank).copy()
        return _array(values, 'wire code')

    def save(self, path):
        self._check_fitted()
        metadata = {'format': 'windlab_pod_ridge_v1', 'config': self.config(),
                    'field_shape': self.field_shape, 'training_info': self.training_info,
                    'wire_signature': self._base_wire_signature}
        _save_npz(path, metadata, mean=self.mean, basis=self.basis,
                  analysis_basis=self.analysis_basis, sqrt_weights=self.sqrt_weights,
                  ridge_coef=self.ridge_coef, intercept=self.intercept)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored['metadata']))
            if metadata.get('format') != 'windlab_pod_ridge_v1':
                raise ValueError('Unsupported POD-ridge checkpoint format')
            result = cls(**metadata['config'])
            result.field_shape = tuple(metadata['field_shape'])
            result.channels, *shape = result.field_shape
            result.spatial_shape = tuple(shape)
            result.features = math.prod(result.field_shape)
            expected_shapes = {'mean': (result.features,), 'basis': (result.rank, result.features),
                               'analysis_basis': (result.rank, result.features),
                               'sqrt_weights': (result.features,),
                               'ridge_coef': (result.history * result.rank, result.horizon * result.rank),
                               'intercept': (result.horizon * result.rank,)}
            for name, shape in expected_shapes.items():
                value = _array(stored[name], name).copy()
                if value.shape != shape:
                    raise ValueError(f'Checkpoint {name} has invalid shape')
                setattr(result, name, value)
            result.training_info = metadata['training_info']
            result._wire_signature = _signature(
                {'method': 'pod_ridge', 'field_shape': result.field_shape, **result.config()},
                (result.mean, result.basis))
            if result._wire_signature != metadata['wire_signature']:
                raise ValueError('Checkpoint decoder identity checksum differs')
            result._base_wire_signature = result._wire_signature
            result.fitted = True
        return result


class PODLast(PODRidge):
    """Same trained ROI basis and byte budget, without the ridge forecast."""
    def encode(self, histories):
        histories=self._check_histories(histories)
        current=self._frame_codes(histories[:,-1]).astype(np.float32)
        return np.repeat(current[:,None],self.horizon,axis=1)


class Persistence:
    """Forecast persistence: transmit the last full frame exactly once."""
    def __init__(self, history, horizon):
        self.history = _positive_integer(history, 'history')
        self.horizon = _positive_integer(horizon, 'horizon')
        self.fitted = False

    def fit(self, histories, targets=None, roi=None):
        histories = _array(histories, 'histories')
        self.field_shape = _history_shape(histories, self.history)
        self.features = math.prod(self.field_shape)
        if self.field_shape[0] > 65535 or self.features * 4 > 2**32 - 1:
            raise ValueError('Field exceeds persistence wire header limits')
        if targets is not None and np.shape(targets) != (len(histories), self.horizon, *self.field_shape):
            raise ValueError('Target shape does not match requested forecast task')
        self._wire_signature = _signature({'method': 'persistence', 'field_shape': self.field_shape,
                                          'history': self.history, 'horizon': self.horizon})
        self._base_wire_signature = self._wire_signature
        self.fitted = True
        return self

    def bind_codec_id(self, checkpoint_sha256):
        self._check_fitted()
        self._wire_signature = _bind_signature(self._base_wire_signature, checkpoint_sha256)
        return self

    def _check_fitted(self):
        if not self.fitted:
            raise RuntimeError('Fit or load the baseline before inference')

    def encode(self, histories):
        self._check_fitted()
        values = _array(histories, 'histories')
        if _history_shape(values, self.history) != self.field_shape:
            raise ValueError('Historical field shape differs from fitted task')
        return values[:, -1].copy()

    def decode(self, code):
        self._check_fitted()
        values = _array(code, 'code')
        if values.shape == self.field_shape:
            values = values[None]
        if values.ndim != len(self.field_shape) + 1 or values.shape[1:] != self.field_shape or not len(values):
            raise ValueError('Persistence code must contain complete last-observed fields')
        return np.repeat(values[:, None], self.horizon, axis=1)

    def predict(self, histories):
        code = self.encode(histories)
        return self.decode(code), code

    @property
    def wire_bytes(self):
        self._check_fitted()
        return _HEADER.size + self.features * 4

    def decoder_parameter_bytes(self):
        self._check_fitted()
        return 0

    def pack(self, code):
        self._check_fitted()
        values = _array(code, 'code')
        if values.shape == (1, *self.field_shape):
            values = values[0]
        if values.shape != self.field_shape:
            raise ValueError('pack accepts one complete last-observed frame')
        payload = values.astype('<f4').tobytes(order='C')
        header = _HEADER.pack(b'WLPS', 1, 32, 1, self.field_shape[0], 0, len(payload), self._wire_signature)
        return header + payload

    def unpack(self, message):
        self._check_fitted()
        if len(message) < 32:
            raise ValueError('Truncated persistence header')
        expected = (b'WLPS', 1, 32, 1, self.field_shape[0], 0, self.features * 4, self._wire_signature)
        if len(message) != self.wire_bytes or _HEADER.unpack_from(message) != expected:
            raise ValueError('Malformed persistence message or different receiver task')
        return _array(np.frombuffer(message, dtype='<f4', offset=32).reshape(self.field_shape).copy(), 'wire code')

    def save(self, path):
        self._check_fitted()
        _save_npz(path, {'format': 'windlab_persistence_v1', 'history': self.history,
                         'horizon': self.horizon, 'field_shape': self.field_shape})

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored['metadata']))
        if metadata.get('format') != 'windlab_persistence_v1':
            raise ValueError('Unsupported persistence checkpoint format')
        result = cls(metadata['history'], metadata['horizon'])
        # Shape-only fit creates no retained observations and never uses labels.
        return result.fit(np.zeros((1, result.history, *metadata['field_shape']), dtype=np.float32))


PersistenceBaseline = Persistence
