"""Pure encoders for a fixed dense forecast, without access to history or labels."""
from __future__ import annotations

from hashlib import sha256
import math

import numpy as np
import torch

from .model import _HEADER
from .predictive_codec import time_cosines


BUDGETS = (160, 288, 544)
SPARSE_ENTRY = np.dtype([("index", "<u2"), ("value", "<f2")])


def entry_count(budget):
    if budget not in BUDGETS:
        raise ValueError(f"Expected one of the declared budgets {BUDGETS}.")
    return (budget - _HEADER.size) // 4


def haar_basis(size):
    """Orthonormal Haar rows, stopping the recursion on an odd coarse grid."""
    basis = np.eye(size, dtype=np.float32)
    active = size
    while active >= 2 and active % 2 == 0:
        even = basis[:active:2].copy()
        odd = basis[1:active:2].copy()
        half = active // 2
        basis[:half] = (even + odd) / math.sqrt(2)
        basis[half:active] = (even - odd) / math.sqrt(2)
        active = half
    return basis


def transform_axis(array, axis, matrix):
    return np.moveaxis(np.moveaxis(array, axis, -1) @ matrix, -1, axis)


class ForecastPacket:
    """One fixed length packet per forecast, with 32 bytes of framing."""

    def __init__(self, name, shape, decoder_arrays, *, sparse):
        self.name, self.shape = name, shape
        self.horizon = shape[0]
        self.sparse = sparse
        digest = sha256(repr((name, shape, sparse)).encode())
        for array in decoder_arrays:
            digest.update(array.tobytes())
        self.decoder_id = digest.hexdigest()
        self.decoder_bytes = sum(a.nbytes for a in decoder_arrays)

    def header(self, budget):
        count = entry_count(budget)
        return _HEADER.pack(
            b"WCC1" if self.sparse else b"WCP1", 1, 32, self.horizon, count,
            0, count * 4, int(self.decoder_id[:8], 16),
        )

    def unpack(self, packet):
        if len(packet) not in BUDGETS or packet[:_HEADER.size] != self.header(len(packet)):
            raise ValueError("Packet size or decoder identity mismatch.")
        return packet[_HEADER.size:]


class TransformCodec(ForecastPacket):
    """Sparse orthogonal transform with a common coefficient budget for all leads."""

    def __init__(self, name, shape, sqrt_weight, basis_name, joint_time):
        self.sqrt_weight = np.ascontiguousarray(sqrt_weight, dtype=np.float32)
        if math.prod(shape) > 2**16:
            raise ValueError("The sparse packet uses uint16 positions.")
        if self.sqrt_weight.shape != shape[2:] or np.any(self.sqrt_weight <= 0):
            raise ValueError("Expected strictly positive fixed spatial weights.")
        basis = time_cosines if basis_name == "dct" else haar_basis
        axes = (0, *range(2, len(shape))) if joint_time else tuple(range(2, len(shape)))
        self.transforms = [(axis, np.asarray(basis(shape[axis]), dtype=np.float32)) for axis in axes]
        arrays = [self.sqrt_weight, *(matrix for _, matrix in self.transforms)]
        super().__init__(name, shape, arrays, sparse=True)

    def encode(self, forecast, budget):
        coefficients = forecast * self.sqrt_weight
        for axis, matrix in self.transforms:
            coefficients = transform_axis(coefficients, axis, matrix.T)
        flat = coefficients.reshape(-1)
        rounded = flat.astype("<f2")
        if not np.isfinite(rounded).all():
            raise FloatingPointError("A forecast coefficient cannot be represented as finite binary16.")
        q = rounded.astype(np.float32)
        gain = 2 * flat * q - q**2
        count = entry_count(budget)
        support = np.sort(np.argpartition(gain, -count)[-count:])
        packed = np.empty(count, dtype=SPARSE_ENTRY)
        packed["index"] = support
        packed["value"] = rounded[support]
        return self.header(budget) + packed.tobytes()

    def decode(self, packet):
        entries = np.frombuffer(self.unpack(packet), dtype=SPARSE_ENTRY)
        indices = entries["index"].astype(np.int32)
        size = math.prod(self.shape)
        if indices[-1] >= size or (np.diff(indices) <= 0).any() or not np.isfinite(entries["value"]).all():
            raise ValueError("Invalid sparse packet contents.")
        values = np.zeros(size, dtype=np.float32)
        values[indices] = entries["value"]
        field = values.reshape(self.shape)
        for axis, matrix in reversed(self.transforms):
            field = transform_axis(field, axis, matrix)
        return field / self.sqrt_weight


class PODProjection(ForecastPacket):
    """Centered weighted POD fitted to forecasts from training windows only."""

    def __init__(self, name, training, sqrt_weight, joint_time, seed=11):
        shape = tuple(training.shape[1:])
        self.vector_shape = shape if joint_time else shape[1:]
        n_features = math.prod(self.vector_shape)
        self.rows_per_window = 1 if joint_time else shape[0]
        maximum_rank = entry_count(max(BUDGETS)) // self.rows_per_window
        frames = training.reshape(-1, n_features)
        if len(frames) <= maximum_rank:
            raise ValueError("Insufficient independent training rows for the largest POD rank.")
        weights = np.broadcast_to(sqrt_weight, self.vector_shape).reshape(-1)
        self.mean = frames.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = (frames - self.mean).astype(np.float64) * weights
        q = min(maximum_rank + 8, len(frames) - 1, n_features)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            _, singular, modes = torch.pca_lowrank(
                torch.from_numpy(centered), q=q, center=False, niter=4,
            )
        tolerance = np.finfo(np.float64).eps * max(centered.shape) * float(singular[0])
        if float(singular[maximum_rank - 1]) <= tolerance:
            raise ValueError("Training POD does not have the required centered numerical rank.")
        modes = modes[:, :maximum_rank].numpy().T
        self.synthesis = np.ascontiguousarray(modes / weights, dtype=np.float32)
        self.analysis = np.ascontiguousarray(modes * weights, dtype=np.float32)
        super().__init__(name, shape, (self.mean, self.synthesis), sparse=False)

    def encode(self, forecast, budget):
        rank = entry_count(budget) // self.rows_per_window
        centered = forecast.reshape(self.rows_per_window, -1) - self.mean
        coefficients = centered @ self.analysis[:rank].T
        return self.header(budget) + coefficients.astype("<f4", copy=False).tobytes()

    def decode(self, packet):
        values = np.frombuffer(self.unpack(packet), dtype="<f4").reshape(self.rows_per_window, -1)
        if not np.isfinite(values).all():
            raise ValueError("Invalid POD coefficient.")
        return (values @ self.synthesis[:values.shape[1]] + self.mean).reshape(self.shape)

    def decoder_bytes_at(self, budget):
        rank = entry_count(budget) // self.rows_per_window
        return self.mean.nbytes + self.synthesis[:rank].nbytes


def make_codecs(training, sqrt_weight):
    shape = tuple(training.shape[1:])
    ones = np.ones(shape[2:], dtype=np.float32)
    return [
        TransformCodec("joint_roi_dct", shape, sqrt_weight, "dct", True),
        TransformCodec("frame_roi_dct", shape, sqrt_weight, "dct", False),
        TransformCodec("joint_uniform_dct", shape, ones, "dct", True),
        TransformCodec("joint_roi_haar", shape, sqrt_weight, "haar", True),
        PODProjection("frame_pod", training, ones, False),
        PODProjection("frame_roi_pod", training, sqrt_weight, False),
        PODProjection("joint_roi_pod", training, sqrt_weight, True),
    ]
