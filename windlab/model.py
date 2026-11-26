"""Causal, strictly transmitted-latent wind forecasting network.

Tensor order is (batch, time, velocity component, [z,] y, x).  Components
are (u_x, u_y[, u_z]).  The receiver gets no observations, physics prior,
encoder feature skip, or future labels: ``decode`` takes only the code.
The representation is a learned nonlinear bottleneck, not a proof that the
data lie on a manifold.  Float32 is the default wire format; float16 is an
optional *measured* IEEE conversion, not a claimed entropy-code bit rate.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


_HEADER = struct.Struct("<4sBBHHHII12x")
assert _HEADER.size == 32
_MAGIC = b"WLC3"


class _WireCast(torch.autograd.Function):
    """Actual forward IEEE rounding with identity straight-through gradient."""
    @staticmethod
    def forward(ctx, value: Tensor, bits: int) -> Tensor:
        return value.to(torch.float16 if bits == 16 else torch.float32).to(value.dtype)

    @staticmethod
    def backward(ctx, gradient: Tensor):
        return gradient, None


class WindForecastCodec(nn.Module):
    """Small CNN + temporal attention + strict low-dimensional forecast code.

    ``history`` frames produce ``horizon`` future frames.  Their physical
    timestamps and normalisation belong to the dataset/run manifest.  A code
    holds ``horizon * latent_dim`` scalars.  The fixed 32-byte wire header and
    every scalar are counted, but shared model weights must be accounted for
    separately.  Routes are used only in the training objective, if enabled;
    no query or route side information is required to decode a snapshot.
    """
    def __init__(
        self,
        spatial_shape: Sequence[int],
        channels: int = 2,
        history: int = 6,
        horizon: int = 5,
        latent_dim: int = 32,
        width: int = 16,
        temporal: str = "transformer",
        quant_bits: int = 32,
    ) -> None:
        super().__init__()
        self.spatial_shape = tuple(int(s) for s in spatial_shape)
        self.ndim = len(self.spatial_shape)
        if self.ndim not in (2, 3) or min(self.spatial_shape) < 4:
            raise ValueError("spatial_shape must have two or three axes, each >= 4")
        for name, value in (("channels", channels), ("history", history),
                            ("horizon", horizon), ("latent_dim", latent_dim),
                            ("width", width)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if horizon > 65535 or latent_dim > 65535:
            raise ValueError("horizon and latent_dim must fit wire uint16 fields")
        if temporal not in ("transformer", "none", "cnn", "mlp"):
            raise ValueError("temporal must be transformer, none/cnn, or mlp")
        if quant_bits not in (16, 32):
            raise ValueError("quant_bits must be 16 or 32")
        self.channels, self.history, self.horizon = channels, history, horizon
        self.latent_dim, self.width = latent_dim, width
        self.temporal, self.quant_bits = temporal, quant_bits
        self.token_width = 2 * width
        self.pool_shape = tuple(min(4, math.ceil(s / 4)) for s in self.spatial_shape)
        self.pool_count = math.prod(self.pool_shape)
        conv = nn.Conv2d if self.ndim == 2 else nn.Conv3d
        pool = nn.AdaptiveAvgPool2d if self.ndim == 2 else nn.AdaptiveAvgPool3d
        self.encoder = nn.Sequential(
            conv(channels, width, 3, stride=2, padding=1), nn.SiLU(),
            conv(width, self.token_width, 3, stride=2, padding=1), nn.SiLU(),
            pool(self.pool_shape),
        )
        self.token_projection = nn.Linear(self.token_width * self.pool_count, self.token_width)
        self.time_position = nn.Parameter(torch.zeros(1, history, self.token_width))
        nn.init.normal_(self.time_position, std=0.01)
        if temporal == "transformer":
            heads = next(h for h in (4, 2, 1) if self.token_width % h == 0)
            layer = nn.TransformerEncoderLayer(
                d_model=self.token_width, nhead=heads,
                dim_feedforward=2 * self.token_width, dropout=0.0,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.time_model = nn.TransformerEncoder(layer, num_layers=1, enable_nested_tensor=False)
        elif temporal == "mlp":
            self.time_model = nn.Sequential(
                nn.Linear(self.token_width, 2 * self.token_width), nn.GELU(),
                nn.Linear(2 * self.token_width, self.token_width),
            )
        else:
            self.time_model = nn.Identity()
        self.code_head = nn.Sequential(
            nn.LayerNorm(self.history * self.token_width),
            nn.Linear(self.history * self.token_width, self.horizon * self.latent_dim),
        )
        self.decoder_projection = nn.Linear(latent_dim, self.token_width * self.pool_count)
        self.decoder_coarse = nn.Sequential(conv(self.token_width, width, 3, padding=1), nn.SiLU())
        self.decoder_fine = nn.Sequential(conv(width, width, 3, padding=1), nn.SiLU(), conv(width, channels, 1))
        signature = json.dumps(self.config(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        self._wire_signature = int.from_bytes(hashlib.sha256(signature).digest()[:4], "little")
        self._codec_id = None

    def bind_codec_id(self, checkpoint_sha256: str) -> None:
        """Bind wire messages to the exact checkpoint used by both endpoints.

        The 32-bit tag detects ordinary mismatches; it is not authentication
        and can collide.  Store and verify the full SHA256 in the deployment
        manifest.  Binding does not alter learned tensors or checkpoint bytes.
        Unbound mode is for internal tests only, not a deployment assertion.
        """
        if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64:
            raise ValueError("checkpoint_sha256 must be a 64-character hexadecimal SHA256")
        try:
            digest = bytes.fromhex(checkpoint_sha256)
        except ValueError as exc:
            raise ValueError("checkpoint_sha256 must be hexadecimal") from exc
        if len(digest) != 32:
            raise ValueError("checkpoint_sha256 must encode exactly 32 bytes")
        self._codec_id = checkpoint_sha256.lower()
        signature = json.dumps(self.config(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        self._wire_signature = int.from_bytes(hashlib.sha256(signature + b"\0" + digest).digest()[:4], "little")

    def config(self) -> dict:
        return {"spatial_shape": list(self.spatial_shape), "channels": self.channels,
                "history": self.history, "horizon": self.horizon, "latent_dim": self.latent_dim,
                "width": self.width, "temporal": self.temporal, "quant_bits": self.quant_bits}

    def _check_history(self, history: Tensor) -> None:
        expected = (self.history, self.channels, *self.spatial_shape)
        if history.ndim != self.ndim + 3 or tuple(history.shape[1:]) != expected:
            raise ValueError(f"history must have shape [B,{','.join(map(str, expected))}]")
        if not history.is_floating_point():
            raise TypeError("history must be a floating-point tensor")

    def encode_raw(self, history: Tensor) -> Tensor:
        self._check_history(history)
        b = history.shape[0]
        local = self.encoder(history.reshape(b * self.history, self.channels, *self.spatial_shape))
        tokens = self.token_projection(local.flatten(1)).reshape(b, self.history, self.token_width)
        tokens = self.time_model(tokens + self.time_position)
        return self.code_head(tokens.flatten(1)).reshape(b, self.horizon, self.latent_dim)

    def encode(self, history: Tensor) -> Tensor:
        """Return the rounded scalars that the receiver will actually decode."""
        return _WireCast.apply(self.encode_raw(history), self.quant_bits)

    def decode(self, code: Tensor) -> Tensor:
        if code.ndim == 2:
            code = code.unsqueeze(0)
        if code.ndim != 3 or tuple(code.shape[1:]) != (self.horizon, self.latent_dim):
            raise ValueError(f"code must have shape [B,{self.horizon},{self.latent_dim}]")
        if not code.is_floating_point():
            raise TypeError("code must be floating point after wire deserialisation")
        b = code.shape[0]
        field = self.decoder_projection(code.reshape(b * self.horizon, self.latent_dim))
        field = field.reshape(b * self.horizon, self.token_width, *self.pool_shape)
        mode = "bilinear" if self.ndim == 2 else "trilinear"
        intermediate = tuple(math.ceil(s / 2) for s in self.spatial_shape)
        field = F.interpolate(field, size=intermediate, mode=mode, align_corners=False)
        field = self.decoder_coarse(field)
        field = F.interpolate(field, size=self.spatial_shape, mode=mode, align_corners=False)
        field = self.decoder_fine(field)
        return field.reshape(b, self.horizon, self.channels, *self.spatial_shape)

    def forward(self, history: Tensor, return_code: bool = False):
        code = self.encode(history)
        prediction = self.decode(code)
        return (prediction, code) if return_code else prediction

    @property
    def wire_bytes(self) -> int:
        return _HEADER.size + self.horizon * self.latent_dim * (self.quant_bits // 8)

    def pack(self, code: Tensor) -> bytes:
        """Serialize one forecast code, counting all bytes; model is pre-shared."""
        if code.ndim == 3 and code.shape[0] == 1:
            code = code[0]
        if tuple(code.shape) != (self.horizon, self.latent_dim):
            raise ValueError("pack serializes one [horizon, latent_dim] snapshot")
        values = code.detach().to(device="cpu", dtype=torch.float32).numpy()
        dtype = np.dtype("<f2" if self.quant_bits == 16 else "<f4")
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.asarray(values, dtype=dtype)
        if not np.isfinite(values).all():
            raise ValueError("cannot transmit nonfinite or overflowing forecast code")
        payload = values.tobytes(order="C")
        header = _HEADER.pack(_MAGIC, 1, self.quant_bits, self.horizon, self.latent_dim,
                              0, len(payload), self._wire_signature)
        result = header + payload
        assert len(result) == self.wire_bytes
        return result

    def unpack(self, message: bytes, device=None) -> Tensor:
        """Deserialize a code; malformed/trailing payloads are rejected."""
        if len(message) < _HEADER.size:
            raise ValueError("truncated code header")
        magic, version, bits, horizon, rank, reserved, length, signature = _HEADER.unpack_from(message)
        expected = (_MAGIC, 1, self.quant_bits, self.horizon, self.latent_dim, 0,
                    self.wire_bytes - _HEADER.size, self._wire_signature)
        if (magic, version, bits, horizon, rank, reserved, length, signature) != expected:
            raise ValueError("code protocol or model configuration mismatch")
        if len(message) != self.wire_bytes:
            raise ValueError("truncated or trailing code payload")
        dtype = np.dtype("<f2" if bits == 16 else "<f4")
        values = np.frombuffer(message, dtype=dtype, offset=_HEADER.size).astype(np.float32, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite code payload")
        parameter = next(self.parameters())
        return torch.from_numpy(values.reshape(horizon, rank)).to(
            device=parameter.device if device is None else device, dtype=parameter.dtype)

    @torch.no_grad()
    def compress(self, history: Tensor) -> bytes:
        if history.shape[0] != 1:
            raise ValueError("compress accepts exactly one snapshot")
        return self.pack(self.encode(history))

    @torch.no_grad()
    def decompress(self, message: bytes) -> Tensor:
        return self.decode(self.unpack(message))

    def decoder_parameter_bytes(self) -> int:
        """Float tensors needed by receiver, excluding external normalisation."""
        return sum(t.numel() * t.element_size()
                   for module in (self.decoder_projection, self.decoder_coarse, self.decoder_fine)
                   for t in module.state_dict().values())
