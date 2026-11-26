"""Bounded neural correction of a training-only causal ROI-POD forecast.

The strong POD-ridge forecast provides an explicit initial solution.  A CNN
and temporal Transformer learn a correction in exactly the same r-dimensional
forecast code.  The receiver uses only the transmitted H*r rounded scalars
and the fixed POD mean/basis; no full-grid input or history bypass exists.

This model does not learn the POD manifold/decoder end to end.  It learns a
nonlinear causal predictor inside a training-fitted linear subspace.  Validation
must retain the unmodified initial solution as a legitimate checkpoint; the
architecture itself does not guarantee test improvement over POD-ridge.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .model import WindForecastCodec


class ResidualWindForecastCodec(WindForecastCodec):
    """POD-ridge plus a bounded CNN/Transformer correction of future codes.

    ``code_scale`` is a fixed scale fitted from *training* target coefficients,
    preferably one standard deviation per horizon/coefficient.  The default
    when omitted is one coefficient unit, not a statistic inferred from test
    data.  ``residual_fraction`` bounds the pre-wire correction to each code
    coordinate by that fraction times its scale.  It is not a field-error or
    physical-safety certificate.
    """
    def __init__(
        self, spatial_shape: Sequence[int], channels: int = 2,
        history: int = 6, horizon: int = 5, latent_dim: int = 32,
        width: int = 16, temporal: str = "transformer", quant_bits: int = 32,
        residual_fraction: float = 0.25, model_type: str = "roi_residual",
    ) -> None:
        if model_type != "roi_residual":
            raise ValueError("ResidualWindForecastCodec model_type must be roi_residual")
        if not math.isfinite(residual_fraction) or residual_fraction < 0:
            raise ValueError("residual_fraction must be finite and nonnegative")
        # Parent __init__ calls self.config() to form a wire signature.
        object.__setattr__(self, "residual_fraction", float(residual_fraction))
        super().__init__(spatial_shape, channels, history, horizon, latent_dim,
                         width, temporal, quant_bits)
        # These scratch-network decoder parameters are not used or exported.
        del self.decoder_projection, self.decoder_coarse, self.decoder_fine
        features = self.channels * math.prod(self.spatial_shape)
        self.register_buffer("pod_mean", torch.zeros(features, dtype=torch.float32))
        self.register_buffer("pod_analysis_basis", torch.zeros(latent_dim, features, dtype=torch.float32))
        self.register_buffer("pod_basis", torch.zeros(latent_dim, features, dtype=torch.float32))
        self.register_buffer("ridge_coef", torch.zeros(history * latent_dim, horizon * latent_dim, dtype=torch.float32))
        self.register_buffer("ridge_intercept", torch.zeros(horizon * latent_dim, dtype=torch.float32))
        self.register_buffer("code_scale", torch.ones(horizon, latent_dim, dtype=torch.float32))
        self.register_buffer("baseline_initialized", torch.tensor(False, dtype=torch.bool))
        self._zero_correction_head()

    def _zero_correction_head(self) -> None:
        linear = self.code_head[-1]
        if not isinstance(linear, nn.Linear):
            raise RuntimeError("Unexpected parent code-head architecture")
        nn.init.zeros_(linear.weight)
        nn.init.zeros_(linear.bias)

    def config(self) -> dict:
        return {**super().config(), "model_type": "roi_residual",
                "residual_fraction": self.residual_fraction}

    @torch.no_grad()
    def initialize_from_baseline(self, baseline, code_scale=None):
        """Copy an already training-fitted PODRidge; never access datasets here.

        Calling this intentionally resets the correction head.  Resume should
        instead construct from config and ``load_state_dict`` with strict=True.
        """
        if not bool(getattr(baseline, "fitted", False)):
            raise ValueError("baseline must already be fitted on training data")
        expected = (self.channels, *self.spatial_shape)
        if tuple(baseline.field_shape) != expected:
            raise ValueError("baseline field shape does not match the residual model")
        if (baseline.history, baseline.horizon, baseline.rank) != (self.history, self.horizon, self.latent_dim):
            raise ValueError("baseline history/horizon/rank does not match residual model")
        arrays = {"pod_mean": baseline.mean, "pod_analysis_basis": baseline.analysis_basis,
                  "pod_basis": baseline.basis, "ridge_coef": baseline.ridge_coef,
                  "ridge_intercept": baseline.intercept}
        for name, source in arrays.items():
            target = getattr(self, name)
            values = np.asarray(source, dtype=np.float32)
            if values.shape != tuple(target.shape) or not np.isfinite(values).all():
                raise ValueError(f"baseline {name} has invalid shape or nonfinite values")
            target.copy_(torch.as_tensor(values, device=target.device, dtype=target.dtype))
        scale = np.asarray(1. if code_scale is None else code_scale, dtype=np.float32)
        try:
            scale = np.broadcast_to(scale, (self.horizon, self.latent_dim)).copy()
        except ValueError as exc:
            raise ValueError("code_scale must be scalar, [r], or [H,r]") from exc
        if not np.isfinite(scale).all() or np.any(scale < 0):
            raise ValueError("code_scale must be finite and nonnegative")
        self.code_scale.copy_(torch.as_tensor(np.maximum(scale, 1e-3), device=self.code_scale.device))
        self.baseline_initialized.fill_(True)
        self._zero_correction_head()
        # Copying a new baseline changes the decoder. A deployment must bind
        # the SHA of the subsequently saved full checkpoint again.
        self._codec_id = None
        import hashlib
        import json
        signature = json.dumps(self.config(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        self._wire_signature = int.from_bytes(hashlib.sha256(signature).digest()[:4], "little")
        return self

    def _check_baseline(self) -> None:
        if not bool(self.baseline_initialized.item()):
            raise RuntimeError("Initialize from a training-fitted baseline or load a full initialized checkpoint")

    def baseline_code(self, history: Tensor) -> Tensor:
        """Causal fixed linear forecast, with full precision outside AMP."""
        self._check_baseline()
        self._check_history(history)
        # AMP is useful in the neural correction, but the initial strong
        # linear solution should not be degraded by fp16/bfloat16 matmuls.
        with torch.autocast(device_type=history.device.type, enabled=False):
            values = history.to(dtype=self.pod_mean.dtype).reshape(-1, self.pod_mean.numel())
            observed_code = (values-self.pod_mean)@self.pod_analysis_basis.T
            observed_code = observed_code.reshape(history.shape[0], self.history*self.latent_dim)
            return (observed_code@self.ridge_coef+self.ridge_intercept).reshape(
                history.shape[0], self.horizon, self.latent_dim)

    def encode_raw(self, history: Tensor) -> Tensor:
        base = self.baseline_code(history)
        neural_raw = WindForecastCodec.encode_raw(self, history)
        correction = torch.tanh(neural_raw)*self.residual_fraction*self.code_scale
        return base+correction

    def decode(self, code: Tensor) -> Tensor:
        self._check_baseline()
        if code.ndim == 2:
            code = code.unsqueeze(0)
        if code.ndim != 3 or tuple(code.shape[1:]) != (self.horizon, self.latent_dim):
            raise ValueError(f"code must have shape [B,{self.horizon},{self.latent_dim}]")
        if not code.is_floating_point():
            raise TypeError("code must be floating point after wire deserialisation")
        with torch.autocast(device_type=code.device.type, enabled=False):
            values = code.to(dtype=self.pod_basis.dtype)
            field = values.reshape(-1, self.latent_dim)@self.pod_basis+self.pod_mean
        return field.reshape(code.shape[0], self.horizon, self.channels, *self.spatial_shape)

    def decoder_parameter_bytes(self) -> int:
        """Receiver float arrays only; server analysis/ridge are not required."""
        return sum(value.numel()*value.element_size() for value in (self.pod_mean, self.pod_basis))
