"""Fixed-rate joint space-time coding for causal velocity forecasts.

The receiver reconstructs from the transmitted coefficients and a fixed
dictionary. The physical predictors and adaptive mixing weights stay at the
encoder. Every ablation keeps the same packet size.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import WindForecastCodec


def time_cosines(horizon: int) -> Tensor:
    position = torch.arange(horizon, dtype=torch.float64) + .5
    frequency = torch.arange(horizon, dtype=torch.float64)
    basis = torch.cos(torch.pi / horizon * frequency[:, None] * position[None, :])
    basis *= math.sqrt(2 / horizon)
    basis[0] /= math.sqrt(2)
    return basis.float()


class PredictiveWindCodec(WindForecastCodec):
    """Compress the forecast jointly in a separable time/space dictionary."""

    def __init__(
        self, spatial_shape, channels=3, history=6, horizon=4, latent_dim=16,
        width=8, temporal="transformer", quant_bits=32, spacing=(10., 10., 10.),
        dt=1., allocation="skill", transport="estimated", predictor="mixture",
        adaptive=True, gate_fraction=.25, model_type="predictive_joint",
    ):
        if model_type != "predictive_joint" or allocation not in ("gain", "skill", "energy", "uniform"):
            raise ValueError("Invalid fixed-rate predictive dictionary configuration")
        if transport not in ("estimated", "mean", "off"):
            raise ValueError("Unknown causal transport estimator")
        if predictor not in ("mixture", "persistence", "advection"):
            raise ValueError("Unknown forecast predictor")
        distances = tuple(float(x) for x in spacing)
        if len(distances) != len(spatial_shape) or any(x <= 0 or not math.isfinite(x) for x in distances):
            raise ValueError("One positive physical grid step per spatial dimension is required")
        if not math.isfinite(dt) or dt <= 0 or not math.isfinite(gate_fraction) or gate_fraction < 0:
            raise ValueError("Time step and neural correction bound are invalid")
        if channels != len(spatial_shape) or history < 2:
            raise ValueError("Predictive codec requires regular vector fields and at least 2 observations")
        self.spacing, self.dt = distances, float(dt)
        self.allocation, self.transport, self.predictor = allocation, transport, predictor
        self.adaptive, self.gate_fraction = bool(adaptive), float(gate_fraction)
        super().__init__(spatial_shape, channels, history, horizon, latent_dim, width, temporal, quant_bits)
        del self.decoder_projection, self.decoder_coarse, self.decoder_fine, self.code_head
        if self.adaptive:
            self.gate = nn.Sequential(
                nn.LayerNorm(history * self.token_width),
                nn.Linear(history * self.token_width, horizon * 3),
            )
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        else:
            del self.encoder, self.token_projection, self.time_position, self.time_model
        count = self.horizon * self.latent_dim
        features = self.channels * math.prod(self.spatial_shape)
        self.register_buffer("cosines", time_cosines(horizon))
        self.register_buffer("means", torch.zeros(horizon, features))
        self.register_buffer("spatial_modes", torch.zeros(count, features))
        self.register_buffer("band", torch.zeros(count, dtype=torch.long))
        self.register_buffer("gain", torch.ones(count))
        self.register_buffer("weight", torch.ones(features))
        self.register_buffer("mix", torch.zeros(horizon, 3))
        self.register_buffer("velocity_mean", torch.zeros(channels))
        self.register_buffer("velocity_scale", torch.ones(()))
        self.register_buffer("initialized", torch.tensor(False))

    def config(self):
        return {
            **super().config(), "model_type": "predictive_joint", "spacing": list(self.spacing),
            "dt": self.dt, "allocation": self.allocation, "transport": self.transport,
            "predictor": self.predictor, "adaptive": self.adaptive, "gate_fraction": self.gate_fraction,
        }

    def _horizontal_speed(self, history):
        # One displacement per height (or one for planar data). Derivatives
        # estimate sweeping, regularized to the observed horizontal mean wind.
        field = history.float()
        view = (1, 1, self.channels) + (1,) * self.ndim
        velocity = field * self.velocity_scale + self.velocity_mean.reshape(view)
        prior = velocity[:, -min(3, self.history):, :2].mean(dim=(1, -2, -1))
        if self.transport == "off":
            return torch.zeros_like(prior)
        if self.transport == "mean":
            return prior
        current, previous = field[:, 1:], field[:, :-1]
        mid = (current + previous) * .5
        dx = (mid[..., 1:-1, 2:] - mid[..., 1:-1, :-2]) / (2 * self.spacing[-1])
        dy = (mid[..., 2:, 1:-1] - mid[..., :-2, 1:-1]) / (2 * self.spacing[-2])
        dt = (current - previous)[..., 1:-1, 1:-1] / self.dt
        axes = (1, 2, -1, -2)
        xx, yy = dx.square().mean(axes), dy.square().mean(axes)
        xy = (dx * dy).mean(axes)
        xt, yt = (dx * dt).mean(axes), (dy * dt).mean(axes)
        ridge = (.25 * (xx + yy)).clamp_min(1e-8)
        aa, bb = xx + ridge, yy + ridge
        x_rhs, y_rhs = -xt + ridge * prior[:, 0], -yt + ridge * prior[:, 1]
        det = (aa * bb - xy.square()).clamp_min(1e-20)
        vx, vy = (bb * x_rhs - xy * y_rhs) / det, (aa * y_rhs - xy * x_rhs) / det
        fitted = torch.stack((vx, vy), dim=1)
        # Keep apparent transport from leaving the scale of observed sweeping.
        bound = prior.square().sum(dim=1, keepdim=True).sqrt() * .75 + 1.
        return prior + torch.clamp(fitted - prior, min=-bound, max=bound)

    def _shift(self, field, speed, times):
        # Each height is shifted horizontally. Border replication is explicit.
        # No points are shifted through the vertical boundaries or across a
        # periodic wrap on a cropped domain.
        b, c = field.shape[:2]
        z = self.spatial_shape[0] if self.ndim == 3 else 1
        y, x = self.spatial_shape[-2:]
        if self.ndim == 2:
            field, speed = field.unsqueeze(2), speed.unsqueeze(-1)
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, y, device=field.device),
            torch.linspace(-1, 1, x, device=field.device), indexing="ij",
        )
        grid = torch.stack((grid_x, grid_y), dim=-1)
        factor = field.new_tensor([2 / ((x - 1) * self.spacing[-1]),
                                   2 / ((y - 1) * self.spacing[-2])])
        shift = speed.transpose(1, 2)[:, None] * times[None, :, None, None] * factor
        grid = (grid[None, None, None] - shift[..., None, None, :]).reshape(-1, y, x, 2)
        plane = field.permute(0, 2, 1, 3, 4).unsqueeze(1).expand(b, len(times), z, c, y, x)
        warped = F.grid_sample(plane.reshape(-1, c, y, x), grid, mode="bilinear",
                               padding_mode="border", align_corners=True)
        warped = warped.reshape(b, len(times), z, c, y, x).transpose(2, 3)
        return warped if self.ndim == 3 else warped.squeeze(3)

    def candidates(self, history):
        """Return [B,candidate,H,D] in the orthonormal time basis."""
        self._check_history(history)
        with torch.autocast(device_type=history.device.type, enabled=False):
            history = history.float()
            current, previous = history[:, -1], history[:, -2]
            steps = torch.arange(1, self.horizon+1, device=history.device, dtype=torch.float32)
            shape = (1, self.horizon, 1) + (1,) * self.ndim
            rate = (steps / (1 + .15 * steps)).reshape(shape)
            persistence = current[:, None].expand(-1, self.horizon, *([-1] * (self.ndim + 1)))
            slope = persistence + rate * (current - previous)[:, None]
            if self.transport == "off" or self.predictor == "persistence":
                transport, material = persistence, slope
            else:
                velocity = self._horizontal_speed(history)
                transport = self._shift(current, velocity, steps * self.dt)
                aligned = self._shift(previous, velocity, (steps + 1) * self.dt)
                material = transport + rate * (transport - aligned)
            raw = torch.stack((persistence, slope, transport, material), dim=1).flatten(3)
            return torch.einsum("kh,bphd->bpkd", self.cosines, raw)

    @torch.no_grad()
    def fit_dictionary(self, x, y, roi, mask, norm, *, roi_weight=1., seed=11,
                       pca_frame_cap=256, fit_batch=6):
        """Fit the forecast, dictionary, and coefficient attenuation on training only."""
        if pca_frame_cap < self.latent_dim + 1:
            raise ValueError("Too few training futures for the requested rank")
        device = self.means.device
        self.velocity_mean.copy_(torch.as_tensor(norm["mean"], device=device))
        self.velocity_scale.fill_(float(norm["scale"]))
        fluid = np.asarray(mask, np.float32)
        region = np.asarray(roi, np.float32)
        weights = fluid * (1 + float(roi_weight) * region / region.mean())
        repeated = np.broadcast_to(weights, (self.channels, *self.spatial_shape)).reshape(-1)
        self.weight.copy_(torch.as_tensor(repeated.copy(), device=device))
        x = np.asarray(x, np.float32)
        y = np.asarray(y, np.float32)
        # Full training windows calibrate the forecast. A deterministic,
        # evenly spaced subset is enough to form the dictionary covariance.
        target_blocks, forecasts = [], []
        grams = torch.zeros(self.horizon, 3, 3, device=device, dtype=torch.float64)
        rhs = torch.zeros(self.horizon, 3, device=device, dtype=torch.float64)
        for a in range(0, len(x), fit_batch):
            history = torch.from_numpy(x[a:a+fit_batch]).to(device)
            future = torch.from_numpy(y[a:a+fit_batch]).to(device).flatten(2)
            target = torch.einsum("kh,bhd->bkd", self.cosines, future)
            candidates = self.candidates(history)
            anchor = candidates[:, :1]
            difference = candidates[:, 1:] - anchor
            gram = torch.einsum("bpkd,bqkd,d->kpq", difference, difference, self.weight)
            cross = torch.einsum("bpkd,bkd,d->kp", difference, target-anchor[:, 0], self.weight)
            grams += gram.double()
            rhs += cross.double()
            target_blocks.append(target.cpu())
            forecasts.append(candidates.cpu())
        target = torch.cat(target_blocks)
        candidates = torch.cat(forecasts)
        means = target.mean(dim=0).to(device)
        self.means.copy_(means)
        if self.predictor == "mixture":
            # Scale the ridge per time band to protect the correlated mixture.
            ridge = grams.diagonal(dim1=-1, dim2=-2).sum(-1).clamp_min(1e-7) * .02
            penalty = torch.eye(3, device=device, dtype=torch.float64)[None] * ridge[:, None, None]
            self.mix.copy_(torch.linalg.solve(grams + penalty, rhs.unsqueeze(-1)).squeeze(-1).clamp(-1., 2.).float())
        elif self.predictor == "advection":
            self.mix[:, 1] = 1.
        mixture = candidates[:, 0] + torch.einsum(
            "kp,bpkd->bkd", self.mix.cpu(), candidates[:, 1:] - candidates[:, :1],
        )
        indices = torch.from_numpy(np.linspace(0, len(x)-1, min(pca_frame_cap, len(x)), dtype=int))
        n_modes = self.horizon * self.latent_dim
        available = min(n_modes, len(indices)-1, target.shape[-1])
        if self.latent_dim > available:
            raise ValueError("Fewer training futures than the requested rank")
        sqrt = self.weight.cpu().sqrt()
        all_bases, all_gains, all_scores = [], [], []
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for k in range(self.horizon):
                t = (target[:, k] - means[k].cpu()) * sqrt
                f = (mixture[:, k] - means[k].cpu()) * sqrt
                reference = t[indices]
                if self.allocation == "gain":
                    # Trial dictionary spans the dominant target and forecast
                    # error directions. Rotate it to maximize projected gain.
                    reference = torch.cat((reference, (t-f)[indices]), dim=0)
                trial_rank = min(available+16, len(reference)-1, t.shape[1])
                _, singular, columns = torch.pca_lowrank(reference, q=trial_rank, center=False, niter=4)
                if not torch.isfinite(singular).all():
                    raise FloatingPointError("Nonfinite training dictionary")
                if self.allocation == "gain":
                    reduced_target = (t @ columns).double()
                    reduced_error = ((t-f) @ columns).double()
                    operator = reduced_target.T @ reduced_target - reduced_error.T @ reduced_error
                    _, vectors = torch.linalg.eigh(operator)
                    axes = columns @ vectors[:, -available:].flip(1).float()
                else:
                    axes = columns[:, :available]
                z, zhat = t @ axes, f @ axes
                covariance, power = (z * zhat).mean(0), zhat.square().mean(0)
                gain = (covariance / power.clamp_min(1e-8)).clamp(0, 1.15)
                energy = z.square().mean(0)
                skill = 2 * gain * covariance - gain.square() * power
                score = skill if self.allocation in ("skill","gain") else energy
                all_bases.append(axes.T / sqrt.clamp_min(1e-8))
                all_gains.append(gain if self.predictor == "mixture" else torch.ones_like(gain))
                all_scores.append(score)
        if self.allocation == "uniform":
            chosen = [(k, j) for k in range(self.horizon) for j in range(self.latent_dim)]
        else:
            eligible = [(float(s), k, j) for k, scores in enumerate(all_scores) for j, s in enumerate(scores)]
            chosen = sorted((k, j) for _, k, j in sorted(eligible, key=lambda tup: (-tup[0], tup[1], tup[2]))[:n_modes])
        bands, ranks = zip(*chosen)
        self.band.copy_(torch.tensor(bands, device=device))
        self.spatial_modes.copy_(torch.stack([all_bases[k][j] for k, j in chosen]).to(device))
        self.gain.copy_(torch.stack([all_gains[k][j] for k,j in chosen]).to(device))
        self.initialized.fill_(True)
        return {
            "training_futures": len(x), "dictionary_futures": len(indices),
            "mode_count_per_temporal_band": self.band.bincount(minlength=self.horizon).tolist(),
            "temporal_basis": "orthonormal DCT-II across the forecast horizon",
            "mode_ranks": [int(rank) for rank in ranks],
            "static_mixture": self.mix.tolist(),
            "allocation_scope": "Training windows only; no validation or test targets accessed during fitting.",
            "basis_objective": ("Top eigenspaces of target covariance minus causal forecast-error covariance "
                                "in a randomized trial space" if self.allocation=="gain" else "Target PCA"),
        }

    def encode_raw(self, history):
        if not bool(self.initialized):
            raise RuntimeError("Fit or load the training dictionary before encoding")
        coefficients = self.candidates(history)
        mix = self.mix[None]
        if self.adaptive:
            b = len(history)
            frames = self.encoder(history.reshape(b * self.history, self.channels, *self.spatial_shape))
            tokens = self.token_projection(frames.flatten(1)).reshape(b, self.history, self.token_width)
            transformed = self.time_model(tokens + self.time_position)
            gate = self.gate(transformed.flatten(1)).reshape(b, self.horizon, 3)
            mix = mix + self.gate_fraction * gate.float().tanh()
        with torch.autocast(device_type=history.device.type, enabled=False):
            anchor = coefficients[:, 0]
            difference = coefficients[:, 1:] - coefficients[:, :1]
            proposal = anchor + torch.einsum("bkp,bpkd->bkd", mix, difference)
            code = []
            for band in range(self.horizon):
                selected = self.band == band
                weighted_modes = self.spatial_modes[selected] * self.weight
                values = (proposal[:, band] - self.means[band]) @ weighted_modes.T
                code.append(values * self.gain[selected])
            return torch.cat(code, dim=-1).reshape(len(history), self.horizon, self.latent_dim)

    def decode(self, code):
        if code.ndim == 2:
            code = code[None]
        if code.ndim != 3 or code.shape[1:] != (self.horizon, self.latent_dim):
            raise ValueError("Invalid packed predictive code dimensions")
        with torch.autocast(device_type=code.device.type, enabled=False):
            vector = code.flatten(1).float()
            bands = []
            for band in range(self.horizon):
                selected = self.band == band
                values = vector[:, selected] @ self.spatial_modes[selected] + self.means[band]
                bands.append(values)
            field = torch.einsum("kh,bkd->bhd", self.cosines, torch.stack(bands, dim=1))
            return field.reshape(len(code), self.horizon, self.channels, *self.spatial_shape)

    def unpack(self, message, device=None):
        # The inherited deserializer only uses a parameter to choose device and
        # dtype. Fixed non-neural variants instead have exclusively buffers.
        from .model import _HEADER, _MAGIC
        if len(message) != self.wire_bytes:
            raise ValueError("Malformed predictive packet size")
        expected = (_MAGIC, 1, self.quant_bits, self.horizon, self.latent_dim, 0,
                    self.wire_bytes - _HEADER.size, self._wire_signature)
        if _HEADER.unpack_from(message) != expected:
            raise ValueError("Predictive code protocol or model configuration mismatch")
        dtype = "<f2" if self.quant_bits == 16 else "<f4"
        values = np.frombuffer(message, dtype=dtype, offset=_HEADER.size).astype(np.float32, copy=True)
        if not np.isfinite(values).all():
            raise ValueError("Invalid latent coefficient")
        return torch.from_numpy(values.reshape(self.horizon, self.latent_dim)).to(
            device=self.means.device if device is None else device,
        )

    def decoder_parameter_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.cosines, self.means, self.spatial_modes, self.band))

