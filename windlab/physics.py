"""Optional incompressibility regularisation on physical velocity grids.

No Navier--Stokes residual is inferred without pressure, forcing, boundary
conditions and units.  Two-component planar slices of 3-D flow MUST NOT use
this loss: their in-plane divergence can be balanced by the missing vertical
derivative.  Spacing follows tensor spatial axes; velocity order is x,y[,z].
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor


def _validate(field: Tensor, spacing: Sequence[float], geometry: str) -> tuple[int, tuple[float, ...]]:
    ndim = field.ndim - 3
    if ndim not in (2, 3):
        raise ValueError("field must have shape [B,H,C,Y,X] or [B,H,C,Z,Y,X]")
    if geometry in ("slice", "slice2d", "2d_slice", "observed_slice"):
        raise ValueError("2-D slices of 3-D flow do not support a planar incompressibility constraint")
    if geometry not in ("volume", "planar", "planar2d", "volume3d", "intrinsic2d"):
        raise ValueError("geometry must explicitly identify a true planar flow or full volume")
    if geometry in ("planar", "planar2d", "intrinsic2d") and ndim != 2:
        raise ValueError("planar geometry requires a 2-D velocity grid")
    if geometry == "volume3d" and ndim != 3:
        raise ValueError("volume3d requires a 3-D velocity grid")
    if field.shape[2] != ndim:
        raise ValueError("incompressibility requires all spatial velocity components")
    if min(field.shape[3:]) < 3:
        raise ValueError("each spatial axis needs >= 3 nodes for interior central differences")
    distances = tuple(float(x) for x in spacing)
    if len(distances) != ndim or not all(math.isfinite(x) and x > 0 for x in distances):
        raise ValueError("spacing must contain a positive finite spacing for each tensor spatial axis")
    return ndim, distances


def divergence_and_mask(field: Tensor, spacing: Sequence[float], fluid_mask: Tensor | None = None,
                        geometry: str = "volume") -> tuple[Tensor, Tensor]:
    """Return interior central divergence and its valid-fluid stencil mask.

    Mask may be spatial-only, B-by-spatial, or B-by-H-by-spatial (with an
    optional singleton channel).  All central and +/-axis stencil nodes must
    be fluid.  Spatial outer boundaries are excluded rather than assuming a
    false wall or periodic boundary.  Result shape is B,H,*interior_grid.
    """
    ndim, distances = _validate(field, spacing, geometry)
    b, h = field.shape[:2]
    spatial = tuple(field.shape[3:])
    center = (slice(None), slice(None)) + (slice(1, -1),) * ndim
    divergence = field[:, :, 0][center] * 0.0
    for component in range(ndim):
        spatial_axis = ndim - 1 - component
        plus = [slice(None), slice(None)] + [slice(1, -1)] * ndim
        minus = plus.copy()
        plus[2 + spatial_axis] = slice(2, None)
        minus[2 + spatial_axis] = slice(None, -2)
        value = field[:, :, component]
        divergence = divergence + (value[tuple(plus)] - value[tuple(minus)]) / (2 * distances[spatial_axis])
    if fluid_mask is None:
        valid = torch.ones_like(divergence, dtype=torch.bool)
    else:
        mask = torch.as_tensor(fluid_mask, device=field.device)
        if mask.ndim == ndim:
            mask = mask[None, None]
        elif mask.ndim == ndim + 1:
            mask = mask[:, None]
        elif mask.ndim == ndim + 3 and mask.shape[2] == 1:
            mask = mask[:, :, 0]
        if mask.ndim != ndim + 2 or tuple(mask.shape[-ndim:]) != spatial:
            raise ValueError("fluid mask spatial shape or rank mismatch")
        if not torch.isfinite(mask).all():
            raise ValueError("fluid mask must be finite")
        try:
            mask = mask.to(torch.bool).expand(b, h, *spatial)
        except RuntimeError as exc:
            raise ValueError("fluid mask batch/time shape mismatch") from exc
        valid = mask[center].clone()
        for axis in range(ndim):
            plus = [slice(None), slice(None)] + [slice(1, -1)] * ndim
            minus = plus.copy()
            plus[2 + axis], minus[2 + axis] = slice(2, None), slice(None, -2)
            valid &= mask[tuple(plus)] & mask[tuple(minus)]
    return divergence, valid


def divergence_loss(field: Tensor, spacing: Sequence[float], fluid_mask: Tensor | None = None,
                    geometry: str = "volume") -> Tensor:
    """Mean squared physical divergence, units s^-2 for SI velocity/spacing."""
    divergence, valid = divergence_and_mask(field, spacing, fluid_mask, geometry)
    count = valid.sum()
    # A crop with no interior fluid stencil contributes zero; callers should
    # log the valid count and avoid interpreting that zero as a physics pass.
    return (divergence.square() * valid).sum() / count.clamp_min(1)


def exactloss(pred: Tensor, spacing: Sequence[float], fluid_mask: Tensor | None = None,
              geometry: str = "volume") -> Tensor:
    """Compatibility alias; this is a finite-difference loss, not a certificate."""
    return divergence_loss(pred, spacing, fluid_mask, geometry)
