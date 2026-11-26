"""Draw a held-out wake window on common vorticity and spatial scales."""
from __future__ import annotations

from run_codec_statistics import JOINT, RESULTS, STUDY

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def main():
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    with np.load(RESULTS / "wake_vorticity_example.npz") as case:
        fields = [case[name] for name in ("truth", JOINT, "temporal_mean")]
        dy, dx = case["spacing"][-2:] * 1000
        laglabels = ("50 ms", "200 ms")
    y_roi, x_roi = np.nonzero(np.load(STUDY / 'model_piv/roi.npy', allow_pickle=False))
    x0, y0 = (x_roi.min() - .5) * dx, (y_roi.min() - .5) * dy
    width = (x_roi.max() - x_roi.min() + 1) * dx
    height = (y_roi.max() - y_roi.min() + 1) * dy
    limit = max(np.abs(field).max() for field in fields)
    ny, nx = fields[0].shape[-2:]
    extent = (.5*dx, (nx+.5)*dx, .5*dy, (ny+.5)*dy)
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 4.32), sharex=True, sharey=True, layout="constrained")
    for row, lag in enumerate(laglabels):
        for j, (title, array) in enumerate(zip(("PIV reference", "Joint ROI-DCT", "Temporal mean"), fields, strict=True)):
            ax = axes[row, j]
            image = ax.imshow(array[row], origin="lower", extent=extent, interpolation="nearest",
                              cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="equal")
            if row == 0:
                ax.set_title(title, loc="left", pad=5, weight="bold")
            if j == 0:
                ax.set_ylabel(f"{lag}\nSpanwise position (mm)")
            if row == 1:
                ax.set_xlabel("Streamwise position (mm)")
            # The central ROI in the original 24-by-32 crop.
            ax.add_patch(Rectangle((x0, y0), width, height, linewidth=.7, linestyle="--",
                                   edgecolor="#383838", facecolor="none"))
            ax.tick_params(length=2.5)
    fig.colorbar(image, ax=axes, fraction=.027, shrink=.93, pad=.024, label="Out-of-plane vorticity (s$^{-1}$)")
    for suffix in ("pdf", "png"):
        fig.savefig(RESULTS / f"Figure_D1.{suffix}", dpi=320)
    plt.close(fig)


if __name__ == "__main__":
    main()

