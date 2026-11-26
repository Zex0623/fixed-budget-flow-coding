"""Test tile-local and global indices at equal rates on the wider AWESCO crop."""

from collections import defaultdict
from hashlib import sha256
import math
from types import SimpleNamespace

import numpy as np
import torch

from prepare_awesco_wide_crop import BLOCK, DESTINATION
from run_codec_control import OUT, PhysicalMetrics, read_frozen, safe_path
from summarize_codec_control import bootstrap
from windlab import runtime
from windlab.codec_control import TransformCodec, transform_axis
from windlab.data import WindData
from windlab.engine import _window_sets, seed_everything
from windlab.model import _HEADER
from windlab.predictive_codec import PredictiveWindCodec, time_cosines


OUTPUT = runtime.ROOT / "study/20261125/wider_crop"
TILE_BUDGET = 288
BUDGET = 2 * TILE_BUDGET
ENTRY32 = np.dtype([("index", "<u4"), ("value", "<f2")])
SLICES = (slice(0, 16), slice(16, 32))


def weight_and_roi():
    roi = np.zeros((8, 32, 24), dtype=bool)
    roi[1:7, 8:24, 6:18] = True
    coordinates = np.meshgrid(*(np.arange(n) for n in roi.shape), indexing="ij")
    squared_distance = sum(((g - (i.min() + i.max()) / 2)
                            / ((i.max() - i.min() + 1) / 2)) ** 2
                           for g, i in zip(coordinates, np.nonzero(roi), strict=True))
    return np.sqrt(1 + .5 * np.exp(-.75 * squared_distance)).astype(np.float32), roi


class GlobalDCT32:
    def __init__(self, shape, weight):
        self.weight, self.shape = weight, shape
        self.transforms = [(axis, time_cosines(shape[axis]).numpy()) for axis in (0, 2, 3, 4)]
        self.entries, padding = divmod(BUDGET - _HEADER.size, ENTRY32.itemsize)
        self.header = _HEADER.pack(b"W32D", 1, 32, shape[0], self.entries, padding,
                                   self.entries * ENTRY32.itemsize,
                                   int.from_bytes(sha256(weight.tobytes()).digest()[:4], "little"))

    def encode(self, forecast):
        values = forecast * self.weight
        for axis, basis in self.transforms:
            values = transform_axis(values, axis, basis.T)
        flat = values.reshape(-1)
        q = flat.astype("<f2")
        gains = 2 * flat * q.astype(np.float32) - q.astype(np.float32)**2
        selected = np.sort(np.argpartition(gains, -self.entries)[-self.entries:])
        entries = np.empty(self.entries, dtype=ENTRY32)
        entries["index"], entries["value"] = selected, q[selected]
        return (self.header + entries.tobytes()).ljust(BUDGET, b"\0")

    def decode(self, packet):
        stop = _HEADER.size + self.entries * ENTRY32.itemsize
        if len(packet) != BUDGET or packet[:_HEADER.size] != self.header or any(packet[stop:]):
            raise ValueError("Wide-grid packet is inconsistent with the decoder")
        entries = np.frombuffer(packet[_HEADER.size:stop], dtype=ENTRY32)
        flat = np.zeros(math.prod(self.shape), dtype=np.float32)
        indices, amplitudes = entries["index"], entries["value"]
        if indices[-1] >= flat.size or np.any(indices[1:] <= indices[:-1]) or not np.isfinite(amplitudes).all():
            raise ValueError("Wide-grid support or amplitudes are invalid")
        flat[indices] = amplitudes
        field = flat.reshape(self.shape)
        for axis, basis in reversed(self.transforms):
            field = transform_axis(field, axis, basis)
        return field / self.weight


def main():
    seed_everything(11, threads=2)
    path = DESTINATION / f"{BLOCK.name}.npy"
    receipt = runtime.read_json(path.with_suffix(".json"))
    assert runtime.sha256(path) == receipt["sha256"]
    data = np.load(path, mmap_mode="r", allow_pickle=False)
    assert data.shape == (180, 3, 8, 32, 24)
    prior = runtime.read_json(OUT / "awesco/codec_results.json")
    _, config, norm, _, _ = read_frozen(safe_path(prior["model_package"]))
    original = WindData(safe_path(prior["predictor_training_manifest"]))
    windows = _window_sets(original, config, norm, test=True)
    assert len(windows) == 43
    h0, horizon = config["history"], config["horizon"]
    shape = (horizon, *data.shape[1:])
    assert math.prod(shape) == 73_728 and math.prod(shape) > 2**16
    weight, roi = weight_and_roi()
    context = SimpleNamespace(mask=np.ones(data.shape[2:], dtype=bool), shape=data.shape[2:],
                              spacing=(10., 10., 10.), geometry="volume")
    metrics = PhysicalMetrics(context, norm, roi, weight)
    model = PredictiveWindCodec(context.shape, history=h0, horizon=horizon,
                                spacing=context.spacing, dt=1., predictor="advection", adaptive=False).eval()
    model.velocity_scale.fill_(norm["scale"])
    model.velocity_mean.copy_(torch.tensor(norm["mean"]))
    mean = np.asarray(norm["mean"], dtype=np.float32).reshape(3, 1, 1, 1)
    leads = torch.arange(1, horizon + 1, dtype=torch.float32)
    wide = GlobalDCT32(shape, weight)
    tiles = {
        name: [TransformCodec(name, (*shape[:3], 16, shape[-1]),
                              weight[:, sl, :], "dct", joint_time=joint)
               for sl in SLICES]
        for name, joint in (("two_tile_joint16", True), ("two_tile_frame16", False))
    }
    rows, packets, inputs = defaultdict(list), defaultdict(list), []
    for i in range(len(windows)):
        record = windows.info(i)
        start = record["start_index"]
        history = torch.from_numpy((data[start:start+h0] - mean) / norm["scale"]).unsqueeze(0)
        truth = np.array(data[start+h0:start+h0+horizon], dtype=np.float32)
        with torch.inference_mode():
            forecast = model._shift(history[:, -1], model._horizontal_speed(history), leads)[0].numpy()
        inputs.append(forecast)
        context_row = metrics.for_window(forecast, truth)
        proof = sha256(np.ascontiguousarray(forecast).tobytes()).hexdigest()
        wide_packet = wide.encode(forecast)
        reconstructed = {"whole_joint32": (wide_packet, wide.decode(wide_packet))}
        for name, encoders in tiles.items():
            parts = [codec.encode(forecast[..., sl, :], TILE_BUDGET)
                     for codec, sl in zip(encoders, SLICES, strict=True)]
            packet = b"".join(parts)
            recovered = [codec.decode(packet[j*TILE_BUDGET:(j+1)*TILE_BUDGET])
                         for j, codec in enumerate(encoders)]
            reconstructed[name] = packet, np.concatenate(recovered, axis=-2)
        for method, (packet, decoded) in reconstructed.items():
            assert len(packet) == BUDGET
            packets[method].append(packet)
            rows[method].append({**record, "forecast_sha256": proof, "wire_bytes": BUDGET,
                                 **metrics.row(decoded, context_row)})

    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT / "frozen_advection.npy", np.stack(inputs), allow_pickle=False)
    packet_files = {}
    for method, byte_strings in packets.items():
        array = np.frombuffer(b"".join(byte_strings), dtype=np.uint8).reshape(-1, BUDGET)
        file = OUTPUT / f"{method}_packets.npy"
        np.save(file, array, allow_pickle=False)
        np.testing.assert_array_equal(np.load(file, allow_pickle=False), array)
        packet_files[method] = {"file": file.name, "sha256": runtime.sha256(file)}
    estimates = {
        method: {
            name: math.sqrt(float(np.mean([row[name.replace("_rmse", "_mse")] for row in sample])))
            for name in ("coding_global_rmse", "coding_roi_rmse", "total_global_rmse", "total_roi_rmse")
        }
        for method, sample in rows.items()
    }
    intervals = {
        method: [
            bootstrap(rows, method, "two_tile_joint16", "coding_global_mse", seconds)
            for seconds in (20., 30., 45.)
        ]
        for method in ("two_tile_frame16", "whole_joint32")
    }
    runtime.write_json(OUTPUT / "window_metrics.json", rows)
    runtime.write_json(OUTPUT / "summary.json", {
        "verified": True, "windows": len(windows), "source_receipt": receipt,
        "forecast_sha256": runtime.sha256(OUTPUT / "frozen_advection.npy"),
        "predictor": "Frozen advection with layerwise speed estimated on the wide six-frame history.",
        "forecast_shape": shape, "wire_bytes": BUDGET, "whole_grid_bits_per_value": 8*BUDGET/math.prod(shape),
        "roi_shape": (6, 16, 12), "tile_budget": TILE_BUDGET, "tile_retained_each": (TILE_BUDGET-32)//4,
        "whole_retained": wide.entries, "whole_padding_bytes": BUDGET-32-ENTRY32.itemsize*wide.entries,
        "metrics": estimates, "coding_rmse_intervals": intervals, "packet_files": packet_files,
    })
    for method, values in estimates.items():
        print(method, values, flush=True)


if __name__ == "__main__":
    main()
