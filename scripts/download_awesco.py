"""Extract reproducible low-altitude AWESCO LES crops by public HTTP byte ranges."""
import argparse
from urllib.request import Request, urlopen
from urllib.error import HTTPError
import os
import re
import time
import io
import sys
from collections import OrderedDict
from pathlib import Path
from dataclasses import dataclass

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from windlab import runtime

BASE = "https://zenodo.org/api/records/1418676/files"
HEADERS = {"Accept-Encoding": "identity", "User-Agent": "WindLab-reproducible-subset/1.0"}


class HTTPRangeReader(io.RawIOBase):
    """Seekable, capped reads from a public object with verified byte ranges."""

    def __init__(self, url, *, block_bytes=1 << 18, max_network_bytes=32 << 20, max_cache=12):
        super().__init__()
        self.url = url
        self.block_bytes = block_bytes
        self.max_network_bytes = max_network_bytes
        self.max_cache = max_cache
        self.cache = OrderedDict()
        self.offset = 0
        self.bytes_read = 0
        self.requests = 0
        self.etag = None
        _, self.size = self.get(0, 512)

    def get(self, offset, size):
        if size <= 0:
            raise ValueError("Empty HTTP range")
        if self.bytes_read + size > self.max_network_bytes:
            raise ValueError("Range transfer exceeded the planned byte budget")
        end = offset + size - 1
        headers = {**HEADERS, "Range": f"bytes={offset}-{end}"}
        if self.etag:
            headers["If-Match"] = self.etag
        for retry in range(4):
            try:
                with urlopen(Request(self.url, headers=headers), timeout=30) as response:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                    if response.status != 206 or match is None or tuple(map(int, match.groups()[:2])) != (offset, end):
                        raise ValueError("Host did not return the requested partial response. Full download stopped.")
                    extent = int(match[3])
                    etag = response.headers.get("ETag")
                    if hasattr(self, "size") and (extent != self.size or (self.etag and self.etag != etag)):
                        raise ValueError("Remote dataset changed during extraction")
                    values = response.read(size + 1)
                    self.requests += 1
                    self.bytes_read += len(values)
                    if len(values) != size:
                        raise OSError("Short range response")
                    self.etag = etag
                    return values, extent
            except HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504) or retry == 3:
                    raise
                guidance = e.headers.get("Retry-After", "")
                time.sleep(max(3 * (retry + 1), int(guidance) if guidance.isdigit() else 0))
            except (OSError, TimeoutError):
                if retry == 3:
                    raise
                time.sleep(2 ** retry)

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.offset

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_SET:
            new_offset = offset
        elif whence == os.SEEK_CUR:
            new_offset = self.offset + offset
        elif whence == os.SEEK_END:
            new_offset = self.size + offset
        else:
            raise ValueError("Invalid seek mode")
        if new_offset < 0:
            raise ValueError("Negative seek")
        self.offset = new_offset
        return new_offset

    def read(self, size=-1):
        size = min(size if size >= 0 else self.size, max(self.size - self.offset, 0))
        parts = []
        stop = self.offset + size
        while self.offset < stop:
            block = self.offset // self.block_bytes
            start = block * self.block_bytes
            if block not in self.cache:
                self.cache[block], _ = self.get(start, min(self.block_bytes, self.size - start))
                if len(self.cache) > self.max_cache:
                    self.cache.popitem(last=False)
            values = self.cache[block]
            self.cache.move_to_end(block)
            take = min(stop - self.offset, start + len(values) - self.offset)
            parts.append(values[self.offset - start:self.offset - start + take])
            self.offset += take
        return b"".join(parts)

    def readinto(self, buffer):
        values = self.read(len(buffer))
        buffer[:len(values)] = values
        return len(values)

    def get_many(self, ranges):
        """Some public Zenodo EOS objects send newline-delimited multipart bodies."""
        total = sum(size for _, size in ranges)
        if self.bytes_read + total + 256 * len(ranges) > self.max_network_bytes:
            raise ValueError("Multipart transfer exceeded its byte limit")
        header = ",".join(f"{start}-{start+size-1}" for start, size in ranges)
        headers = {**HEADERS, "Range": "bytes=" + header}
        if self.etag:
            headers["If-Match"] = self.etag
        if len(ranges) == 1:
            return [self.get(*ranges[0])[0]]
        for retry in range(4):
            try:
                with urlopen(Request(self.url, headers=headers), timeout=40) as response:
                    if response.status != 206:
                        raise ValueError("Host did not honor byte ranges; full response was not read")
                    if self.etag and self.etag != response.headers.get("ETag"):
                        raise ValueError("Remote dataset changed during extraction")
                    body = response.read(total + 256 * len(ranges) + 1)
                    self.requests += 1
                    self.bytes_read += len(body)
                    return split_ranges(body, ranges, self.size)
            except HTTPError as error:
                if error.code not in (429, 500, 502, 503, 504) or retry == 3:
                    raise
                seconds = error.headers.get("Retry-After", "")
                delay = max(4 * (retry + 1), int(seconds) if seconds.isdigit() else 0)
                print(f"HTTP {error.code}, retry in {delay}s", flush=True)
                time.sleep(delay)
            except (OSError, TimeoutError):
                if retry == 3:
                    raise
                time.sleep(2 ** retry)


def split_ranges(body, ranges, extent):
    first_newline = body.find(b"\n")
    separator = b"\r\n" if body[first_newline - 1:first_newline] == b"\r" else b"\n"
    content = body.lstrip(b"\r\n")
    prefix = content.split(separator, 1)[0]
    if not re.fullmatch(rb"--[a-zA-Z0-9_.-]{1,70}", prefix):
        raise ValueError("Unexpected multipart boundary")
    expected = set(ranges)
    found = {}
    position = 0
    while content[position:].startswith(prefix + separator):
        start_header = position + len(prefix) + len(separator)
        end_header = content.find(separator * 2, start_header, start_header + 256)
        if end_header < 0:
            raise ValueError("Malformed range headers")
        match = re.search(rb"(?i)Content-Range:\s*bytes (\d+)-(\d+)/(\d+)", content[start_header:end_header])
        if match is None:
            raise ValueError("Part missing Content-Range")
        offset, end, object_size = map(int, match.groups())
        key = (offset, end - offset + 1)
        if object_size != extent or key not in expected or key in found:
            raise ValueError("Unexpected, overlapping or repeated HTTP part")
        start_body = end_header + 2 * len(separator)
        end_body = start_body + key[1]
        found[key] = content[start_body:end_body]
        if content[end_body:end_body + len(separator)] != separator:
            raise ValueError("Short response or wrong delimiter")
        position = end_body + len(separator)
    if found.keys() != expected or content[position:].strip() != prefix + b"--":
        raise ValueError("Multipart response is missing a planned range")
    return [found[key] for key in ranges]


def remote_file(case, series):
    return f"{BASE}/pdbl_c{case}_tserie{series}.h5/content"


@dataclass(frozen=True)
class Block:
    name: str
    case: int
    first: int
    stop: int
    split: str


# Zero-based source indices. Choose ranges before reading any evaluation values.
BLOCKS = (
    Block("train_a", 0, 40, 168, "train"),
    Block("val_a", 0, 420, 484, "val"),
    Block("dev_check", 0, 516, 548, "val"),
    Block("train_b", 0, 168, 360, "train"),
    Block("val_b", 0, 548, 596, "val"),
    Block("test_local", 0, 700, 880, "test"),
    Block("test_c1", 1, 120, 300, "test"),
    Block("test_c2", 2, 120, 300, "test"),
)
UTAU = (0.30482, 0.44380, 0.46325)
SELECTION = (slice(3, 11), slice(21, 37), slice(35, 59))
SHAPE = tuple(s.stop - s.start for s in SELECTION)
GET_FRAMES = 4


def remote_layout(source, case, *, selection=SELECTION):
    import numpy as np

    tim = np.asarray(source["time_array"]) * (1000 / UTAU[case])
    coordinates = [np.asarray(source[axis]) * 1000 for axis in ("zvec", "yvec", "xvec")]
    if not np.allclose(tim, np.arange(len(tim)), atol=1e-4, rtol=0):
        raise ValueError(f"c{case}: official default scaling did not yield a regular 1-second time grid")
    if any(not np.allclose(np.diff(c), 10, atol=1e-4, rtol=0) for c in coordinates):
        raise ValueError("Official coordinate units/spacing changed")
    if np.any(np.diff(tim) <= 0) or any(len(c) < s.stop for c, s in zip(coordinates, selection, strict=True)):
        raise ValueError("Crop outside the source grid")
    names = {var: sorted(source[var]) for var in ("u", "v", "w")}
    if any(len(keys) != len(tim) for keys in names.values()):
        raise ValueError("Unequal timestamp/component counts")
    import re
    for keys in names.values():
        stamps = [float(re.fullmatch(r"field_t_([\d.]+)", name)[1]) for name in keys]
        if not np.allclose(stamps, np.asarray(source["time_array"]), atol=1e-8, rtol=0):
            raise ValueError("Timestamp order does not match the velocity keys")
    return coordinates, names


def batch(source, reader, case, names, coords, first, stop, *, selection=SELECTION):
    import numpy as np

    ranges, dtypes = [], []
    zslice, yslice, xslice = selection
    shape = tuple(s.stop - s.start for s in selection)
    native_shape = tuple(map(len, coords))
    _, ny, nx = native_shape
    for frame in range(first, stop):
        for component, keys in names.items():
            array = source[component][keys[frame]]
            offset = array.id.get_offset()
            dtype = array.dtype
            if offset is None or array.chunks or array.compression or array.shape != native_shape or dtype.kind != "f" or dtype.itemsize != 8:
                raise ValueError(f"Unexpected storage layout for {component}/{keys[frame]}")
            for z in range(zslice.start, zslice.stop):
                # Read contiguous y rows, then crop x locally. No padded or interpolated labels.
                ranges.append((offset + dtype.itemsize * (z * ny + yslice.start) * nx,
                               dtype.itemsize * (yslice.stop - yslice.start) * nx))
                dtypes.append(dtype)
    raw = reader.get_many(ranges)
    planes = [np.frombuffer(value, dtype=dtype).reshape(shape[1], nx)[:, xslice]
              for value, dtype in zip(raw, dtypes, strict=True)]
    result = (np.stack(planes).reshape(stop - first, 3, *shape) * UTAU[case]).astype(np.float32)
    if not np.isfinite(result).all() or np.abs(result).max() > 100:
        raise ValueError("Source contains invalid or implausibly scaled wind")
    return result


def read_block(root, block, source, reader, coords, names, *, selection=SELECTION):
    import numpy as np

    path = root / (block.name + ".npy")
    receipt_path = path.with_suffix(".json")
    coordinates = [c[s].tolist() for c, s in zip(coords, selection, strict=True)]
    shape = tuple(map(len, coordinates))
    if path.exists():
        receipt = runtime.read_json(receipt_path)
        if (receipt["sha256"] != runtime.sha256(path) or receipt["first"] != block.first
                or receipt["stop"] != block.stop or receipt["coordinates_zyx_m"] != coordinates):
            raise ValueError(f"Existing batch manifest changed for {path}")
        return receipt
    pending = path.with_suffix(".incomplete.npy")
    state_file = path.with_suffix(".incomplete.json")
    count = block.stop - block.first
    size_before = reader.bytes_read
    if pending.exists() and state_file.exists():
        state = runtime.read_json(state_file)
        if state["url"] != reader.url or state["object_bytes"] != reader.size or state["first"] != block.first:
            raise ValueError("Pending download belongs to a different source")
        start = state["next_index"]
        values = np.lib.format.open_memmap(pending, mode="r+")
        if values.shape != (count, 3, *shape) or values.dtype != np.float32 or not block.first <= start <= block.stop:
            raise ValueError("Damaged pending download")
    else:
        start = block.first
        values = np.lib.format.open_memmap(pending, mode="w+", dtype="float32", shape=(count, 3, *shape))
    mid = min(start+GET_FRAMES, block.stop)
    if start == block.first:
        # Independently verify one physical subset through h5py's native slicing.
        vals = batch(source, reader, block.case, names, coords, start, mid, selection=selection)
        reference = np.stack([source[key][names[key][start]][selection] for key in names]) * UTAU[block.case]
        np.testing.assert_array_equal(vals[0], reference.astype(np.float32))
        values[:mid-start] = vals
        values.flush()
        start = mid
        runtime.write_json(state_file, {"url": reader.url, "object_bytes": reader.size, "first": block.first, "next_index": start})
    for frame in range(start, block.stop, GET_FRAMES):
        stop = min(frame + GET_FRAMES, block.stop)
        values[frame-block.first:stop-block.first] = batch(
            source, reader, block.case, names, coords, frame, stop, selection=selection,
        )
        values.flush()
        runtime.write_json(state_file, {"url": reader.url, "object_bytes": reader.size, "first": block.first, "next_index": stop})
        if (stop - block.first) % 24 == 0 or stop == block.stop:
            print(f"{block.name}: {stop-block.first}/{count} frames", flush=True)
    del values
    provenance = {
        "source_url": reader.url, "object_bytes": reader.size, "source_series": 1, "roughness_class": block.case,
        "first": block.first, "stop": block.stop, "array": path.name, "sha256": runtime.sha256(pending),
        "spacing_zyx_m": [10, 10, 10], "coordinates_zyx_m": coordinates,
        "scale_u_tau_m_s": UTAU[block.case], "length_scale_m": 1000,
        "transfer_bytes_this_invocation": reader.bytes_read - size_before,
        "units": "m/s", "frame_step_s": 1.0,
    }
    runtime.write_json(receipt_path, provenance)
    pending.replace(path)
    state_file.unlink(missing_ok=True)
    return provenance


def write_manifest(root, name, blocks, split_override=None):
    split_override = split_override or {}
    files = [runtime.read_json(root / (block.name + ".json")) for block in blocks]
    if any(runtime.sha256(root / f["array"]) != f["sha256"] for f in files):
        raise ValueError("An extracted array changed before manifest creation")
    coords = files[0]["coordinates_zyx_m"]
    if any(f["coordinates_zyx_m"] != coords for f in files):
        raise ValueError("Cross-case crop coordinates differ")
    spec = {
        "schema_version": 1, "dataset_id": "awesco_" + name, "source_kind": "LES",
        "source_description": "KU Leuven AWESCO neutral wall roughness cases; public numerical LES, no sensor measurement",
        "source_url": "https://doi.org/10.5281/zenodo.1418676", "full_source_access": "public HTTP range reads",
        "spatial_shape": list(SHAPE), "channels": 3, "spacing": [10, 10, 10], "dt": 1,
        "geometry": "volume", "incompressible": True, "units": {"length": "m", "time": "s", "velocity": "m/s"},
        "coordinate_origin_zyx": [c[0] for c in coords], "split_policy": "chronological_blocks",
        "minimum_split_gap_s": 30,
        "segments": [
            {"path": f["array"], "case_id": b.name, "group_id": f"awesco_c{b.case}",
             "split": split_override.get(b.name, b.split), "start": 0, "stop": b.stop-b.first,
             "time_origin": float(b.first), "sha256": f["sha256"]} for b, f in zip(blocks, files)],
        "source_files": files,
    }
    path = root / (name + ".json")
    if path.exists():
        if runtime.read_json(path) != spec:
            raise ValueError(f"Existing manifest changed: {path}")
    else:
        runtime.write_json(path, spec)
    print(f"READY {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/awesco")
    parser.add_argument("--dev-only", action="store_true")
    args = parser.parse_args()
    root = runtime.resolve(args.out)
    if not root.is_relative_to(runtime.ROOT):
        parser.error("Keep this dataset inside the project directory")
    root.mkdir(parents=True, exist_ok=True)
    selected = BLOCKS[:3] if args.dev_only else BLOCKS
    import h5py
    for case in sorted({b.case for b in selected}):
        chosen = [b for b in selected if b.case == case]
        if all((root / (b.name + ".npy")).exists() for b in chosen):
            continue
        with HTTPRangeReader(remote_file(case, 1), max_network_bytes=950 << 20) as reader:
            with h5py.File(reader, "r") as source:
                coords, names = remote_layout(source, case)
                for block in chosen:
                    read_block(root, block, source, reader, coords, names)
                    if block.name == "dev_check":
                        write_manifest(root, "development", BLOCKS[:3], {"dev_check": "test"})
                    if block.name == "test_local":
                        write_manifest(root, "local", BLOCKS[:6])
                print(f"c{case}: transferred {reader.bytes_read / 2**20:.1f} MiB in {reader.requests} requests", flush=True)
    write_manifest(root, "development", BLOCKS[:3], {"dev_check": "test"})
    if not args.dev_only:
        write_manifest(root, "local", BLOCKS[:6])
        write_manifest(root, "generalization", BLOCKS[:5] + BLOCKS[6:])


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    main()

