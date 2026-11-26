"""Extract an 8 x 32 x 24 crop that contains the original AWESCO c0 test crop."""

import h5py
import numpy as np

from download_awesco import Block, HTTPRangeReader, read_block, remote_file, remote_layout
from windlab import runtime


DESTINATION = runtime.ROOT / "data/awesco_wide"
SELECTION = (slice(3, 11), slice(13, 45), slice(35, 59))
BLOCK = Block("awesco_c0_wide_test", case=0, first=700, stop=880, split="test")


def main():
    DESTINATION.mkdir(parents=True, exist_ok=True)
    path = DESTINATION / f"{BLOCK.name}.npy"
    if not path.is_file():
        with HTTPRangeReader(remote_file(0, 1), max_network_bytes=200 << 20) as reader:
            with h5py.File(reader, "r") as source:
                coordinates, names = remote_layout(source, 0, selection=SELECTION)
                read_block(DESTINATION, BLOCK, source, reader, coordinates, names, selection=SELECTION)
            print(f"Range transfer: {reader.bytes_read} bytes in {reader.requests} requests", flush=True)
    receipt = runtime.read_json(path.with_suffix(".json"))
    assert receipt["sha256"] == runtime.sha256(path)
    assert (receipt["first"], receipt["stop"]) == (BLOCK.first, BLOCK.stop)
    original = runtime.ROOT / "data/awesco/test_local.npy"
    original_receipt = runtime.read_json(original.with_suffix(".json"))
    assert original_receipt["sha256"] == runtime.sha256(original)
    wide = np.load(path, mmap_mode="r", allow_pickle=False)
    small = np.load(original, mmap_mode="r", allow_pickle=False)
    np.testing.assert_array_equal(wide[..., 8:24, :], small)
    print(f"Verified {wide.shape} and exact overlap with the original {small.shape} crop.", flush=True)


if __name__ == "__main__":
    main()
