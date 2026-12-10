"""Run with the recorded PyAV, Pillow and NumPy versions. Supply the original HEVC path."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import numpy as np
from PIL import Image

SAMPLE_ID = "00e7fff371f0d47e-000"


def verify(source):
    root = Path(__file__).resolve().parent / "optimize" / "data"
    manifest = json.loads((root / "manifest.json").read_text())
    window = next(row for row in manifest["samples"] if row["sample_id"] == SAMPLE_ID)
    segment = next(row for row in manifest["segments"] if row["segment_key"] == window["segment_key"])
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != segment["member_sha256"]["video.hevc"]:
        raise ValueError("Original HEVC digest does not match")
    with np.load(root / window["file"]) as data:
        frames = dict(zip(data["history_raw_frame_indices"], data["history_rgb"], strict=True))
        assert np.array_equal(data["history_rgb"][-1], data["rgb"][0])
        frames.update(zip(data["raw_frame_indices"][1:], data["rgb"][1:], strict=True))
    compared = []
    differences = []
    with av.open(str(source)) as stream:
        for i, frame in enumerate(stream.decode(video=0)):
            if i in frames:
                resized = frame.to_image().convert("RGB").crop(segment["crop_ltrb"]).resize(
                    (448, 256), Image.Resampling.BILINEAR)
                delta = np.asarray(resized, dtype=np.int16) - frames[i].astype(np.int16)
                compared.append(i)
                differences.append(int(np.abs(delta).max()))
            if i >= max(frames):
                break
    if sorted(compared) != sorted(frames) or max(differences) != 0:
        raise ValueError(f"Raw frames mismatch {compared=} {differences=}")
    print(json.dumps({"sample_id": SAMPLE_ID, "source": str(source), "source_sha256": digest,
                      "source_bytes": source.stat().st_size, "native_frame_indices": compared,
                      "max_absolute_rgb_8bit_difference": max(differences), "source_versions": {
                          "PyAV": av.__version__, "NumPy": np.__version__, "Pillow": Image.__version__
                      }, "different_decoder_implementation": False, "status": "passed"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hevc", type=Path)
    verify(parser.parse_args().hevc)
