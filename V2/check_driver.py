"""Check released driver calibration with NumPy and smoke-test the frozen head."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from shared_driver import SharedDriver, CALIBRATION, digest, pool_feature
from train_driver import INDEX, MANIFEST, TEACHERS, ROOT, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    torch.set_num_threads(2)
    report = read(CALIBRATION.parent / "report.json")
    if digest(CALIBRATION) != report["output_sha256"]:
        raise ValueError("Calibration differs from training record")
    driver = SharedDriver("cpu")
    cache = read(INDEX)
    samples = {r["sample_id"]: r for r in read(MANIFEST)["samples"]}
    teachers = {r["source"]["folder"]: r for r in read(TEACHERS)}
    square_fit = square_raw = values = 0
    for entry in cache["samples"]:
        if entry["partition"] != "dev":
            continue
        device_features = torch.load(INDEX.parent / entry["file"], mmap=True, weights_only=True)["uve_features"]
        raw = device_features[-1].numpy()
        # The 16×28 grid divides into 2×4 nonoverlapping 8×7 tiles.
        pooled = raw.astype(np.float64).reshape(384, 2, 8, 4, 7).mean(axis=(2, 4)).reshape(384, 8).T
        np.testing.assert_allclose(pooled, pool_feature(device_features[-1:])[0], rtol=1e-5, atol=1e-4)
        row = samples[entry["sample_id"]]
        teacher = teachers[row["source_folder"]]
        label = np.load(ROOT / teacher["features"]["path"], mmap_mode="r")[row["cutoff_frame_index"] // 10]
        label = label.astype(np.float64).reshape(384, 8).T
        mapped = pooled * driver.scale.numpy() + driver.bias.numpy()
        square_fit += np.square(mapped - label).sum()
        square_raw += np.square(pooled - label).sum()
        values += pooled.size
    rmse = {"pool": (square_raw / values)**.5, "calibrated": (square_fit / values)**.5}
    np.testing.assert_allclose([rmse["pool"], rmse["calibrated"]],
                               [report["dev"]["feature_rmse_pool"], report["dev"]["feature_rmse_calibrated"]],
                               atol=1e-6, rtol=1e-6)
    # Explicitly synthetic. These observations test validation and the actual head's interface only.
    g = torch.Generator().manual_seed(17)
    f = [torch.randn((1, 384, 16, 28), generator=g) for _ in range(4)]
    kwargs = dict(features=f, times=[0., .5, 1., 1.5], speeds=[15.] * 4,
                  speed_timestamps=[0., .49, .99, 1.49], seed=17)
    first = driver.predict(**kwargs)
    repeated = driver.predict(**kwargs)
    assert first == repeated and first["meta"]["anchor_data_ptr"] == f[-1].data_ptr()
    assert first["meta"]["anchor_sha256"] == hashlib.sha256(f[-1].numpy().tobytes()).hexdigest()
    assert first["selected"] == int(np.argmax(first["scores"]))
    rejected = {}
    for key, val in (("times", [0., .1, .2, .3]), ("speed_timestamps", [0., .5, 1., 1.6]), ("features", f[:3])):
        try:
            driver.predict(**{**kwargs, key: val})
        except ValueError as error:
            rejected[key] = str(error)
        else:
            raise AssertionError(key)
    result = {"calibration_sha256": digest(CALIBRATION), "device": "cpu",
              "dev_numpy_feature_rmse": rmse, "checked_dev_anchors": values // (384 * 8),
              "frozen_head_synthetic_interface_only": {
                  "shape": list(np.shape(first["trajectories"])), "score_count": len(first["scores"]),
                  "repeat_identical": True, "anchor_pointer_and_digest_match": True, "argmax_match": True,
                  "rejected_invalid_inputs": rejected}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f_out:
        json.dump(result, f_out, indent=2, allow_nan=False)
        f_out.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
