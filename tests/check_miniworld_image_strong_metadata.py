"""CPU-only real reference check before the new strong-image training exists."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import torch
from miniworld_runtime import ROOT, sha256
from prepare_miniworld_optimize_cache import inventory
from evaluate_miniworld_lora_ablations import newdev_ids
from evaluate_miniworld_prior_bridge import read_warm_reference
from evaluate_miniworld_image_strong import read_weak_reference, SOURCES
from train_miniworld_image_strong import weight_decision
from train_miniworld_matched import atomic_json


def main():
    data = ROOT / "runs/miniworld-optimize-20261207"
    inv = inventory(data, partitions={"dev"})
    ids = newdev_ids(inv, json.loads(Path(inv["manifest_path"]).read_text()))
    warm = read_warm_reference(data / "lora-original/warm-start-500", inv, ids)
    weak = read_weak_reference(data / "image-auxiliary-evaluation-2048", inv, ids, warm)
    selection = weight_decision(data)
    if selection["evidence_sha256"]["image-auxiliary-evaluation-2048/results.json"] != weak["results_sha256"]:
        raise ValueError("Selection and supplemental weak reference differ")
    if torch.cuda.is_initialized(): raise RuntimeError("Metadata check initialized CUDA")
    result = {"schema":"miniworld-image-strong-reference-metadata-v1", "status":"passed",
        "cuda_initialized":False, "dev_windows":len(ids), "new_sample_payloads_opened":0,
        "test_payloads_opened":0, "weak_rows":len(weak["rows"]),
        "weak_reference":{k:v for k,v in weak.items() if k != "rows"}, "selection":selection,
        "source_sha256":{name:sha256(ROOT/name) for name in SOURCES},
        "check_code_sha256":sha256(Path(__file__)),
        "limitation":"Real reference bindings only; strong2048 checkpoint does not exist yet."}
    path = data / "image-strong-code-validation/reference-metadata.json"
    if path.exists(): raise FileExistsError("Keep earlier validation evidence immutable")
    atomic_json(path,result)
    print(json.dumps({"status":"passed", "dev_windows":len(ids), "weak_rows":len(weak["rows"]),
        "cuda_initialized":False, "output":str(path)}),flush=True)


if __name__ == "__main__": main()
