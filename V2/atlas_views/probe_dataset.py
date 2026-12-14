"""用数据集片段整跑一次在线推理路径，确认 ds-* 来源可用。

用法（容器内）：
    python -m V2.atlas_views.probe_dataset dv0
输出：runs/v2-decode-precision/dataset-<key>/result.json
"""
from __future__ import annotations

import sys

from .inputs import ROOT
from .runtime import Engine, local

OUT = ROOT / "runs" / "v2-decode-precision"


def main():
    key = sys.argv[1] if len(sys.argv) > 1 else "dv0"
    source = f"ds-{key}"
    out = OUT / f"dataset-{key}"
    engine = Engine()
    result = engine.run(source, "pan_left", "cache", 17, out, offline=True)
    print("source", source, "arm cache (online fast)", flush=True)
    print("seconds", result["seconds"], flush=True)
    print("peak_GiB %.2f" % result["peak_GiB"], flush=True)
    print("history", result["history"], "rgb_sha", result["rgb_sha"][:16], flush=True)
    print("saved", local(out))


if __name__ == "__main__":
    main()
