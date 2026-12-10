"""Plot already computed development diagnostics; never read images or test data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/miniworld-matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    metadata_path = args.output.with_suffix(".plot.json")
    if args.input.resolve() in (args.output.resolve(), metadata_path.resolve()):
        raise ValueError("Plot outputs must never overwrite source diagnostics")
    data = json.loads(args.input.read_text())
    if data["status"] != "complete" or data["test_images_or_predictions_read"]:
        raise ValueError("Only completed development diagnostics may be plotted")
    names = [
        ("repeat_current", "Repeat observed frame", "#697782", "--"),
        ("lora500_scale0.01", "Original LoRA 500", "#ba792b", "-"),
        ("low_t1024_rho0.5", "Low-noise training 1024", "#598e74", "-"),
        ("bridge1024_rho0.5", "Bridge training 1024", "#4267c7", "-"),
    ]
    metrics = [
        ("lpips", "Perceptual error (LPIPS; lower is better)", "LPIPS"),
        ("ssim", "Structural similarity (higher is better)", "SSIM"),
        ("high_frequency_energy_ratio_to_truth", "High-frequency energy relative to truth", "Energy ratio"),
        ("rgb_change_ratio_to_truth", "RGB change from observation relative to truth", "Change RMS ratio"),
    ]
    with plt.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), sharex=True)
        for axis, (metric, title, ylabel) in zip(axes.flat, metrics):
            for mode, label, color, style in names:
                axis.plot(data["future_times_seconds"], data["overall_equal_route"][mode]["per_future_frame"][metric],
                          label=label, color=color, linestyle=style, linewidth=2, marker="o", markersize=3)
            if metric.endswith("ratio_to_truth"):
                axis.axhline(1, color="#252d35", linewidth=1, linestyle=":")
            axis.set_title(title, loc="left", fontsize=12, pad=11)
            axis.set_ylabel(ylabel)
            axis.grid(alpha=.18)
            axis.set_xticks(data["future_times_seconds"])
        for axis in axes[1]:
            axis.set_xlabel("Seconds after the observed frame")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .965), ncol=4, frameon=False, fontsize=10)
        fig.suptitle("Single-camera development diagnostics | 32 windows, 4 equally weighted routes", y=.995, fontsize=15)
        fig.text(.06, .015, "Descriptive means, not confidence intervals. RGB change is not physical displacement.\n"
                 "High-frequency residual: RGB minus Gaussian blur (sigma 2 px). No final test data or new acceptance gate.", fontsize=10, color="#56616e")
        fig.subplots_adjust(left=.075, right=.98, top=.87, bottom=.12, hspace=.37, wspace=.25)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=160, facecolor="white")
        plt.close(fig)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    metadata_path.write_text(json.dumps({"source": str(args.input.resolve()),
        "source_sha256": digest(args.input), "script_sha256": digest(Path(__file__)),
        "image_sha256": digest(args.output), "matplotlib": matplotlib.__version__,
        "plotted_modes": [row[0] for row in names], "selection": "Fixed four diagnostic arms; no selection by individual frame",
        "scope": "Already computed development metadata only"}, indent=2) + "\n")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
