"""Independent CPU summary and HTML report for the fixed motion experiment.

Reads RUN/evaluation/metrics.json and writes RUN/summary.json + RUN/report.html.
Rows are test-only, one row per sample and all eight MODES, with sample_id,
route, recording_day, partition, mode, psnr_db, ssim, lpips, generation_seconds.
Optional expected_samples detects whole omitted windows. evaluation_contract
can be top-level or inside provenance. Missing declarations prevent a gate pass.

scale_selection: {candidates:[{scale,dev_route_equal_lpips}],selected_scale}.
The candidates are exactly 0,.01,.03,.1,.3. Nonzero selection is a diagnostic
even when scale zero wins; it must not be called a successful motion fix.
No model imports, image generation, checkpoint selection or GPU work occurs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import math
from numbers import Real
from pathlib import Path
import platform
import re
import shlex
import sys
from urllib.parse import quote

import numpy as np


MODES = ("repeat_current", "static_base", "motion_base", "static_uve", "motion_uve",
         "static_uve_motion_pose", "motion_uve_static_pose", "motion_uve_wrong_speed")
METRICS = ("psnr_db", "ssim", "lpips", "generation_seconds")
GATE_COMPARATORS = ("static_uve", "motion_base", "repeat_current")
SCALES = (0., .01, .03, .1, .3)
DECLARATIONS = {"observed_frame0_excluded": True, "paired_generation_seed": True,
                "day_disjoint_partitions": True, "test_used_for_checkpoint_selection": False,
                "test_used_for_scale_selection": False}
LABELS = {"repeat_current": "重复当前图", "static_base": "原模型 + 静态位姿",
          "motion_base": "原模型 + 运动位姿", "static_uve": "旧静态适配器 + 静态位姿",
          "motion_uve": "新运动适配器 + 运动位姿", "static_uve_motion_pose": "旧静态适配器 + 运动位姿",
          "motion_uve_static_pose": "新运动适配器 + 静态位姿", "motion_uve_wrong_speed": "新运动适配器 + 错配速度"}
CONTRASTS = {
    "base_pose_effect": {"motion_base": 1, "static_base": -1},
    "static_adapter_pose_effect": {"static_uve_motion_pose": 1, "static_uve": -1},
    "motion_adapter_pose_effect": {"motion_uve": 1, "motion_uve_static_pose": -1},
    "adapter_change_at_static_pose": {"motion_uve_static_pose": 1, "static_uve": -1},
    "adapter_change_at_motion_pose": {"motion_uve": 1, "static_uve_motion_pose": -1},
    "adapter_pose_interaction": {"motion_uve": 1, "motion_uve_static_pose": -1,
                                  "static_uve_motion_pose": -1, "static_uve": 1},
    "total_recipe_change": {"motion_uve": 1, "static_uve": -1},
}
CONTRAST_LABELS = {"base_pose_effect": "原模型：运动位姿 − 静态位姿",
    "static_adapter_pose_effect": "固定旧适配器：运动位姿 − 静态位姿",
    "motion_adapter_pose_effect": "固定新适配器：运动位姿 − 静态位姿",
    "adapter_change_at_static_pose": "固定静态位姿：新适配器 − 旧适配器",
    "adapter_change_at_motion_pose": "固定运动位姿：新适配器 − 旧适配器",
    "adapter_pose_interaction": "两适配器的位姿效应之差（新 − 旧）",
    "total_recipe_change": "整个方案：运动适配器/运动位姿 − 静态适配器/静态位姿"}


def _label(row, key):
    value = row.get(key)
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(f"Invalid {key}")
    if key == "sample_id" and not re.fullmatch(r"[A-Za-z0-9._-]+", value):
        raise ValueError("sample_id must be a safe filename component")
    return value


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"Nonfinite or nonnumeric {name}")
    return float(value)


def validate_rows(rows, expected_samples=None):
    if not isinstance(rows, list) or not rows:
        raise ValueError("rows must be a nonempty list")
    samples, route_days, day_routes = {}, {}, {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be an object")
        sid, route, part, day, mode = (_label(row, key) for key in ("sample_id", "route", "partition", "recording_day", "mode"))
        if part != "test" or mode not in MODES:
            raise ValueError("Only test rows and the eight predeclared modes are accepted")
        if route in route_days and route_days[route] != day:
            raise ValueError("One route has conflicting recording days")
        if day in day_routes and day_routes[day] != route:
            raise ValueError("Route bootstrap requires one independently recorded route per day")
        route_days[route], day_routes[day] = day, route
        sample = samples.setdefault(sid, {"sample_id": sid, "route": route, "partition": part,
                                         "recording_day": day, "modes": {}, "condition_metadata": {}})
        if (sample["route"], sample["partition"], sample["recording_day"]) != (route, part, day):
            raise ValueError(f"Mismatched sample identity: {sid}")
        if mode in sample["modes"]:
            raise ValueError(f"Duplicate pair: {sid}/{mode}")
        values = {key: _number(row.get(key), key) for key in METRICS}
        if not -1.000001 <= values["ssim"] <= 1.000001 or values["generation_seconds"] < 0:
            raise ValueError("SSIM outside [-1,1] or negative generation_seconds")
        if "evaluated_frame_indices" in row and row["evaluated_frame_indices"] != list(range(1, 9)):
            raise ValueError("Future metrics must use only frames 1 through 8")
        for metric in ("psnr_db", "ssim", "lpips"):
            if metric + "_per_frame" in row:
                frames = row[metric + "_per_frame"]
                if not isinstance(frames, list) or len(frames) != 8:
                    raise ValueError("Each per-frame metric must have eight future values")
                numbers = [_number(value, metric) for value in frames]
                if not math.isclose(float(np.mean(numbers)), values[metric], abs_tol=1e-10, rel_tol=0):
                    raise ValueError("Per-frame metric mean disagrees with row")
        metadata = row.get("condition_metadata", {})
        if not isinstance(metadata, dict):
            raise ValueError("condition_metadata must be an object")
        sample["modes"][mode] = values
        sample["condition_metadata"][mode] = metadata
    for sid, sample in samples.items():
        if set(sample["modes"]) != set(MODES):
            raise ValueError(f"Missing pairs: {sid}")
    if expected_samples is not None:
        if not isinstance(expected_samples, list) or not expected_samples:
            raise ValueError("expected_samples must be a nonempty list")
        expected = {}
        for row in expected_samples:
            sid = _label(row, "sample_id")
            if sid in expected:
                raise ValueError("Duplicate expected sample")
            expected[sid] = tuple(_label(row, key) for key in ("route", "partition", "recording_day"))
        if set(expected) != set(samples):
            raise ValueError("Expected sample coverage mismatch")
        for sid, identity in expected.items():
            if tuple(samples[sid][key] for key in ("route", "partition", "recording_day")) != identity:
                raise ValueError("Expected sample identity mismatch")
    return [samples[key] for key in sorted(samples)]


def route_bootstrap(values, samples=10000, seed=17):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or len(array) < 1 or not np.isfinite(array).all():
        raise ValueError("Expected finite route means")
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 100:
        raise ValueError("At least 100 bootstrap replicates required")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("Bootstrap seed must be a nonnegative integer")
    draws = np.random.default_rng(seed).integers(len(array), size=(samples, len(array)))
    low, high = np.quantile(array[draws].mean(axis=1), [.025, .975], method="linear")
    return {"route_equal_mean": float(array.mean()), "route_bootstrap_95pct": [float(low), float(high)],
            "routes": len(array), "positive_routes": int((array > 0).sum()),
            "negative_routes": int((array < 0).sum()), "zero_routes": int((array == 0).sum())}


def scale_diagnostic(selection):
    if not isinstance(selection, dict):
        raise ValueError("scale_selection must be an object")
    if "candidates" not in selection or "selected_scale" not in selection:
        return {"verified": False, "nonzero_beats_static": False, "zero_wins": None,
                "status": "missing_candidate_scores_or_selected_scale", "selection": selection}
    candidates = selection["candidates"]
    if not isinstance(candidates, list):
        raise ValueError("Scale candidates must be a list")
    scores = {}
    for item in candidates:
        scale = _number(item.get("scale"), "scale")
        if scale in scores:
            raise ValueError("Duplicate scale candidate")
        scores[scale] = _number(item.get("dev_route_equal_lpips"), "dev_route_equal_lpips")
    if set(scores) != set(SCALES):
        raise ValueError("Scale grid must be exactly 0,.01,.03,.1,.3")
    best = min((value for value in scores if value > 0), key=lambda value: (scores[value], value))
    selected = _number(selection["selected_scale"], "selected_scale")
    if selected != best:
        raise ValueError("Selected scale is not the best nonzero dev candidate")
    zero_wins = scores[0.] < scores[best]
    tie = scores[0.] == scores[best]
    return {"verified": True, "selected_scale": best, "selected_dev_lpips": scores[best],
            "static_dev_lpips": scores[0.], "nonzero_beats_static": scores[best] < scores[0.],
            "zero_wins": zero_wins, "ties_static": tie,
            "status": "static_zero_wins_diagnostic_motion_training" if zero_wins else
                      "ties_static_no_supported_motion_gain" if tie else "nonzero_better_on_dev",
            "candidates": [{"scale": scale, "dev_route_equal_lpips": scores[scale]} for scale in SCALES],
            "selection": selection}


def _means(values):
    return {metric: float(np.mean([item[metric] for item in values])) for metric in METRICS}


def normalize_contract(contract):
    """Accept the runner's explicit declarations, rejecting conflicting aliases."""
    if not isinstance(contract, dict):
        raise ValueError("evaluation_contract must be an object")
    aliases = {"observed_frame0_excluded": ("observed_frame_excluded", False),
               "paired_generation_seed": ("paired_noise", False),
               "day_disjoint_partitions": ("recording_day_disjoint", False),
               "test_used_for_checkpoint_selection": ("test_not_used_for_selection", True),
               "test_used_for_scale_selection": ("test_not_used_for_selection", True)}
    normalized = dict(contract)
    for key, (alias, invert) in aliases.items():
        if alias not in contract:
            continue
        raw = contract[alias]
        value = (not raw) if type(raw) is bool and invert else raw
        if key in contract and (type(contract[key]) is not type(value) or contract[key] != value):
            raise ValueError("Conflicting evaluation-contract declarations")
        normalized[key] = value
    return normalized


def summarize_report(payload, bootstrap_samples=10000, seed=17, min_test_routes=7):
    if not isinstance(payload, dict):
        raise ValueError("Input must be an object")
    if "status" in payload and payload["status"] != "complete":
        raise ValueError("Refusing incomplete evaluation")
    if isinstance(min_test_routes, bool) or not isinstance(min_test_routes, int) or min_test_routes < 7:
        raise ValueError("This experiment requires at least seven held-out routes")
    windows = validate_rows(payload.get("rows"), payload.get("expected_samples"))
    grouped = defaultdict(list)
    for window in windows:
        grouped[window["route"]].append(window)
    routes = [{"route": route, "recording_day": group[0]["recording_day"], "windows": len(group),
               "sample_ids": [item["sample_id"] for item in group],
               "modes": {mode: _means([item["modes"][mode] for item in group]) for mode in MODES}}
              for route, group in sorted(grouped.items())]

    def contrast(weights):
        estimates = {}
        for metric in METRICS:
            differences = [sum(coefficient * row["modes"][mode][metric] for mode, coefficient in weights.items()) for row in routes]
            result = route_bootstrap(differences, samples=bootstrap_samples, seed=seed)
            result.update(per_route_delta={row["route"]: value for row, value in zip(routes, differences)},
                          window_equal_mean=float(np.mean([sum(coefficient * row["modes"][mode][metric]
                              for mode, coefficient in weights.items()) for row in windows])))
            estimates[metric] = result
        return estimates

    paired = {mode: contrast({"motion_uve": 1, mode: -1}) for mode in MODES if mode != "motion_uve"}
    factorial = {name: {"coefficients": weights, "metrics": contrast(weights)} for name, weights in CONTRASTS.items()}
    provenance = payload.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance must be an object")
    contract = normalize_contract(payload.get("evaluation_contract", provenance.get("evaluation_contract", {})))
    declaration_checks = {key: {"required": value, "reported": contract.get(key),
                                "passed": type(contract.get(key)) is bool and contract[key] is value}
                          for key, value in DECLARATIONS.items()}
    declarations_passed = all(item["passed"] for item in declaration_checks.values())

    def criteria_for(comparators):
        result = []
        for mode in comparators:
            for metric in ("lpips", "ssim"):
                estimate = paired[mode][metric]
                lower, upper = estimate["route_bootstrap_95pct"]
                result.append({"comparator": mode, "metric": metric,
                               "motion_uve_minus_comparator": estimate["route_equal_mean"],
                               "route_bootstrap_95pct": [lower, upper],
                               "required": "upper < 0" if metric == "lpips" else "lower > 0",
                               "passed": bool(upper < 0 if metric == "lpips" else lower > 0)})
        return result

    criteria = criteria_for(GATE_COMPARATORS)
    enough_routes, inventory = len(routes) >= min_test_routes, payload.get("expected_samples") is not None
    numerical = all(item["passed"] for item in criteria)
    gate_passed = bool(numerical and enough_routes and inventory and declarations_passed)
    status = ("not_eligible_missing_expected_inventory" if not inventory else
              "not_eligible_missing_or_conflicting_declarations" if not declarations_passed else
              "not_eligible_insufficient_test_routes" if not enough_routes else
              "passes_this_run_exploratory_gate" if gate_passed else "does_not_pass")
    speed_criteria = criteria_for(("motion_uve_wrong_speed",))
    by_id = {window["sample_id"]: window for window in windows}
    donors = []
    for window in windows:
        metadata = window["condition_metadata"]["motion_uve_wrong_speed"]
        donor_id = metadata.get("donor_sample_id")
        donor = by_id.get(donor_id)
        valid = donor is not None and donor_id != window["sample_id"] and donor["route"] != window["route"]
        if donor_id is not None and not valid:
            raise ValueError("Wrong-speed donor must be a different route in the same test inventory")
        donor_row = {"sample_id": window["sample_id"], "donor_sample_id": donor_id, "verified": bool(valid)}
        if "donor_observed_speed_mps" in metadata and "recipient_observed_speed_mps" in metadata:
            own_speed = _number(metadata["recipient_observed_speed_mps"], "recipient_observed_speed_mps")
            other_speed = _number(metadata["donor_observed_speed_mps"], "donor_observed_speed_mps")
            donor_row.update(recipient_speed_mps=own_speed, donor_speed_mps=other_speed,
                             absolute_speed_difference_mps=abs(other_speed - own_speed))
        donors.append(donor_row)
    donor_verified = all(item["verified"] for item in donors)
    speed_differences = [item["absolute_speed_difference_mps"] for item in donors if "absolute_speed_difference_mps" in item]
    speed_difference_summary = ({"windows": len(speed_differences), "min": min(speed_differences),
        "median": float(np.median(speed_differences)), "mean": float(np.mean(speed_differences)),
        "max": max(speed_differences)} if speed_differences else None)
    scale = scale_diagnostic(payload.get("scale_selection", {}))
    motion_supported = bool(gate_passed and scale["verified"] and scale["nonzero_beats_static"])
    limitations = [
        f"This report has {len(routes)} newly held-out routes/days against the original eight-day target; route bootstrap intervals remain unstable.",
        "Route resampling does not cover training-seed variability or unseen driving conditions; the six main intervals have no multiple-comparison correction.",
        "The same 16 dev windows select a global scale and a motion checkpoint. Dev results are selection evidence, not unbiased evaluation.",
        "A nonzero scale is an empirical SfM conditioning unit, not recovered metric calibration. If zero wins or ties on dev, diagnostic motion training must not be called a successful fix.",
        "Constant speed along the initial optical axis omits acceleration, turning, pitch and calibrated vehicle-to-camera extrinsics; source UVE features are not geometrically reprojected.",
        "Wrong-speed comparisons are diagnostic and do not enter the main gate. Similar donor speeds can make this an insensitive control.",
        "A metric table cannot independently prove causality, data isolation or unchanged weights. The provenance declarations require data/code/artifact audits.",
        "No driving head or depth head is trained here. A passing exploratory image-quality gate does not establish FSD equivalence, safety or deployment readiness."]
    return {"schema": "miniworld-motion-summary-v1", "coverage": {"windows": len(windows), "rows": len(payload["rows"]),
            "routes": len(routes), "recording_days": len({row["recording_day"] for row in routes}),
            "expected_samples_verified": inventory, "original_requested_test_days": 8, "minimum_for_this_gate": min_test_routes},
            "aggregation": {"primary": "future frames within window, windows within route, then equal route means",
                            "secondary": "equal window means", "bootstrap_unit": "complete route mean",
                            "paired": True, "bootstrap_replicates": bootstrap_samples, "bootstrap_seed": seed, "confidence": .95},
            "partitions": {"test": {"windows": len(windows), "routes": len(routes),
                "route_equal_means": {mode: _means([row["modes"][mode] for row in routes]) for mode in MODES},
                "window_equal_means": {mode: _means([row["modes"][mode] for row in windows]) for mode in MODES},
                "per_route": routes, "paired_motion_uve_minus_comparator": paired}},
            "gate": {"status": status, "passed": gate_passed, "numerical_criteria_passed": numerical,
                     "criteria": criteria, "declaration_checks": declaration_checks, "minimum_routes": min_test_routes,
                     "rule": "All six LPIPS/SSIM paired route intervals for motion_uve versus static_uve, motion_base and repeat_current must be strictly favorable.",
                     "scope": "exploratory held-out image-quality gate; wrong speed is a separate diagnostic"},
            "correct_speed_diagnostic": {"criteria": speed_criteria, "donors": donors, "donors_verified": donor_verified,
                "absolute_speed_difference_mps": speed_difference_summary,
                "numerical_criteria_passed": all(item["passed"] for item in speed_criteria),
                "passed": bool(donor_verified and all(item["passed"] for item in speed_criteria)), "part_of_main_gate": False},
            "factorial_pose_effects": {"cells": {"static_adapter_static_pose": "static_uve",
                 "static_adapter_motion_pose": "static_uve_motion_pose", "motion_adapter_static_pose": "motion_uve_static_pose",
                 "motion_adapter_motion_pose": "motion_uve"}, "contrasts": factorial,
                 "interpretation": "Cross arms hold the trained adapter fixed while changing query pose, or hold pose fixed while changing adapters. The interaction is descriptive for these two fitted adapters."},
            "scale_diagnostic": scale, "motion_fix_supported": motion_supported,
            "speed_optimization_eligible": motion_supported,
            "speed_policy": "No speed optimization unless the held-out quality gate passes and the selected nonzero scale beat static zero on dev.",
            "checkpoint_selection": payload.get("checkpoint_selection", {}), "scale_selection": payload.get("scale_selection", {}),
            "evaluation_contract": contract, "provenance": provenance, "per_window": windows, "limitations": limitations}


def _interval(estimate):
    low, high = estimate["route_bootstrap_95pct"]
    return f"{estimate['route_equal_mean']:+.5f} [{low:+.5f}, {high:+.5f}]"


def render_html(summary, run):
    test, gate, scale = summary["partitions"]["test"], summary["gate"], summary["scale_diagnostic"]
    current = test["route_equal_means"]["motion_uve"]
    previous = test["route_equal_means"]["static_uve"]
    repeat = test["route_equal_means"]["repeat_current"]
    conclusion = ("本轮通过预定测试质量门槛，且非零尺度在 dev 优于静态尺度；可另行研究速度优化。"
                  if summary["speed_optimization_eligible"] else "本轮尚不满足进入速度优化的条件。")
    if scale.get("zero_wins"):
        conclusion += " dev 上 scale=0 更优：非零运动训练仅为诊断，不能称为修复成功。"
    elif scale.get("ties_static"):
        conclusion += " 非零尺度在 dev 与静态尺度并列，没有尺度改善证据。"
    if not scale["verified"]:
        conclusion += " 尺度选择记录尚不完整。"
    blocks = ["<h1>因果恒速运动条件实验</h1>", f"<p class='lead'>{escape(conclusion)}</p>",
        f"<p>相对旧静态适配器，新方案的 LPIPS 从 {previous['lpips']:.4f} 变为 {current['lpips']:.4f}，"
        f"SSIM 从 {previous['ssim']:.4f} 变为 {current['ssim']:.4f}。重复当前画面的 LPIPS 为 {repeat['lpips']:.4f}。"
        f"生成 0.8 秒视频平均耗时 {current['generation_seconds']:.2f} 秒（采样与解码，不含视觉编码）。"
        "完整配对区间和对照见下表。</p>",
        "<p>数据为 comma2k19 单路前视相机：4 张历史 RGB（10 Hz）和截止前 CAN 车速作为观测，"
        "生成接下来 8 张 RGB，即 0.8 秒视频，分辨率 256×448。Depth Pro 2-S 提取冻结的视觉特征，"
        "MiniWorld RE10K 0.5B 使用这些特征、当前画面的 VAE latent 和估计位姿生成未来画面。"
        "本轮只训练视觉条件适配层，未训练驾驶轨迹头。</p>",
        f"<p>独立 test：{test['windows']} 个真实窗口、{test['routes']} 条路线、{summary['coverage']['recording_days']} 个录制日。"
        "最初目标为 8 个新日期；本轮可用范围以实际清单为准。只计算第 1–8 张未来图，排除观测重建帧。</p>",
        "<p>训练沿用 192 个 train / 16 个 dev 窗口。旧静态适配器固定为已有 1,000 步检查点；"
        "新运动适配器预算 1,000 步，dev 在 250/500/1,000 步中选择。Depth Pro 2、MiniWorld 和 VAE 冻结。"
        "CAN 截止前速度按固定时间外推，采用沿初始相机光轴的直行假设；没有输入真实未来位姿。</p>",
        "<h2>八组配对结果</h2><p>先平均每窗未来帧，再平均路线内窗口，最后等权平均路线。LPIPS 为 SqueezeNet 版本。</p>",
        "<table><tr><th>条件</th><th>PSNR ↑</th><th>SSIM ↑</th><th>LPIPS ↓</th><th>生成秒数</th></tr>"]
    for mode in MODES:
        value = test["route_equal_means"][mode]
        timing = "复制基线" if mode == "repeat_current" else f"{value['generation_seconds']:.3f}"
        blocks.append(f"<tr><td>{LABELS[mode]}</td><td>{value['psnr_db']:.3f}</td><td>{value['ssim']:.5f}</td><td>{value['lpips']:.5f}</td><td>{timing}</td></tr>")
    blocks.extend(["</table><p class='note'>生成耗时以原始报告计时范围为准；它不能代替质量门槛，也不能自动称为相机到显示的端到端延迟。</p>",
        f"<h2>预定质量门槛：{'通过' if gate['passed'] else '未通过或不具资格'}</h2>",
        f"<p>{escape(gate['status'])}。六项全部要求 95% 行程 bootstrap 区间严格有利；重采样 {summary['aggregation']['bootstrap_replicates']:,} 次。"
        "区间以完整路线为单位，不能把连续帧当成独立样本。</p>",
        "<table><tr><th>motion_uve 减去</th><th>指标</th><th>均值差 [95%区间]</th><th>数值判断</th></tr>"])
    for item in gate["criteria"]:
        estimate = {"route_equal_mean": item["motion_uve_minus_comparator"], "route_bootstrap_95pct": item["route_bootstrap_95pct"]}
        blocks.append(f"<tr><td>{LABELS[item['comparator']]}</td><td>{escape(item['metric'])}</td><td>{_interval(estimate)}</td><td>{'通过' if item['passed'] else '未通过'}</td></tr>")
    blocks.append("</table><p>LPIPS 差值越负越好，SSIM 越正越好。测试结果不能用来重新选择尺度、检查点或训练预算。</p>")
    blocks.append("<h2>正确速度诊断</h2><p>只替换最后速度的错配对照不进入上述主门槛；接收窗口的时间、UVE 和初始图应保持不变。</p><table><tr><th>指标</th><th>正确速度 − 错配速度</th><th>区间判断</th></tr>")
    for item in summary["correct_speed_diagnostic"]["criteria"]:
        estimate = {"route_equal_mean": item["motion_uve_minus_comparator"], "route_bootstrap_95pct": item["route_bootstrap_95pct"]}
        blocks.append(f"<tr><td>{item['metric']}</td><td>{_interval(estimate)}</td><td>{'有利' if item['passed'] else '无明确改善'}</td></tr>")
    blocks.append(f"</table><p>不同路线 donor 元数据核对：{'完整' if summary['correct_speed_diagnostic']['donors_verified'] else '不完整'}。速度接近时该诊断可能缺乏区分力。</p>")
    speed_gap = summary["correct_speed_diagnostic"]["absolute_speed_difference_mps"]
    if speed_gap:
        blocks.append(f"<p>{speed_gap['windows']} 个窗口有速度差记录：绝对差中位数 {speed_gap['median']:.3f} m/s，"
                      f"均值 {speed_gap['mean']:.3f} m/s，范围 {speed_gap['min']:.3f}–{speed_gap['max']:.3f} m/s。</p>")
    blocks.append("<h2>2×2 位姿与适配器对照</h2><table><tr><th>适配器 / 查询位姿</th><th>静态位姿</th><th>运动位姿</th></tr>")
    for label, modes in (("旧静态适配器", ("static_uve", "static_uve_motion_pose")), ("新运动适配器", ("motion_uve_static_pose", "motion_uve"))):
        cells = "".join(f"<td>LPIPS {test['route_equal_means'][mode]['lpips']:.5f} · SSIM {test['route_equal_means'][mode]['ssim']:.5f}</td>" for mode in modes)
        blocks.append(f"<tr><td>{label}</td>{cells}</tr>")
    blocks.append("</table><table><tr><th>配对差分</th><th>LPIPS 差 [95%区间]</th><th>SSIM 差 [95%区间]</th></tr>")
    for name, contrast in summary["factorial_pose_effects"]["contrasts"].items():
        blocks.append(f"<tr><td>{CONTRAST_LABELS[name]}</td><td>{_interval(contrast['metrics']['lpips'])}</td><td>{_interval(contrast['metrics']['ssim'])}</td></tr>")
    blocks.append("</table><p>交互差分描述这两个已训练适配器的位姿敏感性，不是跨训练种子的因果证明。</p><h2>dev 尺度与检查点选择</h2>")
    if scale["verified"]:
        blocks.append("<table><tr><th>条件单位 / 米</th><th>冻结基础模型 dev LPIPS</th><th>选择</th></tr>")
        for candidate in scale["candidates"]:
            selected = "最优非零（用于诊断训练）" if candidate["scale"] == scale["selected_scale"] else "静态基准" if candidate["scale"] == 0 else ""
            blocks.append(f"<tr><td>{candidate['scale']:g}</td><td>{candidate['dev_route_equal_lpips']:.6f}</td><td>{selected}</td></tr>")
        blocks.append("</table>")
    blocks.append("<p>尺度是 dev 选择的经验条件单位，不能视为恢复了 RE10K 的米制标定。dev 同时参与尺度和检查点选择，其结果不是独立测试。</p>")
    selection = summary["checkpoint_selection"]
    if isinstance(selection, dict) and selection.get("candidates"):
        selected_step = selection.get("selected_step", selection.get("selected_checkpoint", {}).get("step"))
        blocks.append("<table><tr><th>运动适配器更新步数</th><th>dev 等路线 LPIPS</th><th>选择</th></tr>")
        for candidate in selection["candidates"]:
            step, score = candidate.get("step"), candidate.get("dev_route_equal_lpips")
            blocks.append(f"<tr><td>{escape(str(step))}</td><td>{escape(str(score))}</td><td>{'选中' if step == selected_step else ''}</td></tr>")
        blocks.append("</table><p>旧静态适配器固定为此前已选中的第 1,000 步；其参数不在本轮继续更新。</p>")
    else:
        blocks.append(f"<p>检查点选择记录：{escape(json.dumps(selection, ensure_ascii=False))}</p>")
    blocks.append("<h2>逐路线与无损输出</h2><table><tr><th>路线 / 录制日</th><th>窗口</th><th>motion_uve LPIPS</th><th>motion_uve SSIM</th></tr>")
    for row in test["per_route"]:
        blocks.append(f"<tr><td>{escape(row['route'])}<br>{escape(row['recording_day'])}</td><td>{row['windows']}</td><td>{row['modes']['motion_uve']['lpips']:.5f}</td><td>{row['modes']['motion_uve']['ssim']:.5f}</td></tr>")
    blocks.append("</table><p>")
    for row in summary["per_window"]:
        relative = f"evaluation/{row['sample_id']}-frames.npz"
        if (run / relative).is_file():
            blocks.append(f"<a href='{quote(relative)}'>{escape(row['sample_id'])} 无损帧</a> · ")
    blocks.append("</p><h2>固定样例</h2>")
    sid = summary["per_window"][0]["sample_id"]
    blocks.append(f"<p>按 sample ID 字典序选首个 test 窗口：{escape(sid)}，选择不依赖质量。压缩视频仅供观看。</p><div class='videos'>")
    media = 0
    for mode in ("truth", *MODES):
        relative = f"evaluation/{sid}-{mode}.mp4"
        if (run / relative).is_file():
            label = "真实未来" if mode == "truth" else LABELS[mode]
            blocks.append(f"<figure><figcaption>{label}</figcaption><video controls muted loop preload='metadata' src='{quote(relative)}'></video></figure>")
            media += 1
    blocks.append("</div>")
    contact = f"evaluation/{sid}-contact.png"
    if (run / contact).is_file():
        blocks.append(f"<img src='{quote(contact)}' alt='固定首个测试窗口对照图'>")
        media += 1
    if not media:
        blocks.append("<p>固定窗口的预览文件尚未生成；指标汇总不依赖预览文件存在。</p>")
    blocks.append("<h2>限制与来源</h2><ul>" + "".join(f"<li>{escape(item)}</li>" for item in summary["limitations"]) + "</ul><p>")
    for relative in ("evaluation/metrics.json", "summary.json", "experiment-plan.json", "scale-selection.json", "selection.json", "training/report.json", "training-audit.json", "validation.json", "artifact-audit.json", "data-audit.json", "zero-scale-parity.json", "data/manifest.json"):
        if (run / relative).is_file() or relative == "summary.json":
            blocks.append(f"<a href='{quote(relative)}'>{escape(relative)}</a> · ")
    blocks.append(f"</p><details><summary>运行来源记录</summary><pre>{escape(json.dumps(summary['provenance'], ensure_ascii=False, indent=2))}</pre></details>")
    style = "body{max-width:1180px;margin:36px auto;padding:0 24px;font:16px/1.65 system-ui,sans-serif;color:#162432;background:#f6f8fa}h1{font-size:32px}h2{margin-top:36px}.lead{font-size:20px;font-weight:600}table{width:100%;border-collapse:collapse;background:white;font-variant-numeric:tabular-nums;margin:14px 0}td,th{border-bottom:1px solid #dbe3eb;padding:10px;text-align:left}th{background:#eaf0f6}.note{padding:12px;border-left:4px solid #bf882c;background:#fff8e8}.videos{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}figure{margin:0}video,img{width:100%}video{background:#111}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#eef2f5;padding:12px}a{color:#1664a6}summary{cursor:pointer}"
    return "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>MiniWorld 因果运动条件实验</title><style>" + style + "</style></head><body>" + "".join(blocks) + "</body></html>"


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    source = args.run / "evaluation/metrics.json"
    payload = json.loads(source.read_text())
    summary = summarize_report(payload, bootstrap_samples=args.bootstrap_samples, seed=args.seed)
    summary.update(created_utc=datetime.now(timezone.utc).isoformat(), input=str(source.resolve()),
                   input_sha256=digest(source), script_sha256=digest(Path(__file__)),
                   command=shlex.join([sys.executable, *sys.argv]),
                   environment={"python": platform.python_version(), "numpy": np.__version__, "device": "cpu"})
    target = args.run / "summary.json"
    temporary = target.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(target)
    html = args.run / "report.html"
    html.with_suffix(".tmp.html").write_text(render_html(summary, args.run))
    html.with_suffix(".tmp.html").replace(html)
    print(json.dumps({"summary": str(target), "report": str(html), "gate": summary["gate"]["status"],
                      "motion_fix_supported": summary["motion_fix_supported"], "coverage": summary["coverage"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
