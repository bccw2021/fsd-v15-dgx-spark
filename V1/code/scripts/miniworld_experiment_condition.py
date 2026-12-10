"""Causal conditioning and controls for the expanded MiniWorld experiment.

``rollout_frames`` is an explicit number of *latent* frames, including the
observed seed. Target RGB, latent values, trajectories and future poses are
deliberately absent from this interface. Wrong-feature controls use another
route in the same data partition; they keep the recipient's rays and seed.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from miniworld_conditioned import pack_spatial_condition
from miniworld_runtime import static_rays

Sample = Mapping[str, Any]
FEATURE_CHANNELS = 384
MODES = ("correct", "wrong", "zero", "none")


def _identity(sample: Sample) -> tuple[str, str, str, str]:
    values = [sample["sample_id"], sample["route"], sample["split"]]
    partition = sample.get("partition", sample.get("eval_partition", sample["split"]))
    if "partition" in sample and "eval_partition" in sample and sample["partition"] != sample["eval_partition"]:
        raise ValueError("Conflicting partition and eval_partition metadata")
    values.append(partition)
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError("Sample id, route, split and partition must be nonempty strings")
    return tuple(values)


def _recording_date(sample: Sample) -> str | None:
    # comma2k19 route ids end in |YYYY-MM-DD--hh-mm-ss. An unknown route
    # convention disables this preference; route/partition checks still hold.
    match = re.search(r"\|(\d{4}-\d{2}-\d{2})--", sample["route"])
    return match.group(1) if match else None


def validate_donor(sample: Sample, donor: Sample) -> None:
    """Reject self/same-route donors and any cross-split/partition control."""
    own, other = _identity(sample), _identity(donor)
    if own[0] == other[0] or own[1] == other[1]:
        raise ValueError("Wrong-feature donor must be from a different route and sample")
    if own[2:] != other[2:]:
        raise ValueError("Wrong-feature donor must remain in the same split and partition")


def deterministic_donors(samples: Sequence[Sample], seed: int = 17) -> dict[str, str]:
    """Choose reproducible different-route donors, independent of input order.

    Only identity metadata is read. Returned ids should be persisted with the
    evaluation report. This is an ablation mapping, not a training data merge.
    A partition with only one route is rejected rather than borrowing training
    examples for validation or silently using the same route.
    """
    identities = [_identity(sample) for sample in samples]
    dates = {sample["sample_id"]: _recording_date(sample) for sample in samples}
    if len({row[0] for row in identities}) != len(identities):
        raise ValueError("Duplicate sample ids in donor pool")
    result = {}
    for own in sorted(identities):
        eligible = sorted(other[0] for other in identities
                          if other[1] != own[1] and other[2:] == own[2:])
        if not eligible:
            raise ValueError(f"No different-route donor within partition for {own[0]}")
        different_day = [sample_id for sample_id in eligible
                         if dates[own[0]] is not None and dates[sample_id] is not None
                         and dates[own[0]] != dates[sample_id]]
        if different_day:
            eligible = different_day
        digest = hashlib.sha256(f"{int(seed)}\0{own[0]}".encode()).digest()
        result[own[0]] = eligible[int.from_bytes(digest[:8], "big") % len(eligible)]
    return result


def _causal_features(sample: Sample) -> Tensor:
    features = torch.as_tensor(sample["uve_features"])
    timestamps = torch.as_tensor(sample["history_timestamp_s"], dtype=torch.float64)
    cutoff = float(sample["cutoff_timestamp_s"])
    if features.ndim != 4 or features.shape[1] != FEATURE_CHANNELS or features.shape[0] < 1:
        raise ValueError("Expected observed UVE [history,384,height,width]")
    if timestamps.ndim != 1 or len(timestamps) != features.shape[0]:
        raise ValueError("One exposure timestamp is required per observed feature")
    if not math.isfinite(cutoff) or not torch.isfinite(timestamps).all():
        raise ValueError("Nonfinite observed time or prediction cutoff")
    if len(timestamps) > 1 and not torch.all(timestamps[1:] > timestamps[:-1]):
        raise ValueError("Observed feature timestamps must increase strictly")
    if torch.any(timestamps > cutoff + 1e-6) or abs(float(timestamps[-1]) - cutoff) > 1e-6:
        raise ValueError("Observed feature sequence must end at its own prediction cutoff")
    if not features.is_floating_point() or not torch.isfinite(features).all():
        raise ValueError("Observed UVE features must be finite floating point values")
    return features


def condition_for_expanded(
    sample: Sample,
    *,
    rollout_frames: int,
    mode: str = "correct",
    donor: Sample | None = None,
    device: str | torch.device = "cuda",
) -> Tensor:
    """Build static camera-relative rays plus an explicit feature control.

    ``correct`` repeats the final causal streaming feature over the rollout;
    ``wrong`` replaces only those features; ``zero`` packs zero validity and
    therefore disables even a trained adapter; ``none`` uses original pose
    channels only. The initial latent supplies spatial dimensions, never the
    ground-truth future video. No future ego motion is supplied by any mode.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown condition mode {mode!r}; expected {MODES}")
    if not isinstance(rollout_frames, int) or isinstance(rollout_frames, bool) or rollout_frames < 1:
        raise ValueError("rollout_frames must be a positive latent-frame count")
    if mode != "wrong" and donor is not None:
        raise ValueError("Donor is only meaningful for wrong-feature mode")
    initial = sample["initial_latent"]
    if initial.ndim != 5 or tuple(initial.shape[:3]) != (1, 48, 1) or min(initial.shape[-2:]) < 1:
        raise ValueError("Expected one observed initial latent [1,48,1,height,width]")
    height, width = initial.shape[-2:]
    rays = static_rays(sample["intrinsic"], rollout_frames, height * 16, width * 16, device=device)
    if mode == "none":
        return rays
    if mode == "zero":
        features = torch.zeros(1, rollout_frames, FEATURE_CHANNELS, height, width, device=device)
        valid = torch.zeros(1, rollout_frames, 1, height, width, device=device)
    else:
        # Validate the recipient even for a donor condition: its observed input
        # contract must not change between the paired experiment arms.
        own = _causal_features(sample)
        if mode == "wrong":
            if donor is None:
                raise ValueError("Wrong-feature mode requires an explicit donor")
            validate_donor(sample, donor)
            source = _causal_features(donor)
            if source.shape[1:] != own.shape[1:]:
                raise ValueError("Donor and recipient feature grids must match")
        else:
            source = own
        features = source[-1:].to(device=device, dtype=torch.float32)[None].expand(1, rollout_frames, -1, -1, -1)
        valid = torch.ones(1, rollout_frames, 1, *features.shape[-2:], device=device)
    return pack_spatial_condition(rays, features, valid)


def _feature_difference(first: Tensor, second: Tensor) -> dict[str, float]:
    a, b = first.detach().float().cpu(), second.detach().float().cpu()
    if a.shape != b.shape:
        raise ValueError("Feature diagnostics require matching shapes")
    rms = float((a - b).square().mean().sqrt())
    reference_rms = float(a.square().mean().sqrt())
    cosine = torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0, eps=1e-8)
    # LayerNorm removes token-wise offsets and scales before the adapter.
    # Raw feature changes alone can therefore overstate adapter input changes.
    norm = lambda x: torch.nn.functional.layer_norm(x.permute(1, 2, 0), (x.shape[0],))
    return {"rms": rms, "rms_relative_to_first": rms / max(reference_rms, 1e-8),
            "global_cosine": float(cosine), "token_layernorm_rms": float((norm(a) - norm(b)).square().mean().sqrt())}


def feature_diagnostics(sample: Sample, donor: Sample | None = None) -> dict[str, Any]:
    """Describe observed temporal variation and the actual wrong-feature gap."""
    features = _causal_features(sample).detach().float().cpu()
    last = features[-1]
    result: dict[str, Any] = {
        "history_frames": len(features), "last_rms": float(last.square().mean().sqrt()),
        "last_spatial_variation_rms": float((last - last.mean((-2, -1), keepdim=True)).square().mean().sqrt()),
        "first_to_last": _feature_difference(features[0], last),
    }
    if donor is not None:
        validate_donor(sample, donor)
        result["donor_sample_id"] = donor["sample_id"]
        result["last_to_donor"] = _feature_difference(last, _causal_features(donor)[-1])
    return result
