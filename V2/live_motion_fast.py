"""Prepare the frozen motion renderer's spatial transforms from past observations."""

from pathlib import Path
import sys

import numpy as np


MOTION_DIR = Path(__file__).resolve().parents[1] / "runs" / "v2-vehicle-motion-20261208"
sys.path[:0] = [str(MOTION_DIR / "teacher-motion"), str(MOTION_DIR)]
import student
from guide import cv2, gray, grid, inverse_motion, sample
from render import sparse_tracks


def _motion_state(history, times, velocity):
    """Keep the confidence calculations used in the frozen renderer's output."""
    height, width = velocity.shape[:2]
    coords = grid(height, width)
    cutoff = gray(history[-1]).astype(np.float32)
    evidence = []
    for lag in (1, 2):
        seen = gray(history[-1 - lag]).astype(np.float32)
        delta = float(times[-1] - times[-1 - lag])
        registered = sample(seen, coords - velocity * delta)
        before = cv2.GaussianBlur(abs(cutoff - seen), (0, 0), 4.5)
        after = cv2.GaussianBlur(abs(cutoff - registered), (0, 0), 4.5)
        evidence.append(np.clip((before - after) / (after + 1.25), 0, 1))
    state = dict(raw=velocity, trust=np.sqrt(evidence[0] * evidence[1]), points=0)
    tracks = sparse_tracks(history, times)
    if tracks is None:
        return state

    # The learned displacement replaces the sparse displacement. Only sparse
    # support, derived from distances and colours, contributes to the output.
    points = tracks[0]
    queries = coords[::2, ::2].reshape(-1, 2).copy()
    cv2.setRNGSeed(17)
    index = cv2.flann_Index(np.ascontiguousarray(points), dict(algorithm=1, trees=1))
    ids, squared = index.knnSearch(queries, 12, params=dict(checks=64))
    blurred = cv2.GaussianBlur(history[-1], (3, 3), .8)
    color = cv2.cvtColor(blurred, cv2.COLOR_RGB2LAB).astype(np.float32)
    locations = points.astype(int)
    neighbours = color[locations[:, 1], locations[:, 0]][ids]
    colors = color[::2, ::2].reshape(-1, 1, 3)
    color_gap = np.linalg.norm(neighbours - colors, axis=2).min(axis=1)
    nearest = np.sqrt(squared.min(axis=1))
    confidence = np.exp(-np.maximum(nearest - 6., 0) / 13. - np.maximum(color_gap - 14., 0) / 32.)
    support = cv2.resize(confidence.reshape(height // 2, width // 2).astype(np.float32),
                         (width, height), interpolation=cv2.INTER_LINEAR)
    state.update(points=len(points), support=support)
    return state


def prepare(history, times, weights):
    """Build eight transforms from the four observed RGB frames and frozen weights.

    The returned transforms belong to this prediction window. A worker may run
    this function while the GPU predicts the Wan movie for the same cutoff.
    """
    velocity, features = student.features(history, times)
    state = _motion_state(history, times, velocity)
    boundary = student.masking(state)["boundary"]
    source_trust = state["trust"]
    support = state.get("support", np.zeros_like(source_trust))
    learned_trust = np.maximum(np.clip(source_trust * 2.3, 0, 1),
                               np.clip((support - .14) / .58, 0, 1))
    transforms = []
    for step in range(1, 9):
        offset_s = step / 10.
        base_xy, base_valid = inverse_motion(velocity, offset_s)
        base_weight = np.clip(2.3 * sample(source_trust, base_xy) * np.minimum(1., 1.6 * base_valid), 0, 1)
        displacement = student.apply(velocity, features, offset_s, weights)
        xy, valid = inverse_motion(displacement, 1.)
        local_weight = sample(learned_trust, xy) * np.minimum(1., 1.6 * valid)
        transforms.append(((base_xy, base_weight[..., None]),
                           (xy, local_weight[..., None]),
                           {"boundary": sample(boundary, xy)[..., None]}))
    return tuple(transforms)


def finish(plan, movie, current):
    """Render the E0 cutoff and eight futures using this window's Wan movie."""
    anchor = student.reconstruct_anchor(movie, current, 1.)
    result = [anchor]
    for step, transforms in enumerate(plan, start=1):
        result.append(student.frames(anchor, movie, step, transforms, ["boundary"])["boundary"])
    return np.stack(result)


def render(history, times, movie, current, weights):
    """Sequential equivalent of the two-phase path, for paired comparisons."""
    return finish(prepare(history, times, weights), movie, current)
