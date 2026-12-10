"""Publish a sealed driving result before the video branch in the single-worker viewer."""
from contextlib import contextmanager
import time
from unittest.mock import patch


@contextmanager
def publish_driver_early(core, session, epoch, anchor, row, tags=None):
    """Run one prediction inside this scope. The ordinary full prediction is still returned."""
    if row["frame_index"] != anchor:
        raise ValueError("The trajectory cutoff differs from the sealed input")
    tags = dict(tags or {})
    if tags.keys() - {"latency_experiment", "latency_arm", "speed_trial"}:
        raise ValueError("Unexpected early publication tags")
    original = core.driver.predict
    result = None
    observed = False

    def capture(*args, **kwargs):
        nonlocal result
        if result is not None:
            raise RuntimeError("Two driving predictions in a single cutoff")
        result = original(*args, **kwargs)
        return result

    def publish_at_mapper(_mapper, _inputs):
        # SharedModel has already checked the driver's input pointer and content hash.
        # The underlying seed mapper runs once, before MiniWorld or the Wan decoder.
        nonlocal observed
        if observed or result is None:
            raise RuntimeError("Unexpected ordering of the driving and video branches")
        observed = True
        cutoff = row["due_monotonic"]
        with session.cond:
            if session.stop.is_set() or epoch != session.state["round"] or row["clip"] != session.state["clip"]:
                return
            stamp = time.monotonic()
            session.state["early_driver"] = {
                "id": f"{session.session}-{row['clip']}-{epoch}-{anchor}",
                "clip": row["clip"], "round": epoch, "revision": session.state["revision"],
                "anchor_frame_index": anchor, "anchor_time_s": row["source_elapsed_s"],
                "cutoff_monotonic": cutoff, "published_monotonic": stamp,
                "publish_latency_s": stamp - cutoff,
                "driver": {key: result[key] for key in ("trajectories", "scores", "selected")},
                **tags,
            }
            session.save()

    with patch.object(core.driver, "predict", capture), core.mapper.register_forward_pre_hook(publish_at_mapper):
        yield
    if not observed:
        raise RuntimeError("The driving result never reached its publication point")
