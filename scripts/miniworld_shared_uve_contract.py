"""One observed four-frame UVE tensor, two consumers; no encoder or planner.

This is a new feature contract, not an integrated driving/video runtime.
Streaming256x448, usually0.1s-spaced features are NOT interchangeable with the
old RoadNavDP checkpoint's independent192x256,0.5s-history training features.
Pooling establishes tensor shape only. That driver requires new training and
evaluation before any compatibility/performance claim.

Load/hash-check offline caches before calling this module. Live callers supply
four already encoded outputs from one camera and collect four new valid frames
after a discontinuity. This module never loads images, weights, labels or files,
calls an encoder, creates synthetic observations, or pads missing history.
Returned feature views are detached and read-only by convention: do not mutate
their shared backing storage while either branch is consuming it.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import re
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F

SCHEMA = "miniworld-shared-observed-uve-v1"
ENCODER_CONTRACT = "depthpro2-s-unbuffered-fp32-native-patch16-v1"
FEATURE_SHAPE = (4, 384, 16, 28)
IMAGE_HW = (256, 448)
RESET_REASONS = {None, "initial", "manual_reset", "scene_change", "time_gap",
    "image_size_change", "focal_length_change", "inference_error"}
COMPATIBILITY = "Shape only: old RoadNavDP independent192x256/0.5s weights are not validated for streaming256x448/actual timestamps"
TOLERANCE_S = 1e-6


class ContractViolation(ValueError):
    """Structured rejection; callers must not silently pad/reset-and-reuse."""
    def __init__(self, reason: str, message: str):
        super().__init__(message)
        self.reason = reason


def _require(ok, reason, message):
    if not ok: raise ContractViolation(reason, message)


def _name(value, name):
    _require(isinstance(value, str) and bool(value.strip()), "identity", name+" must be explicit and nonempty")
    return value


def _positive(value, name):
    _require(not isinstance(value, bool) and isinstance(value, (float,int)) and math.isfinite(value) and value > 0,
        "configuration", name+" must be finite and positive")
    return float(value)


def _vector(value, name, *, timestamps=False):
    if timestamps and hasattr(value, "dtype"):
        _require(torch.as_tensor(value).dtype == torch.float64, "timestamp_precision", name+" must retain original float64 timestamps")
    result = torch.as_tensor(value, dtype=torch.float64).detach().cpu().clone()
    _require(tuple(result.shape)==(4,) and torch.isfinite(result).all(), "observation_shape", name+" requires four finite values")
    return result


def _signature(value: Mapping[str, Any], max_gap_s: float):
    _require(isinstance(value, Mapping), "encoder_identity", "An explicit streaming encoder signature is required")
    for key, expected in (("contract", ENCODER_CONTRACT), ("frozen", True), ("window",4),
                          ("compute_precision","fp32; autocast and TF32 disabled")):
        _require(value.get(key)==expected,"encoder_identity","Unsupported streaming encoder signature: "+key)
    _require(value.get("max_gap_s")==max_gap_s,"encoder_identity","Encoder and consumer gap policies must agree")
    hashes=[]
    for key in ("weights_sha256", "config_sha256", "implementation_sha256"):
        checksum=value.get(key)
        _require(isinstance(checksum,str) and re.fullmatch(r"[0-9a-f]{64}",checksum),"encoder_identity","Missing encoder digest: "+key)
        hashes.append((key,checksum))
    upstream=value.get("upstream_sha256")
    _require(isinstance(upstream,Mapping) and bool(upstream),"encoder_identity","Missing upstream source identities")
    for key,checksum in sorted(upstream.items()):
        _require(isinstance(key,str) and isinstance(checksum,str) and re.fullmatch(r"[0-9a-f]{64}",checksum),
            "encoder_identity","Invalid upstream digest")
        hashes.append(("upstream/"+key,checksum))
    return tuple(hashes)


@dataclass(frozen=True)
class CausalCAN:
    speed_mps: float
    timestamp_s: float
    age_s: float
    max_age_s: float


@dataclass(frozen=True)
class SharedUVEWindow:
    history_features: Tensor
    video_last_features: Tensor
    driver_rgb_tokens: Tensor
    history_timestamp_s: Tensor
    history_dt_s: Tensor
    history_speed_timestamp_s: Tensor
    history_speed_mps: Tensor
    cutoff_timestamp_s: float
    latest_can: CausalCAN
    scene_id: str
    camera_id: str
    source_id: str
    reset_reasons: tuple
    encoder_hashes: tuple
    source_kind: str

    def video_features(self, latent_frames: int = 3):
        """Latest observation repeated as views [1,T,384,16,28], plus validity.

        This is the UVE part only, not packed ray/pose conditioning. Configured
        future queries repeat observed features; they do not create new UVE.
        """
        _require(isinstance(latent_frames,int) and not isinstance(latent_frames,bool) and latent_frames>0,
            "query_shape","latent_frames must be a positive configured count")
        features=self.video_last_features[None,None].expand(1,latent_frames,-1,-1,-1)
        valid=torch.ones((1,latent_frames,1,16,28),dtype=torch.float32,device=features.device)
        return features,valid

    def driver_observations(self):
        """Unbatched RoadNavDP-shaped observations; a caller may stack batches.

        No target/actions/base trajectory is supplied. Old road_context uses
        rgb/speed/history_dt only; unknown navigation remains explicit metadata.
        Absolute timestamps remain float64. Only small relative dt and speed
        are converted to the driver's FP32 feature device.
        """
        device=self.driver_rgb_tokens.device
        return {"rgb":self.driver_rgb_tokens,
            "speed":self.history_speed_mps.to(device=device,dtype=torch.float32),
            "history_dt":self.history_dt_s.to(device=device,dtype=torch.float32),
            "history_timestamp_s":self.history_timestamp_s,
            "history_speed_timestamp_s":self.history_speed_timestamp_s,
            "history_valid":torch.ones(4,dtype=torch.bool,device=device),
            "navigation":"unknown","navigation_known":False,"navigation_timestamp_s":None,
            "scene":self.scene_id,"camera_id":self.camera_id,
            "feature_contract":SCHEMA,"old_checkpoint_compatibility":COMPATIBILITY}

    def metadata(self):
        return {"schema":SCHEMA,"status":"valid_four_observations","source_kind":self.source_kind,
            "source_id":self.source_id,"scene_id":self.scene_id,"camera_id":self.camera_id,
            "history_timestamp_s":self.history_timestamp_s.tolist(),"history_dt_s":self.history_dt_s.tolist(),
            "history_speed_timestamp_s":self.history_speed_timestamp_s.tolist(),
            "cutoff_timestamp_s":self.cutoff_timestamp_s,"latest_can":vars(self.latest_can),
            "reset_reasons":list(self.reset_reasons),"encoder_hashes":dict(self.encoder_hashes),
            "history_features_shape":[4,384,16,28],"video_feature_shape":[384,16,28],
            "driver_tokens_shape":[4,8,384],"driver_pool":"FP32 adaptive_avg_pool2d(2,4), row-major spatial tokens",
            "navigation":"unknown","navigation_known":False,"labels_read":False,
            "encoder_invocations":0,"old_checkpoint_compatibility":COMPATIBILITY,
            "boundary_policy":"Reject crossed scenes/resets, gaps and nonmonotonic exposure/CAN times; caller collects four valid observations again"}


def shared_uve_window(features: Tensor, *, history_timestamp_s, history_speed_timestamp_s,
                      history_speed_mps, cutoff_timestamp_s: float, frame_scene_ids: Sequence[str],
                      camera_id: str, source_id: str, reset_reasons: Sequence[str | None],
                      encoder_signature: Mapping[str, Any], source_kind="explicit_observations",
                      max_gap_s=.2, max_can_age_s=.1) -> SharedUVEWindow:
    """Validate observations, then fork one detached feature history to two heads.

    No labels, images, future times, depth predictions or encoder object enter
    this API. Strict history length is4; missing frames are a rejection state.
    """
    max_gap_s=_positive(max_gap_s,"max_gap_s");max_can_age_s=_positive(max_can_age_s,"max_can_age_s")
    identities=_signature(encoder_signature,max_gap_s)
    camera_id=_name(camera_id,"camera_id");source_id=_name(source_id,"source_id")
    _name(source_kind,"source_kind")
    _require(isinstance(features,Tensor) and tuple(features.shape)==FEATURE_SHAPE and features.dtype==torch.float32,
        "feature_shape","Expected the single original FP32 UVE tensor [4,384,16,28]")
    _require(torch.isfinite(features).all(),"nonfinite_features","Nonfinite observed UVE features")
    _require(not isinstance(frame_scene_ids,(str,bytes)) and len(frame_scene_ids)==4,"history_length","Four explicit scene identities are required")
    scenes=tuple(_name(s,"scene_id") for s in frame_scene_ids)
    _require(len(set(scenes))==1,"scene_boundary","History cannot cross a scene boundary")
    _require(not isinstance(reset_reasons,(str,bytes)) and len(reset_reasons)==4,"history_length","Four encoder reset records are required")
    resets=tuple(reset_reasons)
    _require(all(r in RESET_REASONS for r in resets),"reset_provenance","Unknown encoder reset reason")
    _require(all(r is None for r in resets[1:]),"encoder_discontinuity","History crosses an encoder reset; collect four valid new frames")
    times=_vector(history_timestamp_s,"history_timestamp_s",timestamps=True)
    can_times=_vector(history_speed_timestamp_s,"history_speed_timestamp_s",timestamps=True)
    speeds=_vector(history_speed_mps,"history_speed_mps")
    _require(not isinstance(cutoff_timestamp_s,bool) and math.isfinite(float(cutoff_timestamp_s)),"cutoff","Finite observed cutoff required")
    cutoff=float(cutoff_timestamp_s);gaps=torch.diff(times)
    _require(torch.all(gaps>0),"nonmonotonic_exposure","Exposure timestamps must strictly increase")
    _require(torch.all(gaps<=max_gap_s+1e-7),"history_gap","History crosses the encoder's maximum allowed gap")
    _require(torch.all(times<=cutoff+TOLERANCE_S) and abs(float(times[-1])-cutoff)<=TOLERANCE_S,
        "future_observation","History must end at the observed prediction cutoff")
    _require(torch.all(torch.diff(can_times)>=0),"nonmonotonic_can","Associated CAN timestamps cannot reverse")
    age=times-can_times
    _require(torch.all(age>=-TOLERANCE_S),"future_can","CAN must have been acquired by its associated image")
    _require(torch.all(age<=max_can_age_s+TOLERANCE_S),"stale_can","CAN exceeds the declared age limit")
    _require(torch.all((speeds>=0)&(speeds<=70)),"can_speed","Current validated comma CAN range is [0,70] m/s")
    observed=features.detach()
    # Exactly the same encoded tensor supplies latest-view video and road pool.
    # Disabled autocast prevents a surrounding AMP context changing this contract.
    with torch.autocast(device_type=observed.device.type,enabled=False):
        tokens=F.adaptive_avg_pool2d(observed,(2,4)).flatten(2).transpose(1,2)
    return SharedUVEWindow(observed,observed[-1],tokens,times,times-times[-1],can_times,speeds,
        cutoff,CausalCAN(float(speeds[-1]),float(can_times[-1]),float(age[-1]),max_can_age_s),
        scenes[0],camera_id,source_id,resets,identities,source_kind)


def from_cached_observations(sample: Mapping[str, Any], *, encoder_signature, camera_id: str):
    """Allowlist reader for the existing, externally verified video cache.

    Cache encodes every window with a manual reset and one route identity. The
    route identity is manifest provenance, not newly inferred from its images.
    Future rgb/target_latents/trajectories and initial VAE latent are never read.
    """
    resets=tuple(sample["uve_reset_reasons"])
    _require(resets==("manual_reset",None,None,None),"cache_reset_provenance","Offline windows require their original manual-reset history")
    return shared_uve_window(sample["uve_features"],history_timestamp_s=sample["history_timestamp_s"],
        history_speed_timestamp_s=sample["history_speed_timestamp_s"],history_speed_mps=sample["history_speed_mps"],
        cutoff_timestamp_s=sample["cutoff_timestamp_s"],frame_scene_ids=[sample["route"]]*4,
        camera_id=camera_id,source_id=sample["sample_id"],reset_reasons=resets,
        encoder_signature=encoder_signature,source_kind="verified_offline_window_route_metadata")


def from_stream_observations(outputs: Sequence[Mapping[str, Any]], *, history_speed_timestamp_s,
                             history_speed_mps, cutoff_timestamp_s, encoder_signature,
                             camera_id: str, source_id: str):
    """Accept four existing StreamingDepthPro2UVE.step outputs; never call step.

    Camera identity is supplied by the owner of that one-camera stream because
    upstream step outputs do not themselves contain a camera_id.
    """
    _require(len(outputs)==4,"history_length","Collect four valid encoded observations before sharing")
    features=[o["features"] for o in outputs]
    _require(all(isinstance(f,Tensor) and tuple(f.shape)==(384,16,28) and f.dtype==torch.float32 for f in features),
        "feature_shape","Each encoded output must keep FP32 [384,16,28]")
    _require(len({f.device for f in features})==1,"feature_device","One camera stream cannot mix feature devices")
    _require(all(tuple(o["image_hw"])==IMAGE_HW for o in outputs),"image_shape","Expected current256x448 stream")
    focals=[float(o["focal_px"]) for o in outputs]
    _require(all(math.isfinite(f) and f>0 for f in focals) and all(math.isclose(f,focals[0],rel_tol=1e-7,abs_tol=1e-7) for f in focals),
        "calibration_change","A shared history cannot cross focal calibration changes")
    return shared_uve_window(torch.stack([f.detach() for f in features]),
        history_timestamp_s=[o["timestamp_s"] for o in outputs],
        history_speed_timestamp_s=history_speed_timestamp_s,history_speed_mps=history_speed_mps,
        cutoff_timestamp_s=cutoff_timestamp_s,frame_scene_ids=[o["scene_id"] for o in outputs],
        camera_id=camera_id,source_id=source_id,reset_reasons=[o["reset_reason"] for o in outputs],
        encoder_signature=encoder_signature,source_kind="four_existing_stream_outputs")
