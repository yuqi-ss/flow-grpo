"""Motion-only physical-quality scorers for HY-Motion GRPO.

All scorers operate on the decoded 3D keypoint sequence
``keypoints3d: (B, L, J, 3)`` produced by
``MotionFlowMatching.decode_motion_from_latent`` so that the full
Flow-GRPO sampling loop never has to render motion -> video -> 2D
detection.

The metric definitions mirror the conventions used by the `pose_score`
sibling project under ``third_person_pipeline`` and the standard motion
quality literature:

* Jerk-based smoothness   -- ``third_person_pipeline/.../smoothness/core.py``
                             and Tevet et al., "Human Motion Diffusion Model"
                             (MDM, 2022).
* Foot skating            -- Yuan et al., "PhysDiff: Physics-Guided Human
                             Motion Diffusion Model" (2023), Eq. 4.
* Ground penetration      -- PhysDiff (2023) Section 4.2; also used in
                             Rempe et al., "HuMoR" (2021).
* Composite ``pose_score`` -- weighted sum, in the same spirit as
                              ``third_person_pipeline/.../filter/scoring.py::get_pid_pose_score``
                              (which combines smoothness, offset, valid-frame and
                              confidence sub-scores).

All raw metrics are mapped through a monotone decreasing function
``exp(-raw / scale)`` so that the final reward lives in ``[0, 1]`` and
is *larger-is-better*, as required by the GRPO advantage formulation
(Liu et al., "Flow-GRPO", arXiv:2505.05470).
"""

from __future__ import annotations

from typing import Any, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch


# Body keypoint indices used by all of the metrics below. They match the
# 22-joint SMPL/SMPLX body skeleton produced by HY-Motion's
# decode_motion_from_latent (and also the first 22 joints of the SMPLX
# joint table used in third_person_pipeline).
_BODY_NUM_JOINTS = 22
_LEFT_ANKLE = 7
_RIGHT_ANKLE = 8
_LEFT_FOOT = 10
_RIGHT_FOOT = 11
_FOOT_JOINTS: Tuple[int, ...] = (_LEFT_ANKLE, _RIGHT_ANKLE, _LEFT_FOOT, _RIGHT_FOOT)


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _resolve_motion_lengths(
    metadata: Any,
    fallback_len: int,
    batch_size: int,
) -> List[int]:
    if isinstance(metadata, dict):
        ml = metadata.get("motion_lengths")
    else:
        ml = [m.get("motion_length") if isinstance(m, dict) else None for m in metadata]
    if ml is None or any(v is None for v in ml):
        return [fallback_len] * batch_size
    return [int(v) for v in ml]


# ---------------------------------------------------------------------------
# Smoothness  (jerk).  Same formula as pose_score/smoothness/core.py.
# ---------------------------------------------------------------------------
def _per_sample_jerk(body_keypoints3d: np.ndarray, motion_len: int) -> float:
    valid = max(4, min(int(motion_len), body_keypoints3d.shape[0]))
    seq = body_keypoints3d[:valid]                                 # (T, J, 3)
    vel = seq[1:] - seq[:-1]
    acc = vel[1:] - vel[:-1]
    jerk = acc[1:] - acc[:-1]                                       # (T-3, J, 3)
    return float(np.mean(np.sum(np.abs(jerk), axis=-1)))


class MotionSmoothnessScorer:
    """Reward = exp(-jerk / scale).  Range [0, 1]."""

    def __init__(self, scale: float = 5e-2) -> None:
        self.scale = float(scale)

    def __call__(
        self,
        keypoints3d: torch.Tensor,
        motion_lengths: Iterable[int],
    ) -> List[float]:
        kp = _to_numpy(keypoints3d)[:, :, :_BODY_NUM_JOINTS, :]
        out: List[float] = []
        for i, mlen in enumerate(motion_lengths):
            jerk = _per_sample_jerk(kp[i], int(mlen))
            out.append(float(np.exp(-jerk / self.scale)))
        return out


# ---------------------------------------------------------------------------
# Foot skating.  PhysDiff (Yuan 2023) Eq. 4 computes the average
# horizontal foot velocity over frames where the foot is in contact with
# the ground (foot height < contact_height_threshold).
# ---------------------------------------------------------------------------
def _per_sample_foot_skate(body_keypoints3d: np.ndarray, motion_len: int,
                           contact_h: float, fps: float) -> float:
    valid = max(2, min(int(motion_len), body_keypoints3d.shape[0]))
    feet = body_keypoints3d[:valid, _FOOT_JOINTS, :]                # (T, 4, 3)
    horiz = np.stack([feet[..., 0], feet[..., 2]], axis=-1)         # (T, 4, 2)
    vel_xz = (horiz[1:] - horiz[:-1]) * fps                          # m/s
    speed = np.linalg.norm(vel_xz, axis=-1)                          # (T-1, 4)
    # Contact based on height in the next frame (consistent with PhysDiff).
    in_contact = feet[1:, :, 1] < float(contact_h)                   # (T-1, 4)
    if not in_contact.any():
        return 0.0
    return float(speed[in_contact].mean())


class FootSkatingScorer:
    """Reward = exp(-skate / scale).  Range [0, 1]."""

    def __init__(self, scale: float = 0.5, contact_h: float = 0.05,
                 fps: float = 30.0) -> None:
        self.scale = float(scale)
        self.contact_h = float(contact_h)
        self.fps = float(fps)

    def __call__(
        self,
        keypoints3d: torch.Tensor,
        motion_lengths: Iterable[int],
    ) -> List[float]:
        kp = _to_numpy(keypoints3d)[:, :, :_BODY_NUM_JOINTS, :]
        out: List[float] = []
        for i, mlen in enumerate(motion_lengths):
            sk = _per_sample_foot_skate(kp[i], int(mlen), self.contact_h, self.fps)
            out.append(float(np.exp(-sk / self.scale)))
        return out


# ---------------------------------------------------------------------------
# Ground penetration.  PhysDiff Section 4.2 / HuMoR (Rempe 2021).
# Penalises any joint with y < 0 (ground at y=0).
# ---------------------------------------------------------------------------
def _per_sample_ground_pen(body_keypoints3d: np.ndarray, motion_len: int) -> float:
    valid = max(1, min(int(motion_len), body_keypoints3d.shape[0]))
    y = body_keypoints3d[:valid, :, 1]                              # (T, J)
    pen = np.clip(-y, a_min=0.0, a_max=None)
    return float(pen.max())


class GroundPenetrationScorer:
    """Reward = exp(-penetration / scale).  Range [0, 1]."""

    def __init__(self, scale: float = 0.10) -> None:
        self.scale = float(scale)

    def __call__(
        self,
        keypoints3d: torch.Tensor,
        motion_lengths: Iterable[int],
    ) -> List[float]:
        kp = _to_numpy(keypoints3d)[:, :, :_BODY_NUM_JOINTS, :]
        out: List[float] = []
        for i, mlen in enumerate(motion_lengths):
            p = _per_sample_ground_pen(kp[i], int(mlen))
            out.append(float(np.exp(-p / self.scale)))
        return out


# ---------------------------------------------------------------------------
# Composite "pose_score" (weighted average of the three sub-scores).
# Mirrors the spirit of third_person_pipeline/.../filter/scoring.py.
# ---------------------------------------------------------------------------
class PoseScoreScorer:
    """Composite reward in [0, 1].

    Default weights match the smoothness-dominant style of the upstream
    ``filter/scoring.py`` (smoothness 0.5, foot skate 0.3, ground 0.2);
    callers can override via ``weights``.
    """

    DEFAULT_WEIGHTS = {
        "smoothness": 0.5,
        "foot_skate": 0.3,
        "ground_pen": 0.2,
    }

    def __init__(
        self,
        weights: Optional[dict] = None,
        smoothness_kwargs: Optional[dict] = None,
        foot_skate_kwargs: Optional[dict] = None,
        ground_pen_kwargs: Optional[dict] = None,
    ) -> None:
        self.weights = dict(self.DEFAULT_WEIGHTS)
        if weights:
            self.weights.update({k: float(v) for k, v in weights.items()})
        self._smooth = MotionSmoothnessScorer(**(smoothness_kwargs or {}))
        self._foot = FootSkatingScorer(**(foot_skate_kwargs or {}))
        self._ground = GroundPenetrationScorer(**(ground_pen_kwargs or {}))

    def __call__(
        self,
        keypoints3d: torch.Tensor,
        motion_lengths: Sequence[int],
    ) -> Tuple[List[float], dict]:
        s = np.asarray(self._smooth(keypoints3d, motion_lengths), dtype=np.float32)
        f = np.asarray(self._foot(keypoints3d, motion_lengths), dtype=np.float32)
        g = np.asarray(self._ground(keypoints3d, motion_lengths), dtype=np.float32)
        w = self.weights
        total = w["smoothness"] * s + w["foot_skate"] * f + w["ground_pen"] * g
        meta = {"smoothness": s, "foot_skate": f, "ground_pen": g}
        return total.tolist(), meta
