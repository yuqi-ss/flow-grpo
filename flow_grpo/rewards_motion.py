"""Reward registry dedicated to the HY-Motion GRPO pipeline.

Kept separate from ``flow_grpo.rewards`` (which targets image / video /
OCR rewards) so that the upstream file stays untouched.

Public API mirrors ``flow_grpo.rewards.multi_score`` exactly so the
training script can swap registries with a single import change:

    from flow_grpo.rewards_motion import multi_score
    reward_fn = multi_score(device, config.reward_fn)
    score_details, _ = reward_fn(keypoints3d, prompts, metadata)

Inputs accepted by every reward in this module:
    keypoints3d : torch.Tensor or np.ndarray of shape (B, L, J, 3)
                  Output of MotionFlowMatching.decode_motion_from_latent.
    prompts     : list[str]   (kept for API parity, not used).
    metadata    : list[dict] | dict
                  Per-sample dict with key ``motion_length`` (int).
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np


def _resolve_motion_lengths(metadata: Any, fallback_len: int, batch_size: int) -> List[int]:
    if isinstance(metadata, dict):
        ml = metadata.get("motion_lengths")
    elif metadata is not None:
        ml = [m.get("motion_length") if isinstance(m, dict) else None for m in metadata]
    else:
        ml = None
    if ml is None or any(v is None for v in ml):
        return [fallback_len] * batch_size
    return [int(v) for v in ml]


def motion_smoothness_score():
    """Jerk-based smoothness; same formula as
    ``third_person_pipeline/pose_score/.../smoothness/core.py``."""
    from flow_grpo.motion_scorer import MotionSmoothnessScorer

    scorer = MotionSmoothnessScorer()

    def _fn(keypoints3d, prompts, metadata):
        del prompts
        lens = _resolve_motion_lengths(metadata, keypoints3d.shape[1], keypoints3d.shape[0])
        return np.asarray(scorer(keypoints3d, lens), dtype=np.float32), {}

    return _fn


def motion_foot_skate_score():
    """Foot-skating reward (PhysDiff Eq. 4)."""
    from flow_grpo.motion_scorer import FootSkatingScorer

    scorer = FootSkatingScorer()

    def _fn(keypoints3d, prompts, metadata):
        del prompts
        lens = _resolve_motion_lengths(metadata, keypoints3d.shape[1], keypoints3d.shape[0])
        return np.asarray(scorer(keypoints3d, lens), dtype=np.float32), {}

    return _fn


def motion_ground_penetration_score():
    """Ground-penetration reward (PhysDiff §4.2 / HuMoR)."""
    from flow_grpo.motion_scorer import GroundPenetrationScorer

    scorer = GroundPenetrationScorer()

    def _fn(keypoints3d, prompts, metadata):
        del prompts
        lens = _resolve_motion_lengths(metadata, keypoints3d.shape[1], keypoints3d.shape[0])
        return np.asarray(scorer(keypoints3d, lens), dtype=np.float32), {}

    return _fn


def motion_pose_score():
    """Composite physical-quality reward (smoothness + foot_skate + ground_pen).

    Conceptually mirrors ``third_person_pipeline/.../filter/scoring.py``
    but uses pure 3D-keypoint metrics so that no DWPose / bbox / video
    rendering is needed in the GRPO inner loop.
    """
    from flow_grpo.motion_scorer import PoseScoreScorer

    scorer = PoseScoreScorer()

    def _fn(keypoints3d, prompts, metadata):
        del prompts
        lens = _resolve_motion_lengths(metadata, keypoints3d.shape[1], keypoints3d.shape[0])
        scores, _meta = scorer(keypoints3d, lens)
        return np.asarray(scores, dtype=np.float32), {}

    return _fn


def multi_score(device, score_dict: Dict[str, float]):
    """API-compatible with ``flow_grpo.rewards.multi_score``.

    ``device`` is unused (all motion rewards are CPU-only) but kept for
    signature parity with the upstream registry.
    """
    del device

    score_functions = {
        "motion_smoothness": motion_smoothness_score,
        "motion_foot_skate": motion_foot_skate_score,
        "motion_ground_pen": motion_ground_penetration_score,
        "motion_pose_score": motion_pose_score,
    }

    score_fns = {name: score_functions[name]() for name in score_dict.keys()}

    def _fn(keypoints3d, prompts, metadata, ref_images=None, only_strict=True):
        del ref_images, only_strict
        total = None
        details: Dict[str, Any] = {}
        for name, weight in score_dict.items():
            scores, _ = score_fns[name](keypoints3d, prompts, metadata)
            details[name] = scores
            weighted = [float(weight) * float(s) for s in scores]
            total = weighted if total is None else [a + b for a, b in zip(total, weighted)]
        details["avg"] = total
        return details, {}

    return _fn
