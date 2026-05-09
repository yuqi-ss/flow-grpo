"""HY-Motion sampling loop with log-probability + KL collection.

This module mirrors ``flow_grpo.diffusers_patch.wan_pipeline_with_logprob``
but operates on a ``MotionFlowMatching`` instance from the hy_motion
project, which exposes a custom ``motion_transformer`` rather than a
diffusers pipeline.

The sampling protocol follows Flow-GRPO (Liu et al. 2025) with the
Brownian-bridge SDE step defined in
``hymotion_sde_with_logprob.hymotion_sde_step_with_logprob``.

Outputs match Flow-GRPO conventions::

    motion_latents:  (B, L, D)              -- final, normalized latent
    all_latents:     list of (B, L, D), len = num_inference_steps + 1
    all_log_probs:   list of (B,),  len = num_inference_steps
    all_kl:          list of (B,),  len = num_inference_steps  (zeros if kl_reward<=0)
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from .hymotion_sde_with_logprob import hymotion_sde_step_with_logprob


def _expand_for_cfg(
    vtxt: torch.Tensor,
    ctxt: torch.Tensor,
    ctxt_mask: torch.Tensor,
    x_mask: torch.Tensor,
    pipeline,
    enable_ctxt_null_feat: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack [uncond; cond] along batch dim, mirroring MotionFlowMatching.generate()."""
    silent_vtxt = pipeline.null_vtxt_feat.expand_as(vtxt).to(vtxt.dtype)
    if enable_ctxt_null_feat:
        silent_ctxt = pipeline.null_ctxt_input.expand_as(ctxt).to(ctxt.dtype)
    else:
        silent_ctxt = ctxt
    vtxt_cfg = torch.cat([silent_vtxt, vtxt], dim=0)
    ctxt_cfg = torch.cat([silent_ctxt, ctxt], dim=0)
    ctxt_mask_cfg = torch.cat([ctxt_mask, ctxt_mask], dim=0)
    x_mask_cfg = torch.cat([x_mask, x_mask], dim=0)
    return vtxt_cfg, ctxt_cfg, ctxt_mask_cfg, x_mask_cfg


def _model_forward(
    transformer,
    *,
    x: torch.Tensor,
    vtxt_input: torch.Tensor,
    ctxt_input: torch.Tensor,
    x_mask_temporal: torch.Tensor,
    ctxt_mask_temporal: torch.Tensor,
    timestep: torch.Tensor,
    do_cfg: bool,
    guidance_scale: float,
) -> torch.Tensor:
    """One transformer pass (with optional CFG); returns velocity."""
    if do_cfg:
        x_in = torch.cat([x, x], dim=0)
        t_in = timestep.repeat(2)
    else:
        x_in = x
        t_in = timestep

    velocity = transformer(
        x=x_in,
        ctxt_input=ctxt_input,
        vtxt_input=vtxt_input,
        timesteps=t_in,
        x_mask_temporal=x_mask_temporal,
        ctxt_mask_temporal=ctxt_mask_temporal,
    )
    if do_cfg:
        v_uncond, v_cond = velocity.chunk(2, dim=0)
        velocity = v_uncond + guidance_scale * (v_cond - v_uncond)
    return velocity


@torch.no_grad()
def hymotion_pipeline_with_logprob(
    pipeline,
    *,
    vtxt_input: torch.Tensor,           # (B, 1, vtxt_dim)
    ctxt_input: torch.Tensor,           # (B, Lctx, ctxt_dim)
    ctxt_mask_temporal: torch.Tensor,   # (B, Lctx) bool
    motion_length: torch.Tensor,        # (B,) long
    motion_dim: int,
    train_frames: int,
    num_inference_steps: int,
    guidance_scale: float = 1.0,
    noise_level: float = 0.0,
    determistic: bool = False,
    kl_reward: float = 0.0,
    generator: Optional[torch.Generator] = None,
    enable_ctxt_null_feat: bool = True,
) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
    """Run a Flow-GRPO style SDE sampling loop on a MotionFlowMatching model."""
    from hymotion.pipeline.motion_diffusion import length_to_mask

    transformer = pipeline.motion_transformer
    device = vtxt_input.device
    batch_size = vtxt_input.shape[0]
    x_mask_temporal = length_to_mask(motion_length, train_frames).to(device)

    do_cfg = guidance_scale > 1.0 and not determistic
    if do_cfg:
        vtxt_in, ctxt_in, ctxt_mask_in, x_mask_in = _expand_for_cfg(
            vtxt_input, ctxt_input, ctxt_mask_temporal, x_mask_temporal,
            pipeline=pipeline,
            enable_ctxt_null_feat=enable_ctxt_null_feat,
        )
    else:
        vtxt_in, ctxt_in = vtxt_input, ctxt_input
        ctxt_mask_in, x_mask_in = ctxt_mask_temporal, x_mask_temporal

    latents = torch.randn(
        batch_size, train_frames, motion_dim,
        device=device, dtype=torch.float32, generator=generator,
    )

    timesteps = torch.linspace(0.0, 1.0, num_inference_steps + 1, device=device)

    all_latents: List[torch.Tensor] = [latents]
    all_log_probs: List[torch.Tensor] = []
    all_kl: List[torch.Tensor] = []

    for i in range(num_inference_steps):
        t_lo = timesteps[i].expand(batch_size)
        t_hi = timesteps[i + 1].expand(batch_size)

        latents_curr = latents.clone()
        velocity = _model_forward(
            transformer,
            x=latents,
            vtxt_input=vtxt_in,
            ctxt_input=ctxt_in,
            x_mask_temporal=x_mask_in,
            ctxt_mask_temporal=ctxt_mask_in,
            timestep=t_lo,
            do_cfg=do_cfg,
            guidance_scale=guidance_scale,
        )

        latents, log_prob, prev_mean, std_dev_t, sqrt_dt = hymotion_sde_step_with_logprob(
            velocity,
            timestep=t_lo,
            next_timestep=t_hi,
            sample=latents,
            noise_level=noise_level,
            determistic=determistic,
            return_dt_and_std_dev_t=True,
            generator=generator,
        )
        all_latents.append(latents)
        all_log_probs.append(log_prob)

        if kl_reward > 0.0 and not determistic:
            # Reference policy = base model (LoRA disabled). Re-evaluate the
            # mean under the reference and compute the analytic KL between two
            # diagonal Gaussians sharing std_dev_t * sqrt_dt; same formula as
            # train_wan2_1.compute_log_prob's KL branch.
            with transformer.module.disable_adapter() if hasattr(transformer, "module") else transformer.disable_adapter():
                velocity_ref = _model_forward(
                    transformer,
                    x=latents_curr,
                    vtxt_input=vtxt_in,
                    ctxt_input=ctxt_in,
                    x_mask_temporal=x_mask_in,
                    ctxt_mask_temporal=ctxt_mask_in,
                    timestep=t_lo,
                    do_cfg=do_cfg,
                    guidance_scale=guidance_scale,
                )
            _, _, prev_mean_ref, _, _ = hymotion_sde_step_with_logprob(
                velocity_ref,
                timestep=t_lo,
                next_timestep=t_hi,
                sample=latents_curr,
                prev_sample=latents,
                noise_level=noise_level,
                determistic=False,
                return_dt_and_std_dev_t=True,
            )
            sigma_dt = (std_dev_t * sqrt_dt).clamp_min(1e-12)
            kl = ((prev_mean - prev_mean_ref) ** 2) / (2.0 * sigma_dt ** 2)
            kl = kl.mean(dim=tuple(range(1, kl.ndim)))
        else:
            kl = torch.zeros(batch_size, device=device)
        all_kl.append(kl)

    return latents, all_latents, all_log_probs, all_kl
