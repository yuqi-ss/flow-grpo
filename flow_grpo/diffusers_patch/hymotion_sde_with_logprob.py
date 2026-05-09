"""SDE step with log-probability for HY-Motion (MotionFlowMatching).

The HY-Motion flow uses the standard *stochastic interpolant* convention
(Albergo & Vanden-Eijnden, 2023; Lipman et al., 2023) with

    x_t = (1 - t) * z + t * x_data,    z ~ N(0, I),  t in [0, 1]

so that the learned velocity satisfies the ODE  dx/dt = v_theta(x_t, t)
with x_0 = noise and x_1 = data.  This is the *opposite* sign / direction
convention to the diffusers FlowMatchEulerDiscreteScheduler used by SD3 /
Flux / Wan, where sigma decreases monotonically and dt < 0.

Following Flow-GRPO (Liu et al., arXiv:2505.05470 §3.2) we turn the Euler
update into a stochastic policy by adding Gaussian noise of std  sigma_t,

    mu_{t+dt} = x_t + v_theta(x_t, t) * dt
    x_{t+dt}  = mu_{t+dt} + sigma_t * sqrt(dt) * eps,    eps ~ N(0, I)

We use a Brownian-bridge style sigma schedule that vanishes at both ends,
matching the SFT bridge in train_sft_diffusers_yuqi.py (`flow_sigma`):

    sigma_t = noise_level * sqrt( t * (1 - t) )

so that with noise_level=0 (or in deterministic mode) the step reduces to
the original deterministic Euler ODE used by ``MotionFlowMatching.generate``.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
from diffusers.utils.torch_utils import randn_tensor


def _sigma_t(
    timestep: torch.Tensor,
    noise_level: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Brownian-bridge std at integration time t in [0, 1]."""
    t = timestep.clamp(min=eps, max=1.0 - eps)
    return noise_level * torch.sqrt(t * (1.0 - t))


def hymotion_sde_step_with_logprob(
    model_output: torch.Tensor,
    timestep: torch.Tensor,
    next_timestep: torch.Tensor,
    sample: torch.Tensor,
    *,
    noise_level: float = 0.0,
    prev_sample: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    determistic: bool = False,
    return_dt_and_std_dev_t: bool = False,
) -> Union[
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """One SDE Euler step under the HY-Motion flow + Brownian-bridge noise.

    Args:
        model_output:  predicted velocity v_theta(x_t, t), shape ``(B, L, D)``.
        timestep:      current t in [0, 1], shape ``(B,)`` (or scalar).
        next_timestep: t + dt in [0, 1], same shape as ``timestep``.
        sample:        x_t, shape ``(B, L, D)``.
        noise_level:   coefficient in the Brownian-bridge std.
        prev_sample:   if given, evaluate log p(prev_sample | sample) under
                       the current model rather than re-sampling. Used by the
                       training-time recomputation of log_prob.
        determistic:   collapse to plain Euler ODE (used at evaluation).
        return_dt_and_std_dev_t: also return ``(std_dev_t, sqrt_dt)`` so that
                       the caller can build KL terms identical to Flow-GRPO.

    Returns:
        Tuple consistent with ``flow_grpo.diffusers_patch.wan_pipeline_with_logprob.sde_step_with_logprob``:
        ``(prev_sample, log_prob, prev_sample_mean, std_dev_t * sqrt_dt)``;
        when ``return_dt_and_std_dev_t`` is set, returns
        ``(prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_dt)``.
    """
    # All math in fp32 to keep log_prob errors small (see Flow-GRPO FAQ).
    model_output = model_output.float()
    sample = sample.float()
    if prev_sample is not None:
        prev_sample = prev_sample.float()

    # Make sure t / t_next broadcast over (B, L, D).
    while timestep.ndim < sample.ndim:
        timestep = timestep.unsqueeze(-1)
    while next_timestep.ndim < sample.ndim:
        next_timestep = next_timestep.unsqueeze(-1)
    dt = (next_timestep - timestep).to(sample.dtype)

    prev_sample_mean = sample + dt * model_output
    std_dev_t = _sigma_t(timestep.squeeze(), noise_level=noise_level).to(sample.dtype)
    while std_dev_t.ndim < sample.ndim:
        std_dev_t = std_dev_t.unsqueeze(-1)
    sqrt_dt = torch.sqrt(dt.clamp_min(0.0))

    if prev_sample is not None and generator is not None:
        raise ValueError(
            "Cannot pass both `generator` and `prev_sample`; provide at most one."
        )

    if prev_sample is None:
        if determistic or noise_level <= 0.0:
            prev_sample = prev_sample_mean
        else:
            variance_noise = randn_tensor(
                model_output.shape,
                generator=generator,
                device=model_output.device,
                dtype=model_output.dtype,
            )
            prev_sample = prev_sample_mean + std_dev_t * sqrt_dt * variance_noise

    # log p(prev | curr) under N(mean, (std_dev_t * sqrt_dt)^2 * I)
    if determistic or noise_level <= 0.0:
        # Degenerate Gaussian -> log_prob is not defined; return zeros so the
        # caller can still build a ratio (which will collapse to 1 anyway when
        # `determistic=True` is used only for evaluation).
        log_prob = torch.zeros(prev_sample.shape[0], device=prev_sample.device)
    else:
        sigma_dt = (std_dev_t * sqrt_dt).clamp_min(1e-12)
        log_prob = (
            -((prev_sample.detach() - prev_sample_mean) ** 2) / (2.0 * sigma_dt ** 2)
            - torch.log(sigma_dt)
            - 0.5 * math.log(2.0 * math.pi)
        )
        # Average across all non-batch dims to match Flow-GRPO convention.
        log_prob = log_prob.mean(dim=tuple(range(1, log_prob.ndim)))

    if return_dt_and_std_dev_t:
        return prev_sample, log_prob, prev_sample_mean, std_dev_t, sqrt_dt
    return prev_sample, log_prob, prev_sample_mean, std_dev_t * sqrt_dt
