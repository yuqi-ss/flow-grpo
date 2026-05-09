"""Flow-GRPO training entry point for HY-Motion (MotionFlowMatching).

This script is structured after ``scripts/train_wan2_1.py``; the only
modifications are the four hy_motion-specific points:

    * model loading (custom MotionFlowMatching pipeline + Qwen3 text encoder)
    * text encoding  (vtxt + ctxt + ctxt_mask, *not* a single embeds tensor)
    * SDE sampling   (hymotion_pipeline_with_logprob, t in [0,1])
    * reward input   (decoded keypoints3d instead of pixel video)

All other plumbing (DistributedKRepeatSampler, PerPromptStatTracker, EMA,
PPO clipping, checkpointing) is identical to Flow-GRPO so the same set of
hyper-parameters in ``config/grpo.py`` continues to apply.
"""

from __future__ import annotations

import contextlib
import datetime
import json
import os
import random
import sys
import tempfile
import time
from collections import defaultdict
from concurrent import futures
from functools import partial
from pathlib import Path

import numpy as np
import torch
import tqdm
import wandb
from absl import app, flags
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from ml_collections import config_flags
from peft import LoraConfig, PeftModel, get_peft_model
from torch.utils.data import DataLoader, Dataset, Sampler

import flow_grpo.rewards_motion
from flow_grpo.diffusers_patch.hymotion_pipeline_with_logprob import (
    hymotion_pipeline_with_logprob,
)
from flow_grpo.diffusers_patch.hymotion_sde_with_logprob import (
    hymotion_sde_step_with_logprob,
)
from flow_grpo.ema import EMAModuleWrapper
from flow_grpo.stat_tracking import PerPromptStatTracker

tqdm = partial(tqdm.tqdm, dynamic_ncols=True)

FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", "config/base.py", "Training configuration.")

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# hy_motion package wiring (the project ships as a namespace package and the
# YAML configs reference it under the alias ``hymotion``; mirror what
# scripts/train/train_sft_diffusers_yuqi.sh does).
# ---------------------------------------------------------------------------
def _bootstrap_hymotion(repo_root: str) -> None:
    parent = str(Path(repo_root).resolve().parent)
    repo = str(Path(repo_root).resolve())
    for p in (parent, repo):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import hy_motion as _hy_motion  # type: ignore  # namespace package
        sys.modules.setdefault("hymotion", _hy_motion)
    except ImportError:
        # Fallback: create an alias so ``hymotion.pipeline.*`` resolves to
        # the sibling package modules under repo_root.
        import importlib

        for sub in ("pipeline", "network", "utils"):
            mod_name = f"hymotion.{sub}"
            if mod_name not in sys.modules:
                try:
                    sys.modules[mod_name] = importlib.import_module(sub)
                except ImportError:
                    pass


# ---------------------------------------------------------------------------
# Dataset / sampler (identical to train_wan2_1.py)
# ---------------------------------------------------------------------------
class TextPromptDataset(Dataset):
    def __init__(self, dataset_dir: str, split: str = "train") -> None:
        self.file_path = os.path.join(dataset_dir, f"{split}.txt")
        with open(self.file_path, "r", encoding="utf-8") as f:
            self.prompts = [line.strip() for line in f if line.strip()]

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int):
        return {"prompt": self.prompts[idx], "metadata": {}}

    @staticmethod
    def collate_fn(examples):
        prompts = [example["prompt"] for example in examples]
        metadatas = [example["metadata"] for example in examples]
        return prompts, metadatas


class DistributedKRepeatSampler(Sampler):
    def __init__(self, dataset, batch_size, k, num_replicas, rank, seed=0):
        self.dataset = dataset
        self.batch_size = batch_size
        self.k = k
        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.total_samples = num_replicas * batch_size
        assert self.total_samples % self.k == 0, (
            f"k can not div n*b, k{k}-num_replicas{num_replicas}-batch_size{batch_size}"
        )
        self.m = self.total_samples // self.k
        self.epoch = 0

    def __iter__(self):
        while True:
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g)[: self.m].tolist()
            repeated = [idx for idx in indices for _ in range(self.k)]
            shuffled = torch.randperm(len(repeated), generator=g).tolist()
            shuffled_samples = [repeated[i] for i in shuffled]
            per_card = [
                shuffled_samples[i * self.batch_size : (i + 1) * self.batch_size]
                for i in range(self.num_replicas)
            ]
            yield per_card[self.rank]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)


# ---------------------------------------------------------------------------
# HY-Motion specific helpers
# ---------------------------------------------------------------------------
def build_pipeline(config, device, mixed_dtype: torch.dtype):
    from hymotion.utils.loaders import load_object, read_yaml

    cfg = read_yaml(config.hymotion_model_config)
    pipeline = load_object(
        cfg["train_pipeline"],
        cfg["train_pipeline_args"],
        network_module=cfg["network_module"],
        network_module_args=cfg["network_module_args"],
    )

    # Load pretrained checkpoint (state dict from SFT).
    ckpt_path = config.pretrained.model
    if ckpt_path and os.path.isfile(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt))
        # Align mean/std buffer shapes if the ckpt has per-dim stats.
        for key in ("mean", "std"):
            cur = getattr(pipeline, key, None)
            new = state.get(key, None)
            if torch.is_tensor(cur) and torch.is_tensor(new) and cur.shape != new.shape:
                pipeline.register_buffer(key, torch.empty_like(new), persistent=True)
        missing, unexpected = pipeline.load_state_dict(state, strict=False)
        if missing or unexpected:
            logger.warning(
                f"[hy_motion] load ckpt missing={len(missing)} unexpected={len(unexpected)}"
            )
    else:
        logger.warning(
            f"[hy_motion] pretrained_ckpt does not exist: {ckpt_path!r} -- training from scratch"
        )

    # Load motion-norm stats (Mean.npy / Std.npy) if present and shape matches.
    stats_dir = config.hymotion_stats_dir
    if stats_dir and os.path.isdir(stats_dir):
        mean = torch.from_numpy(np.load(os.path.join(stats_dir, "Mean.npy"))).float()
        std = torch.from_numpy(np.load(os.path.join(stats_dir, "Std.npy"))).float()
        pipeline.register_buffer("mean", mean.to(device), persistent=True)
        pipeline.register_buffer("std", std.to(device), persistent=True)

    pipeline.to(device)

    # Build text encoder (Qwen3 + CLIP). Heavy; kept frozen at all times.
    pipeline.load_in_demo(ckpt_path or "", build_text_encoder=True, allow_empty_ckpt=True)
    pipeline.text_encoder.to(device)
    pipeline.text_encoder.requires_grad_(False)

    pipeline.eval()
    pipeline.motion_transformer.train()
    pipeline.motion_transformer.requires_grad_(not config.use_lora)
    return pipeline


def encode_prompts(pipeline, prompts, max_text_len: int, device):
    """Run pipeline.encode_text and crop ctxt to ``max_text_len``."""
    out = pipeline.encode_text({"text": list(prompts)})
    vtxt = out["text_vec_raw"].to(device)
    ctxt = out["text_ctxt_raw"].to(device)
    ctxt_len = out["text_ctxt_raw_length"].to(device)
    if ctxt.shape[1] > max_text_len:
        ctxt = ctxt[:, :max_text_len].contiguous()
        ctxt_len = ctxt_len.clamp(max=max_text_len)

    if vtxt.ndim == 2:
        vtxt = vtxt.unsqueeze(1)
    return vtxt.float(), ctxt.float(), ctxt_len.long()


def length_to_mask_local(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    if lengths.ndim == 1:
        lengths = lengths.unsqueeze(1)
    mask = torch.arange(max_len, device=lengths.device).expand(len(lengths), max_len) < lengths
    return mask


# ---------------------------------------------------------------------------
# Per-step log-prob recomputation (used during training)
# ---------------------------------------------------------------------------
def compute_log_prob(transformer, sample, j, *, vtxt, ctxt, ctxt_mask, x_mask,
                     timesteps_grid, noise_level, do_cfg, guidance_scale,
                     null_vtxt=None, null_ctxt=None):
    if do_cfg:
        vtxt_in = torch.cat([null_vtxt.expand_as(vtxt), vtxt], dim=0)
        ctxt_in = torch.cat([null_ctxt.expand_as(ctxt), ctxt], dim=0)
        ctxt_mask_in = torch.cat([ctxt_mask, ctxt_mask], dim=0)
        x_mask_in = torch.cat([x_mask, x_mask], dim=0)
        x_in = torch.cat([sample["latents"][:, j], sample["latents"][:, j]], dim=0)
        t_in = sample["timesteps"][:, j].repeat(2)
    else:
        vtxt_in, ctxt_in = vtxt, ctxt
        ctxt_mask_in, x_mask_in = ctxt_mask, x_mask
        x_in = sample["latents"][:, j]
        t_in = sample["timesteps"][:, j]

    velocity = transformer(
        x=x_in,
        ctxt_input=ctxt_in,
        vtxt_input=vtxt_in,
        timesteps=t_in,
        x_mask_temporal=x_mask_in,
        ctxt_mask_temporal=ctxt_mask_in,
    )
    if do_cfg:
        v_uncond, v_cond = velocity.chunk(2, dim=0)
        velocity = v_uncond + guidance_scale * (v_cond - v_uncond)

    t_lo = sample["timesteps"][:, j]
    t_hi = sample["next_timesteps"][:, j]
    return hymotion_sde_step_with_logprob(
        velocity,
        timestep=t_lo,
        next_timestep=t_hi,
        sample=sample["latents"][:, j],
        prev_sample=sample["next_latents"][:, j],
        noise_level=noise_level,
        determistic=False,
        return_dt_and_std_dev_t=True,
    )


# ---------------------------------------------------------------------------
# Eval / save helpers
# ---------------------------------------------------------------------------
def unwrap_model(model, accelerator):
    from diffusers.utils.torch_utils import is_compiled_module

    model = accelerator.unwrap_model(model)
    return model._orig_mod if is_compiled_module(model) else model


def save_ckpt(save_dir, transformer, global_step, accelerator, ema, params, config):
    save_root = os.path.join(save_dir, "checkpoints", f"checkpoint-{global_step}")
    save_root_lora = os.path.join(save_root, "lora")
    os.makedirs(save_root_lora, exist_ok=True)
    if accelerator.is_main_process:
        if config.train.ema:
            ema.copy_ema_to(params, store_temp=True)
        unwrap_model(transformer, accelerator).save_pretrained(save_root_lora)
        if config.train.ema:
            ema.copy_temp_to(params)


@torch.no_grad()
def evaluate(pipeline, test_dataloader, config, accelerator, global_step,
             reward_fn, executor, ema, params):
    if config.train.ema:
        ema.copy_ema_to(params, store_temp=True)

    all_rewards = defaultdict(list)
    for prompts, metadatas in tqdm(
        test_dataloader,
        desc="Eval",
        disable=not accelerator.is_local_main_process,
    ):
        vtxt, ctxt, ctxt_len = encode_prompts(
            pipeline, prompts, config.hymotion_max_text_len, accelerator.device
        )
        ctxt_mask = length_to_mask_local(ctxt_len, ctxt.shape[1])
        motion_length = torch.full(
            (len(prompts),), config.hymotion_motion_length,
            dtype=torch.long, device=accelerator.device,
        )
        latents, _, _, _ = hymotion_pipeline_with_logprob(
            pipeline,
            vtxt_input=vtxt, ctxt_input=ctxt, ctxt_mask_temporal=ctxt_mask,
            motion_length=motion_length,
            motion_dim=config.hymotion_motion_dim,
            train_frames=config.hymotion_train_frames,
            num_inference_steps=config.sample.eval_num_steps,
            guidance_scale=config.sample.eval_guidance_scale,
            noise_level=0.0,
            determistic=True,
            kl_reward=0.0,
            enable_ctxt_null_feat=getattr(pipeline, "enable_ctxt_null_feat", True),
        )
        decoded = pipeline.decode_motion_from_latent(latents, should_apply_smooothing=False)
        keypoints3d = decoded["keypoints3d"]
        meta = {"motion_lengths": motion_length.cpu().tolist()}
        score_details, _ = reward_fn(keypoints3d, prompts, meta)
        for k, v in score_details.items():
            all_rewards[k].append(np.asarray(v))

    if config.train.ema:
        ema.copy_temp_to(params)
    if accelerator.is_main_process:
        merged = {k: np.concatenate(v) for k, v in all_rewards.items()}
        accelerator.log({f"eval/reward_{k}": float(v.mean()) for k, v in merged.items()},
                        step=global_step)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(_):
    config = FLAGS.config

    _bootstrap_hymotion(config.hymotion_repo_root)

    unique_id = datetime.datetime.now().strftime("%Y.%m.%d_%H.%M.%S")
    config.run_name = (config.run_name + "_" + unique_id) if config.run_name else unique_id

    num_train_timesteps = int(config.sample.num_steps * config.train.timestep_fraction)
    train_timesteps = list(range(num_train_timesteps))
    gradient_accumulation_steps = config.train.gradient_accumulation_steps * num_train_timesteps

    accelerator_config = ProjectConfiguration(
        project_dir=os.path.join(config.logdir, config.run_name),
        automatic_checkpoint_naming=True,
        total_limit=config.num_checkpoint_limit,
    )
    accelerator = Accelerator(
        log_with="wandb",
        mixed_precision=config.mixed_precision,
        project_config=accelerator_config,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )
    if accelerator.is_main_process:
        wandb_project = os.environ.get("WANDB_PROJECT", "hymotion_flow_grpo")
        wandb_run_name = os.environ.get("WANDB_NAME") or os.environ.get(
            "WANDB_RUN_NAME"
        ) or config.run_name
        wandb_init_kwargs = {"name": wandb_run_name}
        if os.environ.get("WANDB_ENTITY"):
            wandb_init_kwargs["entity"] = os.environ["WANDB_ENTITY"]
        accelerator.init_trackers(
            project_name=wandb_project,
            config=config.to_dict(),
            init_kwargs={"wandb": wandb_init_kwargs},
        )
    logger.info(f"\n{config}")
    set_seed(config.seed, device_specific=True)

    inference_dtype = {
        "fp16": torch.float16, "bf16": torch.bfloat16, "no": torch.float32,
    }.get(accelerator.mixed_precision, torch.float32)

    # ---------------- Build pipeline ----------------
    pipeline = build_pipeline(config, accelerator.device, inference_dtype)
    pipeline.text_encoder.to(accelerator.device, dtype=inference_dtype)

    # LoRA on motion_transformer (target the standard MMDiT projections).
    if config.use_lora:
        lora_target_modules = [
            "motion_qkv", "motion_out_proj",
            "text_qkv", "text_out_proj",
            "linear1", "linear2",
        ]
        transformer_lora_config = LoraConfig(
            r=32, lora_alpha=64, init_lora_weights="gaussian",
            target_modules=lora_target_modules,
        )
        if config.train.lora_path:
            pipeline.motion_transformer = PeftModel.from_pretrained(
                pipeline.motion_transformer, config.train.lora_path,
            )
            pipeline.motion_transformer.set_adapter("default")
        else:
            pipeline.motion_transformer = get_peft_model(
                pipeline.motion_transformer, transformer_lora_config,
            )

    transformer = pipeline.motion_transformer
    if getattr(config, "gradient_checkpointing", False) and hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()

    transformer_trainable_parameters = list(
        filter(lambda p: p.requires_grad, transformer.parameters())
    )
    ema = EMAModuleWrapper(
        transformer_trainable_parameters,
        decay=0.9, update_step_interval=8, device=accelerator.device,
    )

    if config.allow_tf32:
        torch.backends.cuda.matmul.allow_tf32 = True

    optimizer_cls = torch.optim.AdamW
    optimizer = optimizer_cls(
        transformer_trainable_parameters,
        lr=config.train.learning_rate,
        betas=(config.train.adam_beta1, config.train.adam_beta2),
        weight_decay=config.train.adam_weight_decay,
        eps=config.train.adam_epsilon,
    )

    # ---------------- Data ----------------
    train_dataset = TextPromptDataset(config.dataset, "train")
    test_dataset = TextPromptDataset(config.dataset, "test")
    train_sampler = DistributedKRepeatSampler(
        dataset=train_dataset,
        batch_size=config.sample.train_batch_size,
        k=config.sample.num_image_per_prompt,
        num_replicas=accelerator.num_processes,
        rank=accelerator.process_index,
        seed=42,
    )
    train_dataloader = DataLoader(
        train_dataset, batch_sampler=train_sampler, num_workers=1,
        collate_fn=TextPromptDataset.collate_fn,
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=config.sample.test_batch_size,
        collate_fn=TextPromptDataset.collate_fn, shuffle=False, num_workers=2,
    )

    # ---------------- Reward ----------------
    reward_fn = flow_grpo.rewards_motion.multi_score(
        accelerator.device, config.reward_fn,
    )
    eval_reward_fn = flow_grpo.rewards_motion.multi_score(
        accelerator.device, config.reward_fn,
    )

    if config.sample.num_image_per_prompt * config.sample.sample_time_per_prompt == 1:
        config.per_prompt_stat_tracking = False
    if config.per_prompt_stat_tracking:
        stat_tracker = PerPromptStatTracker(config.sample.global_std)

    autocast = contextlib.nullcontext if config.use_lora else accelerator.autocast

    transformer, optimizer, train_dataloader, test_dataloader = accelerator.prepare(
        transformer, optimizer, train_dataloader, test_dataloader,
    )
    executor = futures.ThreadPoolExecutor(max_workers=4)

    samples_per_epoch = (
        config.sample.train_batch_size
        * accelerator.num_processes
        * config.sample.num_batches_per_epoch
    )
    total_train_batch_size = (
        config.train.batch_size
        * accelerator.num_processes
        * config.train.gradient_accumulation_steps
    )
    logger.info("***** Running training *****")
    logger.info(f"  Num Epochs = {config.num_epochs}")
    logger.info(f"  Sample batch size per device = {config.sample.train_batch_size}")
    logger.info(f"  Train batch size per device = {config.train.batch_size}")
    logger.info(f"  Gradient Accumulation steps = {config.train.gradient_accumulation_steps}")
    logger.info(f"  Total samples per epoch = {samples_per_epoch}")
    logger.info(f"  Total train batch size (parallel x distributed x accum) = {total_train_batch_size}")

    if config.resume_from:
        logger.info(f"Resuming from {config.resume_from}")
        accelerator.load_state(config.resume_from)
        first_epoch = int(config.resume_from.split("_")[-1]) + 1
    else:
        first_epoch = 0
    global_step = 0
    train_iter = iter(train_dataloader)
    null_vtxt = pipeline.null_vtxt_feat.detach().float().to(accelerator.device)
    null_ctxt = pipeline.null_ctxt_input.detach().float().to(accelerator.device)

    for epoch in range(first_epoch, config.num_epochs):
        # =================== SAMPLING ===================
        transformer.eval()
        samples = []
        for i in tqdm(
            range(config.sample.num_batches_per_epoch),
            desc=f"Epoch {epoch}: sampling",
            disable=not accelerator.is_local_main_process,
        ):
            train_sampler.set_epoch(epoch * config.sample.num_batches_per_epoch + i)
            prompts, prompt_metadata = next(train_iter)

            if i == 0 and epoch % config.eval_freq == 0 and epoch > 0:
                evaluate(pipeline, test_dataloader, config, accelerator, global_step,
                         eval_reward_fn, executor, ema, transformer_trainable_parameters)
            if i == 0 and epoch % config.save_freq == 0 and epoch > 0 and accelerator.is_main_process:
                save_ckpt(config.save_dir, transformer, global_step,
                          accelerator, ema, transformer_trainable_parameters, config)
            # Same group-stabilisation hack as train_wan2_1: skip the first
            # two epochs so that PerPromptStatTracker has enough samples.
            if epoch < 2:
                continue

            vtxt, ctxt, ctxt_len = encode_prompts(
                pipeline, prompts, config.hymotion_max_text_len, accelerator.device,
            )
            ctxt_mask = length_to_mask_local(ctxt_len, ctxt.shape[1])
            motion_length = torch.full(
                (len(prompts),), config.hymotion_motion_length,
                dtype=torch.long, device=accelerator.device,
            )

            for j in range(config.sample.sample_time_per_prompt):
                with autocast():
                    latents_final, all_latents, all_log_probs, all_kl = hymotion_pipeline_with_logprob(
                        pipeline,
                        vtxt_input=vtxt, ctxt_input=ctxt, ctxt_mask_temporal=ctxt_mask,
                        motion_length=motion_length,
                        motion_dim=config.hymotion_motion_dim,
                        train_frames=config.hymotion_train_frames,
                        num_inference_steps=config.sample.num_steps,
                        guidance_scale=config.sample.guidance_scale,
                        noise_level=config.sample.noise_level,
                        determistic=False,
                        kl_reward=config.sample.kl_reward,
                        enable_ctxt_null_feat=getattr(pipeline, "enable_ctxt_null_feat", True),
                    )
                latents = torch.stack(all_latents, dim=1)              # (B, T+1, L, D)
                log_probs = torch.stack(all_log_probs, dim=1)          # (B, T)
                kls = torch.stack(all_kl, dim=1)
                kl = kls.detach()

                ts_grid = torch.linspace(0.0, 1.0, config.sample.num_steps + 1, device=accelerator.device)
                timesteps = ts_grid[:-1].repeat(len(prompts), 1)
                next_timesteps = ts_grid[1:].repeat(len(prompts), 1)

                # Reward = exp(-jerk) on decoded keypoints; needs no CFG / VAE.
                with torch.no_grad():
                    decoded = pipeline.decode_motion_from_latent(
                        latents_final.detach(), should_apply_smooothing=False,
                    )
                meta = {"motion_lengths": motion_length.cpu().tolist()}
                rewards = executor.submit(
                    reward_fn, decoded["keypoints3d"], prompts, meta,
                )
                time.sleep(0)

                samples.append({
                    "prompt_embeds_vtxt": vtxt,
                    "prompt_embeds_ctxt": ctxt,
                    "ctxt_mask": ctxt_mask,
                    "motion_length": motion_length,
                    "timesteps": timesteps,
                    "next_timesteps": next_timesteps,
                    "latents": latents[:, :-1],
                    "next_latents": latents[:, 1:],
                    "log_probs": log_probs,
                    "kl": kl,
                    "rewards": rewards,
                    "prompts": prompts,
                })

        if epoch < 2:
            continue

        # Wait for reward results.
        for sample in samples:
            scores, _ = sample["rewards"].result()
            sample["rewards"] = {
                k: torch.as_tensor(v, device=accelerator.device).float()
                for k, v in scores.items()
            }

        # Collate.
        prompts_flat = sum([s["prompts"] for s in samples], [])
        merged = {}
        for k in samples[0].keys():
            if k == "prompts":
                continue
            v0 = samples[0][k]
            if isinstance(v0, dict):
                merged[k] = {sk: torch.cat([s[k][sk] for s in samples], dim=0) for sk in v0}
            else:
                merged[k] = torch.cat([s[k] for s in samples], dim=0)
        samples = merged

        samples["rewards"]["ori_avg"] = samples["rewards"]["avg"]
        samples["rewards"]["avg"] = (
            samples["rewards"]["avg"].unsqueeze(-1)
            - config.sample.kl_reward * samples["kl"]
        )
        gathered_rewards = {
            k: accelerator.gather(v).cpu().numpy() for k, v in samples["rewards"].items()
        }
        accelerator.log(
            {
                "rollout/epoch": epoch,
                **{f"rollout/reward_{k}": v.mean() for k, v in gathered_rewards.items()},
                "rollout/kl": samples["kl"].mean().cpu().numpy(),
                "rollout/kl_abs": samples["kl"].abs().mean().cpu().numpy(),
            },
            step=global_step,
        )

        if config.per_prompt_stat_tracking:
            gathered_prompts = [None] * accelerator.num_processes
            torch.distributed.all_gather_object(
                gathered_prompts, prompts_flat,
            ) if accelerator.num_processes > 1 else None
            if accelerator.num_processes > 1:
                gathered_prompts = sum(gathered_prompts, [])
            else:
                gathered_prompts = list(prompts_flat)
            advantages = stat_tracker.update(gathered_prompts, gathered_rewards["avg"])
            stat_tracker.clear()
        else:
            advantages = (
                gathered_rewards["avg"] - gathered_rewards["avg"].mean()
            ) / (gathered_rewards["avg"].std() + 1e-4)

        advantages = torch.as_tensor(advantages)
        samples["advantages"] = (
            advantages.reshape(accelerator.num_processes, -1, advantages.shape[-1])[
                accelerator.process_index
            ].to(accelerator.device)
        )
        del samples["rewards"]

        mask = (samples["advantages"].abs().sum(dim=1) != 0)
        num_batches = config.sample.num_batches_per_epoch * config.sample.sample_time_per_prompt
        true_count = int(mask.sum())
        if true_count == 0:
            samples["advantages"] = samples["advantages"] + 1e-6
            mask = (samples["advantages"].abs().sum(dim=1) != 0)
            true_count = int(mask.sum())
        if true_count % num_batches != 0:
            false_idx = torch.where(~mask)[0]
            n_to_change = num_batches - (true_count % num_batches)
            if len(false_idx) >= n_to_change:
                pick = torch.randperm(len(false_idx))[:n_to_change]
                mask[false_idx[pick]] = True
        samples = {k: v[mask] for k, v in samples.items()}

        total_batch_size, num_timesteps = samples["timesteps"].shape
        assert num_timesteps == config.sample.num_steps

        # =================== TRAINING ===================
        for inner_epoch in range(config.train.num_inner_epochs):
            perm = torch.randperm(total_batch_size, device=accelerator.device)
            samples = {k: v[perm] for k, v in samples.items()}

            micro_batch = total_batch_size // (
                config.sample.num_batches_per_epoch * config.sample.sample_time_per_prompt
            )
            samples_batched = {k: v.reshape(-1, micro_batch, *v.shape[1:]) for k, v in samples.items()}
            samples_batched = [
                dict(zip(samples_batched, x)) for x in zip(*samples_batched.values())
            ]

            transformer.train()
            info = defaultdict(list)
            for i, sample in tqdm(
                list(enumerate(samples_batched)),
                desc=f"Epoch {epoch}.{inner_epoch}: training",
                disable=not accelerator.is_local_main_process,
            ):
                vtxt = sample["prompt_embeds_vtxt"]
                ctxt = sample["prompt_embeds_ctxt"]
                ctxt_mask = sample["ctxt_mask"]
                x_mask = length_to_mask_local(sample["motion_length"], config.hymotion_train_frames)

                for j in train_timesteps:
                    with accelerator.accumulate(transformer):
                        with autocast():
                            (prev_sample, log_prob, prev_mean, std_dev_t, sqrt_dt) = compute_log_prob(
                                transformer, sample, j,
                                vtxt=vtxt, ctxt=ctxt, ctxt_mask=ctxt_mask, x_mask=x_mask,
                                timesteps_grid=None,
                                noise_level=config.sample.noise_level,
                                do_cfg=config.train.cfg,
                                guidance_scale=config.sample.guidance_scale,
                                null_vtxt=null_vtxt, null_ctxt=null_ctxt,
                            )
                            if config.train.beta > 0:
                                with torch.no_grad():
                                    base = transformer.module if hasattr(transformer, "module") else transformer
                                    with base.disable_adapter():
                                        (_, _, prev_mean_ref, _, _) = compute_log_prob(
                                            transformer, sample, j,
                                            vtxt=vtxt, ctxt=ctxt, ctxt_mask=ctxt_mask, x_mask=x_mask,
                                            timesteps_grid=None,
                                            noise_level=config.sample.noise_level,
                                            do_cfg=config.train.cfg,
                                            guidance_scale=config.sample.guidance_scale,
                                            null_vtxt=null_vtxt, null_ctxt=null_ctxt,
                                        )
                        adv = torch.clamp(
                            sample["advantages"][:, j],
                            -config.train.adv_clip_max, config.train.adv_clip_max,
                        )
                        ratio = torch.exp(log_prob - sample["log_probs"][:, j])
                        unclipped = -adv * ratio
                        clipped = -adv * torch.clamp(
                            ratio, 1.0 - config.train.clip_range, 1.0 + config.train.clip_range,
                        )
                        policy_loss = torch.mean(torch.maximum(unclipped, clipped))

                        if config.train.beta > 0:
                            sigma_dt = (std_dev_t * sqrt_dt).clamp_min(1e-12)
                            kl_loss = ((prev_mean - prev_mean_ref) ** 2).mean(
                                dim=tuple(range(1, prev_mean.ndim)), keepdim=False,
                            ) / (2.0 * sigma_dt.squeeze().clamp_min(1e-12) ** 2)
                            kl_loss = kl_loss.mean()
                            loss = policy_loss + config.train.beta * kl_loss
                            info["kl_loss"].append(kl_loss.detach())
                        else:
                            loss = policy_loss

                        info["approx_kl"].append(
                            0.5 * torch.mean((log_prob - sample["log_probs"][:, j]) ** 2).detach()
                        )
                        info["clipfrac"].append(
                            torch.mean((torch.abs(ratio - 1.0) > config.train.clip_range).float()).detach()
                        )
                        info["policy_loss"].append(policy_loss.detach())
                        info["loss"].append(loss.detach())

                        accelerator.backward(loss)
                        if accelerator.sync_gradients:
                            accelerator.clip_grad_norm_(
                                transformer.parameters(), config.train.max_grad_norm,
                            )
                        optimizer.step()
                        optimizer.zero_grad()

                    if accelerator.sync_gradients:
                        info_log = {k: torch.mean(torch.stack(v)) for k, v in info.items()}
                        info_log = accelerator.reduce(info_log, reduction="mean")
                        info_log = {f"train/{k}": v for k, v in info_log.items()}
                        info_log.update({"train/epoch": epoch, "train/inner_epoch": inner_epoch})
                        accelerator.log(info_log, step=global_step)
                        global_step += 1
                        info = defaultdict(list)
                if config.train.ema:
                    ema.step(transformer_trainable_parameters, global_step)


if __name__ == "__main__":
    app.run(main)
