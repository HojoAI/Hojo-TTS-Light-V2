import contextlib
import json
import math
import os
import sys
import time
from collections import OrderedDict
from types import SimpleNamespace
import random

import lightning.fabric as lightning_fabric
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from absl import logging

from model.tts.core import constants, lora
from model.tts.data import caching
from model.tts.utils import configuration

_ATTN_IMPLEMENTATION = "flash_attention_2"
_LOCAL_WEIGHT_FILES = (
    "pytorch_model.bin",
    "pytorch_model.bin.index.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "tf_model.h5",
    "flax_model.msgpack",
)
# Raw Hojo path: AudioVAE (64-d mu @12.5Hz) -> Linear+LN -> LM -> DiT.
# No LocEnc / no Qwen RVQ / no local_code_predictor. One LM token per VAE frame.
# Train vae_to_lm + LM + DiT end-to-end; VAE / speaker encoder stay frozen.
_DEFAULT_WAV_ENCODER_CKPT = (
    ""
)
_DEFAULT_AUDIO_TRAIN_MODE = "hojo"  # this raw project only supports hojo
_HOJO_SRC_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
# Hojo AudioVAE latent dim (continuous mu). LocEnc consumes patch_size=2
# frames per LM token, matching Hojo (12.5Hz / 2 = 6.25Hz).
_AUDIO_LATENT_DIM = 64
_AUDIO_PATCH_SIZE = 2
_AUDIO_BITS_DIM = _AUDIO_LATENT_DIM * _AUDIO_PATCH_SIZE
_AUDIO_VAE_HOP_LENGTH = 1920  # 24kHz / 12.5Hz
_DEFAULT_HOJO_TTS_CKPT = (
    ""
)
_DEFAULT_HOJO_CONFIG = (
    ""
)
_DEFAULT_HOJO_SPEAKER_DIR = (
    ""
)
_DEFAULT_HOJO_AUDIO_VAE = (
    ""
)
_LM_SPEAKER_EMBEDDING_DIM = 256
_HOJO_AUDIO_PAD_TOKEN_ID = 0
_HOJO_TEXT_SUFFIX_TOKEN = "<|endofprompt|>"
_VOICE_CLONE_PREFIX = (
    "Transform the text into speech output, utilizing the distinct voice "
    "of the provided speech sample.\nvoice reference:\n<|im_start|>"
)
_VOICE_CLONE_AFTER_SPEAKER = "<|im_end|>\n<|im_start|>"
_SPEAKER_REF_MAX_SECONDS = 8.0
_SPEAKER_REF_MIN_SECONDS = 2.0
_AUDIO_LOSS_WEIGHT = 1.0
_AUDIO_BCE_LOSS_WEIGHT = 0.0
_AUDIO_DIFFUSION_LOSS_WEIGHT = 1.0
_AUDIO_DIFFUSION_MODEL_DIM = 1024
_AUDIO_DIFFUSION_DEPTH = 6
_AUDIO_DIFFUSION_ADALN_DEPTH = 2
_AUDIO_DIFFUSION_TIME_SHIFT = 1.0
_AUDIO_DIFFUSION_P_MEAN = -0.8
_AUDIO_DIFFUSION_P_STD = 0.8
_AUDIO_DIFFUSION_NUM_TIME_SAMPLES = int(
    os.environ.get("TTS_AUDIO_DIFFUSION_NUM_TIME_SAMPLES", "10")
)
# CFG 训练能力，默认 0.1
_AUDIO_DIFFUSION_COND_DROP_PROB = float(
    os.environ.get("TTS_AUDIO_DIFFUSION_COND_DROP_PROB", "0.1")
)
# 采样 CFG scale，默认 1.0 等价于不增强

_AUDIO_DIFFUSION_CFG_SCALE = float(
    os.environ.get("TTS_AUDIO_DIFFUSION_CFG_SCALE", "1.0")
)
# SOAR 默认关闭
_AUDIO_DIFFUSION_SOAR_ENABLED = os.environ.get(
    "TTS_AUDIO_DIFFUSION_SOAR_ENABLED", "1"
).lower() in ("1", "true", "yes", "on")
# SOAR 权重，默认 0.05
_AUDIO_DIFFUSION_SOAR_WEIGHT = float(
    os.environ.get("TTS_AUDIO_DIFFUSION_SOAR_WEIGHT", "1")# from 0.05
)
# SOAR 步数，默认 1
_AUDIO_DIFFUSION_SOAR_POINTS = int(
    os.environ.get("TTS_AUDIO_DIFFUSION_SOAR_POINTS", "3") # from 1
)
# SOAR CFG scale，默认 1.5
_AUDIO_DIFFUSION_SOAR_CFG_SCALE = float(
    os.environ.get("TTS_AUDIO_DIFFUSION_SOAR_CFG_SCALE", "1.5")
)
# SOAR 步长，默认 0.05
_AUDIO_DIFFUSION_SOAR_STEP_SIZE = float(
    os.environ.get("TTS_AUDIO_DIFFUSION_SOAR_STEP_SIZE", "0.05")
)


def _timestep_embedding(
    t: torch.Tensor,
    dim: int,
    max_period: int = 10000,
    time_factor: float = 1000.0,
) -> torch.Tensor:
    half = dim // 2
    t = time_factor * t.float()
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t[:, None] * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


def _time_shift_func(t: torch.Tensor, flow_shift: float = 1.0, sigma: float = 1.0) -> torch.Tensor:
    return (1 / flow_shift) / ((1 / flow_shift) + (1 / t - 1) ** sigma)


class AudioTimestepEmbedder(nn.Module):
    """BitDance-style scalar timestep embedding for the audio diffusion head."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = _timestep_embedding(t, self.frequency_embedding_size)
        return self.mlp(t_freq.to(dtype=self.mlp[0].weight.dtype))


class AudioDiffusionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        num_heads = max(1, channels // 128)
        self.norm1 = nn.LayerNorm(channels, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            channels,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(channels, eps=1e-6)
        hidden_dim = int(channels * 1.5)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        scale1: torch.Tensor,
        shift1: torch.Tensor,
        gate1: torch.Tensor,
        scale2: torch.Tensor,
        shift2: torch.Tensor,
        gate2: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.norm1(x) * (1 + scale1) + shift1
        h, _ = self.attn(
            h,
            h,
            h,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        x = x + h * gate1
        h = self.norm2(x) * (1 + scale2) + shift2
        return x + self.mlp(h) * gate2


class AudioDiffusionTransEncoder(nn.Module):
    """Small transformer denoiser adapted from BitDance's diffusion head."""

    def __init__(
        self,
        in_channels: int,
        model_channels: int,
        cond_channels: int,
        num_blocks: int,
        num_adaln_blocks: int,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, model_channels)
        self.time_embed = AudioTimestepEmbedder(model_channels)
        self.cond_embed = nn.Linear(cond_channels, model_channels)
        self.blocks = nn.ModuleList(
            AudioDiffusionBlock(model_channels) for _ in range(num_blocks)
        )
        self.ada_ln_blocks = nn.ModuleList(
            nn.Linear(model_channels, model_channels * 6)
            for _ in range(num_adaln_blocks)
        )
        self.ada_ln_switch_freq = max(1, num_blocks // num_adaln_blocks)
        self.final_norm = nn.LayerNorm(model_channels, eps=1e-6, elementwise_affine=False)
        self.final_ada_ln = nn.Linear(model_channels, model_channels * 2)
        self.final_linear = nn.Linear(model_channels, in_channels)
        self.initialize_weights()

    def initialize_weights(self) -> None:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)
        nn.init.normal_(self.time_embed.mlp[0].weight, std=0.02)
        nn.init.normal_(self.time_embed.mlp[2].weight, std=0.02)
        for block in self.ada_ln_blocks:
            nn.init.constant_(block.weight, 0)
            nn.init.constant_(block.bias, 0)
        nn.init.constant_(self.final_ada_ln.weight, 0)
        nn.init.constant_(self.final_ada_ln.bias, 0)
        nn.init.constant_(self.final_linear.weight, 0)
        nn.init.constant_(self.final_linear.bias, 0)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        param_dtype = self.input_proj.weight.dtype
        x = self.input_proj(x.to(dtype=param_dtype))
        t = self.time_embed(t).unsqueeze(1)
        cond = self.cond_embed(cond.to(dtype=param_dtype))
        y = F.silu(t + cond)
        scale1, shift1, gate1, scale2, shift2, gate2 = self.ada_ln_blocks[0](y).chunk(6, dim=-1)
        for idx, block in enumerate(self.blocks):
            if idx > 0 and idx % self.ada_ln_switch_freq == 0:
                ada_ln_idx = min(idx // self.ada_ln_switch_freq, len(self.ada_ln_blocks) - 1)
                scale1, shift1, gate1, scale2, shift2, gate2 = self.ada_ln_blocks[ada_ln_idx](y).chunk(6, dim=-1)
            x = block(
                x,
                scale1,
                shift1,
                gate1,
                scale2,
                shift2,
                gate2,
                key_padding_mask=key_padding_mask,
            )
        scale, shift = self.final_ada_ln(y).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + scale) + shift
        return 2 * torch.sigmoid(self.final_linear(x)) - 1


class AudioDiffusionHead(nn.Module):
    """Flow-matching head for robust 32-bit audio-frame generation."""

    def __init__(
        self,
        target_dim: int,
        cond_dim: int,
        model_dim: int = _AUDIO_DIFFUSION_MODEL_DIM,
        depth: int = _AUDIO_DIFFUSION_DEPTH,
        adaln_depth: int = _AUDIO_DIFFUSION_ADALN_DEPTH,
        time_shift: float = _AUDIO_DIFFUSION_TIME_SHIFT,
        p_mean: float = _AUDIO_DIFFUSION_P_MEAN,
        p_std: float = _AUDIO_DIFFUSION_P_STD,
        num_time_samples: int = _AUDIO_DIFFUSION_NUM_TIME_SAMPLES,
    ):
        super().__init__()
        self.target_dim = target_dim
        self.time_shift = time_shift
        self.p_mean = p_mean
        self.p_std = p_std
        self.num_time_samples = max(1, int(num_time_samples))
        self.cond_drop_prob = min(max(_AUDIO_DIFFUSION_COND_DROP_PROB, 0.0), 1.0)
        self.soar_enabled = _AUDIO_DIFFUSION_SOAR_ENABLED
        self.soar_weight = max(_AUDIO_DIFFUSION_SOAR_WEIGHT, 0.0)
        self.soar_points = max(0, int(_AUDIO_DIFFUSION_SOAR_POINTS))
        self.soar_cfg_scale = _AUDIO_DIFFUSION_SOAR_CFG_SCALE
        self.soar_step_size = max(_AUDIO_DIFFUSION_SOAR_STEP_SIZE, 0.0)
        self.null_cond = nn.Parameter(torch.zeros(1, 1, cond_dim))
        self.net = AudioDiffusionTransEncoder(
            in_channels=target_dim,
            model_channels=model_dim,
            cond_channels=cond_dim,
            num_blocks=depth,
            num_adaln_blocks=adaln_depth,
        )

    def _null_cond_like(self, cond: torch.Tensor) -> torch.Tensor:
        return self.null_cond.to(device=cond.device, dtype=cond.dtype).expand_as(cond)

    def _apply_cond_dropout(self, cond: torch.Tensor) -> torch.Tensor:
        if not self.training or self.cond_drop_prob <= 0.0:
            return cond
        drop_shape = (cond.shape[0],) + (1,) * (cond.dim() - 1)
        drop_mask = torch.rand(drop_shape, device=cond.device) < self.cond_drop_prob
        return torch.where(drop_mask, self._null_cond_like(cond), cond)

    def _predict_x(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Chunking avoids PyTorch MultiheadAttention CUDA grid size limit (65535).
        if x.shape[0] <= 60000:
            return self.net(x, t, cond, key_padding_mask=key_padding_mask)

        x_preds = []
        chunk_size = 60000
        for i in range(0, x.shape[0], chunk_size):
            mask_chunk = (
                key_padding_mask[i : i + chunk_size]
                if key_padding_mask is not None
                else None
            )
            x_preds.append(
                self.net(
                    x[i : i + chunk_size],
                    t[i : i + chunk_size],
                    cond[i : i + chunk_size],
                    key_padding_mask=mask_chunk,
                )
            )
        return torch.cat(x_preds, dim=0)

    def _predict_velocity(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_pred = self._predict_x(x, t, cond, key_padding_mask=key_padding_mask)
        ti = t.view(-1, 1, 1)
        return (x_pred.float() - x.float()) / (1 - ti).clamp_min(0.05)

    def _cfg_velocity(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        cfg_scale: float,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        v_cond = self._predict_velocity(
            x,
            t,
            cond,
            key_padding_mask=key_padding_mask,
        )
        if abs(float(cfg_scale) - 1.0) < 1e-6:
            return v_cond
        v_uncond = self._predict_velocity(
            x,
            t,
            self._null_cond_like(cond),
            key_padding_mask=key_padding_mask,
        )
        return v_uncond + float(cfg_scale) * (v_cond - v_uncond)

    def forward(
        self,
        target: torch.Tensor,
        cond: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if target.numel() == 0:
            return cond.sum() * 0.0
        target_for_loss = target
        cond_for_loss = cond
        valid_mask_for_loss = valid_mask
        if self.num_time_samples > 1:
            target_for_loss = target.repeat_interleave(self.num_time_samples, dim=0)
            cond_for_loss = cond.repeat_interleave(self.num_time_samples, dim=0)
            if valid_mask is not None:
                valid_mask_for_loss = valid_mask.repeat_interleave(
                    self.num_time_samples,
                    dim=0,
                )
        with torch.no_grad():
            t = (
                torch.randn((target_for_loss.shape[0],), device=target.device)
                * self.p_std
                + self.p_mean
            ).sigmoid()
            if self.time_shift != 1.0:
                t = _time_shift_func(t, self.time_shift)
            noise = torch.randn_like(target_for_loss)
            ti = t.view(-1, 1, 1)
            z = (1.0 - ti) * noise + ti * target_for_loss
            velocity = (target_for_loss - z) / (1 - ti).clamp_min(0.05)

        key_padding_mask = None
        if valid_mask_for_loss is not None:
            key_padding_mask = ~valid_mask_for_loss

        base_cond = self._apply_cond_dropout(cond_for_loss)
        v_pred = self._predict_velocity(
            z,
            t,
            base_cond,
            key_padding_mask=key_padding_mask,
        )
        frame_loss = torch.mean((velocity.float() - v_pred.float()) ** 2, dim=-1)
        if valid_mask_for_loss is not None:
            loss_mask = valid_mask_for_loss
        else:
            loss_mask = torch.ones_like(frame_loss, dtype=torch.bool)

        base_sum = frame_loss[loss_mask].sum()
        base_count = loss_mask.sum().to(dtype=base_sum.dtype)
        if (
            not self.soar_enabled
            or self.soar_weight <= 0.0
            or self.soar_points <= 0
            or self.soar_step_size <= 0.0
        ):
            return base_sum / base_count.clamp_min(1.0)

        aux_sum = base_sum.new_zeros(())
        aux_count = base_count.new_zeros(())
        with torch.no_grad():
            t1 = (t + self.soar_step_size).clamp(max=0.95)
            valid_time_mask = t1.gt(t).view(-1, 1)
            dt_rollout = (t1 - t).clamp_min(0.0)
            v_cfg = self._cfg_velocity(
                z,
                t,
                cond_for_loss,
                cfg_scale=self.soar_cfg_scale,
                key_padding_mask=key_padding_mask,
            )
            z_hat = z + dt_rollout.view(-1, 1, 1) * v_cfg

        aux_mask = loss_mask & valid_time_mask
        for _ in range(self.soar_points):
            with torch.no_grad():
                t_prime = torch.rand_like(t) * t1
                beta = (t_prime / t1.clamp_min(1e-5)).view(-1, 1, 1)
                z_prime = beta * z_hat + (1.0 - beta) * noise
                v_corr = (target_for_loss - z_prime) / (
                    1.0 - t_prime.view(-1, 1, 1)
                ).clamp_min(0.05)

            v_prime = self._predict_velocity(
                z_prime,
                t_prime,
                cond_for_loss,
                key_padding_mask=key_padding_mask,
            )
            aux_frame_loss = torch.mean(
                (v_prime.float() - v_corr.float()) ** 2,
                dim=-1,
            )
            aux_sum = aux_sum + aux_frame_loss[aux_mask].sum()
            aux_count = aux_count + aux_mask.sum().to(dtype=aux_sum.dtype)

        total_sum = base_sum + self.soar_weight * aux_sum
        total_count = base_count + self.soar_weight * aux_count
        return total_sum / total_count.clamp_min(1.0)

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        num_sampling_steps: int = 20,
        last_step_size: float = 0.05,
        init: str = "random",
        cfg_scale: float = _AUDIO_DIFFUSION_CFG_SCALE,
    ) -> torch.Tensor:
        if cond.dim() != 3:
            raise ValueError(f"Expected cond shape [B, T, C], got {tuple(cond.shape)}")
        net_dtype = self.net.input_proj.weight.dtype
        if init == "random":
            x = torch.randn(
                (*cond.shape[:-1], self.target_dim),
                device=cond.device,
                dtype=net_dtype,
            )
        elif init == "zero":
            x = torch.zeros(
                (*cond.shape[:-1], self.target_dim),
                device=cond.device,
                dtype=net_dtype,
            )
        else:
            raise ValueError(f"Unsupported diffusion sample init: {init}")
        t_all = torch.linspace(
            0,
            1 - last_step_size,
            num_sampling_steps + 1,
            device=cond.device,
            dtype=torch.float32,
        )
        if self.time_shift != 1.0:
            t_all = _time_shift_func(t_all, self.time_shift)
        dt = t_all[1:] - t_all[:-1]
        t = torch.tensor(0.0, device=cond.device, dtype=torch.float32)
        t_batch = torch.zeros(cond.shape[0], device=cond.device, dtype=torch.float32)
        for step_idx in range(num_sampling_steps):
            t_batch[:] = t
            v = self._cfg_velocity(x, t_batch, cond, cfg_scale=cfg_scale)
            x = (x.float() + v * dt[step_idx]).to(dtype=net_dtype)
            t += dt[step_idx]
        t_batch[:] = 1 - last_step_size
        v = self._cfg_velocity(x, t_batch, cond, cfg_scale=cfg_scale)
        return x.float() + v * last_step_size
    @staticmethod
    def _score_from_velocity(
        velocity: torch.Tensor,
        x: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        ti = t.view(-1, 1, 1)
        sigma_t = 1.0 - ti
        var = (sigma_t**2 + ti * sigma_t).clamp_min(1e-5)
        return (ti * velocity - x) / var

    @torch.no_grad()
    def sample_euler_maruyama(
        self,
        cond: torch.Tensor,
        num_sampling_steps: int = 20,
        last_step_size: float = 0.05,
        init: str = "random",
        sde_noise_scale: float = 1.0,
        cfg_scale: float = _AUDIO_DIFFUSION_CFG_SCALE,
    ) -> torch.Tensor:
        if cond.dim() != 3:
            raise ValueError(f"Expected cond shape [B, T, C], got {tuple(cond.shape)}")
        if sde_noise_scale < 0.0:
            raise ValueError(f"Expected non-negative sde_noise_scale, got {sde_noise_scale}")

        net_dtype = self.net.input_proj.weight.dtype

        if init == "random":
            x = torch.randn(
                (*cond.shape[:-1], self.target_dim),
                device=cond.device,
                dtype=net_dtype,
            )
        elif init == "zero":
            x = torch.zeros(
                (*cond.shape[:-1], self.target_dim),
                device=cond.device,
                dtype=net_dtype,
            )
        else:
            raise ValueError(f"Unsupported diffusion sample init: {init}")

        t_all = torch.linspace(
            0,
            1 - last_step_size,
            num_sampling_steps + 1,
            device=cond.device,
            dtype=torch.float32,
        )

        if self.time_shift != 1.0:
            t_all = _time_shift_func(t_all, self.time_shift)

        dt = t_all[1:] - t_all[:-1]
        t_end = t_all[-1]
        final_dt = 1.0 - t_end

        t = torch.tensor(
            0.0,
            device=cond.device,
            dtype=torch.float32,
        )
        t_batch = torch.zeros(
            cond.shape[0],
            device=cond.device,
            dtype=torch.float32,
        )

        for step_idx in range(num_sampling_steps):
            dt_cur = dt[step_idx]
            t_batch.fill_(t)

            x_float = x.float()
            v = self._cfg_velocity(x, t_batch, cond, cfg_scale=cfg_scale)

            score = self._score_from_velocity(v, x_float, t_batch)
            drift = v + (1 - t_batch.view(-1, 1, 1)) * score
            noise_std = torch.sqrt(
                (2.0 * (1.0 - t).clamp_min(0.0) * dt_cur).clamp_min(0.0)
            )
            if sde_noise_scale > 0.0:
                noise = noise_std * sde_noise_scale * torch.randn_like(x_float)
            else:
                noise = torch.zeros_like(x_float)
            x = (x_float + drift * dt_cur + noise).to(net_dtype)
            t = t + dt_cur

        t_batch.fill_(t_end)
        v = self._cfg_velocity(x, t_batch, cond, cfg_scale=cfg_scale)
        return x.float() + v * final_dt

    @torch.no_grad()
    def sample(
        self,
        cond: torch.Tensor,
        num_sampling_steps: int = 20,
        last_step_size: float = 0.05,
        init: str = "random",
        cfg_scale: float = _AUDIO_DIFFUSION_CFG_SCALE,
    ) -> torch.Tensor:
        if cond.dim() != 3:
            raise ValueError(f"Expected cond shape [B, T, C], got {tuple(cond.shape)}")

        net_dtype = self.net.input_proj.weight.dtype

        if init == "random":
            x = torch.randn(
                (*cond.shape[:-1], self.target_dim),
                device=cond.device,
                dtype=net_dtype,
            )
        elif init == "zero":
            x = torch.zeros(
                (*cond.shape[:-1], self.target_dim),
                device=cond.device,
                dtype=net_dtype,
            )
            # x = x+0.5
        else:
            raise ValueError(f"Unsupported diffusion sample init: {init}")

        t_all = torch.linspace(
            0,
            1 - last_step_size,
            num_sampling_steps + 1,
            device=cond.device,
            dtype=torch.float32,
        )

        if self.time_shift != 1.0:
            t_all = _time_shift_func(t_all, self.time_shift)

        dt = t_all[1:] - t_all[:-1]
        t_end = t_all[-1]
        final_dt = 1.0 - t_end

        t = torch.tensor(
            0.0,
            device=cond.device,
            dtype=torch.float32,
        )

        t_batch = torch.zeros(
            cond.shape[0],
            device=cond.device,
            dtype=torch.float32,
        )

        for step_idx in range(num_sampling_steps):

            dt_cur = dt[step_idx]

            #
            # ---------- k1 ----------
            #
            t_batch.fill_(t)

            k1 = self._cfg_velocity(x, t_batch, cond, cfg_scale=cfg_scale)

            #
            # Predictor
            #
            x_tmp = x.float() + dt_cur * k1

            #
            # ---------- k2 ----------
            #
            t_next = t + dt_cur
            t_batch.fill_(t_next)

            k2 = self._cfg_velocity(
                x_tmp.to(net_dtype),
                t_batch,
                cond,
                cfg_scale=cfg_scale,
            )

            #
            # Corrector
            #
            x = (
                x.float()
                + 0.5 * dt_cur * (k1 + k2)
            ).to(net_dtype)

            t = t_next

        #
        # Last step (保持与你原来的实现一致)
        #
        t_batch[:] = t_end

        v = self._cfg_velocity(
            x,
            t_batch,
            cond,
            cfg_scale=cfg_scale,
        )

        return x.float() + v * final_dt


def _resolve_hojo_audio_vae_dir(path: str) -> str:
    """Accept either the audio_vae folder or a direct model.safetensors path."""
    if os.path.isdir(path):
        return path
    if os.path.isfile(path):
        return os.path.dirname(path)
    return path


def _load_hojo_audio_vae(vae_dir: str) -> torch.nn.Module:
    """Build Hojo AudioVAE and load its pretrained safetensors weights."""
    vae_dir = _resolve_hojo_audio_vae_dir(vae_dir)
    config_path = os.path.join(vae_dir, "config.json")
    weights_path = os.path.join(vae_dir, "model.safetensors")
    if not os.path.isfile(config_path) or not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Hojo AudioVAE requires config.json and model.safetensors under {vae_dir}"
        )

    if _HOJO_SRC_PATH not in sys.path:
        sys.path.insert(0, _HOJO_SRC_PATH)
    from model.audio_codec.model.audio_vae import AudioVAE
    from safetensors.torch import load_file

    with open(config_path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.pop("component", None) != "audio_vae":
        raise ValueError(f"Invalid Hojo AudioVAE component declaration in {config_path}")

    audio_vae = AudioVAE(**config)
    missing, unexpected = audio_vae.load_state_dict(
        load_file(weights_path),
        strict=True,
    )
    if missing or unexpected:
        raise RuntimeError(
            f"Hojo AudioVAE did not load strictly: "
            f"missing={missing}, unexpected={unexpected}"
        )
    return audio_vae.eval()


def _ensure_hojo_src_on_path() -> None:
    if _HOJO_SRC_PATH not in sys.path:
        sys.path.insert(0, _HOJO_SRC_PATH)


def _load_hojo_module_prefix(
    module: torch.nn.Module,
    state: dict[str, torch.Tensor],
    prefix: str,
) -> None:
    module_sd = {
        key[len(prefix) :]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }
    if not module_sd:
        raise RuntimeError(f"Hojo checkpoint is missing prefix [{prefix}].")
    missing, unexpected = module.load_state_dict(module_sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Hojo [{prefix}] did not load strictly: "
            f"missing={missing}, unexpected={unexpected}"
        )


def _repeat_past_min_seconds(waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
    threshold = int(_SPEAKER_REF_MIN_SECONDS * sample_rate)
    if waveform.numel() == 0:
        raise ValueError("Reference audio is empty.")
    if waveform.shape[-1] < threshold:
        repeats = math.ceil((threshold + 1) / waveform.shape[-1])
        waveform = waveform.repeat(repeats)
    return waveform


def _load_hojo_speaker_encoder() -> nn.Module | None:
    """Load Hojo FbankECAPAEncoder, or return None to use zero embeddings."""
    speaker_dir = os.environ.get(
        "TTS_HOJO_SPEAKER_DIR", _DEFAULT_HOJO_SPEAKER_DIR
    )
    config_path = os.path.join(speaker_dir, "config.json")
    weights_path = os.path.join(speaker_dir, "model.safetensors")
    if not os.path.isfile(config_path) or not os.path.isfile(weights_path):
        logging.warning(
            "Hojo speaker encoder not found under [%s]; "
            "voice-clone LM speaker slots will use zeros.",
            speaker_dir,
        )
        return None
    _ensure_hojo_src_on_path()
    from model.audio_codec.model.speaker_encoder import FbankECAPAEncoder
    from safetensors.torch import load_file

    with open(config_path, "r", encoding="utf-8") as handle:
        speaker_config = json.load(handle)
    if speaker_config.pop("component", None) != "speaker_encoder":
        raise ValueError(f"Invalid speaker encoder component: {speaker_dir}")
    encoder = FbankECAPAEncoder(**speaker_config)
    missing, unexpected = encoder.load_state_dict(load_file(weights_path), strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Hojo speaker encoder did not load strictly: "
            f"missing={missing}, unexpected={unexpected}"
        )
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    logging.info("Loaded Hojo speaker encoder from [%s].", speaker_dir)
    return encoder


def _maybe_attach_wav_encoder(model: torch.nn.Module) -> torch.nn.Module:
    """Attach Hojo AudioVAE encoder/decoder with pretrained weights.

    Controlled by env var:
    - TTS_WAV_ENCODER_CKPT / TTS_HOJO_AUDIO_VAE: path to Hojo
      ``cuda/audio_vae`` directory (or the ``model.safetensors`` inside it).

    encoder = model.wav_encoder["encoder"]
    decoder = model.wav_encoder["decoder"]
    mu = encoder(wav)["mu"]      # [B, 64, T] @ 12.5Hz
    recon = decoder(mu)
    """
    encoder_ckpt = os.environ.get(
        "TTS_WAV_ENCODER_CKPT",
        os.environ.get("TTS_HOJO_AUDIO_VAE", _DEFAULT_WAV_ENCODER_CKPT),
    )
    vae_dir = _resolve_hojo_audio_vae_dir(encoder_ckpt)
    audio_vae = _load_hojo_audio_vae(vae_dir)
    wav_encoder = nn.ModuleDict(
        {
            "encoder": audio_vae.encoder,
            "decoder": audio_vae.decoder,
        }
    )
    wav_encoder.sample_rate = int(audio_vae.sample_rate)
    wav_encoder.hop_length = int(audio_vae.hop_length)
    wav_encoder.vae_dim = int(audio_vae.vae_dim)
    wav_encoder.frame_rate = float(audio_vae.frame_rate)

    for parameter in wav_encoder.parameters():
        parameter.requires_grad = False

    model.wav_encoder = wav_encoder
    logging.info(
        "Attached Hojo AudioVAE encoder/decoder from [%s] "
        "(sample_rate=%d, hop_length=%d, vae_dim=%d, frame_rate=%.2f).",
        vae_dir,
        wav_encoder.sample_rate,
        wav_encoder.hop_length,
        wav_encoder.vae_dim,
        wav_encoder.frame_rate,
    )
    return model


def _str_to_torch_dtype(dtype: str) -> torch.dtype:
    """Converts a string to a torch dtype."""
    str_to_dtype = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "int8": torch.int8,
    }
    if dtype not in str_to_dtype:
        raise ValueError(f"Unknown dtype [{dtype}].")
    return str_to_dtype[dtype]


def _load_hojo_architecture(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    architecture = payload.get("architecture")
    if not isinstance(architecture, dict):
        raise ValueError(f"Hojo config missing architecture: {config_path}")
    return architecture


def _select_top_indices(scores: torch.Tensor, k: int, metric: str) -> torch.Tensor:
    """Return sorted indices of the top-k scores (or the first k for 'first')."""
    if k >= scores.numel():
        return torch.arange(scores.numel())
    if metric == "first":
        return torch.arange(k)
    topk = torch.topk(scores, k).indices
    return topk.sort().values


def _prune_hojo_lm_state(
    backbone_sd: dict[str, torch.Tensor],
    lm_config,
    src_num_layers: int,
    src_intermediate_size: int,
    src_num_kv_heads: int,
) -> dict[str, torch.Tensor]:
    """Structured-prune Hojo qwen_backbone weights to the target LM config.

    - Keeps the first ``lm_config.num_hidden_layers`` layers.
    - FFN: keeps the top ``intermediate_size`` channels per layer, ranked by
      ``||gate_row||2 + ||up_row||2 + ||down_col||2`` (env TTS_LM_PRUNE_METRIC=
      "mag" [default] or "first" for first-N).
    - KV heads: keeps the top ``num_key_value_heads`` head groups (head_dim
      rows each), ranked by combined k/v row L2 norm; group order preserved.

    Returns a complete state dict for the target backbone (strict-loadable).
    """
    metric = str(os.environ.get("TTS_LM_PRUNE_METRIC", "mag")).lower()
    if metric not in ("mag", "first"):
        raise ValueError(f"Unknown TTS_LM_PRUNE_METRIC: {metric}")

    num_layers = int(lm_config.num_hidden_layers)
    intermediate = int(lm_config.intermediate_size)
    kv_heads = int(lm_config.num_key_value_heads)
    head_dim = int(getattr(lm_config, "head_dim", 128))

    pruned: dict[str, torch.Tensor] = {}
    for key, value in backbone_sd.items():
        if key.startswith("layers."):
            layer_idx = int(key.split(".")[1])
            if layer_idx >= num_layers:
                continue  # dropped layer
        pruned[key] = value

    for layer_idx in range(num_layers):
        prefix = f"layers.{layer_idx}."
        if intermediate < src_intermediate_size:
            gate = pruned[f"{prefix}mlp.gate_proj.weight"]  # [F, H]
            up = pruned[f"{prefix}mlp.up_proj.weight"]  # [F, H]
            down = pruned[f"{prefix}mlp.down_proj.weight"]  # [H, F]
            scores = (
                gate.float().norm(dim=1)
                + up.float().norm(dim=1)
                + down.float().norm(dim=0)
            )
            keep = _select_top_indices(scores, intermediate, metric).to(gate.device)
            pruned[f"{prefix}mlp.gate_proj.weight"] = gate.index_select(0, keep)
            pruned[f"{prefix}mlp.up_proj.weight"] = up.index_select(0, keep)
            pruned[f"{prefix}mlp.down_proj.weight"] = down.index_select(1, keep)

        if kv_heads < src_num_kv_heads:
            k_proj = pruned[f"{prefix}self_attn.k_proj.weight"]  # [kv*hd, H]
            v_proj = pruned[f"{prefix}self_attn.v_proj.weight"]
            group_scores = (
                k_proj.float().reshape(src_num_kv_heads, head_dim, -1).norm(dim=(1, 2))
                + v_proj.float().reshape(src_num_kv_heads, head_dim, -1).norm(dim=(1, 2))
            )
            keep_groups = _select_top_indices(group_scores, kv_heads, metric)
            row_idx = torch.cat([
                torch.arange(g * head_dim, (g + 1) * head_dim) for g in keep_groups.tolist()
            ]).to(k_proj.device)
            pruned[f"{prefix}self_attn.k_proj.weight"] = k_proj.index_select(0, row_idx)
            pruned[f"{prefix}self_attn.v_proj.weight"] = v_proj.index_select(0, row_idx)

    logging.info(
        "Pruned Hojo LM state (metric=%s): layers %d->%d, FFN %d->%d, "
        "KV heads %d->%d.",
        metric,
        src_num_layers,
        num_layers,
        src_intermediate_size,
        intermediate,
        src_num_kv_heads,
        kv_heads,
    )
    return pruned


def _construct_hojo_qwen_lm(
    torch_dtype: torch.dtype,
    vocab_size: int,
) -> torch.nn.Module:
    """Build Hojo's truncated Qwen3 backbone and wrap it as CausalLM.

    Matches ``HojoModel``: ``AutoModel.from_config(lm_config)`` after
    ``num_hidden_layers = lm_keep_num_hidden_layers``, then
    ``resize_token_embeddings(extended_vocab_size)``, then load
    ``qwen_backbone.*`` from the Hojo TTS safetensors.
    """
    _ensure_hojo_src_on_path()
    from transformers import AutoModel, Qwen3Config
    from safetensors.torch import load_file

    config_path = os.environ.get("TTS_HOJO_CONFIG", _DEFAULT_HOJO_CONFIG)
    ckpt_path = os.environ.get("TTS_HOJO_TTS_CKPT", _DEFAULT_HOJO_TTS_CKPT)
    architecture = _load_hojo_architecture(config_path)
    lm_cfg_dict = dict(architecture["lm_config"])
    lm_cfg_dict.pop("architectures", None)
    lm_config = Qwen3Config(
        **{key: value for key, value in lm_cfg_dict.items() if key != "model_type"}
    )
    keep_layers = int(architecture.get("lm_keep_num_hidden_layers", 7))
    lm_config.num_hidden_layers = keep_layers

    # Optional architecture overrides for the shrunken (e.g. ~80M) LM.
    # TTS_LM_NUM_LAYERS / TTS_LM_INTERMEDIATE_SIZE / TTS_LM_NUM_KV_HEADS resize
    # the backbone; TTS_LM_INIT selects weight initialization:
    #   "hojo" (default): strict load of qwen_backbone.* (requires identical
    #                        architecture);
    #   "prune":             structured pruning from qwen_backbone.* — keep the
    #                        first TTS_LM_NUM_LAYERS layers, keep top-magnitude
    #                        FFN channels / KV head groups;
    #   "scratch":           random init, no Hojo weights.
    src_num_layers = keep_layers
    src_intermediate_size = int(lm_config.intermediate_size)
    src_num_kv_heads = int(lm_config.num_key_value_heads)
    keep_layers = int(os.environ.get("TTS_LM_NUM_LAYERS", keep_layers))
    lm_config.num_hidden_layers = keep_layers
    lm_config.intermediate_size = int(
        os.environ.get("TTS_LM_INTERMEDIATE_SIZE", src_intermediate_size)
    )
    lm_config.num_key_value_heads = int(
        os.environ.get("TTS_LM_NUM_KV_HEADS", src_num_kv_heads)
    )
    lm_init_mode = str(os.environ.get("TTS_LM_INIT", "hojo")).lower()
    if lm_init_mode not in ("hojo", "prune", "scratch"):
        raise ValueError(f"Unknown TTS_LM_INIT mode: {lm_init_mode}")
    arch_unchanged = (
        keep_layers == src_num_layers
        and int(lm_config.intermediate_size) == src_intermediate_size
        and int(lm_config.num_key_value_heads) == src_num_kv_heads
    )
    if lm_init_mode == "hojo" and not arch_unchanged:
        logging.warning(
            "TTS_LM_INIT=hojo but architecture changed (layers=%d->%d, "
            "intermediate=%d->%d, kv_heads=%d->%d); switching to prune.",
            src_num_layers, keep_layers,
            src_intermediate_size, int(lm_config.intermediate_size),
            src_num_kv_heads, int(lm_config.num_key_value_heads),
        )
        lm_init_mode = "prune"
    if arch_unchanged and lm_init_mode == "prune":
        lm_init_mode = "hojo"
    attn_impl = str(architecture.get("attn_implementation") or _ATTN_IMPLEMENTATION)
    if attn_impl == "flash_attention_2":
        try:
            import flash_attn  # noqa: F401
        except ImportError:
            logging.warning(
                "flash_attention_2 is not installed; falling back to sdpa."
            )
            attn_impl = "sdpa"
    lm_config._attn_implementation = attn_impl

    backbone = AutoModel.from_config(lm_config)
    if not hasattr(backbone, "layers"):
        raise ValueError("The Qwen3 backbone does not expose decoder layers.")
    extended_vocab_size = int(architecture.get("extended_vocab_size", 16385))
    if extended_vocab_size:
        backbone.resize_token_embeddings(extended_vocab_size)

    if lm_init_mode == "scratch":
        logging.warning(
            "TTS_LM_INIT=scratch: LM initialized randomly (layers=%d, "
            "intermediate=%d, kv_heads=%d); no Hojo weights loaded.",
            keep_layers,
            int(lm_config.intermediate_size),
            int(lm_config.num_key_value_heads),
        )
    else:
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Hojo TTS checkpoint not found: {ckpt_path}")
        tts_state = load_file(ckpt_path)
        backbone_sd = {
            key[len("qwen_backbone.") :]: value
            for key, value in tts_state.items()
            if key.startswith("qwen_backbone.")
        }
        if lm_init_mode == "prune":
            backbone_sd = _prune_hojo_lm_state(
                backbone_sd,
                lm_config,
                src_num_layers=src_num_layers,
                src_intermediate_size=src_intermediate_size,
                src_num_kv_heads=src_num_kv_heads,
            )
        missing, unexpected = backbone.load_state_dict(backbone_sd, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"Hojo qwen_backbone did not load strictly "
                f"(mode={lm_init_mode}): "
                f"missing={missing}, unexpected={unexpected}"
            )

    # Keep HF CausalLM layout expected by OnlineWavTtsModel (.model / .lm_head).
    model = transformers.AutoModelForCausalLM.from_config(lm_config)
    if extended_vocab_size:
        model.resize_token_embeddings(extended_vocab_size)
    model.model.load_state_dict(backbone.state_dict(), strict=True)
    del backbone
    if getattr(model.config, "tie_word_embeddings", False):
        model.tie_weights()
    model = model.to(dtype=torch_dtype)
    n_lm_params = sum(p.numel() for p in model.parameters())
    logging.info(
        "Constructed Hojo Qwen LM: layers=%d, vocab=%d, hidden=%d, "
        "intermediate=%d, kv_heads=%d, init=%s, params=%.1fM, ckpt=%s",
        keep_layers,
        model.get_input_embeddings().weight.size(0),
        lm_config.hidden_size,
        int(lm_config.intermediate_size),
        int(lm_config.num_key_value_heads),
        lm_init_mode,
        n_lm_params / 1e6,
        ckpt_path,
    )

    current_vocab = model.get_input_embeddings().weight.size(0)
    if current_vocab != vocab_size:
        logging.info(
            "Resizing Hojo LM embeddings from [%d] to tokenizer vocab [%d]...",
            current_vocab,
            vocab_size,
        )
        model.resize_token_embeddings(vocab_size)
        model.vocab_size = vocab_size
        if vocab_size != model.get_input_embeddings().weight.size(0):
            raise ValueError("Embedding size mismatch!")
        if vocab_size != model.lm_head.weight.size(0):
            raise ValueError("LM head size mismatch!")
        if getattr(model.config, "tie_word_embeddings", False):
            model.tie_weights()
    return model


def _construct_model(
    model_name: str, torch_dtype: torch.dtype | str, vocab_size: int, cache_dir: str
) -> torch.nn.Module:
    del model_name, cache_dir
    if isinstance(torch_dtype, str):
        torch_dtype = _str_to_torch_dtype(torch_dtype)
    model = _construct_hojo_qwen_lm(torch_dtype=torch_dtype, vocab_size=vocab_size)
    model = _maybe_attach_wav_encoder(model)
    return model

def flip_tensor_elements_uniform_prob(tensor: torch.Tensor, p_max=0.3, mode= "constant") -> torch.Tensor:
    ##### 额外随机 flop p_max 比例的tensor元素
    if mode == "constant":
        p_max = p_max
    else:
        p_max= random.uniform(0.0, p_max)
    if not 0.0 <= p_max <= 1.0:
        raise ValueError(f"p_max must be in [0.0, 1.0] range, but got: {p_max}")
    r1 = torch.rand_like(tensor)
    r2 = torch.rand_like(tensor)
    flip_mask = r1 < p_max * r2
    multiplier = torch.where(flip_mask, -1.0, 1.0)
    multiplier = multiplier.to(tensor.dtype)
    flipped_tensor = tensor * multiplier
    return flipped_tensor


class OnlineWavTtsModel(nn.Module):
    """Raw Hojo training: wav -> AudioVAE mu -> Linear+LN -> LM -> DiT.

    No LocEnc / no local_code_predictor / no RVQ. One LM token per 12.5Hz VAE
    frame. VAE / speaker encoder stay frozen; vae_to_lm, LM, DiT train.
    """

    _CODEC_STATE_PREFIXES = (
        "wav_encoder.",
        "lm.wav_encoder.",
        "speaker_encoder.",
    )

    def __init__(
        self,
        lm: torch.nn.Module,
        wav_encoder: nn.ModuleDict,
        tokenizer: transformers.PreTrainedTokenizerBase,
        max_seq_len: int,
        ignore_audio_prompt_seconds: float = 0.0,
    ):

        super().__init__()
        self.lm = lm
        self.wav_encoder = wav_encoder
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.audio_train_mode = "hojo"
        self.use_bypass_rvq_train = False
        self.train_diffusion_head_only = False
        self.audio_encode_mode = "bypass"
        self.audio_latent_dim = int(
            getattr(wav_encoder, "vae_dim", _AUDIO_LATENT_DIM)
        )
        if self.audio_latent_dim != _AUDIO_LATENT_DIM:
            raise ValueError(
                f"Raw Hojo path expects AudioVAE latent_dim={_AUDIO_LATENT_DIM}, "
                f"got {self.audio_latent_dim}."
            )
        # One 64-d VAE frame = one LM audio token (no LocEnc patch pack).
        self.audio_bits_dim = _AUDIO_LATENT_DIM
        hop = float(getattr(wav_encoder, "hop_length", _AUDIO_VAE_HOP_LENGTH))
        lm_audio_hz = 24000.0 / hop  # 12.5Hz
        self.ignore_audio_prompt_tokens = int(
            ignore_audio_prompt_seconds * lm_audio_hz
        )
        if self.ignore_audio_prompt_tokens < 0:
            raise ValueError("ignore_audio_prompt_seconds must be >= 0.")
        self.audio_pad_token_id = _HOJO_AUDIO_PAD_TOKEN_ID
        self.endofprompt_id = tokenizer.convert_tokens_to_ids(_HOJO_TEXT_SUFFIX_TOKEN)
        if self.endofprompt_id == tokenizer.unk_token_id:
            raise ValueError(
                f"Tokenizer cannot find Hojo suffix token: {_HOJO_TEXT_SUFFIX_TOKEN}"
            )


        input_embeddings = self.lm.get_input_embeddings()
        hidden_size = input_embeddings.weight.shape[-1]
        embedding_weight = input_embeddings.weight
        _ensure_hojo_src_on_path()
        from safetensors.torch import load_file
        from model.modeling.diffusion_head import AudioDiTHead

        hojo_ckpt = os.environ.get(
            "TTS_HOJO_TTS_CKPT", _DEFAULT_HOJO_TTS_CKPT
        )
        if not os.path.isfile(hojo_ckpt):
            raise FileNotFoundError(f"Hojo TTS checkpoint not found: {hojo_ckpt}")
        hojo_state = load_file(hojo_ckpt)

        # VAE mu [..., 64] -> LM hidden (trainable embedding projection).
        self.vae_to_lm = nn.Linear(_AUDIO_LATENT_DIM, hidden_size, bias=False).to(
            device=embedding_weight.device, dtype=embedding_weight.dtype
        )
        self.vae_input_norm = nn.LayerNorm(hidden_size).to(
            device=embedding_weight.device, dtype=embedding_weight.dtype
        )
        # Optional warm start (present in converted raw-pipeline checkpoints,
        # absent in the official Hojo weights). Disable with
        # TTS_SKIP_VAE_TO_LM_INIT=1.
        if (
            not os.environ.get("TTS_SKIP_VAE_TO_LM_INIT")
            and "vae_to_lm.weight" in hojo_state
            and "vae_input_norm.weight" in hojo_state
        ):
            _load_hojo_module_prefix(self.vae_to_lm, hojo_state, "vae_to_lm.")
            _load_hojo_module_prefix(
                self.vae_input_norm, hojo_state, "vae_input_norm."
            )
            logging.info(
                "Warm-started vae_to_lm / vae_input_norm from [%s].", hojo_ckpt
            )
        self.register_buffer("speech_scaling_factor", torch.tensor(float("nan")))
        self.register_buffer("speech_bias_factor", torch.tensor(float("nan")))
        if (
            "speech_scaling_factor" not in hojo_state
            or "speech_bias_factor" not in hojo_state
        ):
            raise RuntimeError(
                "Hojo checkpoint is missing speech_scaling_factor / "
                "speech_bias_factor (required by DiT latent scaling)."
            )
        self.speech_scaling_factor.copy_(
            hojo_state["speech_scaling_factor"].reshape(()).float()
        )
        self.speech_bias_factor.copy_(
            hojo_state["speech_bias_factor"].reshape(()).float()
        )
        # Optional override when a non-Hojo AudioVAE is used: the scaling
        # constants must match the VAE's mu distribution. Point
        # TTS_SPEECH_LATENT_STATS at a JSON file with keys
        # "speech_scaling_factor" / "speech_bias_factor" (see
        # tools/compute_latent_stats.py).
        latent_stats_path = os.environ.get("TTS_SPEECH_LATENT_STATS")
        if latent_stats_path:
            with open(latent_stats_path, "r", encoding="utf-8") as handle:
                latent_stats = json.load(handle)
            self.speech_scaling_factor.copy_(
                torch.tensor(float(latent_stats["speech_scaling_factor"]))
            )
            self.speech_bias_factor.copy_(
                torch.tensor(float(latent_stats["speech_bias_factor"]))
            )
            logging.warning(
                "Overriding speech latent scaling from [%s]: scaling=%.6f, "
                "bias=%.6f (Hojo defaults were scaling=%.6f, bias=%.6f).",
                latent_stats_path,
                self.speech_scaling_factor.item(),
                self.speech_bias_factor.item(),
                hojo_state["speech_scaling_factor"].reshape(()).float().item(),
                hojo_state["speech_bias_factor"].reshape(()).float().item(),
            )

        self.lm_speaker_linear = nn.Linear(
            _LM_SPEAKER_EMBEDDING_DIM, hidden_size, bias=False
        ).to(device=embedding_weight.device, dtype=embedding_weight.dtype)
        self.stop_predictor = nn.Linear(hidden_size, 2).to(
            device=embedding_weight.device, dtype=embedding_weight.dtype
        )
        _load_hojo_module_prefix(
            self.lm_speaker_linear, hojo_state, "lm_speaker_linear."
        )
        _load_hojo_module_prefix(
            self.stop_predictor, hojo_state, "stop_predictor."
        )
        self.speaker_encoder = _load_hojo_speaker_encoder()
        if self.speaker_encoder is not None:
            self.speaker_encoder.to(device=embedding_weight.device, dtype=torch.float32)

        # Unused BCE head kept for API compatibility; frozen.
        self.audio_head = nn.Linear(hidden_size, _AUDIO_LATENT_DIM).to(
            device=embedding_weight.device, dtype=embedding_weight.dtype
        )
        for parameter in self.audio_head.parameters():
            parameter.requires_grad_(False)

        architecture = _load_hojo_architecture(
            os.environ.get("TTS_HOJO_CONFIG", _DEFAULT_HOJO_CONFIG)
        )
        # One LM hidden = one 12.5Hz VAE frame → DiT patch_size=1.
        self.audio_diffusion_head = AudioDiTHead(
            latent_dim=int(architecture.get("acoustic_latent_dim", _AUDIO_LATENT_DIM)),
            cond_dim=hidden_size,
            hidden_dim=int(architecture.get("diff_dit_hidden_dim", 1024)),
            ffn_dim=int(architecture.get("diff_dit_ffn_dim", 4096)),
            num_layers=int(architecture.get("diff_dit_layers", 4)),
            num_heads=int(architecture.get("diff_dit_num_heads", 16)),
            num_kv_heads=int(architecture.get("diff_dit_num_kv_heads", 2)),
            patch_size=1,
            use_rope=bool(architecture.get("diff_dit_use_rope", True)),
            rope_theta=float(architecture.get("diff_dit_rope_theta", 10000.0)),
            speaker_adaln_zero_enabled=bool(
                architecture.get("diff_dit_speaker_adaln_zero_enabled", True)
            ),
            speaker_embedding_dim=int(
                architecture.get(
                    "diff_dit_speaker_embedding_dim", _LM_SPEAKER_EMBEDDING_DIM
                )
            ),
            cfg_strength_embedding_enabled=bool(
                architecture.get("diff_dit_cfg_strength_embedding_enabled", False)
            ),
            cfg_strength_max=float(architecture.get("diff_dit_cfg_strength_max", 5.0)),
            step_size_embedding_enabled=bool(
                architecture.get("diff_dit_step_size_embedding_enabled", False)
            ),
            step_schedule=str(architecture.get("diff_dit_step_schedule", "uniform")),
        ).to(device=embedding_weight.device, dtype=torch.float32)
        _load_hojo_module_prefix(
            self.audio_diffusion_head, hojo_state, "head."
        )
        logging.info(
            "Enabled raw Hojo path: AudioVAE(%d-d @12.5Hz) -> "
            "vae_to_lm+LN -> LM -> DiT(patch_size=1). No LocEnc / "
            "no local_code_predictor. Trainable: vae_to_lm, vae_input_norm, "
            "lm, lm_speaker_linear, stop_predictor, audio_diffusion_head.",
            self.audio_latent_dim,
        )

    @classmethod
    def _is_codec_state_key(cls, key: str) -> bool:
        return key.startswith(cls._CODEC_STATE_PREFIXES)

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        for key in list(state.keys()):
            if self._is_codec_state_key(key):
                del state[key]
        return state

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        current_state = super().state_dict()
        filtered_state_dict = OrderedDict()
        skipped_missing_key = 0
        skipped_shape_mismatch = []
        skipped_codec_key = 0
        for key, value in state_dict.items():
            if self._is_codec_state_key(key):
                skipped_codec_key += 1
                continue
            if key not in current_state:
                skipped_missing_key += 1
                continue
            if current_state[key].shape != value.shape:
                skipped_shape_mismatch.append(
                    (key, tuple(value.shape), tuple(current_state[key].shape))
                )
                continue
            filtered_state_dict[key] = value

        incompatible = super().load_state_dict(
            filtered_state_dict,
            strict=False,
            assign=assign,
        )
        if skipped_codec_key or skipped_missing_key or skipped_shape_mismatch:
            logging.info(
                "Partially loaded OnlineWavTtsModel state_dict: loaded=%d, "
                "skipped_codec=%d, skipped_unknown=%d, skipped_shape_mismatch=%d.",
                len(filtered_state_dict),
                skipped_codec_key,
                skipped_missing_key,
                len(skipped_shape_mismatch),
            )
            if skipped_shape_mismatch:
                logging.warning(
                    "Skipped shape-mismatched checkpoint keys: %s",
                    skipped_shape_mismatch[:20],
                )
        return incompatible

    @torch.no_grad()
    def _encode_wav_batch(
        self,
        wav: torch.Tensor,
        wav_lengths: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        """Encode wav with Hojo AudioVAE → continuous mu frames [T, 64]."""
        if wav.dim() != 2:
            raise ValueError(f"Expected wav shape [B, T], got {tuple(wav.shape)}")
        device = next(self.lm.parameters()).device
        wav = wav.to(device)
        if wav_lengths is None:
            wav_lengths = torch.full(
                (wav.shape[0],), wav.shape[1], dtype=torch.long, device=device
            )
        else:
            wav_lengths = wav_lengths.to(device)

        codes: list[torch.Tensor] = []
        hop_length = int(
            getattr(self.wav_encoder, "hop_length", _AUDIO_VAE_HOP_LENGTH)
        )
        for idx, sample_len in enumerate(wav_lengths.tolist()):
            sample_wav = wav[idx : idx + 1, : int(sample_len)].unsqueeze(1)  # [1,1,T]
            right_pad = (-sample_wav.shape[-1]) % hop_length
            if right_pad:
                sample_wav = F.pad(sample_wav, (0, right_pad))

            encoded = self.wav_encoder["encoder"](sample_wav)
            mu = encoded["mu"]  # [1, 64, frames]
            sample_code = mu.squeeze(0).transpose(0, 1).contiguous()  # [T, 64]
            if sample_code.dim() == 1:
                sample_code = sample_code.unsqueeze(0)
            if sample_code.shape[-1] != _AUDIO_LATENT_DIM:
                raise ValueError(
                    f"Expected VAE mu dim {_AUDIO_LATENT_DIM}, "
                    f"got {tuple(sample_code.shape)}"
                )
            codes.append(sample_code.to(torch.float32).cpu())
        return codes

    def _append_audio_codes_segment(
        self,
        text_ids: list[torch.Tensor],
        audio_codes: list[torch.Tensor],
        audio_input_mask: list[torch.Tensor],
        speaker_linear_mask: list[torch.Tensor],
        codes: torch.Tensor,
        ref_vae_latents: list[torch.Tensor] | None = None,
        ref_vae_mask: list[torch.Tensor] | None = None,
        latents: torch.Tensor | None = None,
    ) -> None:
        """Append one audio segment.

        Discrete RVQ codes go in ``audio_codes``; when ``latents`` is given the
        same positions are marked in ``ref_vae_mask`` and the continuous Hojo
        VAE mu is stored in ``ref_vae_latents`` (used instead of codes for the
        LM input).
        """
        audio_len = int(codes.shape[0])
        text_ids.append(
            torch.full((audio_len,), self.audio_pad_token_id, dtype=torch.long)
        )
        audio_codes.append(codes.to(torch.long))
        audio_input_mask.append(torch.ones(audio_len, dtype=torch.bool))
        speaker_linear_mask.append(torch.zeros(audio_len, dtype=torch.bool))
        if ref_vae_latents is not None and ref_vae_mask is not None:
            if latents is None:
                latents = torch.zeros(
                    (audio_len, _AUDIO_LATENT_DIM), dtype=torch.float32
                )
                ref_vae_mask.append(torch.zeros(audio_len, dtype=torch.bool))
            else:
                ref_vae_mask.append(torch.ones(audio_len, dtype=torch.bool))
            ref_vae_latents.append(latents.to(torch.float32))

    def _get_rvq_code_embeddings(self, codec_ids: torch.Tensor) -> torch.Tensor:
        """Lookup summed RVQ code embeddings from the frozen tokenizer codebooks.

        Args:
            codec_ids: [..., K] long codes, K = num_code_groups (1 semantic + K-1 acoustic).

        Returns:
            [..., 512] summed code vectors after each branch output projection.
        """
        if codec_ids.shape[-1] != self.num_code_groups:
            raise ValueError(
                f"Expected codec_ids[..., {self.num_code_groups}], "
                f"got {tuple(codec_ids.shape)}"
            )
        codec_ids = codec_ids.long()
        device = codec_ids.device
        sem_emb = self._semantic_codebook_embedding(codec_ids[..., 0], device=device)
        out = sem_emb
        for layer_idx in range(1, self.num_code_groups):
            layer_codes = codec_ids[..., layer_idx].clamp(0, self.codebook_size - 1)
            layer_emb = self._acoustic_codebook_embedding(
                layer_codes, layer_idx - 1, device=device
            )
            out = out + layer_emb
        return out

    def _raw_codebook_embedding(
        self,
        codes: torch.Tensor,
        *,
        semantic: bool,
        layer_idx: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Raw 256-d codebook vector lookup (EMA embed_sum / cluster_usage)."""
        quantizer = self.wav_encoder["codec"].official_rvq.encoder.quantizer
        branch = (
            quantizer.semantic_residual_vector_quantizer
            if semantic
            else quantizer.acoustic_residual_vector_quantizer
        )
        codebook = branch.layers[layer_idx].codebook
        embed = codebook.embed_sum.to(device=device, dtype=torch.float32)
        usage = codebook.cluster_usage.to(device=device, dtype=torch.float32)
        embed = embed / usage.clamp(min=1e-5).unsqueeze(-1)
        return F.embedding(codes.clamp(0, self.codebook_size - 1), embed)

    def _semantic_codebook_embedding(
        self, codes: torch.Tensor, device: torch.device
    ) -> torch.Tensor:
        """Semantic codebook vector (code_0) mapped to the 512-d decoder space."""
        looked = self._raw_codebook_embedding(
            codes, semantic=True, layer_idx=0, device=device
        )
        return self._apply_quantizer_output_proj(looked, semantic=True)

    def _acoustic_codebook_embedding(
        self, codes: torch.Tensor, layer_idx: int, device: torch.device
    ) -> torch.Tensor:
        """Acoustic codebook vector (code_1 .. code_{K-1}) in the 512-d space."""
        looked = self._raw_codebook_embedding(
            codes, semantic=False, layer_idx=layer_idx, device=device
        )
        return self._apply_quantizer_output_proj(looked, semantic=False)

    def _apply_quantizer_output_proj(
        self, embed: torch.Tensor, semantic: bool
    ) -> torch.Tensor:
        """Map a 256-d code vector through the frozen semantic/acoustic output proj."""
        quantizer = self.wav_encoder["codec"].official_rvq.encoder.quantizer
        branch = (
            quantizer.semantic_residual_vector_quantizer
            if semantic
            else quantizer.acoustic_residual_vector_quantizer
        )
        if branch.output_proj is None:
            return embed
        weight = branch.output_proj.weight.detach().squeeze(-1)
        weight = weight.to(device=embed.device, dtype=embed.dtype)
        return embed @ weight.transpose(0, 1)

    @torch.no_grad()
    def _encode_speaker_embeddings(
        self,
        ref_wav: torch.Tensor,
        ref_wav_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        """ECAPA 256-d embeddings from reference wav, or zeros if encoder is missing."""
        batch_size = int(ref_wav.shape[0])
        if self.speaker_encoder is None:
            return torch.zeros(
                (batch_size, _LM_SPEAKER_EMBEDDING_DIM), dtype=torch.float32
            )

        device = next(self.speaker_encoder.parameters()).device
        speaker_sr = int(self.speaker_encoder.sample_rate)
        wav_sr = int(constants.CODEC_SAMPLE_RATE)
        if ref_wav_lengths is None:
            ref_wav_lengths = torch.full(
                (batch_size,), ref_wav.shape[1], dtype=torch.long
            )

        # Batched GPU resample of the whole batch (previously each sample was
        # moved to CPU and sinc-resampled there — the main CPU hotspot).
        ref_wav = ref_wav.to(device=device, dtype=torch.float32)
        ref_wav_lengths = ref_wav_lengths.to(device)
        if wav_sr != speaker_sr:
            import torchaudio.functional as audio_functional

            resampled = audio_functional.resample(ref_wav, wav_sr, speaker_sr)
            # torchaudio output length for a sample of length L is
            # ceil(L * speaker_sr / wav_sr); match it for per-sample slicing.
            new_lengths = torch.div(
                ref_wav_lengths * speaker_sr + wav_sr - 1,
                wav_sr,
                rounding_mode="floor",
            )
        else:
            resampled = ref_wav
            new_lengths = ref_wav_lengths

        embeddings = []
        max_samples = int(_SPEAKER_REF_MAX_SECONDS * speaker_sr)
        for idx, sample_len in enumerate(new_lengths.tolist()):
            sample = resampled[idx, : int(sample_len)]
            sample = sample[:max_samples]
            sample = _repeat_past_min_seconds(sample, speaker_sr)
            output = self.speaker_encoder(
                sample.unsqueeze(0),
                int(speaker_sr),
            )
            embeddings.append(output["embedding"].float().squeeze(0))
        return torch.stack(embeddings, dim=0)

    def _tokenize_text(self, text: str) -> torch.Tensor:
        encoded = self.tokenizer.encode(text, add_special_tokens=False)
        if isinstance(encoded, torch.Tensor):
            return encoded.to(torch.long).reshape(-1)
        return torch.tensor(encoded, dtype=torch.long)

    def _append_segment(
        self,
        text_ids: list[torch.Tensor],
        audio_bits: list[torch.Tensor],
        audio_input_mask: list[torch.Tensor],
        speaker_linear_mask: list[torch.Tensor],
        token_ids: torch.Tensor,
    ) -> None:
        length = int(token_ids.shape[0])
        text_ids.append(token_ids.to(torch.long))
        audio_bits.append(
            torch.zeros((length, self.audio_bits_dim), dtype=torch.float32)
        )
        audio_input_mask.append(torch.zeros(length, dtype=torch.bool))
        speaker_linear_mask.append(torch.zeros(length, dtype=torch.bool))

    def _append_speaker_slot(
        self,
        text_ids: list[torch.Tensor],
        audio_bits: list[torch.Tensor],
        audio_input_mask: list[torch.Tensor],
        speaker_linear_mask: list[torch.Tensor],
    ) -> None:
        text_ids.append(
            torch.tensor([self.audio_pad_token_id], dtype=torch.long)
        )
        audio_bits.append(
            torch.zeros((1, self.audio_bits_dim), dtype=torch.float32)
        )
        audio_input_mask.append(torch.zeros(1, dtype=torch.bool))
        speaker_linear_mask.append(torch.ones(1, dtype=torch.bool))

    def _append_audio_segment(
        self,
        text_ids: list[torch.Tensor],
        audio_bits: list[torch.Tensor],
        audio_input_mask: list[torch.Tensor],
        speaker_linear_mask: list[torch.Tensor],
        bits: torch.Tensor,
    ) -> None:
        audio_len = int(bits.shape[0])
        text_ids.append(
            torch.full((audio_len,), self.audio_pad_token_id, dtype=torch.long)
        )
        audio_bits.append(bits.to(torch.float32))
        audio_input_mask.append(torch.ones(audio_len, dtype=torch.bool))
        speaker_linear_mask.append(torch.zeros(audio_len, dtype=torch.bool))

    def _compile_batch(
        self,
        transcript: list[str],
        wav: torch.Tensor,
        wav_lengths: torch.Tensor | None = None,
        ref_wav: torch.Tensor | None = None,
        ref_wav_lengths: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if len(transcript) != wav.shape[0]:
            raise ValueError(
                f"Batch mismatch: {len(transcript)} transcripts vs {wav.shape[0]} wavs."
            )
        if ref_wav is None:
            raise ValueError(
                "Hojo training packing requires ref_wav (voice_clone prompt)."
            )
        if ref_wav.shape[0] != wav.shape[0]:
            raise ValueError(
                f"Batch mismatch between wav and ref_wav batch size: "
                f"{wav.shape[0]} vs {ref_wav.shape[0]}."
            )
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            raise ValueError("Tokenizer pad_token_id is None.")

        codes_batch = self._encode_wav_batch(wav, wav_lengths)
        ref_codes_batch = self._encode_wav_batch(ref_wav, ref_wav_lengths)
        speaker_embeddings = self._encode_speaker_embeddings(ref_wav, ref_wav_lengths)

        input_text_ids_list = []
        input_audio_bits_list = []
        text_labels_list = []
        audio_labels_list = []
        audio_loss_mask_list = []
        stop_labels_list = []
        speech_mask_list = []
        speaker_linear_mask_list = []
        attention_mask_list = []
        speaker_embedding_list = []

        for sample_idx, (text, audio_bits) in enumerate(zip(transcript, codes_batch)):
            curr_ref_audio_bits = ref_codes_batch[sample_idx]
            if curr_ref_audio_bits.numel() == 0 or audio_bits.numel() == 0:
                continue

            text_ids_parts: list[torch.Tensor] = []
            audio_bits_parts: list[torch.Tensor] = []
            audio_input_mask_parts: list[torch.Tensor] = []
            speaker_linear_mask_parts: list[torch.Tensor] = []

            self._append_segment(
                text_ids_parts,
                audio_bits_parts,
                audio_input_mask_parts,
                speaker_linear_mask_parts,
                self._tokenize_text(_VOICE_CLONE_PREFIX),
            )
            self._append_speaker_slot(
                text_ids_parts,
                audio_bits_parts,
                audio_input_mask_parts,
                speaker_linear_mask_parts,
            )
            self._append_segment(
                text_ids_parts,
                audio_bits_parts,
                audio_input_mask_parts,
                speaker_linear_mask_parts,
                self._tokenize_text(_VOICE_CLONE_AFTER_SPEAKER),
            )
            self._append_audio_segment(
                text_ids_parts,
                audio_bits_parts,
                audio_input_mask_parts,
                speaker_linear_mask_parts,
                curr_ref_audio_bits,
            )
            self._append_segment(
                text_ids_parts,
                audio_bits_parts,
                audio_input_mask_parts,
                speaker_linear_mask_parts,
                self._tokenize_text(
                    f"<|im_end|>\ntext input:\n{text}\n{_HOJO_TEXT_SUFFIX_TOKEN}"
                ),
            )
            target_audio_start = sum(int(part.shape[0]) for part in text_ids_parts)
            self._append_audio_segment(
                text_ids_parts,
                audio_bits_parts,
                audio_input_mask_parts,
                speaker_linear_mask_parts,
                audio_bits,
            )
            target_audio_end = target_audio_start + int(audio_bits.shape[0])

            full_text_ids = torch.cat(text_ids_parts)[: self.max_seq_len]
            full_audio_bits = torch.cat(audio_bits_parts)[: self.max_seq_len]
            full_speech_mask = torch.cat(audio_input_mask_parts)[: self.max_seq_len]
            full_speaker_mask = torch.cat(speaker_linear_mask_parts)[: self.max_seq_len]
            if full_text_ids.shape[0] < 2:
                continue

            target_audio_start = min(target_audio_start, int(full_text_ids.shape[0]))
            target_audio_end = min(target_audio_end, int(full_text_ids.shape[0]))
            if target_audio_end <= target_audio_start:
                continue

            full_target_audio_mask = torch.zeros(
                int(full_text_ids.shape[0]), dtype=torch.bool
            )
            full_target_audio_mask[target_audio_start:target_audio_end] = True

            input_text_ids = full_text_ids[:-1]
            input_audio_bits = full_audio_bits[:-1]
            speech_mask = full_speech_mask[:-1]
            speaker_linear_mask = full_speaker_mask[:-1]
            audio_labels = full_audio_bits[1:].clone()
            audio_loss_mask = full_target_audio_mask[1:].clone()
            text_labels = torch.full_like(
                input_text_ids, constants.LOSS_IGNORE_TOKEN_ID
            )
            stop_labels = torch.zeros_like(input_text_ids, dtype=torch.long)
            last_target_index = target_audio_end - 1
            if 0 <= last_target_index - 1 < stop_labels.shape[0]:
                stop_labels[last_target_index - 1] = 1

            input_text_ids_list.append(input_text_ids)
            input_audio_bits_list.append(input_audio_bits)
            text_labels_list.append(text_labels)
            audio_labels_list.append(audio_labels)
            audio_loss_mask_list.append(audio_loss_mask)
            stop_labels_list.append(stop_labels)
            speech_mask_list.append(speech_mask)
            speaker_linear_mask_list.append(speaker_linear_mask)
            attention_mask_list.append(torch.ones_like(input_text_ids))
            speaker_embedding_list.append(speaker_embeddings[sample_idx])

        if not input_text_ids_list:
            raise ValueError("Hojo packing produced an empty batch.")

        device = next(self.lm.parameters()).device
        return {
            "input_text_ids": torch.nn.utils.rnn.pad_sequence(
                input_text_ids_list, batch_first=True, padding_value=pad_token_id
            ).to(device),
            "input_audio_bits": torch.nn.utils.rnn.pad_sequence(
                input_audio_bits_list, batch_first=True, padding_value=0.0
            ).to(device),
            "text_labels": torch.nn.utils.rnn.pad_sequence(
                text_labels_list,
                batch_first=True,
                padding_value=constants.LOSS_IGNORE_TOKEN_ID,
            ).to(device),
            "audio_labels": torch.nn.utils.rnn.pad_sequence(
                audio_labels_list, batch_first=True, padding_value=0.0
            ).to(device),
            "audio_loss_mask": torch.nn.utils.rnn.pad_sequence(
                audio_loss_mask_list, batch_first=True, padding_value=False
            ).to(device),
            "stop_labels": torch.nn.utils.rnn.pad_sequence(
                stop_labels_list, batch_first=True, padding_value=0
            ).to(device),
            "speech_mask": torch.nn.utils.rnn.pad_sequence(
                speech_mask_list, batch_first=True, padding_value=False
            ).to(device),
            "speaker_linear_mask": torch.nn.utils.rnn.pad_sequence(
                speaker_linear_mask_list, batch_first=True, padding_value=False
            ).to(device),
            "attention_mask": torch.nn.utils.rnn.pad_sequence(
                attention_mask_list, batch_first=True, padding_value=0
            ).to(device),
            "speaker_embeddings": torch.stack(speaker_embedding_list, dim=0).to(
                device
            ),
        }

    def _build_inputs_embeds(
        self,
        input_text_ids: torch.Tensor,
        input_audio_bits: torch.Tensor,
        speech_mask: torch.Tensor,
        speaker_linear_mask: torch.Tensor,
        speaker_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        text_embeds = self.lm.get_input_embeddings()(input_text_ids)
        audio_bits = input_audio_bits.to(
            device=text_embeds.device, dtype=self.acoustic_embedding_dtype()
        )
        audio_embeds = self.embed_acoustic_latents(audio_bits).to(text_embeds.dtype)
        speech_mask = speech_mask.to(device=text_embeds.device)
        embeds = text_embeds.clone()
        if bool(speech_mask.any()):
            embeds[speech_mask] = audio_embeds[speech_mask]

        speaker_linear_mask = speaker_linear_mask.to(device=text_embeds.device)
        if bool(speaker_linear_mask.any()):
            projected = self.lm_speaker_linear(
                speaker_embeddings.to(
                    device=text_embeds.device,
                    dtype=self.lm_speaker_linear.weight.dtype,
                )
            ).to(text_embeds.dtype)
            slot_counts = speaker_linear_mask.sum(dim=1)
            if bool((slot_counts != 1).any()) or int(projected.shape[0]) != int(
                speaker_linear_mask.shape[0]
            ):
                raise ValueError(
                    "Each packed sample must contain exactly one speaker-linear slot."
                )
            embeds[speaker_linear_mask] = projected
        return embeds

    def acoustic_embedding_dtype(self) -> torch.dtype:
        return self.vae_to_lm.weight.dtype

    def embed_acoustic_latents(self, speech_tensor: torch.Tensor) -> torch.Tensor:
        """Project VAE mu frames into LM space: Linear(64→H) + LayerNorm."""
        if self.vae_to_lm is None or self.vae_input_norm is None:
            raise RuntimeError("vae_to_lm / vae_input_norm are not initialized.")
        latents = speech_tensor.to(dtype=self.acoustic_embedding_dtype())
        if latents.size(-1) != _AUDIO_LATENT_DIM:
            raise ValueError(
                f"Expected VAE mu last-dim={_AUDIO_LATENT_DIM}, got {tuple(latents.shape)}"
            )
        return self.vae_input_norm(self.vae_to_lm(latents))

    def _scale_acoustic_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return (latents + self.speech_bias_factor) * self.speech_scaling_factor

    def _unscale_acoustic_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return latents / self.speech_scaling_factor - self.speech_bias_factor

    def _to_dit_patch(self, latents: torch.Tensor) -> torch.Tensor:
        # patch_size=1: one [64] frame -> [1, 64] DiT patch.
        if latents.dim() == 2 and latents.size(-1) == _AUDIO_LATENT_DIM:
            return latents.unsqueeze(1)
        if latents.dim() == 3 and latents.size(-1) == _AUDIO_LATENT_DIM:
            return latents
        raise ValueError(f"Unexpected DiT latent shape: {tuple(latents.shape)}")

    def _pack_target_audio_for_diffusion(
        self,
        hidden_states: torch.Tensor,
        audio_labels: torch.Tensor,
        audio_loss_mask: torch.Tensor,
        speaker_embeddings: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        target_sequences = []
        cond_sequences = []
        prev_sequences = []
        speaker_sequences = []
        for batch_idx in range(int(audio_loss_mask.shape[0])):
            sample_mask = audio_loss_mask[batch_idx]
            if not bool(sample_mask.any()):
                continue
            target = audio_labels[batch_idx, sample_mask]
            cond = hidden_states[batch_idx, sample_mask]
            prev = torch.zeros_like(target)
            if int(target.shape[0]) > 1:
                prev[1:] = target[:-1]
            target_sequences.append(target)
            cond_sequences.append(cond)
            prev_sequences.append(prev)
            speaker_sequences.append(
                speaker_embeddings[batch_idx : batch_idx + 1].expand(
                    int(target.shape[0]), -1
                )
            )
        if not target_sequences:
            return None

        target = torch.cat(target_sequences, dim=0)
        cond = torch.cat(cond_sequences, dim=0)
        prev_cond = torch.cat(prev_sequences, dim=0)
        speaker = torch.cat(speaker_sequences, dim=0)
        target = self._scale_acoustic_latents(target)
        prev_cond = self._scale_acoustic_latents(prev_cond)
        # Hojo starts AR from zeros in DiT (scaled) space, not scaled(zero mu).
        offset = 0
        for sample_target in target_sequences:
            prev_cond[offset].zero_()
            offset += int(sample_target.shape[0])
        return target, cond, prev_cond, speaker

    def _apply_dit_condition_dropout(
        self,
        z: torch.Tensor,
        speaker: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Drop LM/speaker conditions with p=0.1; keep previous patch (CFG uncond)."""
        if not self.training or _AUDIO_DIFFUSION_COND_DROP_PROB <= 0.0:
            return z, speaker
        drop_mask = (
            torch.rand((z.size(0), 1), device=z.device) < _AUDIO_DIFFUSION_COND_DROP_PROB
        )
        z = torch.where(drop_mask, torch.zeros_like(z), z)
        speaker = torch.where(drop_mask, torch.zeros_like(speaker), speaker)
        return z, speaker

    def _hojo_dit_loss(
        self,
        target: torch.Tensor,
        cond: torch.Tensor,
        prev_cond: torch.Tensor,
        speaker_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        target_patch = self._to_dit_patch(target.float())
        prev_patch = self._to_dit_patch(prev_cond.float())
        z = cond.reshape(cond.size(0), -1).float()
        speaker = speaker_embeddings.float()
        if _AUDIO_DIFFUSION_NUM_TIME_SAMPLES > 1:
            repeats = int(_AUDIO_DIFFUSION_NUM_TIME_SAMPLES)
            target_patch = target_patch.repeat_interleave(repeats, dim=0)
            prev_patch = prev_patch.repeat_interleave(repeats, dim=0)
            z = z.repeat_interleave(repeats, dim=0)
            speaker = speaker.repeat_interleave(repeats, dim=0)
        z, speaker = self._apply_dit_condition_dropout(z, speaker)
        # Base Hojo: t = sigmoid(u), u ~ N(0, 1) (logit-normal).
        t = torch.sigmoid(
            torch.randn(
                (target_patch.size(0),),
                device=target_patch.device,
                dtype=torch.float32,
            )
        )
        noise = torch.randn_like(target_patch)
        t_view = t.view(-1, 1, 1)
        xt = (1.0 - t_view) * noise + t_view * target_patch
        velocity = target_patch - noise
        predicted = self.audio_diffusion_head._predict(
            xt,
            t,
            z,
            prev_patch,
            speaker_embedding=speaker,
        )
        return torch.mean((predicted.float() - velocity.float()) ** 2)

    def _hojo_dit_sample(
        self,
        cond: torch.Tensor,
        prev_cond: torch.Tensor | None = None,
        speaker_embeddings: torch.Tensor | None = None,
        num_sampling_steps: int = 10,
        cfg_scale: float = 0.0,
    ) -> torch.Tensor:
        z = cond.reshape(cond.size(0), -1).float()
        if prev_cond is None:
            dit_cond = None
        else:
            dit_cond = self._to_dit_patch(prev_cond.float())
        sampled = self.audio_diffusion_head.sample(
            z,
            cfg=float(cfg_scale),
            num_sampling_steps=int(num_sampling_steps),
            cond=dit_cond,
            speaker_embedding=(
                None if speaker_embeddings is None else speaker_embeddings.float()
            ),
        )
        sampled = sampled.reshape(sampled.size(0), _AUDIO_LATENT_DIM)
        return self._unscale_acoustic_latents(sampled)

    def _unpack_sampled_audio_from_diffusion(
        self,
        sampled_audio_bits: torch.Tensor,
        audio_loss_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Restore flat [N, 1, D] diffusion samples to [B, T, D] batch layout."""
        batch_size, seq_len = audio_loss_mask.shape
        sampled = sampled_audio_bits.squeeze(1)
        out = torch.zeros(
            batch_size,
            seq_len,
            sampled.shape[-1],
            device=sampled.device,
            dtype=sampled.dtype,
        )
        offset = 0
        for batch_idx in range(batch_size):
            sample_mask = audio_loss_mask[batch_idx]
            if not bool(sample_mask.any()):
                continue
            num_frames = int(sample_mask.sum().item())
            out[batch_idx, sample_mask] = sampled[offset : offset + num_frames]
            offset += num_frames
        return out

    @torch.no_grad()
    def sample_audio_bits(
        self,
        cond_hidden_states: torch.Tensor,
        num_sampling_steps: int = 10,
        quantize: bool = False,
        init: str = "zero",
        sampler: str = "euler",
        sde_noise_scale: float = 1.0,
        cfg_scale: float = 0.0,
        previous_cond: torch.Tensor | None = None,
        speaker_embeddings: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del init, sampler, sde_noise_scale
        sampled = self._hojo_dit_sample(
            cond_hidden_states,
            prev_cond=previous_cond,
            speaker_embeddings=speaker_embeddings,
            num_sampling_steps=num_sampling_steps,
            cfg_scale=cfg_scale,
        )
        sampled = sampled.unsqueeze(1)
        if not quantize:
            return sampled
        return torch.where(
            sampled > 0,
            torch.ones_like(sampled),
            -torch.ones_like(sampled),
        )

    @torch.no_grad()
    def _debug_write_vq_wav(self, vq_code: torch.Tensor, output_path: str) -> None:
        import soundfile as sf

        decoder = self.wav_encoder["decoder"]
        # Continuous VAE mu frames: [B, T, 64] or [T, 64].
        if vq_code.dim() == 2:
            vq_code = vq_code.unsqueeze(0)
        latents = vq_code.to(
            device=next(decoder.parameters()).device,
            dtype=next(decoder.parameters()).dtype,
        )
        if latents.shape[-1] != _AUDIO_LATENT_DIM:
            raise ValueError(
                f"Expected VAE mu [B, T, {_AUDIO_LATENT_DIM}], got {tuple(latents.shape)}"
            )
        latents = latents.transpose(1, 2)  # [B, 64, T]
        recon = decoder(latents).squeeze(0).squeeze(0).float().cpu().numpy()
        sample_rate = int(getattr(self.wav_encoder, "sample_rate", 24000))
        sf.write(output_path, recon, sample_rate)

    @torch.no_grad()
    def _debug_autoregressive_generate(
        self,
        input_text_ids: torch.Tensor,
        input_audio_bits: torch.Tensor,
        audio_loss_mask: torch.Tensor,
        output_dir: str,
    ) -> None:
        if not bool(audio_loss_mask.any()):
            return

        max_samples = int(os.environ.get("TTS_DEBUG_AR_MAX_SAMPLES", "12"))
        was_training = self.lm.training
        self.lm.eval()
        try:
            for idx in range(min(int(input_text_ids.shape[0]), max_samples)):
                sample_mask = audio_loss_mask[idx]
                if not bool(sample_mask.any()):
                    continue

                start_positions = (
                    input_text_ids[idx] == self.endofprompt_id
                ).nonzero(as_tuple=False)
                if start_positions.numel() == 0:
                    print(f"[debug ar] sample {idx}: <|endofprompt|> not found")
                    continue

                target_len = int(sample_mask.sum().item())
                max_steps = int(os.environ.get("TTS_DEBUG_AR_MAX_STEPS", str(target_len)))
                start_pos = int(start_positions[-1].item())
                cur_text_ids = input_text_ids[idx : idx + 1, : start_pos + 1].clone()
                cur_audio_bits = input_audio_bits[idx : idx + 1, : start_pos + 1].clone()
                generated_bits = []
                stop_reason = "max_steps"
                first_non_audio_token = None

                for step in range(max_steps):
                    cur_audio_loss_mask = torch.zeros(
                        cur_text_ids.shape,
                        dtype=torch.bool,
                        device=cur_text_ids.device,
                    )
                    cur_speech_mask = cur_audio_bits.abs().sum(dim=-1).gt(0)
                    cur_speaker_mask = torch.zeros_like(cur_text_ids, dtype=torch.bool)
                    inputs_embeds = self._build_inputs_embeds(
                        input_text_ids=cur_text_ids,
                        input_audio_bits=cur_audio_bits,
                        speech_mask=cur_speech_mask,
                        speaker_linear_mask=cur_speaker_mask,
                        speaker_embeddings=torch.zeros(
                            (1, _LM_SPEAKER_EMBEDDING_DIM),
                            device=cur_text_ids.device,
                            dtype=torch.float32,
                        ),
                    )
                    outputs = self.lm(
                        inputs_embeds=inputs_embeds,
                        attention_mask=torch.ones_like(cur_text_ids),
                        output_hidden_states=True,
                        return_dict=True,
                    )
                    last_hidden = outputs.hidden_states[-1][:, -1, :]
                    if int(self.stop_predictor(last_hidden).argmax(dim=-1).item()) == 1:
                        stop_reason = f"end_at_{step}"
                        break

                    next_bits = self.sample_audio_bits(last_hidden.unsqueeze(1)).squeeze(1)
                    generated_bits.append(next_bits.squeeze(0).detach().cpu())

                    next_text_ids = torch.full(
                        (1, 1),
                        self.audio_pad_token_id,
                        device=cur_text_ids.device,
                        dtype=cur_text_ids.dtype,
                    )
                    cur_text_ids = torch.cat([cur_text_ids, next_text_ids], dim=1)
                    cur_audio_bits = torch.cat(
                        [cur_audio_bits, next_bits.unsqueeze(1).to(cur_audio_bits.dtype)],
                        dim=1,
                    )

                if not generated_bits:
                    print(f"[debug ar] sample {idx}: generated no audio, {stop_reason}")
                    continue

                vq_code = torch.stack(generated_bits, dim=0).unsqueeze(0)
                output_path = os.path.join(
                    output_dir,
                    f"ar_recon_wav_batch_{idx}_{len(generated_bits)}_{stop_reason}.wav",
                )
                self._debug_write_vq_wav(vq_code, output_path)
                print(
                    f"[debug ar] sample {idx}: wrote {output_path}, "
                    f"target_len={target_len}, generated_len={len(generated_bits)}, "
                    f"stop={stop_reason}, first_non_audio_token={first_non_audio_token}"
                )
        finally:
            if was_training:
                self.lm.train()

    def _replace_target_audio_with_sampled_context(
        self,
        input_text_ids: torch.Tensor,
        input_audio_bits: torch.Tensor,
        audio_labels: torch.Tensor,
        audio_loss_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        speech_mask: torch.Tensor,
        speaker_linear_mask: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        lm_kwargs: dict,
    ) -> torch.Tensor:
        """Replace target-audio teacher forcing with sampled latents.

        Extra LM/DiT forwards stay in inference_mode so they are not part of the
        DDP autograd graph. The clone returned here is a normal tensor used as
        a constant input to the single training forward.
        """
        ### 现在不用 先不使用context，只是保留这个逻辑
        context_rounds = 0
        # context_rounds = random.randint(0, 2)
        if context_rounds <= 0:
            return input_audio_bits

        with torch.inference_mode():
            replaced = input_audio_bits.clone()
            inputs_embeds = self._build_inputs_embeds(
                input_text_ids=input_text_ids,
                input_audio_bits=replaced,
                speech_mask=speech_mask,
                speaker_linear_mask=speaker_linear_mask,
                speaker_embeddings=speaker_embeddings,
            )
            for _ in range(context_rounds):
                outputs = self.lm.model(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    return_dict=True,
                    **lm_kwargs,
                )
                diffusion_inputs = self._pack_target_audio_for_diffusion(
                    hidden_states=outputs.last_hidden_state,
                    audio_labels=audio_labels,
                    audio_loss_mask=audio_loss_mask,
                    speaker_embeddings=speaker_embeddings,
                )
                if diffusion_inputs is None:
                    break
                _, diffusion_cond, diffusion_prev, diffusion_speaker = diffusion_inputs
                sampled_audio_bits = self._hojo_dit_sample(
                    diffusion_cond,
                    prev_cond=diffusion_prev,
                    speaker_embeddings=diffusion_speaker,
                ).unsqueeze(1)
                sampled_batch = self._unpack_sampled_audio_from_diffusion(
                    sampled_audio_bits,
                    audio_loss_mask,
                )
                replace_mask = audio_loss_mask[:, :-1].unsqueeze(-1)
                replaced[:, 1:] = torch.where(
                    replace_mask,
                    sampled_batch[:, :-1],
                    replaced[:, 1:],
                )
                inputs_embeds = self._build_inputs_embeds(
                    input_text_ids=input_text_ids,
                    input_audio_bits=replaced,
                    speech_mask=speech_mask,
                    speaker_linear_mask=speaker_linear_mask,
                    speaker_embeddings=speaker_embeddings,
                )
        return replaced.clone()

    def _forward_multimodal_batch(
        self,
        input_text_ids: torch.Tensor,
        input_audio_bits: torch.Tensor,
        text_labels: torch.Tensor,
        audio_labels: torch.Tensor,
        audio_loss_mask: torch.Tensor,
        attention_mask: torch.Tensor,
        stop_labels: torch.Tensor,
        speech_mask: torch.Tensor,
        speaker_linear_mask: torch.Tensor,
        speaker_embeddings: torch.Tensor,
        **kwargs,
    ) -> SimpleNamespace:
        kwargs = dict(kwargs)
        kwargs.setdefault("use_cache", False)
        # Sampled context replacement must not build a second autograd graph.
        # DDP find_unused_parameters marks a param ready once per iteration;
        # extra lm/LocEnc/DiT forwards in this same forward() would trip
        # "marked as ready twice" (often reported on stop_predictor.*).
        if self.training:
            input_audio_bits = self._replace_target_audio_with_sampled_context(
                input_text_ids=input_text_ids,
                input_audio_bits=input_audio_bits,
                audio_labels=audio_labels,
                audio_loss_mask=audio_loss_mask,
                attention_mask=attention_mask,
                speech_mask=speech_mask,
                speaker_linear_mask=speaker_linear_mask,
                speaker_embeddings=speaker_embeddings,
                lm_kwargs=kwargs,
            )

        inputs_embeds = self._build_inputs_embeds(
            input_text_ids=input_text_ids,
            input_audio_bits=input_audio_bits,
            speech_mask=speech_mask,
            speaker_linear_mask=speaker_linear_mask,
            speaker_embeddings=speaker_embeddings,
        )

        #### 正常前向（每个 DDP iteration 只走这一次带梯度的 LM forward）
        outputs = self.lm.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            return_dict=True,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        text_loss_mask = text_labels != constants.LOSS_IGNORE_TOKEN_ID
        if bool(text_loss_mask.any()):
            text_logits = self.lm.lm_head(hidden_states[text_loss_mask])
            text_loss = F.cross_entropy(
                text_logits.float(),
                text_labels[text_loss_mask],
            )
        else:
            text_loss = hidden_states.sum() * 0.0

        if bool(audio_loss_mask.any()):
            if _AUDIO_BCE_LOSS_WEIGHT > 0.0: ## 现在不用
                audio_logits = self.audio_head(hidden_states)
                audio_targets = ((audio_labels + 1.0) * 0.5).clamp(0.0, 1.0)
                audio_bce_loss = F.binary_cross_entropy_with_logits(
                    audio_logits[audio_loss_mask].float(),
                    audio_targets[audio_loss_mask].float(),
                )
            else:
                audio_bce_loss = hidden_states.new_zeros(())
            diffusion_inputs = self._pack_target_audio_for_diffusion(
                hidden_states=hidden_states,
                audio_labels=audio_labels,
                audio_loss_mask=audio_loss_mask,
                speaker_embeddings=speaker_embeddings,
            )
            if diffusion_inputs is None:
                audio_diffusion_loss = audio_bce_loss.new_zeros(())
            else:
                diffusion_target, diffusion_cond, diffusion_prev, diffusion_speaker = (
                    diffusion_inputs
                )
                audio_diffusion_loss = self._hojo_dit_loss(
                    diffusion_target,
                    diffusion_cond,
                    diffusion_prev,
                    diffusion_speaker,
                ) 

            audio_loss = (
                _AUDIO_BCE_LOSS_WEIGHT * audio_bce_loss
                + _AUDIO_DIFFUSION_LOSS_WEIGHT * audio_diffusion_loss
            )
            stop_logits = self.stop_predictor(hidden_states[audio_loss_mask])
            stop_loss = F.cross_entropy(
                stop_logits.float(),
                stop_labels[audio_loss_mask],
            )
        else:
            audio_loss = text_loss.new_zeros(())
            audio_diffusion_loss = text_loss.new_zeros(())
            stop_loss = text_loss.new_zeros(())
        # loss = text_loss + _AUDIO_LOSS_WEIGHT * audio_loss + stop_loss
        loss =  _AUDIO_LOSS_WEIGHT * audio_loss + stop_loss
        # Keep DDP reducers happy without find_unused_parameters (context sampling
        # does extra module forwards; unused-param hooks then fire twice).
        # loss = loss + self.lm.lm_head.weight.reshape(-1)[0] * 0.0
        if not bool(audio_loss_mask.any()):
            loss = (
                loss
                + self.stop_predictor.weight.reshape(-1)[0] * 0.0
                + next(self.audio_diffusion_head.parameters()).reshape(-1)[0] * 0.0
            )

        return SimpleNamespace(
            loss=loss,
            # tts_loss=loss.detach(),
            stop_loss=stop_loss.detach(),
            audio_diffusion_loss=audio_diffusion_loss.detach(),
        )

    def forward(self, **kwargs):
        has_input_ids = kwargs.get("input_ids", None) is not None
        has_inputs_embeds = kwargs.get("inputs_embeds", None) is not None
        if has_input_ids or has_inputs_embeds:
            return self.lm(**kwargs)

        transcript = kwargs.pop("transcript", None)
        wav = kwargs.pop("wav", None)
        wav_lengths = kwargs.pop("wav_lengths", None)
        kwargs.pop("wav_attention_mask", None)
        kwargs.pop("duration", None)
        kwargs.pop("ref_transcript", None)
        ref_wav = kwargs.pop("ref_wav", None)
        ref_wav_lengths = kwargs.pop("ref_wav_lengths", None)
        kwargs.pop("ref_wav_attention_mask", None)
        kwargs.pop("ref_duration", None)
        kwargs.pop("ref_code_len", None)
        kwargs.pop("code_len", None)

        if transcript is None or wav is None:
            raise ValueError(
                "OnlineWavTtsModel expects either input_ids or (transcript, wav)."
            )
        lm_batch = self._compile_batch(
            transcript=transcript,
            wav=wav,
            wav_lengths=wav_lengths,
            ref_wav=ref_wav,
            ref_wav_lengths=ref_wav_lengths,
        )
        return self._forward_multimodal_batch(**lm_batch, **kwargs)

    def generate(self, *args, **kwargs):
        return self.lm.generate(*args, **kwargs)

    @staticmethod
    def _freeze_module(module: torch.nn.Module | None) -> None:
        if module is None:
            return
        module.eval()
        for parameter in module.parameters():
            parameter.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        # VAE / speaker encoder stay frozen feature extractors.
        if self.speaker_encoder is not None:
            self.speaker_encoder.eval()
        self.wav_encoder.eval()
        for parameter in self.wav_encoder.parameters():
            parameter.requires_grad_(False)
        return self


def keep_hojo_fp32_modules(model: torch.nn.Module) -> torch.nn.Module:
    """Keep VAE / speaker encoder / DiT in fp32 after Fabric precision conversion."""
    unwrapped = model
    for _ in range(4):
        inner = getattr(unwrapped, "module", None)
        if inner is None or inner is unwrapped:
            break
        unwrapped = inner
    for attr in (
        "audio_diffusion_head",
        "speaker_encoder",
        "wav_encoder",
    ):
        module = getattr(unwrapped, attr, None)
        if module is not None:
            module.to(dtype=torch.float32)
    return model


def maybe_wrap_online_tts_model(
    model: torch.nn.Module,
    tokenizer: transformers.PreTrainedTokenizerBase | None,
    max_seq_len: int | None,
    ignore_audio_prompt_seconds: float = 0.0,
) -> torch.nn.Module:
    if tokenizer is None or max_seq_len is None:
        return model
    wav_encoder = getattr(model, "wav_encoder", None)
    if wav_encoder is None:
        return model
    wrapped = OnlineWavTtsModel(
        lm=model,
        wav_encoder=wav_encoder,
        tokenizer=tokenizer,
        max_seq_len=int(max_seq_len),
        ignore_audio_prompt_seconds=ignore_audio_prompt_seconds,
    )
    logging.info(
        "Wrapped LM into OnlineWavTtsModel with ignore_audio_prompt_seconds=%.2f.",
        ignore_audio_prompt_seconds,
    )
    return wrapped


def warm_start_model(
    model: torch.nn.Module,
    checkpoint_path: str | None,
    allowed_prefixes: tuple[str, ...] = (
        "lm.",
        "vae_to_lm.",
        "vae_input_norm.",
        "audio_head.",
        "audio_diffusion_head.",
    ),
) -> torch.nn.Module:
    """Partially initializes stage-2 weights from a v4 first-stage checkpoint."""
    if checkpoint_path is None:
        logging.info("Warm-start checkpoint path is not set; skipping warm-start.")
        return model
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Warm-start checkpoint does not exist: {checkpoint_path}")

    logging.info(
        "Loading warm-start checkpoint from [%s] with allowed prefixes: %s.",
        checkpoint_path,
        allowed_prefixes,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_state = checkpoint.get("model", checkpoint)
    if not isinstance(checkpoint_state, dict):
        raise ValueError(
            f"Warm-start checkpoint [{checkpoint_path}] does not contain a model state dict."
        )

    current_state = model.state_dict()
    filtered_state = {}
    skipped_prefix = 0
    skipped_missing_key = 0
    skipped_shape_mismatch = []
    partial_rows = {}
    for key, value in checkpoint_state.items():
        if allowed_prefixes and not key.startswith(allowed_prefixes):
            skipped_prefix += 1
            continue
        if key not in current_state:
            skipped_missing_key += 1
            continue
        if current_state[key].shape != value.shape:
            can_partial_copy_rows = (
                key in ("lm.model.embed_tokens.weight", "lm.lm_head.weight")
                and current_state[key].ndim == 2
                and value.ndim == 2
                and current_state[key].shape[1] == value.shape[1]
                and current_state[key].shape[0] >= value.shape[0]
            )
            if can_partial_copy_rows:
                merged_value = current_state[key].detach().cpu().clone()
                merged_value[: value.shape[0]] = value.to(dtype=merged_value.dtype)
                filtered_state[key] = merged_value
                partial_rows[key] = int(value.shape[0])
                continue
            skipped_shape_mismatch.append((key, tuple(value.shape), tuple(current_state[key].shape)))
            continue
        filtered_state[key] = value

    missing_keys, unexpected_keys = model.load_state_dict(filtered_state, strict=False)
    _initialize_stage2_token_rows(model)
    logging.info(
        "Warm-started model from [%s]: loaded=%d, skipped_prefix=%d, "
        "skipped_missing_key=%d, shape_mismatch=%d, partial_rows=%s, "
        "missing_after_load=%d, unexpected=%d.",
        checkpoint_path,
        len(filtered_state),
        skipped_prefix,
        skipped_missing_key,
        len(skipped_shape_mismatch),
        partial_rows,
        len(missing_keys),
        len(unexpected_keys),
    )
    if skipped_shape_mismatch:
        preview = ", ".join(
            f"{key}: {old_shape}->{new_shape}"
            for key, old_shape, new_shape in skipped_shape_mismatch[:5]
        )
        logging.info("Warm-start skipped shape mismatches: %s", preview)
    return model

def _initialize_stage2_token_rows(model: torch.nn.Module) -> None:
    """Seed stage-2 control-token rows from related first-stage tokens."""
    tokenizer = getattr(model, "tokenizer", None)
    lm = getattr(model, "lm", model)
    if tokenizer is None or not hasattr(lm, "get_input_embeddings"):
        return

    copy_pairs = (
        (constants.REF_SPEECH_START_TOKEN, constants.SPEECH_START_TOKEN),
        (constants.TARGET_SPEECH_START_TOKEN, constants.SPEECH_START_TOKEN),
        (constants.REF_SPEECH_END_TOKEN, constants.SPEECH_END_TOKEN),
        (constants.TARGET_SPEECH_END_TOKEN, constants.SPEECH_END_TOKEN),
        (constants.REF_TEXT_START_TOKEN, constants.TEXT_PROMPT_START_TOKEN),
        (constants.TARGET_TEXT_START_TOKEN, constants.TEXT_PROMPT_START_TOKEN),
        (constants.REF_TEXT_END_TOKEN, constants.TEXT_PROMPT_END_TOKEN),
        (constants.TARGET_TEXT_END_TOKEN, constants.TEXT_PROMPT_END_TOKEN),
    )
    input_embeddings = lm.get_input_embeddings()
    lm_head = getattr(lm, "lm_head", None)
    initialized = 0
    with torch.no_grad():
        for dst_token, src_token in copy_pairs:
            dst_id = tokenizer.convert_tokens_to_ids(dst_token)
            src_id = tokenizer.convert_tokens_to_ids(src_token)
            if dst_id == tokenizer.unk_token_id or src_id == tokenizer.unk_token_id:
                continue
            if dst_id >= input_embeddings.weight.shape[0] or src_id >= input_embeddings.weight.shape[0]:
                continue
            input_embeddings.weight[dst_id].copy_(input_embeddings.weight[src_id])
            if lm_head is not None and dst_id < lm_head.weight.shape[0] and src_id < lm_head.weight.shape[0]:
                lm_head.weight[dst_id].copy_(lm_head.weight[src_id])
            initialized += 1
    logging.info("Initialized [%d] stage2 control-token row pair(s).", initialized)


def load_tokenizer_config_and_model(
    checkpoint_path: str,
) -> tuple[
    transformers.PreTrainedTokenizerBase,
    dict,
    torch.nn.Module,
    configuration.LoraConfig | None,
]:
    """Loads tokenizer, config, and model from a checkpoint.

    This is a common pattern used across multiple scripts that load models
    from checkpoints. It handles loading the tokenizer, training config,
    extracting LoRA config if present, and loading the model.

    Args:
        checkpoint_path: Path to the checkpoint file or directory.
        set_pad_token: Whether to set the tokenizer's pad_token to eos_token.

    Returns:
        Tuple of (tokenizer, config, model, lora_config).
    """
    checkpoint_dir = (
        checkpoint_path
        if os.path.isdir(checkpoint_path)
        else os.path.dirname(checkpoint_path)
    )

    # Load tokenizer
    start_time = time.time()
    tokenizer = transformers.AutoTokenizer.from_pretrained(checkpoint_dir)
    logging.info(
        "Tokenizer with size: %d loaded in %.2f seconds.",
        len(tokenizer),
        time.time() - start_time,
    )

    # Load training config
    training_config_file = os.path.join(checkpoint_dir, constants.CONFIG_FILE_NAME)
    with open(training_config_file) as f:
        config = json.load(f)

    # Extract LoRA config if present
    lora_config = None
    if "lora" in config and config["lora"] is not None:
        lora_config = configuration.LoraConfig.from_dict(config["lora"])

    # Load model
    start_time = time.time()
    model = load_model_from_checkpoint(
        model_name=config["modeling"]["parameters"]["model_name"],
        vocab_size=len(tokenizer),
        checkpoint_path=checkpoint_path,
        precision=config["training"]["precision"],
        lora_config=lora_config,
    )
    logging.info("Model loaded in %.2f seconds.", time.time() - start_time)

    return tokenizer, config, model, lora_config


def build_model(
    fabric: lightning_fabric.Fabric,
    model_name: str,
    precision: str,
    vocab_size: int,
    deepspeed: bool = False,
    gradient_checkpointing: bool = False,
) -> torch.nn.Module:
    """Builds a TTS model on top of a pre-trained LLM."""
    cache_dir = caching.get_hf_cache_dir()
    logging.info(
        "Loading pretrained model [%s] using the following HF cache directory: [%s]...",
        model_name,
        cache_dir,
    )

    # TODO: debug why using DDP multi-GPU training leaks memory.
    model_init_context = contextlib.nullcontext()
    if fabric.world_size == 1 or deepspeed:
        model_init_context = fabric.init_module()
    with model_init_context:
        model = _construct_model(
            model_name, _str_to_torch_dtype(precision), vocab_size, cache_dir
        )
    if gradient_checkpointing:
        logging.info("Enabling gradient checkpointing...")
        model.gradient_checkpointing_enable()

    return model


def load_model_from_checkpoint(
    model_name: str,
    vocab_size: int,
    checkpoint_path: str,
    precision: str,
    lora_config: dict | None = None,
) -> torch.nn.Module:
    """Loads a model from a checkpoint file to CPU."""
    cache_dir = caching.get_hf_cache_dir()
    torch_dtype = _str_to_torch_dtype(precision)
    logging.info(
        "Loading model from [%s] using the following HF cache directory: [%s]...",
        checkpoint_path,
        cache_dir,
    )
    model = _construct_model(model_name, torch_dtype, vocab_size, cache_dir)
    if lora_config is not None:
        model = lora.apply_lora(model, lora_config)
        logging.info("Applied LoRA adapter [%s] to the base model.", lora_config)
    checkpoint = torch.load(checkpoint_path, weights_only=False)["model"]
    model.load_state_dict(checkpoint)
    return model
