"""Local transformer for residual RVQ code prediction (Qwen3-TTS code_predictor style).

Training layout mirrors ``forward_sub_talker_finetune`` in Qwen3-TTS:

  inputs_embeds = cat([
      talker_hidden,          # pos 0
      emb_semantic(code_0),   # pos 1
      emb_res_0(code_1),      # pos 2
      ...
      emb_res_{K-2}(code_{K-1}),
  ], dim=1)                   # [N, K, H]

  logits_i = lm_head[i](hidden[:, i + 1])   # predict code_{i+1}, i = 0 .. K-2
  loss = CE(logits, codes[:, 1:])

Discrete codebook targets use cross-entropy (same as Qwen SFT), not BCE.
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def _parse_layer_weights(raw: str, n: int) -> list[float] | None:
    """Parse a comma list of per-layer multipliers; pad with the last value."""
    raw = (raw or "").strip()
    if not raw:
        return None
    try:
        vals = [float(x) for x in raw.split(",") if x.strip() != ""]
    except ValueError:
        return None
    if not vals:
        return None
    return (vals + [vals[-1]] * n)[:n]


def _layer_weights(
    num_residual_groups: int,
    device: torch.device,
    dtype: torch.dtype,
    *,
    layer_weights: str = "",
    curriculum_steps: int = 0,
    ramp_steps: int = 1000,
    ramp_floor: float = 0.05,
    step: int = 0,
) -> torch.Tensor:
    """Per-RVQ-layer CE weights (code1..codeK-1), normalized to mean 1.0.

    - ``layer_weights``: optional comma list of per-layer multipliers (padded
      with the last value). ``""`` = uniform.
    - ``curriculum_steps`` > 0: coarse->fine ramp; layer ``i`` ramps
      ``ramp_floor`` -> 1.0 over ``ramp_steps`` steps starting at
      ``i * curriculum_steps``. Final state is uniform 1.0.
    """
    n = int(num_residual_groups)
    base = torch.ones(n, device=device, dtype=torch.float32)

    static = _parse_layer_weights(layer_weights, n)
    if static is not None:
        base = torch.tensor(static, device=device, dtype=torch.float32)

    if int(curriculum_steps) > 0:
        ramp_steps = max(1, int(ramp_steps))
        idx = torch.arange(n, device=device, dtype=torch.float32)
        start = idx * float(curriculum_steps)
        prog = (float(step) - start) / float(ramp_steps)
        w = torch.clamp(prog, min=0.0, max=1.0)
        w = float(ramp_floor) + (1.0 - float(ramp_floor)) * w
        base = base * w

    mean = base.mean().clamp(min=1e-6)
    return (base / mean).to(dtype=dtype)


def _residual_weight_config() -> dict:
    """Pull the residual layer-weight config from model.tts.core.modeling constants.

    Local import to avoid a module cycle (modeling imports LocalCodePredictor).
    """
    from model.tts.core import modeling

    return {
        "layer_weights": modeling._RESIDUAL_LAYER_WEIGHTS,
        "curriculum_steps": modeling._RESIDUAL_CURRICULUM_STEPS,
        "ramp_steps": modeling._RESIDUAL_RAMP_STEPS,
        "ramp_floor": modeling._RESIDUAL_RAMP_FLOOR,
        "step": int(os.environ.get("TTS_TRAINING_STEP", "0")),
    }


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x.to(self.weight.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


class _RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0):
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE head_dim must be even, got {head_dim}")
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq.to(device=x.device, dtype=torch.float32))
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype=x.dtype), emb.sin().to(dtype=x.dtype)


class _LocalDecoderLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        attention_dropout: float = 0.0,
        num_key_value_heads: int | None = None,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by num_heads ({num_heads})"
            )
        if num_key_value_heads is None:
            num_key_value_heads = max(1, num_heads // 2)
        if num_heads % num_key_value_heads != 0:
            raise ValueError(
                f"num_heads ({num_heads}) must be divisible by "
                f"num_key_value_heads ({num_key_value_heads})"
            )
        self.num_heads = num_heads
        self.num_key_value_heads = int(num_key_value_heads)
        self.num_kv_groups = num_heads // self.num_key_value_heads
        self.head_dim = hidden_size // num_heads
        kv_size = self.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, kv_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, kv_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = _RMSNorm(self.head_dim)
        self.k_norm = _RMSNorm(self.head_dim)
        self.rotary = _RotaryEmbedding(self.head_dim, theta=rope_theta)
        self.attn_dropout = float(attention_dropout)

        self.input_layernorm = _RMSNorm(hidden_size)
        self.post_attention_layernorm = _RMSNorm(hidden_size)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        residual = hidden_states
        x = self.input_layernorm(hidden_states)
        batch, seq_len, _ = x.shape
        q = self.q_norm(
            self.q_proj(x).view(batch, seq_len, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(x).view(batch, seq_len, self.num_key_value_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(x).view(
            batch, seq_len, self.num_key_value_heads, self.head_dim
        ).transpose(1, 2)

        cos, sin = self.rotary(x, seq_len)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        q = (q * cos) + (_rotate_half(q) * sin)
        k = (k * cos) + (_rotate_half(k) * sin)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        # Causal self-attention over the short K-length code group axis.
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            dropout_p=self.attn_dropout if self.training else 0.0,
            is_causal=True,
        )
        attn = attn.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        hidden_states = residual + self.o_proj(attn)

        residual = hidden_states
        x = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return hidden_states


class LocalCodePredictor(nn.Module):
    """Predict residual RVQ layers conditioned on LM hidden + teacher-forced codes."""

    def __init__(
        self,
        hidden_size: int,
        codebook_size: int = 2048,
        num_code_groups: int = 16,
        num_layers: int = 5,
        num_heads: int = 16,
        num_key_value_heads: int | None = None,
        intermediate_size: int | None = None,
        attention_dropout: float = 0.0,
        rope_theta: float = 10000.0,
        talker_hidden_size: int | None = None,
    ):
        super().__init__()
        if num_code_groups < 2:
            raise ValueError("num_code_groups must be >= 2 (semantic + >=1 residual).")
        talker_hidden_size = (
            int(hidden_size) if talker_hidden_size is None else int(talker_hidden_size)
        )
        intermediate_size = (
            3 * hidden_size if intermediate_size is None else int(intermediate_size)
        )

        self.hidden_size = int(hidden_size)
        self.talker_hidden_size = talker_hidden_size
        self.codebook_size = int(codebook_size)
        self.num_code_groups = int(num_code_groups)
        self.num_residual_groups = self.num_code_groups - 1

        if talker_hidden_size != hidden_size:
            self.input_proj = nn.Linear(talker_hidden_size, hidden_size, bias=True)
        else:
            self.input_proj = nn.Identity()

        # Semantic code embedding (code_0) fed at local position 1.
        self.semantic_embedding = nn.Embedding(self.codebook_size, talker_hidden_size)
        # Residual code embeddings for layers 1..K-1 (also reused as LM teacher-force adds).
        self.codec_embedding = nn.ModuleList(
            [
                nn.Embedding(self.codebook_size, talker_hidden_size)
                for _ in range(self.num_residual_groups)
            ]
        )
        self.layers = nn.ModuleList(
            [
                _LocalDecoderLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    num_key_value_heads=num_key_value_heads,
                    intermediate_size=intermediate_size,
                    attention_dropout=attention_dropout,
                    rope_theta=rope_theta,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = _RMSNorm(hidden_size)
        self.lm_head = nn.ModuleList(
            [
                nn.Linear(hidden_size, self.codebook_size, bias=False)
                for _ in range(self.num_residual_groups)
            ]
        )
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_input_embeddings(self) -> nn.ModuleList:
        return self.codec_embedding

    def residual_code_embeddings(self, codec_ids: torch.Tensor) -> torch.Tensor:
        """Sum residual-layer embeddings (code_1 .. code_{K-1})."""
        if codec_ids.shape[-1] != self.num_code_groups:
            raise ValueError(
                f"Expected codec_ids[..., {self.num_code_groups}], "
                f"got {tuple(codec_ids.shape)}"
            )
        out = None
        for i, emb in enumerate(self.codec_embedding):
            layer_ids = codec_ids[..., i + 1].clamp(0, self.codebook_size - 1)
            layer_emb = emb(layer_ids)
            out = layer_emb if out is None else out + layer_emb
        return out

    def discrete_audio_embeddings(self, codec_ids: torch.Tensor) -> torch.Tensor:
        """Qwen-style LM audio input: emb(c0) + emb(c1) + ... + emb(c_{K-1}).

        Args:
            codec_ids: [..., K] long codes.
        Returns:
            [..., H] summed discrete code embeddings.
        """
        if codec_ids.shape[-1] != self.num_code_groups:
            raise ValueError(
                f"Expected codec_ids[..., {self.num_code_groups}], "
                f"got {tuple(codec_ids.shape)}"
            )
        codec_ids = codec_ids.long()
        out = self.semantic_embedding(
            codec_ids[..., 0].clamp(0, self.codebook_size - 1)
        )
        out = out + self.residual_code_embeddings(codec_ids)
        return out

    def forward(
        self,
        codec_ids: torch.Tensor,
        talker_hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Qwen-style residual CE over gathered audio frames.

        Args:
            codec_ids: [N, K] long
            talker_hidden_states: [N, H_talker]
        Returns:
            logits: [N, K-1, V]
            loss: scalar CE
        """
        if codec_ids.dim() != 2 or talker_hidden_states.dim() != 2:
            raise ValueError(
                f"Expected codec_ids [N,K] and hidden [N,H], got "
                f"{tuple(codec_ids.shape)} / {tuple(talker_hidden_states.shape)}"
            )
        if codec_ids.shape[0] != talker_hidden_states.shape[0]:
            raise ValueError("Batch mismatch between codec_ids and talker_hidden_states.")
        if codec_ids.shape[1] != self.num_code_groups:
            raise ValueError(
                f"Expected {self.num_code_groups} code groups, got {codec_ids.shape[1]}"
            )
        if talker_hidden_states.shape[1] != self.talker_hidden_size:
            raise ValueError(
                f"Expected talker hidden {self.talker_hidden_size}, "
                f"got {talker_hidden_states.shape[1]}"
            )

        # Qwen layout: [hs, emb(code0), emb(code1), ..., emb(code_{K-2})]
        # length K; logits at positions 1..K-1 predict code1..code_{K-1}.
        codec_ids = codec_ids.long()
        pieces = [talker_hidden_states.unsqueeze(1)]
        for i in range(self.num_code_groups - 1):
            if i == 0:
                pieces.append(
                    self.semantic_embedding(
                        codec_ids[:, 0].clamp(0, self.codebook_size - 1)
                    ).unsqueeze(1)
                )
            else:
                pieces.append(
                    self.codec_embedding[i - 1](
                        codec_ids[:, i].clamp(0, self.codebook_size - 1)
                    ).unsqueeze(1)
                )
        inputs_embeds = torch.cat(pieces, dim=1)

        hidden = self.input_proj(inputs_embeds)
        for layer in self.layers:
            hidden = layer(hidden)
        hidden = self.norm(hidden)

        logits = torch.stack(
            [self.lm_head[i](hidden[:, i + 1]) for i in range(self.num_residual_groups)],
            dim=1,
        )  # [N, K-1, V]
        labels = codec_ids[:, 1:].clamp(0, self.codebook_size - 1)
        # Per-RVQ-layer CE, then weighted coarse->fine average. Default weights
        # are uniform (mean 1.0), which reduces to the previous plain mean CE.
        per_layer = F.cross_entropy(
            logits.reshape(-1, self.codebook_size).float(),
            labels.reshape(-1),
            reduction="none",
        ).reshape(labels.shape[0], self.num_residual_groups)
        weights = _layer_weights(
            self.num_residual_groups,
            per_layer.device,
            per_layer.dtype,
            **_residual_weight_config(),
        )
        loss = (per_layer * weights).mean()
        return logits, loss

    @torch.no_grad()
    def sample(
        self,
        talker_hidden_states: torch.Tensor,
        semantic_ids: torch.Tensor,
        *,
        temperature: float = 1.0,
        top_k: int = 0,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        """Autoregressively sample residual codes given LM hidden + semantic id.

        Args:
            talker_hidden_states: [N, H]
            semantic_ids: [N] long (code_0)
        Returns:
            codes: [N, K] long (code_0 .. code_{K-1})
        """
        if talker_hidden_states.dim() != 2 or semantic_ids.dim() != 1:
            raise ValueError(
                f"Expected hidden [N,H] and semantic_ids [N], got "
                f"{tuple(talker_hidden_states.shape)} / {tuple(semantic_ids.shape)}"
            )
        if talker_hidden_states.shape[0] != semantic_ids.shape[0]:
            raise ValueError("Batch mismatch between hidden and semantic_ids.")

        batch = int(talker_hidden_states.shape[0])
        device = talker_hidden_states.device
        codes = torch.zeros(
            (batch, self.num_code_groups), dtype=torch.long, device=device
        )
        semantic_ids = semantic_ids.long().clamp(0, self.codebook_size - 1)
        codes[:, 0] = semantic_ids

        pieces = [
            talker_hidden_states.unsqueeze(1),
            self.semantic_embedding(semantic_ids).unsqueeze(1),
        ]
        for i in range(self.num_residual_groups):
            inputs_embeds = torch.cat(pieces, dim=1)
            hidden = self.input_proj(inputs_embeds)
            for layer in self.layers:
                hidden = layer(hidden)
            hidden = self.norm(hidden)
            logits = self.lm_head[i](hidden[:, -1])
            sampled = _sample_token_ids(
                logits, temperature=temperature, top_k=top_k, top_p=top_p
            )
            codes[:, i + 1] = sampled
            if i + 1 < self.num_residual_groups:
                pieces.append(
                    self.codec_embedding[i](
                        sampled.clamp(0, self.codebook_size - 1)
                    ).unsqueeze(1)
                )
        return codes


def _sample_token_ids(
    logits: torch.Tensor,
    *,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> torch.Tensor:
    """Sample token ids from logits [N, V]."""
    logits = logits.float()
    if temperature is None or temperature <= 0:
        return torch.argmax(logits, dim=-1)
    logits = logits / float(temperature)
    if top_k is not None and int(top_k) > 0:
        top_k = min(int(top_k), int(logits.size(-1)))
        values, _ = torch.topk(logits, top_k, dim=-1)
        cutoff = values[:, -1:].clone()
        logits = torch.where(
            logits < cutoff, torch.full_like(logits, float("-inf")), logits
        )
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        mask = cumulative > float(top_p)
        mask[..., 1:] = mask[..., :-1].clone()
        mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
        logits = torch.zeros_like(logits).scatter(-1, sorted_indices, sorted_logits)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)
