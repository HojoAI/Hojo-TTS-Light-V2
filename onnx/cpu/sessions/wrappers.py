"""Torch modules with explicit IO suitable for ONNX export."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


class ExportRMSNorm(nn.Module):
    """ONNX-friendly RMSNorm (aten::rms_norm is missing from older opsets)."""

    def __init__(self, weight: torch.Tensor, eps: float):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone())
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


def replace_rms_norm_for_onnx(module: nn.Module) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.RMSNorm):
            setattr(module, name, ExportRMSNorm(child.weight, child.eps))
        elif child.__class__.__name__ == "Qwen3RMSNorm":
            eps = float(getattr(child, "variance_epsilon", getattr(child, "eps", 1e-6)))
            setattr(module, name, ExportRMSNorm(child.weight, eps))
        else:
            replace_rms_norm_for_onnx(child)


class DitFrame(nn.Module):
    """One CachedEuler model frame: conditions are plain inputs (not session state)."""

    def __init__(self, head: nn.Module, steps: int):
        super().__init__()
        if head.patch_size != 1:
            raise ValueError("ONNX DiT requires patch_size=1")
        self.head = head
        self.steps = int(steps)
        self.dt = 1.0 / self.steps
        self.num_layers = len(head.decoder.layers)
        self.hidden_dim = int(head.hidden_dim)
        self.ch_target = int(head.ch_target)

    def forward(
        self,
        noise: torch.Tensor,
        hidden: torch.Tensor,
        previous: torch.Tensor,
        times: torch.Tensor,
        delta: torch.Tensor,
        strength: torch.Tensor,
        step_condition: torch.Tensor,
        modulation: torch.Tensor,
    ) -> torch.Tensor:
        # times: [S, H], delta/strength/step_condition: [1, H], modulation: [L, 1, 6H]
        head = self.head
        x = noise
        mu = (head.mu_proj(hidden) + strength) + step_condition
        cond = head.cond_proj(previous.unsqueeze(1))
        for step in range(self.steps):
            t = times[step : step + 1]
            seq = torch.cat(
                ((mu + t + delta).unsqueeze(1), cond, head.in_proj(x.unsqueeze(1))),
                dim=1,
            )
            for i, layer in enumerate(head.decoder.layers):
                shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = modulation[i].chunk(6, dim=-1)
                attn = layer.self_attn(layer._modulate(layer.input_layernorm(seq), shift_a, scale_a))
                seq = seq + (1.0 + gate_a.unsqueeze(1)) * attn
                mlp_in = layer._modulate(layer.post_attention_layernorm(seq), shift_m, scale_m)
                mlp = layer.mlp(mlp_in)
                seq = seq + (1.0 + gate_m.unsqueeze(1)) * mlp
            velocity = head.out_proj(head.decoder.norm(seq)[:, 2:, :])[:, 0, :]
            x = x + velocity * self.dt
        return x


def precompute_dit_conditions(head, steps: int, guidance: float, speaker: torch.Tensor):
    """Match CachedEuler model condition buffers for branches=1."""
    from utils.dit_sampler import CachedEuler

    template = speaker.new_zeros(speaker.shape[0])
    cached = CachedEuler(head, steps, 0.0, 0.0, speaker, False, guidance)
    times = torch.stack(list(cached.times), dim=0)
    if times.dim() == 3:
        times = times[:, 0, :]
    delta = cached.delta[:1] if cached.delta.dim() == 2 else cached.delta
    strength = cached.strength[:1] if cached.strength.dim() == 2 else cached.strength
    step_condition = (
        cached.step_condition[:1] if cached.step_condition.dim() == 2 else cached.step_condition
    )
    modulation = torch.stack(list(cached.modulation), dim=0)
    return times, delta, strength, step_condition, modulation, cached


@dataclass
class VaeStateSpec:
    kind: str  # "conv" | "trans"
    channels: int
    length: int
    trim: int = 0
    stride: int = 1


def collect_vae_state_specs(decoder: nn.Module) -> list[tuple[nn.Module, VaeStateSpec]]:
    specs = []
    for module in decoder.modules():
        causal_padding = getattr(module, "_CausalConv1d__padding", None)
        if isinstance(module, nn.Conv1d) and causal_padding is not None:
            output_padding = int(getattr(module, "_CausalConv1d__output_padding", 0))
            pad_size = int(causal_padding) * 2 - output_padding
            if pad_size > 0:
                specs.append((module, VaeStateSpec("conv", module.in_channels, pad_size)))
            continue
        transpose_padding = getattr(module, "_CausalTransposeConv1d__padding", None)
        if isinstance(module, nn.ConvTranspose1d) and transpose_padding is not None:
            output_padding = int(getattr(module, "_CausalTransposeConv1d__output_padding", 0))
            trim = int(transpose_padding) * 2 - output_padding
            context_size = (int(module.kernel_size[0]) - 1) // int(module.stride[0])
            if context_size > 0:
                specs.append((
                    module,
                    VaeStateSpec(
                        "trans",
                        module.in_channels,
                        context_size,
                        trim=trim,
                        stride=int(module.stride[0]),
                    ),
                ))
    return specs


class ExplicitVAEDecodeChunk(nn.Module):
    """Causal VAE decode_chunk with explicit state tensors (ONNX-friendly)."""

    def __init__(self, decoder: nn.Module):
        super().__init__()
        self.decoder = decoder
        self._pairs = collect_vae_state_specs(decoder)
        self.specs = [spec for _, spec in self._pairs]
        # Keep modules reachable for export; we call their Conv ops explicitly.
        self._modules_list = nn.ModuleList([module for module, _ in self._pairs])

    def zero_states(self, batch: int = 1, device=None, dtype=torch.float32):
        device = device or next(self.decoder.parameters()).device
        return [
            torch.zeros(batch, spec.channels, spec.length, device=device, dtype=dtype)
            for spec in self.specs
        ]

    def forward(self, latent: torch.Tensor, *states_in: torch.Tensor):
        # latent: [1, 1, 64] as used by the streaming adapter; decoder wants [B, C, T].
        if len(states_in) != len(self.specs):
            raise ValueError(f"Expected {len(self.specs)} states, got {len(states_in)}")
        x = latent.transpose(1, 2).contiguous()
        originals = []
        collected = []

        def make_conv_forward(module, spec, index):
            def forward(value, _module=module, _spec=spec, _index=index):
                state = states_in[_index]
                padded = torch.cat([state, value], dim=-1)
                if value.shape[-1] >= _spec.length:
                    new_state = value[..., -_spec.length:]
                else:
                    new_state = torch.cat([state, value], dim=-1)[..., -_spec.length:]
                collected.append((_index, new_state))
                return nn.Conv1d.forward(_module, padded)
            return forward

        def make_trans_forward(module, spec, index):
            def forward(value, _module=module, _spec=spec, _index=index):
                state = states_in[_index]
                full_input = torch.cat([state, value], dim=-1)
                new_state = full_input[..., -_spec.length:]
                collected.append((_index, new_state))
                output = nn.ConvTranspose1d.forward(_module, full_input)
                left = _spec.length * _spec.stride
                if _spec.trim > 0:
                    return output[..., left:-_spec.trim]
                return output[..., left:]
            return forward

        try:
            for index, (module, spec) in enumerate(self._pairs):
                originals.append((module, module.forward))
                if spec.kind == "conv":
                    module.forward = make_conv_forward(module, spec, index)
                else:
                    module.forward = make_trans_forward(module, spec, index)
            pcm = self.decoder(x).float()
        finally:
            for module, original in reversed(originals):
                module.forward = original

        # Reorder collected states by index (decode visits modules in order).
        collected.sort(key=lambda item: item[0])
        states_out = [item[1] for item in collected]
        if len(states_out) != len(self.specs):
            raise RuntimeError(
                f"VAE state count mismatch: got {len(states_out)}, expected {len(self.specs)}"
            )
        return (pcm.reshape(pcm.shape[0], -1), *states_out)


def _cache_write(past: torch.Tensor, token: torch.Tensor, position: torch.Tensor) -> torch.Tensor:
    """Replace past[..., position, :] with token (ONNX-friendly one-hot write)."""
    capacity = past.shape[-2]
    idx = torch.arange(capacity, device=past.device).view(1, 1, capacity, 1)
    hot = (idx == position.view(1, 1, 1, 1)).to(dtype=past.dtype)
    return past * (1.0 - hot) + token * hot


class QwenDecodeStep(nn.Module):
    """One acoustic-token Qwen3 step with explicit KV cache tensors."""

    def __init__(self, model: nn.Module, capacity: int):
        super().__init__()
        backbone = model.lm.model
        cfg = backbone.config
        self.capacity = int(capacity)
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        self.hidden_size = int(cfg.hidden_size)
        self.repeat = self.num_heads // self.num_kv_heads
        self.vae_to_lm = model.vae_to_lm
        self.vae_input_norm = model.vae_input_norm
        self.layers = nn.ModuleList(backbone.layers[: self.num_layers])
        self.norm = backbone.norm
        self.rotary_emb = backbone.rotary_emb
        self.scaling = float(self.layers[0].self_attn.scaling)

    def zero_cache(self, device=None, dtype=torch.float32):
        device = device or next(self.parameters()).device
        shape = (1, self.num_kv_heads, self.capacity, self.head_dim)
        caches = []
        for _ in range(self.num_layers):
            caches.append(torch.zeros(shape, device=device, dtype=dtype))
            caches.append(torch.zeros(shape, device=device, dtype=dtype))
        return caches

    def forward(self, latent: torch.Tensor, position: torch.Tensor, *past_kv: torch.Tensor):
        # latent [1, 64], position long [1], past_kv interleaved K/V per layer.
        if len(past_kv) != 2 * self.num_layers:
            raise ValueError(f"Expected {2 * self.num_layers} KV tensors, got {len(past_kv)}")
        hidden = self.vae_input_norm(self.vae_to_lm(latent)).unsqueeze(1)
        position_ids = position.view(1, 1)
        cos, sin = self.rotary_emb(hidden, position_ids)
        length = position + 1
        # Additive mask over the fixed capacity: attend to indices < length.
        arange = torch.arange(self.capacity, device=latent.device)
        invalid = (arange >= length).to(dtype=hidden.dtype).view(1, 1, 1, self.capacity)
        attn_mask = invalid * torch.finfo(hidden.dtype).min

        outputs = []
        for i, layer in enumerate(self.layers):
            past_k = past_kv[2 * i]
            past_v = past_kv[2 * i + 1]
            residual = hidden
            x = layer.input_layernorm(hidden)
            attn = layer.self_attn
            bsz, seq_len, _ = x.shape
            shape = (bsz, seq_len, -1, self.head_dim)
            query = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            key = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            value = attn.v_proj(x).view(shape).transpose(1, 2)
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

            query, key = apply_rotary_pos_emb(query, key, cos, sin)
            past_k = _cache_write(past_k, key, position)
            past_v = _cache_write(past_v, value, position)
            outputs.extend((past_k, past_v))
            if self.repeat != 1:
                key_full = past_k.repeat_interleave(self.repeat, dim=1)
                value_full = past_v.repeat_interleave(self.repeat, dim=1)
            else:
                key_full, value_full = past_k, past_v
            attn_out = torch.nn.functional.scaled_dot_product_attention(
                query, key_full, value_full, attn_mask=attn_mask, dropout_p=0.0, is_causal=False,
                scale=self.scaling,
            )
            # Pruned Hojo keeps head_dim=128 with 16 heads (2048) while hidden_size=1024.
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
            hidden = residual + attn.o_proj(attn_out)
            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

        hidden = self.norm(hidden)[:, 0, :]
        return (hidden, *outputs)


class QwenPrefill(nn.Module):
    """Full-prefix Qwen3 forward with dynamic sequence length and explicit KV outputs."""

    def __init__(self, model: nn.Module):
        super().__init__()
        backbone = model.lm.model
        cfg = backbone.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
        self.hidden_size = int(cfg.hidden_size)
        self.repeat = self.num_heads // self.num_kv_heads
        self.layers = nn.ModuleList(backbone.layers[: self.num_layers])
        self.norm = backbone.norm
        self.rotary_emb = backbone.rotary_emb
        self.scaling = float(self.layers[0].self_attn.scaling)

    def forward(self, inputs_embeds: torch.Tensor):
        # inputs_embeds: [1, S, H] — real prefix length, no capacity padding.
        device = inputs_embeds.device
        dtype = inputs_embeds.dtype
        bsz, seq, _ = inputs_embeds.shape
        position_ids = torch.arange(seq, device=device).view(1, -1)
        cos, sin = self.rotary_emb(inputs_embeds, position_ids)

        q_pos = torch.arange(seq, device=device).view(1, 1, seq, 1)
        k_pos = torch.arange(seq, device=device).view(1, 1, 1, seq)
        attn_mask = (k_pos > q_pos).to(dtype) * torch.finfo(dtype).min

        hidden = inputs_embeds
        outputs = []
        for layer in self.layers:
            residual = hidden
            x = layer.input_layernorm(hidden)
            attn = layer.self_attn
            shape = (bsz, seq, -1, self.head_dim)
            query = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
            key = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
            value = attn.v_proj(x).view(shape).transpose(1, 2)
            from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

            query, key = apply_rotary_pos_emb(query, key, cos, sin)
            outputs.extend((key, value))
            if self.repeat != 1:
                key_full = key.repeat_interleave(self.repeat, dim=1)
                value_full = value.repeat_interleave(self.repeat, dim=1)
            else:
                key_full, value_full = key, value
            attn_out = torch.nn.functional.scaled_dot_product_attention(
                query, key_full, value_full, attn_mask=attn_mask, dropout_p=0.0, is_causal=False,
                scale=self.scaling,
            )
            attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq, -1)
            hidden = residual + attn.o_proj(attn_out)
            residual = hidden
            hidden = residual + layer.mlp(layer.post_attention_layernorm(hidden))

        last = self.norm(hidden)[:, -1, :]
        return (last, *outputs)
