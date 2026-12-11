"""Fixed KV storage for batch-one Qwen3 decode on CPU (no CUDA Graph)."""

import torch
from transformers.cache_utils import StaticCache
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


class PrefixViewCache(StaticCache):
    """Keep the original unmasked SDPA call's effective sequence length."""

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k, v = super().update(key_states, value_states, layer_idx, cache_kwargs)
        return k[:, :, :self.valid], v[:, :, :self.valid]


class StaticQwenDecode:
    """Static-KV Qwen step for CPU. Graph capture is not supported."""

    def __init__(self, model, prefix_cache, capacity, dtype):
        self.model = model
        self.dtype = dtype
        backbone = model.lm.model
        if backbone.config._attn_implementation != "sdpa" or backbone.has_sliding_layers:
            raise ValueError("Static Qwen decode requires full-attention Qwen3 with SDPA")
        self.cache = PrefixViewCache(config=backbone.config, max_cache_len=capacity)
        self.cache.valid = 1
        self.layers = backbone.layers[:backbone.config.num_hidden_layers]
        for i in range(len(self.layers)):
            self.cache.layers[i].lazy_initialization(prefix_cache.layers[i].keys)
        device = prefix_cache.layers[0].keys.device
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        self.latent = torch.zeros(1, model.vae_to_lm.in_features, device=device, dtype=torch.float32)

    def load_prefix(self, prefix_cache):
        for i in range(len(self.layers)):
            dst, src = self.cache.layers[i], prefix_cache.layers[i]
            length = src.keys.shape[-2]
            dst.keys[:, :, :length].copy_(src.keys)
            dst.values[:, :, :length].copy_(src.values)

    def _embedding(self):
        return self.model.embed_acoustic_latents(self.latent).to(self.dtype).unsqueeze(1)

    def step(self, latent, position):
        self.latent.copy_(latent)
        self.position.fill_(position)
        self.cache.valid = position + 1
        out = self.model.lm.model(
            inputs_embeds=self._embedding(),
            attention_mask={"full_attention": None},
            cache_position=self.position,
            position_ids=self.position.unsqueeze(0),
            past_key_values=self.cache,
            use_cache=True,
            return_dict=True,
        )
        return out.last_hidden_state[:, -1, :]
