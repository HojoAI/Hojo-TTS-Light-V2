"""Fixed KV storage and graphed batch-one Qwen3 decode for the Hojo."""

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
    def __init__(self, model, prefix_cache, capacity, dtype, capture):
        self.model = model
        self.dtype = dtype
        backbone = model.lm.model
        if backbone.config._attn_implementation != "sdpa" or backbone.has_sliding_layers:
            raise ValueError("Static Qwen decode requires full-attention Qwen3 with SDPA")
        self.cache = PrefixViewCache(config=backbone.config, max_cache_len=capacity)
        self.cache.valid = 1
        # The pruned config retains layer_types entries for the original 28 layers.
        self.layers = backbone.layers[:backbone.config.num_hidden_layers]
        for i in range(len(self.layers)):
            self.cache.layers[i].lazy_initialization(prefix_cache.layers[i].keys)
        device = prefix_cache.layers[0].keys.device
        self.position = torch.zeros(1, dtype=torch.long, device=device)
        self.latent = torch.zeros(1, model.vae_to_lm.in_features, device=device, dtype=torch.float32)
        self.projections = []
        self.feedforwards = []
        self.queries = []
        self.attention_buffers = []
        if capture:
            self._build_graphs()

    def load_prefix(self, prefix_cache):
        for i in range(len(self.layers)):
            dst, src = self.cache.layers[i], prefix_cache.layers[i]
            length = src.keys.shape[-2]
            dst.keys[:, :, :length].copy_(src.keys)
            dst.values[:, :, :length].copy_(src.values)

    def _embedding(self):
        return self.model.embed_acoustic_latents(self.latent).to(self.dtype).unsqueeze(1)

    def _project(self, layer, hidden, rotary, storage):
        attn = layer.self_attn
        x = layer.input_layernorm(hidden)
        shape = (1, 1, -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(x).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(x).view(shape)).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *rotary)
        storage.update(k, v, {"cache_position": self.position})
        return q

    @staticmethod
    def _finish_layer(layer, hidden, attention):
        x = hidden + layer.self_attn.o_proj(attention.reshape(1, 1, -1).contiguous())
        return x + layer.mlp(layer.post_attention_layernorm(x))

    def _attention(self, i, length):
        attn = self.layers[i].self_attn
        layer = self.cache.layers[i]
        out, _ = sdpa_attention_forward(
            attn, self.queries[i], layer.keys[:, :, :length], layer.values[:, :, :length],
            attention_mask=None, scaling=attn.scaling,
        )
        return out

    def _capture(self, fn, *args):
        fn(*args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream(self.latent.device)):
            out = fn(*args)
        graph.replay()
        return graph, out

    def _input(self):
        hidden = self._embedding()
        rotary = self.model.lm.model.rotary_emb(hidden, self.position.unsqueeze(0))
        return hidden, rotary

    def _build_graphs(self):
        self.input_graph, (hidden, rotary) = self._capture(self._input)
        for i, layer in enumerate(self.layers):
            graph, query = self._capture(self._project, layer, hidden, rotary, self.cache.layers[i])
            self.projections.append(graph)
            self.queries.append(query)
            buffer = self._attention(i, 1)
            self.attention_buffers.append(buffer)
            graph, hidden = self._capture(self._finish_layer, layer, hidden, buffer)
            self.feedforwards.append(graph)
        self.output_graph, self.output = self._capture(self.model.lm.model.norm, hidden)

    def step(self, latent, position):
        self.latent.copy_(latent)
        self.position.fill_(position)
        length = position + 1
        if self.projections:
            self.input_graph.replay()
            for i in range(len(self.layers)):
                self.projections[i].replay()
                self.attention_buffers[i].copy_(self._attention(i, length))
                self.feedforwards[i].replay()
            self.output_graph.replay()
            return self.output[:, -1, :]
        self.cache.valid = length
        out = self.model.lm.model(
            inputs_embeds=self._embedding(), attention_mask={"full_attention": None},
            cache_position=self.position, position_ids=self.position.unsqueeze(0),
            past_key_values=self.cache, use_cache=True, return_dict=True,
        )
        return out.last_hidden_state[:, -1, :]
