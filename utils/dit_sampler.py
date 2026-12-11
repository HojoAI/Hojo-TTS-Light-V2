"""Static conditions for the FP32 patch-size-one Hojo Euler samplers."""

import torch
from torch.nn import functional as F


class CachedEuler:
    def __init__(self, head, steps, cfg, sway, speaker, fuse_gate_up, guidance=None,
                 compile_kernels=True):
        if (sway != 0 or head.patch_size != 1 or not head.speaker_adaln_zero_enabled
                or head.cfg_strength_embedding_enabled != (guidance is not None)
                or head.step_size_embedding_enabled != (guidance is not None)):
            raise ValueError("Cached DiT requires the patch-size-one AdaLN model with uniform Euler sampling")
        self.head = head
        self.steps = steps
        self.dt = 1.0 / steps
        self.cfg = cfg
        self.guidance = guidance
        self.branches = speaker.shape[0]
        self.gate_up = tuple(
            torch.cat((layer.mlp.gate_proj.weight, layer.mlp.up_proj.weight))
            for layer in head.decoder.layers
        ) if fuse_gate_up else ()
        self.modulation = tuple(layer.speaker_adaln(speaker) for layer in head.decoder.layers)
        template = speaker.new_zeros(self.branches)
        if guidance is not None:
            # The baseline runs eager FP32 linear layers, including
            # their bias. Preserve its arithmetic when precomputing conditions.
            self.times = tuple(head.time_mlp(head.time_embeddings(torch.full_like(template, i * self.dt)))
                               for i in range(steps))
            self.delta = head.delta_time_mlp(head.time_embeddings(template))
            self.strength, self.step_condition = self._distill_conditions(template)
            self.sample = self._sample
        elif compile_kernels:
            self.times, self.delta = torch.compile(self._time_table, fullgraph=True)(template)
            self.sample = torch.compile(self._sample, fullgraph=True)
        else:
            # CPU teacher path: skip CUDA-oriented fullgraph compile.
            self.times, self.delta = self._time_table(template)
            self.sample = self._sample

    def _time_table(self, template):
        head = self.head

        def project(mlp, t):
            x = mlp.act(mlp.linear_1(head.time_embeddings(t)))
            # The full-sampler compiler separates the final bias from the GEMM.
            return F.linear(x, mlp.linear_2.weight)

        times = tuple(project(head.time_mlp, torch.full_like(template, i * self.dt))
                      for i in range(self.steps))
        return times, project(head.delta_time_mlp, torch.zeros_like(template))

    def load_speaker(self, speaker):
        for layer, buffer in zip(self.head.decoder.layers, self.modulation):
            buffer.copy_(layer.speaker_adaln(speaker))

    def _distill_conditions(self, template):
        kwargs = dict(batch_size=self.branches, dtype=template.dtype, device=template.device, validate=False)
        strength = self.head._cfg_strength_condition(self.guidance, **kwargs)
        step = self.head._step_size_condition(torch.full_like(template, self.dt), **kwargs)
        return strength, step

    def _sample(self, hidden, previous, noise):
        head = self.head
        x = noise
        mu = head.mu_proj(hidden)
        if self.guidance is not None:
            mu = (mu + self.strength) + self.step_condition
        cond = head._prepare_cond_for_sample(hidden, previous, self.branches)
        cond = head.cond_proj(cond.unsqueeze(1))
        delta = self.delta if self.guidance is not None else self.delta + head.delta_time_mlp.linear_2.bias
        for step in range(self.steps):
            t = self.times[step]
            if self.guidance is None:
                t = t + head.time_mlp.linear_2.bias
            combined = torch.cat([x] * self.branches, dim=0)
            seq = torch.cat(((mu + t + delta).unsqueeze(1), cond, head.in_proj(combined.unsqueeze(1))), dim=1)
            for i, layer in enumerate(head.decoder.layers):
                shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.modulation[i].chunk(6, dim=-1)
                attn = layer.self_attn(layer._modulate(layer.input_layernorm(seq), shift_a, scale_a))
                seq = seq + (1.0 + gate_a.unsqueeze(1)) * attn
                mlp_in = layer._modulate(layer.post_attention_layernorm(seq), shift_m, scale_m)
                if self.gate_up:
                    gate, up = F.linear(mlp_in, self.gate_up[i]).chunk(2, dim=-1)
                    mlp = layer.mlp.down_proj(F.silu(gate) * up)
                else:
                    mlp = layer.mlp(mlp_in)
                seq = seq + (1.0 + gate_m.unsqueeze(1)) * mlp
            velocity = head.out_proj(head.decoder.norm(seq)[:, 2:, :])[:, 0, :]
            if self.branches == 2:
                conditional, unconditional = velocity.chunk(2, dim=0)
                velocity = conditional + self.cfg * (conditional - unconditional)
            x = x + velocity * self.dt
        return x
