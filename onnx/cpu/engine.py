"""CPU streaming engine for the Hojo Guidance-Step model (no CUDA Graph)."""

from contextlib import nullcontext
import math
import os
import threading
import time

import torch

import utils.infer_qwtts_rvq as offline
import utils.infer_qwtts_stream as baseline
from model.modeling.audio_adapter import AudioStreamingVAEDecoder
from cpu.chunk_timing import TimedReferenceEncoders
from types import SimpleNamespace

from cpu.sessions.runtime import (
    OnnxDitSession, OnnxQwenPrefillSession, OnnxQwenSession, OnnxVaeSession,
    choose_qwen_capacity, onnx_dit_enabled, onnx_prefill_enabled, onnx_qwen_enabled,
    onnx_vae_enabled,
)
from cpu.sessions.wrappers import precompute_dit_conditions


def _prefix_cache_from_past(past_arrays, seq_len: int, num_layers: int):
    """Build a StaticQwenDecode-compatible prefix view from ORT prefill KV."""
    layers = []
    for i in range(num_layers):
        keys = torch.from_numpy(past_arrays[2 * i][:, :, :seq_len].copy())
        values = torch.from_numpy(past_arrays[2 * i + 1][:, :, :seq_len].copy())
        layers.append(SimpleNamespace(keys=keys, values=values))
    return SimpleNamespace(layers=layers)


class FrameSampler:
    """Euler sampler with fixed buffers; optionally uses CachedEuler or ONNX Runtime."""

    def __init__(self, model, steps, cfg, sway, mode, compile_dit=False, use_onnx=False):
        head = model.audio_diffusion_head
        self.guidance = None
        self.steps = steps
        self.cfg = cfg
        self.sway = sway
        self.use_onnx = bool(use_onnx)
        self.onnx = None
        if head.step_size_embedding_enabled:
            if steps not in (1, 2, 4) or cfg != 0 or sway != 0:
                raise ValueError("Distilled sampling requires 1, 2 or 4 uniform steps and outer CFG=0")
            self.guidance = float(head.sample.keywords["distilled_cfg_strength"])
            if not math.isfinite(self.guidance) or not 0 <= self.guidance <= head.cfg_strength_max:
                raise ValueError(f"Invalid distilled guidance: {self.guidance}")
        self.device = next(head.parameters()).device
        self.previous = torch.zeros(1, head.ch_target, device=self.device, dtype=torch.float32)
        self.noise = torch.zeros_like(self.previous)
        if self.guidance is not None:
            self.guidance_buffer = self.noise.new_tensor(self.guidance)
        branches = 2 if cfg > 0 else 1
        self.hidden = self.previous.new_zeros((branches, model.vae_to_lm.out_features))
        self.speaker = self.previous.new_zeros((branches, model.lm_speaker_linear.in_features))
        self.cached = None
        if self.use_onnx and mode not in ("cached", "fused"):
            # Benchmark still probes dit_mode=base under the same env flag.
            self.use_onnx = False
        if self.use_onnx:
            if self.guidance is None:
                raise ValueError("ONNX_DIT currently supports the Guidance-Step model only")
            self.onnx = OnnxDitSession(steps)
        elif mode in ("cached", "fused"):
            from utils.dit_sampler import CachedEuler

            self.cached = CachedEuler(head, steps, cfg, sway, self.speaker, mode == "fused", self.guidance)
            if compile_dit and self.guidance is not None:
                self.cached.sample = torch.compile(self.cached._sample, fullgraph=False)
        elif mode != "base":
            raise ValueError(f"Unknown DiT mode: {mode}")
        self.head = head

    def load_speaker(self, speaker):
        self.speaker[:1].copy_(speaker)
        if self.onnx is not None:
            times, delta, strength, step_condition, modulation, _ = precompute_dit_conditions(
                self.head, self.steps, self.guidance, self.speaker)
            # Match export shapes: times [S,H], others [1,H], modulation [L,1,6H]
            if times.dim() == 3:
                times = times[:, 0, :]
            self.onnx.load_conditions(times, delta, strength, step_condition, modulation)
        elif self.cached is not None:
            self.cached.load_speaker(self.speaker)

    def frame(self, hidden, previous, speaker):
        self.hidden[:1].copy_(hidden)
        self.previous.copy_(previous)
        if self.cached is None and self.onnx is None:
            self.speaker[:1].copy_(speaker)
        torch.randn(self.noise.shape, out=self.noise)
        if self.onnx is not None:
            output = self.onnx.run(self.noise, self.hidden[:1], self.previous)
        elif self.cached is not None:
            output = self.cached.sample(self.hidden, self.previous, self.noise)
        elif self.guidance is not None:
            output = self.head._euler_sample_core(
                self.noise, self.hidden, self.previous, self.speaker,
                self.guidance_buffer, self.cfg, self.steps)
        else:
            output = self.head.sample(
                self.hidden, cfg=self.cfg, num_sampling_steps=self.steps, cond=self.previous,
                speaker_embedding=self.speaker, sway_sampling_coefficient=self.sway,
                initial_x=self.noise,
            )
        return output.reshape(1, self.head.ch_target)


class FrameDecoder:
    """Stateful causal VAE decode without CUDA Graph capture."""

    def __init__(self, model, use_onnx=False):
        head = model.audio_diffusion_head
        self.latent = torch.zeros(1, 1, head.ch_target, device=next(head.parameters()).device)
        self.adapter = baseline._RawDecoderAdapter(model)
        self._decoder = None
        self.use_onnx = bool(use_onnx)
        self.onnx = OnnxVaeSession() if self.use_onnx else None

    def reset(self):
        if self._decoder is not None:
            self._decoder.__exit__(None, None, None)
            self._decoder = None
        if self.onnx is not None:
            self.onnx.reset()

    def frame(self, latent):
        self.latent.copy_(latent.reshape_as(self.latent))
        if self.onnx is not None:
            return self.onnx.run(self.latent).reshape(1, -1)
        if self._decoder is None:
            self._decoder = AudioStreamingVAEDecoder(self.adapter)
            self._decoder.__enter__()
        return self._decoder.decode_chunk(self.latent).reshape(1, -1)

    def close(self):
        self.reset()


class StreamingEngine:
    """One loaded CPU model per worker. Yields independently owned PCM chunks."""

    @torch.inference_mode()
    def __init__(self, model, diffusion_steps=1, cfg_strength=0.0, sway_coefficient=0.0, dit_mode="cached"):
        self.model = model
        self.device = next(model.lm.parameters()).device
        if self.device.type != "cpu" or model.training:
            raise ValueError("StreamingEngine requires a CPU model in eval mode")
        if diffusion_steps != 1:
            raise ValueError(
                f"CPU / ONNX path only supports diffusion_steps=1; got {diffusion_steps}"
            )
        self.lock = threading.Lock()
        self.qwen_decoders = {}
        self.qwen_prefills = {}
        compile_dit = os.environ.get("CPU_COMPILE_DIT", "1") not in ("0", "false", "False")
        use_onnx_dit = onnx_dit_enabled()
        use_onnx_vae = onnx_vae_enabled()
        self.use_onnx_qwen = onnx_qwen_enabled()
        self.use_onnx_prefill = onnx_prefill_enabled()
        if use_onnx_dit:
            compile_dit = False
        self.sampler = FrameSampler(
            model, diffusion_steps, max(0., cfg_strength), sway_coefficient, dit_mode,
            compile_dit=compile_dit, use_onnx=use_onnx_dit,
        )
        self.decoder = FrameDecoder(model, use_onnx=use_onnx_vae)

    @torch.inference_mode()
    def generate_stream(self, text, reference_audio, *, seed=None, metrics=None,
                        stop_threshold=0.3, min_decode_length=1, max_decode_length=750,
                        max_audio_seconds=300, feedback_ema=0., n_samples=1, feedback="first",
                        chunk_timer=None, qwen_decode="static"):
        if qwen_decode == "graph":
            raise ValueError("QWEN_DECODE=graph is not supported on CPU; use dynamic or static")
        if qwen_decode not in ("dynamic", "static"):
            raise ValueError(f"Unknown Qwen decode mode: {qwen_decode}")
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("One active stream per StreamingEngine is supported")
        try:
            yield from self._generate(text, reference_audio, seed, metrics, stop_threshold,
                                      min_decode_length, max_decode_length, max_audio_seconds,
                                      feedback_ema, n_samples, feedback, chunk_timer, qwen_decode)
        finally:
            self.lock.release()

    def _generate(self, text, reference_audio, seed, metrics, threshold,
                  min_length, max_length, max_seconds, ema, n_samples, feedback, chunk_timer, qwen_decode):
        started = time.perf_counter()
        stats = metrics if metrics is not None else {}
        text = str(text).strip()
        if not text:
            raise ValueError("text must not be empty")
        if seed is not None:
            torch.manual_seed(seed)

        def stage(chunk, name):
            return chunk_timer.stage(chunk, name) if chunk_timer is not None else nullcontext()

        model = self.model
        wav, length = offline._load_reference_wav(reference_audio)
        prefix_model = TimedReferenceEncoders(model, chunk_timer) if chunk_timer is not None else model
        prefix = offline._build_voice_clone_prefix(prefix_model, text, wav, length)
        speaker = prefix["speaker_embeddings"]
        # Speaker registration (Ref VAE + ECAPA) can be amortized; exclude from first-packet.
        # Prefill depends on the new text, so it stays inside first-packet / synthesis clocks.
        stats["registration_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        budget = 2 * offline._estimate_max_frames(text, max_length, max_seconds)
        with stage(1, "qwen_prefill"):
            inputs = model._build_inputs_embeds(**prefix)
            prefix_length = inputs.shape[1]
            qwen_decoder = None
            lm = None
            if self.use_onnx_prefill:
                if qwen_decode == "dynamic":
                    raise ValueError("ONNX_PREFILL requires QWEN_DECODE=static (or ONNX_QWEN=1)")
                if "dyn" not in self.qwen_prefills:
                    self.qwen_prefills["dyn"] = OnnxQwenPrefillSession()
                hidden, past = self.qwen_prefills["dyn"].run(inputs)
                needed = min(model.max_seq_len, prefix_length + budget - 1)
                capacity = choose_qwen_capacity(needed)
                if self.use_onnx_qwen:
                    key = ("onnx", capacity)
                    if key not in self.qwen_decoders:
                        self.qwen_decoders[key] = OnnxQwenSession(capacity)
                    qwen_decoder = self.qwen_decoders[key]
                    qwen_decoder.load_past_arrays(past)
                else:
                    prefix_cache = _prefix_cache_from_past(
                        past, prefix_length, self.qwen_prefills["dyn"].num_layers)
                    key = ("static", capacity)
                    if key not in self.qwen_decoders:
                        from cpu.qwen_decode import StaticQwenDecode

                        self.qwen_decoders[key] = StaticQwenDecode(
                            model, prefix_cache, capacity, inputs.dtype)
                    qwen_decoder = self.qwen_decoders[key]
                    qwen_decoder.load_prefix(prefix_cache)
            else:
                lm = offline._lm_forward(model, inputs)
                hidden = lm.last_hidden_state[:, -1, :]
                if qwen_decode != "dynamic":
                    needed = min(model.max_seq_len, prefix_length + budget - 1)
                    if self.use_onnx_qwen:
                        capacity = choose_qwen_capacity(needed)
                        key = ("onnx", capacity)
                        if key not in self.qwen_decoders:
                            self.qwen_decoders[key] = OnnxQwenSession(capacity)
                        qwen_decoder = self.qwen_decoders[key]
                        qwen_decoder.load_prefix(lm.past_key_values)
                    else:
                        capacity = min(model.max_seq_len, 1 << (needed - 1).bit_length())
                        key = ("static", capacity)
                        if key not in self.qwen_decoders:
                            from cpu.qwen_decode import StaticQwenDecode

                            self.qwen_decoders[key] = StaticQwenDecode(
                                model, lm.past_key_values, capacity, inputs.dtype)
                        qwen_decoder = self.qwen_decoders[key]
                        qwen_decoder.load_prefix(lm.past_key_values)
                    del lm
                    lm = None
        self.decoder.reset()
        previous = self.sampler.previous.new_zeros(self.sampler.previous.shape)
        previous_feedback = None
        max_stop = 0.
        sample_count = max(int(n_samples), 1)
        reason = f"text_budget_{budget}_max_stop_p0.000"
        try:
            for frame in range(1, budget + 1):
                with stage(frame, "stop_head"):
                    stop = model.stop_predictor(hidden).float().softmax(dim=-1)[0, 1]
                with stage(frame, "dit"):
                    if frame == 1 and (self.sampler.cached is not None or self.sampler.onnx is not None):
                        self.sampler.load_speaker(speaker)
                    scaled = self.sampler.frame(hidden, previous, speaker)
                    feedback_scaled = scaled
                    if sample_count > 1:
                        samples = [scaled.clone()]
                        for _ in range(1, sample_count):
                            samples.append(self.sampler.frame(hidden, previous, speaker).clone())
                        scaled = samples[0]
                        feedback_scaled = torch.stack(samples).mean(0) if feedback == "mean" else scaled
                with stage(frame, "vae_decode"):
                    latent = model._unscale_acoustic_latents(scaled)
                    pcm = self.decoder.frame(latent).contiguous()
                if not torch.isfinite(pcm).all():
                    raise RuntimeError("Invalid decoded PCM chunk")
                probability = stop.item()
                max_stop = max(max_stop, probability)
                if frame == 1:
                    stats["first_pcm_seconds"] = time.perf_counter() - started
                yield baseline.AudioChunk(pcm, model.wav_encoder.sample_rate)

                if probability >= threshold and frame >= min_length:
                    reason = f"stop_at_{frame}_p{probability:.3f}"
                    break
                if inputs.shape[1] + frame >= model.max_seq_len:
                    reason = "max_seq_len"
                    break
                if frame == budget:
                    reason = f"text_budget_{budget}_max_stop_p{max_stop:.3f}"
                    break
                with stage(frame + 1, "qwen_decode"):
                    previous = feedback_scaled
                    if feedback_scaled is not scaled:
                        latent = model._unscale_acoustic_latents(feedback_scaled)
                    if ema > 0.:
                        if previous_feedback is not None:
                            latent = ema * previous_feedback + (1. - ema) * latent
                        previous_feedback = latent
                    if qwen_decoder is None:
                        embedding = model.embed_acoustic_latents(latent).to(inputs.dtype).unsqueeze(1)
                        lm = offline._lm_forward(model, embedding, past_key_values=lm.past_key_values)
                        hidden = lm.last_hidden_state[:, -1, :]
                    else:
                        hidden = qwen_decoder.step(latent, prefix_length + frame - 1)
            stats.update(frames=frame, stop_reason=reason, synthesis_seconds=time.perf_counter() - started)
        finally:
            self.decoder.close()
