"""Single-request CUDA graphs for the Hojo TTS Light runtime."""

from contextlib import contextmanager, nullcontext
import math
import threading
import time

import torch

import utils.infer_qwtts_rvq as offline
import utils.infer_qwtts_stream as baseline
from model.modeling.audio_adapter import AudioStreamingVAEDecoder
from model.chunk_timing import TimedReferenceEncoders


@contextmanager
def _capture_stream(device):
    current = torch.cuda.current_stream(device)
    side = torch.cuda.Stream(device=device)
    side.wait_stream(current)
    try:
        with torch.cuda.stream(side):
            yield side
    finally:
        current.wait_stream(side)


class FrameSampler:
    """Replay a model-specific Euler sampler with fresh frame noise."""

    def __init__(self, model, steps, cfg, sway, mode):
        head = model.audio_diffusion_head
        self.guidance = None
        if head.step_size_embedding_enabled:
            if steps not in (1, 2, 4) or cfg != 0 or sway != 0:
                raise ValueError("Distilled sampling requires 1, 2 or 4 uniform steps and outer CFG=0")
            # The original model loader binds the checkpoint's guidance to sample().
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
        if mode in ("cached", "fused"):
            from utils.dit_sampler import CachedEuler

            self.cached = CachedEuler(head, steps, cfg, sway, self.speaker, mode == "fused", self.guidance)
        elif mode != "base":
            raise ValueError(f"Unknown DiT mode: {mode}")

        def sample():
            if self.cached is not None:
                return self.cached.sample(self.hidden, self.previous, self.noise)
            if self.guidance is not None:
                # The model loader selects eager FP32 sampling. Keep those
                # operations in the graph and move scalar validation outside capture.
                return head._euler_sample_core(
                    self.noise, self.hidden, self.previous, self.speaker, self.guidance_buffer, cfg, steps)
            return head.sample(
                self.hidden, cfg=cfg, num_sampling_steps=steps, cond=self.previous,
                speaker_embedding=self.speaker, sway_sampling_coefficient=sway,
                initial_x=self.noise,
            )

        # Compile and initialize kernels before entering CUDA stream capture.
        self.graph = torch.cuda.CUDAGraph()
        with _capture_stream(self.device) as side:
            sample()
            with torch.cuda.graph(self.graph, stream=side):
                self.output = sample().reshape(1, head.ch_target)

    def frame(self, hidden, previous, speaker):
        # The unconditional row of hidden/speaker stays zero. The original head
        # duplicates the previous latent for the two CFG branches.
        self.hidden[:1].copy_(hidden)
        self.previous.copy_(previous)
        if self.cached is None:
            self.speaker[:1].copy_(speaker)
        torch.randn(self.noise.shape, out=self.noise)
        self.graph.replay()
        return self.output


class FrameDecoder:
    """Capture the stock causal decoder, keeping its convolution history on device."""

    def __init__(self, model):
        head = model.audio_diffusion_head
        self.latent = torch.zeros(1, 1, head.ch_target, device=next(head.parameters()).device)
        self.adapter = baseline._RawDecoderAdapter(model)
        self.graph = None
        self.history = {}

    def _first_frame(self):
        # The encoder and decoder share the scripted Snake activation. Run both
        # on real data in baseline order before capturing steady-state kernels.
        with _capture_stream(self.latent.device) as side, AudioStreamingVAEDecoder(self.adapter) as decoder:
            first = decoder.decode_chunk(self.latent).reshape(1, -1)
            history = {key: value.clone() for key, value in decoder._states.items()}
            if not history:
                raise RuntimeError("Streaming VAE did not expose causal convolution history")
            decoder._states.update(history)
            decoder.decode_chunk(self.latent)
            decoder._states.update(history)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                pcm = decoder.decode_chunk(self.latent).reshape(1, -1)
                # At capture the stock decoder rebinds its entries to new tensor
                # views. Replay must write next-frame history to fixed addresses.
                for key, buffer in history.items():
                    buffer.copy_(decoder._states[key])
        self.history, self.graph, self.pcm = history, graph, pcm
        return first

    def reset(self):
        for buffer in self.history.values():
            buffer.zero_()

    def frame(self, latent):
        self.latent.copy_(latent.reshape_as(self.latent))
        if self.graph is None:
            return self._first_frame()
        self.graph.replay()
        return self.pcm


class StreamingEngine:
    """One loaded model and graph set per worker. Yields independently owned PCM chunks."""

    @torch.inference_mode()
    def __init__(self, model, diffusion_steps=10, cfg_strength=1.0, sway_coefficient=0.0, dit_mode="cached"):
        self.model = model
        self.device = next(model.lm.parameters()).device
        if self.device.type != "cuda" or model.training:
            raise ValueError("StreamingEngine requires a CUDA model in eval mode")
        if diffusion_steps < 1:
            raise ValueError("diffusion_steps must be positive")
        self.lock = threading.Lock()
        self.qwen_decoders = {}
        with torch.cuda.device(self.device), torch.random.fork_rng(devices=[self.device]):
            self.sampler = FrameSampler(model, diffusion_steps, max(0., cfg_strength), sway_coefficient, dit_mode)
            self.decoder = FrameDecoder(model)
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def generate_stream(self, text, reference_audio, *, seed=None, metrics=None,
                        stop_threshold=0.3, min_decode_length=1, max_decode_length=750,
                        max_audio_seconds=300, feedback_ema=0., n_samples=1, feedback="first",
                        chunk_timer=None, qwen_decode="graph"):
        if qwen_decode not in ("dynamic", "static", "graph"):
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
        # Speaker registration (Ref VAE + ECAPA) can be amortized across turns.
        stats["registration_seconds"] = time.perf_counter() - started
        started = time.perf_counter()
        budget = 2 * offline._estimate_max_frames(text, max_length, max_seconds)
        with stage(1, "qwen_prefill"):
            inputs = model._build_inputs_embeds(**prefix)
            lm = offline._lm_forward(model, inputs)
            hidden = lm.last_hidden_state[:, -1, :]
            prefix_length = inputs.shape[1]
            qwen_decoder = None
            if qwen_decode != "dynamic":
                needed = min(model.max_seq_len, prefix_length + budget - 1)
                capacity = min(model.max_seq_len, 1 << (needed - 1).bit_length())
                key = (qwen_decode, capacity)
                if key not in self.qwen_decoders:
                    from model.qwen_decode import StaticQwenDecode

                    # One-time CUDA Graph capture for this KV capacity. Shift the
                    # first-packet clock forward so capture is not counted as latency.
                    capture_started = time.perf_counter()
                    with _capture_stream(self.device):
                        self.qwen_decoders[key] = StaticQwenDecode(
                            model, lm.past_key_values, capacity, inputs.dtype, qwen_decode == "graph")
                    torch.cuda.synchronize(self.device)
                    capture_seconds = time.perf_counter() - capture_started
                    stats["qwen_graph_capture_seconds"] = (
                        stats.get("qwen_graph_capture_seconds", 0.) + capture_seconds)
                    started += capture_seconds
                qwen_decoder = self.qwen_decoders[key]
                qwen_decoder.load_prefix(lm.past_key_values)
                del lm
        self.decoder.reset()
        previous = self.sampler.previous.new_zeros(self.sampler.previous.shape)
        previous_feedback = None
        max_stop = 0.
        sample_count = max(int(n_samples), 1)
        for frame in range(1, budget + 1):
            with stage(frame, "stop_head"):
                stop = model.stop_predictor(hidden).float().softmax(dim=-1)[0, 1]
            with stage(frame, "dit"):
                if frame == 1 and self.sampler.cached is not None:
                    self.sampler.speaker[:1].copy_(speaker)
                    self.sampler.cached.load_speaker(self.sampler.speaker)
                scaled = self.sampler.frame(hidden, previous, speaker)
                feedback_scaled = scaled
                if sample_count > 1:
                    # Graph output storage is reused by the next replay.
                    samples = [scaled.clone()]
                    for _ in range(1, sample_count):
                        samples.append(self.sampler.frame(hidden, previous, speaker).clone())
                    scaled = samples[0]
                    feedback_scaled = torch.stack(samples).mean(0) if feedback == "mean" else scaled
            with stage(frame, "vae_decode"):
                latent = model._unscale_acoustic_latents(scaled)
                device_pcm = self.decoder.frame(latent)
            with stage(frame, "pcm_d2h"):
                pcm = device_pcm.cpu().contiguous()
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
            # Preserve the previous frame even when multiple replays are used for
            # the next frame. The PCM and LM consume the unscaled VAE latent.
            # This Qwen call produces the hidden state consumed by the *next* chunk.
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

