"""Streaming PCM output for the project's raw AudioVAE -> LM -> DiT path.

Uses Hojo's Apache-2.0 AudioStreamingVAEDecoder for causal-convolution
state. The AR loop below is copied from infer_qwtts_rvq.py; its sole behavior
addition is a callback after each generated latent. The original file is intact.
Only one active stream per model instance is supported.
"""

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
import os
from pathlib import Path
import queue
import threading
import time
from types import SimpleNamespace

import soundfile as sf
import torch
import torch.nn.functional as F
from absl import logging
from model.modeling.audio_adapter import AudioStreamingVAEDecoder

import utils.infer_qwtts_rvq as offline
from utils.infer_qwtts_rvq import (
    _LM_AUDIO_HZ, _build_voice_clone_prefix, _estimate_max_frames,
    _lm_forward, _load_reference_wav, _sample_dit_latent, _status,
)
from model.chunk_timing import TimedReferenceEncoders


@contextmanager
def _vae_fp32():
    # CUDA can route small convolutions through the matmul backend, so disable
    # TF32 for both backends while decoding. Restore the caller's settings.
    previous = torch.get_float32_matmul_precision()
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.backends.cudnn.flags(allow_tf32=False):
            yield
    finally:
        torch.set_float32_matmul_precision(previous)


class _RawDecoderAdapter:
    """Give the official state cache access to the existing distilled decoder."""

    def __init__(self, model):
        self.model = SimpleNamespace(decoder=model.wav_encoder["decoder"])
        self._streaming_decoder_active = False

    def decode(self, latent):
        device = next(self.model.decoder.parameters()).device
        # TF32 convolution error depends on chunk shape. Use true FP32 for
        # consistent incremental and full-sequence VAE decoding.
        with _vae_fp32():
            return self.model.decoder(
                latent.to(device=device, dtype=torch.float32).transpose(1, 2)
            ).float()


@dataclass(frozen=True)
class AudioChunk:
    waveform: torch.Tensor  # CPU float32 [1, samples]
    sample_rate: int


class _Cancelled(Exception):
    pass


@dataclass
class _Failure:
    error: BaseException


_DONE = object()


@torch.inference_mode()
def _generate_voice_clone_with_callback(
    model,
    text,
    reference_audio,
    *,
    cfg_strength=1.0,
    diffusion_steps=10,
    max_decode_length=750,
    min_decode_length=1,
    stop_threshold=0.5,
    max_audio_seconds=None,
    feedback_ema=0.0,
    sway_coefficient=0.0,
    n_samples=1,
    feedback="first",
    latent_callback=None,
    chunk_timer=None,
    metrics=None,
    on_registered=None,
):
    """Closed-loop AR matching the raw VAE->LM->DiT training pipeline.

    At each step the LM hidden drives two heads:
      stop_predictor      -> whether this is the last frame
      audio_diffusion_head -> scaled Hojo VAE latent of this frame
    The UNSCALED DiT latent is fed back via ``embed_acoustic_latents``
    (vae_to_lm + LayerNorm) -- exactly the LM audio input used at every audio
    position in training. Returns (latents [T, 64], stop_reason).
    """
    text = str(text).strip()
    if not text:
        raise ValueError("text must not be empty.")

    def stage(chunk, name):
        return chunk_timer.stage(chunk, name) if chunk_timer is not None else nullcontext()

    frame_budget = _estimate_max_frames(text, max_decode_length, max_audio_seconds)*2
    _status(
        f"AR budget={frame_budget} frames "
        f"(~{frame_budget / _LM_AUDIO_HZ:.2f}s, stop_threshold={stop_threshold}, "
        f"diffusion_steps={diffusion_steps}, cfg={cfg_strength})"
    )

    reg_started = time.perf_counter()
    ref_wav, ref_len = _load_reference_wav(reference_audio)
    prefix_model = TimedReferenceEncoders(model, chunk_timer) if chunk_timer is not None else model
    prefix = _build_voice_clone_prefix(prefix_model, text, ref_wav, ref_len)
    if metrics is not None:
        metrics["registration_seconds"] = time.perf_counter() - reg_started
    if on_registered is not None:
        on_registered()

    with stage(1, "qwen_prefill"):
        cond_embeds = model._build_inputs_embeds(
            input_text_ids=prefix["input_text_ids"],
            input_audio_bits=prefix["input_audio_bits"],
            speech_mask=prefix["speech_mask"],
            speaker_linear_mask=prefix["speaker_linear_mask"],
            speaker_embeddings=prefix["speaker_embeddings"],
        )
        cond_out = _lm_forward(model, cond_embeds)
        hidden = cond_out.last_hidden_state[:, -1, :]
        cond_cache = cond_out.past_key_values

    generated_latents = []
    stop_reason = "max_decode_length"
    max_stop_prob = 0.0
    # Training zeros the first previous patch (in scaled space), so start at 0.
    prev_scaled = torch.zeros(
        (1, int(model.audio_diffusion_head.ch_target)),
        device=hidden.device,
        dtype=torch.float32,
    )
    speaker = prefix["speaker_embeddings"]
    prev_feedback = None

    try:
        from tqdm import tqdm
        step_iter = tqdm(range(frame_budget), desc="qwtts-dit-ar")
    except ImportError:
        step_iter = range(frame_budget)

    for step in step_iter:
        frame = step + 1
        with stage(frame, "stop_head"):
            stop_logits = model.stop_predictor(hidden).float()
            stop_prob = float(F.softmax(stop_logits, dim=-1)[0, 1].item())
        max_stop_prob = max(max_stop_prob, stop_prob)
        stop_after = stop_prob >= float(stop_threshold)

        # Closed-loop latent: hidden -> DiT -> scaled mu -> unscale to VAE space.
        with stage(frame, "dit"):
            sampled_scaled, feedback_scaled = _sample_dit_latent(
                model,
                hidden,
                prev_scaled,
                speaker,
                cfg_strength,
                diffusion_steps,
                sway_coefficient,
                n_samples,
                feedback,
            )
            unscaled = model._unscale_acoustic_latents(
                sampled_scaled.to(dtype=torch.float32)
            )
            unscaled_feedback = model._unscale_acoustic_latents(
                feedback_scaled.to(dtype=torch.float32)
            )
        generated_latents.append(unscaled.squeeze(0).detach().cpu())
        if latent_callback is not None:
            try:
                latent_callback(unscaled.unsqueeze(1), frame)
            except TypeError:
                # Older callers (tests) only accept the latent tensor.
                latent_callback(unscaled.unsqueeze(1))

        if stop_after and frame >= min_decode_length:
            stop_reason = f"stop_at_{frame}_p{stop_prob:.3f}"
            break
        if prefix["input_text_ids"].shape[1] + frame >= int(model.max_seq_len):
            stop_reason = "max_seq_len"
            break
        if frame >= frame_budget:
            stop_reason = f"text_budget_{frame_budget}_max_stop_p{max_stop_prob:.3f}"
            break

        prev_scaled = feedback_scaled.to(dtype=torch.float32)
        # Feedback = the same VAE-mu embedding the LM consumed in training
        # (vae_to_lm + LayerNorm). Optional EMA smoothing ablation.
        feedback_latent = unscaled_feedback
        if float(feedback_ema) > 0.0:
            if prev_feedback is None:
                prev_feedback = unscaled_feedback
            else:
                prev_feedback = float(feedback_ema) * prev_feedback + (
                    1.0 - float(feedback_ema)
                ) * unscaled_feedback
            feedback_latent = prev_feedback
        with stage(frame + 1, "qwen_decode"):
            next_embed = model.embed_acoustic_latents(
                feedback_latent.to(device=hidden.device)
            ).to(dtype=cond_embeds.dtype).unsqueeze(1)
            cond_out = _lm_forward(model, next_embed, past_key_values=cond_cache)
            hidden = cond_out.last_hidden_state[:, -1, :]
            cond_cache = cond_out.past_key_values

    if not generated_latents:
        raise RuntimeError("Closed-loop DiT AR produced no audio frames.")
    if stop_reason.startswith("text_budget") or stop_reason == "max_decode_length":
        _status(
            f"Stop head did not fire (max P(stop)={max_stop_prob:.4f}); "
            f"ended by {stop_reason}."
        )
    return torch.stack(generated_latents, dim=0), stop_reason


def generate_stream(model, text, reference_audio, *, seed=42, metrics=None,
                    verify_offline=False, chunk_timer=None, **generation_kwargs):
    """Yield PCM while AR generation progresses, with bounded queue and cleanup.

    Closing this iterator cancels at the next latent callback and restores every
    decoder forward method. ``metrics`` receives completion and timing details.
    Registration (ref VAE + ECAPA) is timed separately and excluded from
    ``synthesis_seconds`` / ``first_pcm_seconds``, matching the accel runtime.
    """
    if getattr(model, "_pcm_stream_active", False):
        raise RuntimeError("Only one active stream per model instance is supported.")
    model._pcm_stream_active = True
    messages = queue.Queue(maxsize=2)
    cancelled = threading.Event()
    stats = metrics if metrics is not None else {}
    started = time.perf_counter()
    synth_anchor = [started]

    def stage(chunk, name):
        return chunk_timer.stage(chunk, name) if chunk_timer is not None else nullcontext()

    def publish(value):
        while not cancelled.is_set():
            try:
                messages.put(value, timeout=0.1)
                return
            except queue.Full:
                continue
        raise _Cancelled()

    def run():
        chunks = []
        try:
            with torch.inference_mode():
                if seed is not None:
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)
                rng_cpu = torch.get_rng_state() if verify_offline else None
                rng_cuda = torch.cuda.get_rng_state_all() if verify_offline and torch.cuda.is_available() else None
                # Stage timing kwargs must not leak into offline verify/generate.
                ar_kwargs = {
                    k: v for k, v in generation_kwargs.items()
                    if k not in ("chunk_timer", "metrics", "on_registered", "latent_callback")
                }
                if verify_offline:
                    # torch.compile's cold initialization is not RNG-neutral.
                    # Compare both AR paths after the same sampler warm-up.
                    offline.generate_voice_clone(model, text, reference_audio,
                                                 **ar_kwargs)
                    torch.set_rng_state(rng_cpu)
                    if rng_cuda is not None:
                        torch.cuda.set_rng_state_all(rng_cuda)
                adapter = _RawDecoderAdapter(model)
                with AudioStreamingVAEDecoder(adapter) as decoder:
                    if not decoder._originals:
                        raise RuntimeError("No causal decoder layers were cached.")
                    stats["cached_decoder_layers"] = len(decoder._originals)

                    def on_registered():
                        # Match accel runtime: synthesis / first-PCM clocks start after registration.
                        synth_anchor[0] = time.perf_counter()

                    def emit(latent, frame=1):
                        if cancelled.is_set():
                            raise _Cancelled()
                        with stage(frame, "vae_decode"):
                            waveform = decoder.decode_chunk(latent).reshape(1, -1)
                        with stage(frame, "pcm_d2h"):
                            waveform = waveform.detach().to("cpu", torch.float32).contiguous()
                        if waveform.numel() == 0 or not torch.isfinite(waveform).all():
                            raise RuntimeError("Invalid decoded PCM chunk.")
                        stats.setdefault(
                            "first_pcm_seconds", time.perf_counter() - synth_anchor[0])
                        if verify_offline:
                            chunks.append(waveform)
                        publish(AudioChunk(waveform, int(getattr(model.wav_encoder, "sample_rate", 24000))))

                    latents, stop_reason = _generate_voice_clone_with_callback(
                        model, text, reference_audio, latent_callback=emit,
                        chunk_timer=chunk_timer, metrics=stats,
                        on_registered=on_registered, **ar_kwargs,
                    )
                stats.update(frames=len(latents), stop_reason=stop_reason,
                             synthesis_seconds=time.perf_counter() - synth_anchor[0])
                if verify_offline:
                    with _vae_fp32():
                        full = offline._decode_latents(model, latents).reshape(1, -1)
                    stream = torch.cat(chunks, dim=-1)
                    if full.shape != stream.shape:
                        raise AssertionError((full.shape, stream.shape))
                    error = (full - stream).abs()
                    stats["decoder_max_abs_error"] = float(error.max())
                    stats["decoder_mean_abs_error"] = float(error.mean())
                    torch.testing.assert_close(stream, full, rtol=1e-4, atol=2e-5)
                    torch.set_rng_state(rng_cpu)
                    if rng_cuda is not None:
                        torch.cuda.set_rng_state_all(rng_cuda)
                    baseline, reason = offline.generate_voice_clone(
                        model, text, reference_audio, **ar_kwargs,
                    )
                    torch.testing.assert_close(latents, baseline, rtol=0, atol=0)
                    assert reason == stop_reason, (reason, stop_reason)
                    stats["ar_latents_identical"] = True
        except _Cancelled:
            pass
        except BaseException as error:
            if not cancelled.is_set():
                publish(_Failure(error))
        finally:
            if not cancelled.is_set():
                try:
                    publish(_DONE)
                except _Cancelled:
                    pass

    worker = threading.Thread(target=run, name="raw-tts-pcm-stream", daemon=True)
    worker.start()
    try:
        while True:
            message = messages.get()
            if message is _DONE:
                break
            if isinstance(message, _Failure):
                raise message.error
            yield message
    finally:
        cancelled.set()
        worker.join()
        model._pcm_stream_active = False


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--text")
    parser.add_argument("--text2")
    parser.add_argument("--reference_audio")
    parser.add_argument("--wav1_path")
    parser.add_argument("--output_path")
    parser.add_argument("--records_jsonl")
    parser.add_argument("--output_dir")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--cfg_strength", type=float, default=1.0)
    parser.add_argument("--diffusion_steps", type=int, default=10)
    parser.add_argument(
        "--model_checkpoint",
        help="Guidance-Step model checkpoint. Use --diffusion_steps 1, 2, or 4.",
    )
    parser.add_argument("--stop_threshold", type=float, default=0.3)
    parser.add_argument("--max_audio_seconds", type=float, default=300)
    parser.add_argument("--max_decode_length", type=int, default=750)
    parser.add_argument("--min_decode_length", type=int, default=1)
    parser.add_argument("--sway_coefficient", type=float, default=0.0)
    parser.add_argument("--n_samples", type=int, default=1)
    parser.add_argument("--feedback", choices=["first", "mean"], default="first")
    parser.add_argument("--feedback_ema", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stream_metrics_jsonl")
    parser.add_argument("--verify_offline_decode", action="store_true")
    parser.set_defaults(tf_target_audio=None)
    return parser.parse_args()


def main():
    args = _parse_args()
    logging.set_verbosity(logging.INFO)
    checkpoint = offline._resolve_checkpoint_path(args.checkpoint_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model_checkpoint is None:
        _, _, model = offline._load_model_for_inference(checkpoint)
        offline._apply_finetune_checkpoint(model, checkpoint)
    else:
        raise SystemExit("Hojo-TTS-Light-V2 only supports the HF model package; use infer.py")
    model.to(device).eval()
    model.train(False)
    # model load_actor leaves fp32; restore LM to bf16 like the teacher path.
    model.to(dtype=torch.bfloat16)
    for module in [model.wav_encoder, model.speaker_encoder, model.audio_diffusion_head]:
        module.to(dtype=torch.float32)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    records = offline._load_records(args)
    for index, record in enumerate(records):
        output = Path(record["output_path"])
        if args.output_dir:
            output = Path(args.output_dir) / output
        if args.skip_existing and output.exists():
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        partial = output.with_name(output.stem + ".partial.wav")
        metrics = {"output_path": str(output), "seed": args.seed}
        options = {name: getattr(args, name) for name in [
            "cfg_strength", "diffusion_steps", "stop_threshold", "max_audio_seconds",
            "max_decode_length", "min_decode_length", "sway_coefficient",
            "n_samples", "feedback", "feedback_ema",
        ]}
        # Preserve the old evaluation's once-per-worker RNG sequence.
        with sf.SoundFile(str(partial), mode="w", samplerate=24000,
                          channels=1, subtype="PCM_16") as audio_file:
            for chunk in generate_stream(
                model, record["text"], record["reference_audio"], seed=None,
                metrics=metrics, verify_offline=args.verify_offline_decode, **options,
            ):
                audio_file.write(chunk.waveform.squeeze(0).numpy())
                audio_file.flush()
        os.replace(partial, output)
        _status("STREAM_COMPLETE " + json.dumps(metrics, ensure_ascii=False))
        if args.stream_metrics_jsonl:
            path = Path(args.stream_metrics_jsonl)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(metrics, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
