#!/usr/bin/env python3
# raw Hojo inference (VAE->LM->DiT). See infer_qwtts_rvq.sh.

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F
from absl import logging

# Keep Hojo-TTS-Light-V2 root on sys.path for model.* / utils.* imports.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Raw Hojo path; must be set before OnlineWavTtsModel construction.
os.environ.setdefault("TTS_AUDIO_TRAIN_MODE", "hojo")
# Only mirror a non-empty AudioVAE path. Never setdefault "" — that permanently
# shadows TTS_HOJO_AUDIO_VAE when another module imports this file before HF env
# is applied (configure_hf_env / load_model_from_hf).
_vae_ckpt = (os.environ.get("TTS_HOJO_AUDIO_VAE") or "").strip()
if _vae_ckpt:
    os.environ.setdefault("TTS_WAV_ENCODER_CKPT", _vae_ckpt)


from model.tts.core import constants, lora, modeling, tokenization  # noqa: E402
from model.tts.data import caching, data_utils  # noqa: E402
from model.tts.utils import configuration  # noqa: E402

_DEFAULT_HOJO_TOKENIZER = tokenization.DEFAULT_HOJO_TOKENIZER
_LM_AUDIO_HZ = constants.CODEC_SAMPLE_RATE / float(modeling._AUDIO_VAE_HOP_LENGTH)


def _status(message: str) -> None:
    print(f"[infer_qwtts_rvq] {message}", flush=True)


def _strip_distributed_prefixes(key: str) -> str:
    prefixes = ("_forward_module.", "module.")
    changed = True
    new_key = key
    while changed:
        changed = False
        for prefix in prefixes:
            if new_key.startswith(prefix):
                new_key = new_key[len(prefix):]
                changed = True
    return new_key


def _resolve_checkpoint_path(path):
    if path is None:
        return None
    if os.path.isfile(path):
        return path
    if not os.path.isdir(path):
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
    candidates = []
    for name in os.listdir(path):
        if name.startswith("checkpoint_") and name.endswith(".pt"):
            full = os.path.join(path, name)
            candidates.append((os.path.getmtime(full), full))
    if candidates:
        candidates.sort(key=lambda item: item[0])
        latest = candidates[-1][1]
        _status(f"Selected newest checkpoint: {latest}")
        return latest
    _status(f"No .pt checkpoint in {path}; using init weights only.")
    return None


def _resolve_output_path(output_path, output_dir):
    if not output_path:
        return output_path
    if os.path.isabs(output_path) or output_dir is None:
        return output_path
    return os.path.join(output_dir, output_path)


def _load_records(args):
    if args.records_jsonl:
        if not os.path.isfile(args.records_jsonl):
            raise FileNotFoundError(args.records_jsonl)
        records = []
        with open(args.records_jsonl, "r", encoding="utf-8") as handle:
            for line_idx, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                text = str(record.get("text") or record.get("text2") or "")
                ref = str(record.get("reference_audio") or record.get("wav1_path") or "")
                output_path = _resolve_output_path(
                    str(record.get("output_path") or ""), args.output_dir
                )
                if not text or not ref or not output_path:
                    raise ValueError(
                        f"{args.records_jsonl}:{line_idx} needs text/text2, "
                        "reference_audio/wav1_path, output_path"
                    )
                records.append(
                    {
                        "text": text,
                        "reference_audio": ref,
                        "output_path": output_path,
                        "target_audio": str(record.get("target_audio") or ""),
                    }
                )
        if not records:
            raise ValueError(f"No records in {args.records_jsonl}")
        return records

    text = args.text or args.text2
    ref = args.reference_audio or args.wav1_path
    if not text or not ref or not args.output_path:
        raise ValueError(
            "Provide --text/--reference_audio/--output_path, or --records_jsonl."
        )
    return [
        {
            "text": text,
            "reference_audio": ref,
            "output_path": _resolve_output_path(args.output_path, args.output_dir),
            "target_audio": str(args.tf_target_audio or ""),
        }
    ]


def _load_tokenizer(checkpoint_dir, max_seq_len):
    candidates = []
    env_tokenizer = os.environ.get("TTS_HOJO_TOKENIZER")
    if env_tokenizer:
        candidates.append(env_tokenizer)
    if checkpoint_dir:
        candidates.append(checkpoint_dir)
    candidates.append(_DEFAULT_HOJO_TOKENIZER)
    seen = set()
    for path in candidates:
        if not path or path in seen:
            continue
        seen.add(path)
        tokenizer_model = os.path.join(path, "tokenizer.model")
        if os.path.isfile(tokenizer_model) or os.path.isdir(path):
            try:
                return tokenization.build_tokenizer(path, max_seq_len)
            except Exception as exc:
                _status(f"build_tokenizer failed from {path}: {exc}")
                try:
                    tokenizer = tokenization._load_hojo_tokenizer(path, max_seq_len)
                    _status(f"Tokenizer loaded from {path} (vocab={len(tokenizer)})")
                    return tokenizer
                except Exception as exc2:
                    _status(f"Tokenizer load failed from {path}: {exc2}")
    # Last resort: resolve via env / defaults without requiring the path probe above.
    return tokenization.build_tokenizer(
        env_tokenizer or _DEFAULT_HOJO_TOKENIZER, max_seq_len
    )


def _load_reference_wav(path):
    wav, _sr = data_utils.load_wav(path, target_sample_rate=constants.CODEC_SAMPLE_RATE)
    if wav.dim() != 2:
        raise ValueError(f"Expected wav [1, T], got {tuple(wav.shape)}")
    wav = wav.float()
    length = torch.tensor([wav.shape[-1]], dtype=torch.long)
    return wav, length


def _load_model_for_inference(checkpoint_path):
    os.environ["TTS_AUDIO_TRAIN_MODE"] = "hojo"

    checkpoint_dir = os.path.dirname(checkpoint_path) if checkpoint_path else None
    config = {}
    if checkpoint_dir:
        config_path = os.path.join(checkpoint_dir, constants.CONFIG_FILE_NAME)
        if os.path.isfile(config_path):
            _status(f"Loading training config from: {config_path}")
            with open(config_path, encoding="utf-8") as handle:
                config = json.load(handle)

    modeling_params = config.get("modeling", {}).get("parameters", {})
    max_seq_len = int(modeling_params.get("max_seq_len", 2048))
    precision = config.get("training", {}).get("precision", "bf16")
    model_name = modeling_params.get(
        "model_name", ""
    )
    tokenizer_name = modeling_params.get("tokenizer_name", _DEFAULT_HOJO_TOKENIZER)

    tokenizer = _load_tokenizer(checkpoint_dir, max_seq_len)
    if tokenizer_name:
        _status(f"Tokenizer ready (config tokenizer_name={tokenizer_name}).")

    torch_dtype = modeling._str_to_torch_dtype(precision)
    _status(
        f"Constructing model: precision={precision}, vocab={len(tokenizer)}, "
        f"train_mode={os.environ.get('TTS_AUDIO_TRAIN_MODE')}"
    )
    model = modeling._construct_model(
        model_name=model_name,
        torch_dtype=torch_dtype,
        vocab_size=len(tokenizer),
        cache_dir=caching.get_hf_cache_dir(),
    )
    lora_config = config.get("lora")
    if lora_config:
        model = lora.apply_lora(model, configuration.LoraConfig.from_dict(lora_config))

    ignore_audio_prompt_seconds = float(
        (config.get("dataset") or {}).get("ignore_audio_prompt_seconds", 0.0)
    )
    model = modeling.maybe_wrap_online_tts_model(
        model=model,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        ignore_audio_prompt_seconds=ignore_audio_prompt_seconds,
    )
    required = (
        "lm",
        "vae_to_lm",
        "vae_input_norm",
        "audio_diffusion_head",
        "stop_predictor",
        "lm_speaker_linear",
        "wav_encoder",
        "_encode_wav_batch",
        "_encode_speaker_embeddings",
        "embed_acoustic_latents",
        "_build_inputs_embeds",
        "_scale_acoustic_latents",
        "_unscale_acoustic_latents",
    )
    missing = [attr for attr in required if getattr(model, attr, None) is None]
    if missing:
        raise ValueError(
            "Loaded model is missing raw Hojo inference modules: "
            f"{missing}. Ensure TTS_AUDIO_TRAIN_MODE=hojo."
        )
    return tokenizer, config, model


def _apply_finetune_checkpoint(model, checkpoint_path):
    """Load raw-path trainable weights from a finetune checkpoint."""
    if not checkpoint_path:
        _status("No finetune checkpoint; trainable heads are randomly initialized.")
        return
    _status(f"Loading finetune checkpoint: {checkpoint_path}")
    checkpoint_obj = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = (
        checkpoint_obj["model"]
        if isinstance(checkpoint_obj, dict) and "model" in checkpoint_obj
        else checkpoint_obj
    )
    if not isinstance(state_dict, dict):
        raise TypeError("Checkpoint model payload is not a state_dict.")
    normalized = {
        _strip_distributed_prefixes(key): value for key, value in state_dict.items()
    }
    incompatible = model.load_state_dict(normalized, strict=False)
    _status(
        f"Applied {len(normalized)} checkpoint tensors "
        f"(missing={len(getattr(incompatible, 'missing_keys', []))}, "
        f"unexpected={len(getattr(incompatible, 'unexpected_keys', []))})."
    )
    required_ckpts = (
        "vae_to_lm.weight",
        "vae_input_norm.weight",
        "vae_input_norm.bias",
        "stop_predictor.weight",
        "lm_speaker_linear.weight",
        "lm.model.embed_tokens.weight",
    )
    missing_required = [k for k in required_ckpts if k not in normalized]
    if missing_required:
        raise ValueError(
            "Checkpoint is missing raw-path train weights "
            f"{missing_required}. Refuse to run with randomly initialized heads."
        )
    if not any(k.startswith("audio_diffusion_head.") for k in normalized):
        _status(
            "WARNING: checkpoint has no audio_diffusion_head.* weights; "
            "DiT falls back to the Hojo pretrained init."
        )
    stats = (
        checkpoint_obj.get("loss_statistics")
        if isinstance(checkpoint_obj, dict)
        else None
    )
    if isinstance(stats, dict) and "step" in stats:
        _status(f"Checkpoint step={stats.get('step')}")


def _build_voice_clone_prefix(model, text, ref_wav, ref_wav_lengths):
    """Pack voice-clone prefix using the same helpers as ``_compile_batch``.

    Ref audio -> Hojo AudioVAE mu frames go into the ``audio_bits`` channel
    with ``speech_mask=1``; speaker goes into its dedicated slot. The returned
    dict feeds ``model._build_inputs_embeds`` directly.
    """
    ref_latents = model._encode_wav_batch(ref_wav, ref_wav_lengths)[0]
    speaker = model._encode_speaker_embeddings(ref_wav, ref_wav_lengths)[:1]
    if ref_latents.numel() == 0:
        raise ValueError("Reference wav produced empty VAE latents.")

    text_ids_parts = []
    audio_bits_parts = []
    audio_input_mask_parts = []
    speaker_linear_mask_parts = []

    model._append_segment(
        text_ids_parts, audio_bits_parts, audio_input_mask_parts,
        speaker_linear_mask_parts,
        model._tokenize_text(modeling._VOICE_CLONE_PREFIX),
    )
    model._append_speaker_slot(
        text_ids_parts, audio_bits_parts, audio_input_mask_parts,
        speaker_linear_mask_parts,
    )
    model._append_segment(
        text_ids_parts, audio_bits_parts, audio_input_mask_parts,
        speaker_linear_mask_parts,
        model._tokenize_text(modeling._VOICE_CLONE_AFTER_SPEAKER),
    )
    model._append_audio_segment(
        text_ids_parts, audio_bits_parts, audio_input_mask_parts,
        speaker_linear_mask_parts,
        ref_latents,
    )
    suffix = modeling._HOJO_TEXT_SUFFIX_TOKEN
    prompt_tail = (
        "<" + "|im_end|>" + "\ntext input:\n" + str(text) + "\n" + str(suffix)
    )
    model._append_segment(
        text_ids_parts, audio_bits_parts, audio_input_mask_parts,
        speaker_linear_mask_parts,
        model._tokenize_text(prompt_tail),
    )

    device = next(model.lm.parameters()).device
    input_text_ids = torch.cat(text_ids_parts).unsqueeze(0).to(device)
    input_audio_bits = torch.cat(audio_bits_parts).unsqueeze(0).to(device)
    speech_mask = torch.cat(audio_input_mask_parts).unsqueeze(0).to(device)
    speaker_linear_mask = torch.cat(speaker_linear_mask_parts).unsqueeze(0).to(device)
    if input_text_ids.shape[1] >= int(model.max_seq_len):
        raise ValueError(
            f"Prefix length {input_text_ids.shape[1]} exceeds "
            f"max_seq_len={model.max_seq_len}."
        )
    return {
        "input_text_ids": input_text_ids,
        "input_audio_bits": input_audio_bits,
        "speech_mask": speech_mask,
        "speaker_linear_mask": speaker_linear_mask,
        "speaker_embeddings": speaker.to(device=device, dtype=torch.float32),
    }


def _lm_forward(model, inputs_embeds, past_key_values=None):
    return model.lm.model(
        inputs_embeds=inputs_embeds,
        past_key_values=past_key_values,
        use_cache=True,
        return_dict=True,
    )


@torch.inference_mode()
def _estimate_max_frames(text, max_decode_length, max_audio_seconds):
    """Hard cap on AR frames when the stop head fails to fire."""
    text = str(text).strip()
    n_chars = max(1, len(text))
    cjk = sum(1 for ch in text if "一" <= ch <= "鿿")
    if cjk >= 0.3 * n_chars:
        seconds = n_chars / 4.0 + 0.8
    else:
        seconds = n_chars / 12.0 + 0.8
    if max_audio_seconds is not None and max_audio_seconds > 0:
        seconds = min(seconds, float(max_audio_seconds))
    frames = int(seconds * _LM_AUDIO_HZ) + 8
    return max(1, min(int(frames), int(max_decode_length)))


def _sample_dit_latent(
    model,
    hidden,
    prev_scaled,
    speaker,
    cfg_strength,
    diffusion_steps,
    sway_coefficient=0.0,
    n_samples=1,
    feedback="first",
):
    """Sample one scaled Hojo frame [1, 64] from the DiT head.

    Unconditional branch matches training condition dropout: zero the LM
    hidden and the speaker embedding, keep the previous latent.

    ``n_samples>1`` averages the DiT samples before the LM feedback
    (``feedback="mean"``). The returned waveform latent is the first sample;
    the averaged latent is returned alongside it.
    """
    z = hidden.reshape(1, -1).float()
    prev = prev_scaled.reshape(1, -1).float()
    spk = speaker.reshape(1, -1).float()
    cfg = float(cfg_strength)
    if cfg > 0.0:
        z = torch.cat([z, torch.zeros_like(z)], dim=0)
        spk = torch.cat([spk, torch.zeros_like(spk)], dim=0)
    else:
        cfg = 0.0
    n_samples = max(1, int(n_samples))
    samples = []
    for _ in range(n_samples):
        sampled = model.audio_diffusion_head.sample(
            z,
            cfg=cfg,
            num_sampling_steps=int(diffusion_steps),
            cond=prev,
            speaker_embedding=spk,
            sway_sampling_coefficient=float(sway_coefficient),
        )
        if sampled.dim() == 3:
            sampled = sampled[:, 0, :]
        samples.append(sampled[:1])
    first = samples[0]
    if n_samples > 1 and str(feedback) == "mean":
        feedback_latent = torch.stack(samples, dim=0).mean(dim=0)
    else:
        feedback_latent = first
    return first, feedback_latent


@torch.inference_mode()
def generate_voice_clone(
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

    frame_budget = _estimate_max_frames(text, max_decode_length, max_audio_seconds)*2
    _status(
        f"AR budget={frame_budget} frames "
        f"(~{frame_budget / _LM_AUDIO_HZ:.2f}s, stop_threshold={stop_threshold}, "
        f"diffusion_steps={diffusion_steps}, cfg={cfg_strength})"
    )

    ref_wav, ref_len = _load_reference_wav(reference_audio)
    prefix = _build_voice_clone_prefix(model, text, ref_wav, ref_len)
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
        stop_logits = model.stop_predictor(hidden).float()
        stop_prob = float(F.softmax(stop_logits, dim=-1)[0, 1].item())
        max_stop_prob = max(max_stop_prob, stop_prob)
        stop_after = stop_prob >= float(stop_threshold)

        # Closed-loop latent: hidden -> DiT -> scaled mu -> unscale to VAE space.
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

        if stop_after and (step + 1) >= min_decode_length:
            stop_reason = f"stop_at_{step + 1}_p{stop_prob:.3f}"
            break
        if prefix["input_text_ids"].shape[1] + step + 1 >= int(model.max_seq_len):
            stop_reason = "max_seq_len"
            break
        if step + 1 >= frame_budget:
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


def _decode_latents(model, latents):
    """Decode unscaled Hojo latents [T, 64] to a 1-D waveform."""
    decoder = model.wav_encoder["decoder"]
    device = next(decoder.parameters()).device
    z = latents.unsqueeze(0).to(device=device, dtype=torch.float32)  # [1, T, 64]
    z = z.transpose(1, 2)  # [1, 64, T]
    wav = decoder(z)
    if wav.dim() == 3:
        wav = wav.squeeze(0).squeeze(0)
    elif wav.dim() == 2:
        wav = wav.squeeze(0)
    return wav.float().cpu()


def _decode_and_write(model, latents, output_path):
    """Decode unscaled Hojo latents [T, 64] via the AudioVAE decoder."""
    import soundfile as sf

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    recon = _decode_latents(model, latents)
    sample_rate = int(getattr(model.wav_encoder, "sample_rate", 24000))
    sf.write(output_path, recon.numpy(), sample_rate)
    return recon, sample_rate


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[mid])
    return float(0.5 * (ordered[mid - 1] + ordered[mid]))


def _silence_stats(wav, sample_rate, *, min_gap_sec=0.16, rel_thresh=0.15):
    """Internal speech/silence runs on one waveform.

    A frame is silent when its RMS is below ``rel_thresh`` times the 90th
    percentile RMS. Leading and trailing silence are ignored, so a file that
    simply starts or ends quietly is not counted as a mid-utterance pause.
    """
    hop = int(round(float(sample_rate) / _LM_AUDIO_HZ))
    wav = wav.float().reshape(-1)
    n = int(wav.numel() // hop)
    empty = {
        "silence_ratio": 0.0,
        "internal_gap_ratio": 0.0,
        "n_gaps": 0,
        "median_gap_sec": 0.0,
        "median_burst_sec": 0.0,
        "rms": [],
    }
    if n <= 0:
        return empty
    frames = wav[: n * hop].reshape(n, hop)
    rms = torch.sqrt(frames.pow(2).mean(dim=1).clamp_min(1e-12))
    speech_level = float(torch.quantile(rms, 0.90).item())
    thresh = max(speech_level * float(rel_thresh), 1e-4)
    silent = (rms < thresh).tolist()
    runs = []
    i = 0
    while i < n:
        j = i + 1
        while j < n and silent[j] == silent[i]:
            j += 1
        runs.append((silent[i], i, j))
        i = j
    if runs and runs[0][0]:
        runs = runs[1:]
    if runs and runs[-1][0]:
        runs = runs[:-1]
    min_gap_frames = max(1, int(round(float(min_gap_sec) * _LM_AUDIO_HZ)))
    gaps = [(b - a) for is_sil, a, b in runs if is_sil and (b - a) >= min_gap_frames]
    bursts = [(b - a) for is_sil, a, b in runs if not is_sil]
    internal_silent = sum(b - a for is_sil, a, b in runs if is_sil)
    to_sec = lambda frames: frames / _LM_AUDIO_HZ
    return {
        "silence_ratio": float(sum(silent) / n),
        "internal_gap_ratio": float(internal_silent / n),
        "n_gaps": len(gaps),
        "median_gap_sec": _median([to_sec(g) for g in gaps]),
        "median_burst_sec": _median([to_sec(b) for b in bursts]),
        "rms": [float(v) for v in rms.tolist()],
    }


def _pause_verdict(silence):
    """Say whether the pauses come from the closed loop or from the LM itself."""
    gt = silence["gt"]
    tf = silence["tf"]
    cl = silence.get("cl")
    lines = [
        "GT recon: silence={silence_ratio:.2f} internal={internal_gap_ratio:.2f} "
        "gaps={n_gaps} median_gap={median_gap_sec:.2f}s median_burst={median_burst_sec:.2f}s".format(**gt),
        "TF (GT history): silence={silence_ratio:.2f} internal={internal_gap_ratio:.2f} "
        "gaps={n_gaps} median_gap={median_gap_sec:.2f}s median_burst={median_burst_sec:.2f}s".format(**tf),
    ]
    if cl is None:
        lines.append("Closed-loop branch was not run.")
        return "\n".join(lines)
    lines.append(
        "CL (own feedback): silence={silence_ratio:.2f} internal={internal_gap_ratio:.2f} "
        "gaps={n_gaps} median_gap={median_gap_sec:.2f}s median_burst={median_burst_sec:.2f}s".format(**cl)
    )
    extra = cl["internal_gap_ratio"] - tf["internal_gap_ratio"]
    tf_vs_gt = tf["internal_gap_ratio"] - gt["internal_gap_ratio"]
    if extra >= 0.10 and cl["n_gaps"] >= tf["n_gaps"] + 2:
        lines.append(
            "Verdict: closed-loop collapse. Teacher-forced history does not insert "
            "these pauses; feeding the sampled latent back does."
        )
    elif tf_vs_gt >= 0.10 and extra < 0.10:
        lines.append(
            "Verdict: the LM predicts the pauses itself. They remain when every "
            "history frame is the ground-truth latent."
        )
    elif tf_vs_gt < 0.08 and extra < 0.08:
        lines.append(
            "Verdict: neither branch adds much internal silence beyond the "
            "ground-truth reconstruction."
        )
    else:
        lines.append(
            "Verdict: mixed. Compare internal gap ratios; a large TF-vs-GT gap "
            "means the LM inserts pauses, a large CL-vs-TF gap means the loop does."
        )
    return "\n".join(lines)


def _cos_sim(a, b):
    a = a.float().reshape(-1)
    b = b.float().reshape(-1)
    return float(F.cosine_similarity(a, b, dim=0, eps=1e-8).item())


@torch.inference_mode()
def generate_teacher_forced_diagnostic(
    model,
    text,
    reference_audio,
    target_audio,
    *,
    cfg_strength=0.0,
    diffusion_steps=10,
    max_decode_length=1500,
    stop_threshold=0.3,
    run_closed_loop=True,
    sway_coefficient=0.0,
    n_samples=1,
    feedback="first",
):
    """Teacher-forced vs closed-loop lockstep diagnostic on the raw pipeline.

    Branch A (teacher-forced): LM consumes GT Hojo VAE-mu of ``target_audio``
    at every step (the history it sees in training). Branch B (closed loop)
    feeds back its own DiT samples, runs exactly T_gt steps with no early stop.
    """
    text = str(text).strip()
    if not text:
        raise ValueError("text must not be empty.")

    ref_wav, ref_len = _load_reference_wav(reference_audio)
    prefix = _build_voice_clone_prefix(model, text, ref_wav, ref_len)
    cond_embeds = model._build_inputs_embeds(
        input_text_ids=prefix["input_text_ids"],
        input_audio_bits=prefix["input_audio_bits"],
        speech_mask=prefix["speech_mask"],
        speaker_linear_mask=prefix["speaker_linear_mask"],
        speaker_embeddings=prefix["speaker_embeddings"],
    )

    tgt_wav, tgt_len = _load_reference_wav(target_audio)
    gt = model._encode_wav_batch(tgt_wav, tgt_len)[0]
    device = next(model.lm.parameters()).device
    gt = gt.to(device=device, dtype=torch.float32)
    total = min(int(gt.shape[0]), int(max_decode_length))
    if total <= 0:
        raise ValueError(f"Target audio produced no VAE frames: {target_audio}")
    gt = gt[:total]
    gt_scaled = model._scale_acoustic_latents(gt)
    _status(
        f"TF diagnostic: GT={total} frames (~{total / _LM_AUDIO_HZ:.2f}s) "
        f"from {target_audio}, closed_loop_branch={run_closed_loop}"
    )

    speaker = prefix["speaker_embeddings"]
    ch = int(model.audio_diffusion_head.ch_target)

    out_a = _lm_forward(model, cond_embeds)
    hid_a = out_a.last_hidden_state[:, -1, :]
    cache_a = out_a.past_key_values
    prev_a = torch.zeros((1, ch), device=device, dtype=torch.float32)

    if run_closed_loop:
        out_b = _lm_forward(model, cond_embeds)
        hid_b = out_b.last_hidden_state[:, -1, :]
        cache_b = out_b.past_key_values
        prev_b = torch.zeros((1, ch), device=device, dtype=torch.float32)
    else:
        hid_b = cache_b = prev_b = None

    lat_a = []
    lat_b = []
    metrics = []
    first_stop_a = None
    first_stop_b = None

    try:
        from tqdm import tqdm
        step_iter = tqdm(range(total), desc="qwtts-tf-diag")
    except ImportError:
        step_iter = range(total)

    for step in step_iter:
        stop_a = float(F.softmax(model.stop_predictor(hid_a).float(), dim=-1)[0, 1].item())
        if first_stop_a is None and stop_a >= float(stop_threshold):
            first_stop_a = step + 1
        sampled_a, _feedback_a = _sample_dit_latent(
            model,
            hid_a,
            prev_a,
            speaker,
            cfg_strength,
            diffusion_steps,
            sway_coefficient,
            n_samples,
            feedback,
        )
        unscaled_a = model._unscale_acoustic_latents(sampled_a.to(dtype=torch.float32))
        lat_a.append(unscaled_a.squeeze(0).detach().cpu())

        row = {
            "t": step,
            "stop_A": stop_a,
            "l2_A_gt": float((unscaled_a.squeeze(0).cpu() - gt[step].cpu()).norm().item()),
        }

        if run_closed_loop:
            stop_b = float(F.softmax(model.stop_predictor(hid_b).float(), dim=-1)[0, 1].item())
            if first_stop_b is None and stop_b >= float(stop_threshold):
                first_stop_b = step + 1
            sampled_b, feedback_b = _sample_dit_latent(
                model,
                hid_b,
                prev_b,
                speaker,
                cfg_strength,
                diffusion_steps,
                sway_coefficient,
                n_samples,
                feedback,
            )
            unscaled_b = model._unscale_acoustic_latents(sampled_b.to(dtype=torch.float32))
            unscaled_b_feedback = model._unscale_acoustic_latents(
                feedback_b.to(dtype=torch.float32)
            )
            lat_b.append(unscaled_b.squeeze(0).detach().cpu())
            row.update(
                stop_B=stop_b,
                cos_AB=_cos_sim(hid_a, hid_b),
                l2_B_gt=float((unscaled_b.squeeze(0).cpu() - gt[step].cpu()).norm().item()),
                l2_AB=float((unscaled_b.squeeze(0).cpu() - unscaled_a.squeeze(0).cpu()).norm().item()),
            )
        metrics.append(row)

        # Branch A feedback: GT mu (teacher forcing == training input).
        embed_a = model.embed_acoustic_latents(gt[step:step + 1]).to(
            dtype=cond_embeds.dtype
        ).unsqueeze(1)
        out_a = _lm_forward(model, embed_a, past_key_values=cache_a)
        hid_a = out_a.last_hidden_state[:, -1, :]
        cache_a = out_a.past_key_values
        prev_a = gt_scaled[step:step + 1]

        # Branch B feedback: its own sampled latent (closed loop).
        if run_closed_loop:
            embed_b = model.embed_acoustic_latents(
                unscaled_b_feedback.to(device=device)
            ).to(
                dtype=cond_embeds.dtype
            ).unsqueeze(1)
            out_b = _lm_forward(model, embed_b, past_key_values=cache_b)
            hid_b = out_b.last_hidden_state[:, -1, :]
            cache_b = out_b.past_key_values
            prev_b = feedback_b.to(dtype=torch.float32)

    def _mean(key, rows):
        vals = [r[key] for r in rows if key in r]
        return float(sum(vals) / len(vals)) if vals else None

    summary = {
        "target_audio": target_audio,
        "frames": total,
        "seconds": round(total / _LM_AUDIO_HZ, 3),
        "cfg_strength": cfg_strength,
        "diffusion_steps": diffusion_steps,
        "stop_threshold": stop_threshold,
        "first_stop_frame_TF": first_stop_a,
        "first_stop_frame_CL": first_stop_b,
        "first_stop_sec_TF": (first_stop_a / _LM_AUDIO_HZ) if first_stop_a else None,
        "first_stop_sec_CL": (first_stop_b / _LM_AUDIO_HZ) if first_stop_b else None,
        "l2_A_gt_mean": _mean("l2_A_gt", metrics),
        "l2_B_gt_mean": _mean("l2_B_gt", metrics),
        "cos_AB_mean_first50": _mean("cos_AB", metrics[:50]),
        "cos_AB_mean_last50": _mean("cos_AB", metrics[-50:]),
        "stop_A_max": max(r["stop_A"] for r in metrics),
        "stop_B_max": _mean("stop_B", metrics[-20:]),
    }
    return {
        "latents_tf": torch.stack(lat_a, dim=0),
        "latents_gt": gt.detach().cpu(),
        "latents_cl": torch.stack(lat_b, dim=0) if run_closed_loop else None,
        "metrics": metrics,
        "summary": summary,
    }


def _plot_tf_diagnostic(result, png_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        _status(f"matplotlib unavailable ({exc}); skip diag plot.")
        return
    rows = result["metrics"]
    summary = result["summary"]
    t = [r["t"] for r in rows]
    has_b = "stop_B" in rows[0]
    rms = result.get("rms") or {}
    n_axes = 4 if rms else 3
    fig, axes = plt.subplots(n_axes, 1, figsize=(11, 3.1 * n_axes), sharex=False)

    ax = axes[0]
    ax.plot(t, [r["stop_A"] for r in rows], label="P(stop) teacher-forced", color="tab:blue")
    if has_b:
        ax.plot(t, [r["stop_B"] for r in rows], label="P(stop) closed-loop", color="tab:red", alpha=0.85)
    ax.axhline(float(summary["stop_threshold"]), ls="--", c="gray", lw=0.8, label="threshold")
    if summary["first_stop_frame_TF"]:
        ax.axvline(summary["first_stop_frame_TF"], color="tab:blue", ls=":", lw=1)
    if summary["first_stop_frame_CL"]:
        ax.axvline(summary["first_stop_frame_CL"], color="tab:red", ls=":", lw=1)
    ax.set_ylabel("P(stop)")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("Stop head: TF vs closed-loop")

    ax = axes[1]
    if has_b:
        ax.plot(t, [r["cos_AB"] for r in rows], color="tab:purple")
        ax.set_ylabel("cos(h_TF, h_CL)")
        ax.set_title("Hidden-state divergence (teacher-forced vs closed-loop)")
    else:
        ax.text(0.5, 0.5, "closed-loop branch disabled", ha="center", va="center", transform=ax.transAxes)

    ax = axes[2]
    ax.plot(t, [r["l2_A_gt"] for r in rows], label="||sample_TF - GT||", color="tab:blue")
    if has_b:
        ax.plot(t, [r["l2_B_gt"] for r in rows], label="||sample_CL - GT||", color="tab:red", alpha=0.85)
    ax.set_ylabel("latent L2")
    ax.set_xlabel("frame (12.5Hz)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_title("DiT sample vs GT latent")

    if rms:
        ax = axes[3]
        for name, color in (("gt", "black"), ("tf", "tab:blue"), ("cl", "tab:red")):
            series = rms.get(name)
            if series:
                ax.plot(series, label=name, color=color, alpha=0.85)
        ax.set_ylabel("frame RMS")
        ax.set_xlabel("frame (12.5Hz)")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title("Decoded energy (gaps here are the pauses you hear)")

    fig.suptitle(
        f"TF diagnostic | frames={summary['frames']} "
        f"stop_TF={summary['first_stop_frame_TF']} stop_CL={summary['first_stop_frame_CL']}"
    )
    fig.tight_layout()
    fig.savefig(png_path, dpi=110)
    plt.close(fig)
    _status(f"Wrote diagnostic plot: {png_path}")


def _write_tf_diagnostic_outputs(model, result, output_path):
    root, _ext = os.path.splitext(output_path)
    branches = [("gt", result["latents_gt"], f"{root}_gtrecon.wav")]
    branches.append(("tf", result["latents_tf"], f"{root}_tf.wav"))
    if result["latents_cl"] is not None:
        branches.append(("cl", result["latents_cl"], f"{root}_cl.wav"))
    silence = {}
    rms = {}
    sample_rate = int(getattr(model.wav_encoder, "sample_rate", 24000))
    for name, latents, path in branches:
        wav, sample_rate = _decode_and_write(model, latents, path)
        stats = _silence_stats(wav, sample_rate)
        rms[name] = stats.pop("rms")
        silence[name] = stats
    result["rms"] = rms
    verdict = _pause_verdict(silence)
    result["summary"]["silence"] = silence
    result["summary"]["verdict"] = verdict
    for line in verdict.splitlines():
        _status(line)
    metrics_path = f"{root}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(
            {"summary": result["summary"], "per_frame": result["metrics"]},
            handle,
            ensure_ascii=False,
            indent=2,
        )
    _status(f"Wrote diagnostic metrics: {metrics_path}")
    _plot_tf_diagnostic(result, f"{root}_diag.png")


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Closed-loop raw Hojo DiT voice-clone inference "
        "(VAE-mu -> Linear+LN -> LM -> DiT pipeline)."
    )
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Finetune checkpoint .pt or directory.")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--text2", type=str, default=None)
    parser.add_argument("--reference_audio", type=str, default=None)
    parser.add_argument("--wav1_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--records_jsonl", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument(
        "--diffusion_steps", type=int, default=10,
        help="DiT sampling steps per 12.5Hz frame.",
    )
    parser.add_argument(
        "--model_checkpoint",
        help="Guidance-Step model checkpoint. Use --diffusion_steps 1, 2, or 4.",
    )
    parser.add_argument(
        "--cfg_strength", type=float, default=1.0,
        help="DiT CFG scale; 0 disables the unconditional branch.",
    )
    parser.add_argument("--max_decode_length", type=int, default=750)
    parser.add_argument("--min_decode_length", type=int, default=1)
    parser.add_argument(
        "--feedback_ema", type=float, default=0.0,
        help="Closed-loop ablation: EMA coefficient for the feedback latent "
        "(0=off). Output latents are unaffected.",
    )
    parser.add_argument(
        "--sway_coefficient", type=float, default=0.0,
        help="DiT sway sampling coefficient; -1.0 matches Hojo default.",
    )
    parser.add_argument(
        "--n_samples", type=int, default=1,
        help="DiT samples per frame; average them for the LM feedback.",
    )
    parser.add_argument(
        "--feedback", type=str, default="first", choices=["first", "mean"],
        help="What is fed back to the LM: the first sample, or the mean of n_samples.",
    )
    parser.add_argument(
        "--tf_target_audio", type=str, default=None,
        help="Teacher-forced diagnostic mode: GT wav aligned with --text.",
    )
    parser.add_argument(
        "--tf_skip_closed_loop", action="store_true",
        help="TF diagnostic: skip the lockstep closed-loop branch (faster).",
    )
    parser.add_argument(
        "--stop_threshold", type=float, default=0.5,
        help="Stop when softmax P(stop=1) >= threshold.",
    )
    parser.add_argument(
        "--max_audio_seconds", type=float, default=None,
        help="Hard audio duration cap (also used with text-length estimate).",
    )
    # Kept for CLI compatibility with the old RVQ script; unused on raw path.
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = _parse_args()
    logging.set_verbosity(logging.INFO)
    _vae = (os.environ.get("TTS_HOJO_AUDIO_VAE") or "").strip()
    if _vae:
        os.environ.setdefault("TTS_WAV_ENCODER_CKPT", _vae)
    os.environ.setdefault("TTS_HOJO_TOKENIZER", _DEFAULT_HOJO_TOKENIZER)
    os.environ["TTS_AUDIO_TRAIN_MODE"] = "hojo"

    ckpt_path = _resolve_checkpoint_path(args.checkpoint_path)
    if ckpt_path:
        _status(f"Using checkpoint: {ckpt_path}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.model_checkpoint is None:
        tokenizer, config, model = _load_model_for_inference(ckpt_path)
        del tokenizer, config
        _apply_finetune_checkpoint(model, ckpt_path)
    else:
        raise SystemExit("Hojo-TTS-Light-V2 only supports the HF model package; use infer.py")

    _status(f"Moving model to {device}")
    model = model.to(device)
    # Keep frozen VAE / speaker encoder / DiT in fp32.
    if getattr(model, "wav_encoder", None) is not None:
        model.wav_encoder.to(dtype=torch.float32)
    if getattr(model, "speaker_encoder", None) is not None:
        model.speaker_encoder.to(dtype=torch.float32)
    if getattr(model, "audio_diffusion_head", None) is not None:
        model.audio_diffusion_head.to(dtype=torch.float32)
    model.eval()
    model.train(False)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    records = _load_records(args)
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        _status(f"Output directory: {args.output_dir}")
    _status(f"Running inference for {len(records)} record(s).")
    for idx, record in enumerate(records, 1):
        out_path = record["output_path"]
        if args.skip_existing and os.path.isfile(out_path) and os.path.getsize(out_path) > 0:
            _status(f"[{idx}/{len(records)}] skip existing {out_path}")
            continue
        started = time.time()
        _status(f"[{idx}/{len(records)}] ref={record['reference_audio']} -> {out_path}")
        target_audio = args.tf_target_audio or record.get("target_audio") or ""
        if target_audio:
            try:
                result = generate_teacher_forced_diagnostic(
                    model,
                    record["text"],
                    record["reference_audio"],
                    target_audio,
                    cfg_strength=args.cfg_strength,
                    diffusion_steps=args.diffusion_steps,
                    max_decode_length=max(int(args.max_decode_length), 1500),
                    stop_threshold=args.stop_threshold,
                    run_closed_loop=not args.tf_skip_closed_loop,
                    sway_coefficient=args.sway_coefficient,
                    n_samples=args.n_samples,
                    feedback=args.feedback,
                )
            except Exception as exc:
                _status(f"[{idx}/{len(records)}] TF diagnostic FAILED: {exc}")
                continue
            _write_tf_diagnostic_outputs(model, result, out_path)
            summary = result["summary"]
            _status(
                f"TF diag done in {time.time() - started:.1f}s: frames={summary['frames']} "
                f"stop_TF={summary['first_stop_frame_TF']} stop_CL={summary['first_stop_frame_CL']} "
                f"cosAB_first50={summary['cos_AB_mean_first50']} "
                f"cosAB_last50={summary['cos_AB_mean_last50']}"
            )
            continue
        try:
            latents, stop_reason = generate_voice_clone(
                model,
                record["text"],
                record["reference_audio"],
                cfg_strength=args.cfg_strength,
                diffusion_steps=args.diffusion_steps,
                max_decode_length=args.max_decode_length,
                min_decode_length=args.min_decode_length,
                stop_threshold=args.stop_threshold,
                max_audio_seconds=args.max_audio_seconds,
                feedback_ema=args.feedback_ema,
                sway_coefficient=args.sway_coefficient,
                n_samples=args.n_samples,
                feedback=args.feedback,
            )
        except Exception as exc:
            _status(f"[{idx}/{len(records)}] FAILED: {exc}")
            continue
        duration_sec = latents.shape[0] / _LM_AUDIO_HZ
        _status(
            f"Generated {latents.shape[0]} frames "
            f"({duration_sec:.2f}s), stop={stop_reason}"
        )
        _decode_and_write(model, latents, out_path)
        _status(f"Wrote {out_path} (VAE decode) in {time.time() - started:.1f}s")
    _status("All inference records completed.")


if __name__ == "__main__":
    main()
