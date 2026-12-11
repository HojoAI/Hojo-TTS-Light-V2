"""Load the exported split HF model package into the OnlineWavTts accel path."""

from __future__ import annotations

import json
import math
import os
import tempfile
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


# Published HF package keeps Torch weights under ``cuda/`` (ORT graphs stay in ``onnx/``).
_CUDA = "cuda"


def _llm_path(root: Path) -> Path:
    return root / _CUDA / "llm" / "model.safetensors"


def _dit_path(root: Path) -> Path:
    return root / _CUDA / "dit" / "model.safetensors"


def _online_adapters_path(root: Path) -> Path:
    return root / _CUDA / "llm" / "online_adapters.safetensors"


def is_hf_model_dir(path: str | Path) -> bool:
    root = Path(path)
    return (
        (root / "config.json").is_file()
        and _llm_path(root).is_file()
        and _dit_path(root).is_file()
        and _online_adapters_path(root).is_file()
        and (root / _CUDA / "audio_vae" / "model.safetensors").is_file()
    )


def merge_online_tts_weights(hf_dir: Path, dest: Path) -> Path:
    """Merge split llm + dit + online adapters into one safetensors for modeling.py."""
    state = {}
    state.update(load_file(str(_llm_path(hf_dir))))
    state.update(load_file(str(_dit_path(hf_dir))))
    state.update(load_file(str(_online_adapters_path(hf_dir))))
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, str(dest))
    return dest


def configure_hf_env(hf_dir: Path, *, online_tts_ckpt: Path) -> dict:
    """Point modeling.py env vars at the HF package (merged online ckpt for this process)."""
    hf_dir = hf_dir.resolve()
    updates = {
        "TTS_AUDIO_TRAIN_MODE": "hojo",
        "TTS_HOJO_CONFIG": str(hf_dir / "config.json"),
        "TTS_HOJO_TTS_CKPT": str(online_tts_ckpt),
        "TTS_HOJO_TOKENIZER": str(hf_dir / "tokenizer"),
        "TTS_HOJO_AUDIO_VAE": str(hf_dir / _CUDA / "audio_vae"),
        "TTS_WAV_ENCODER_CKPT": str(hf_dir / _CUDA / "audio_vae"),
        "TTS_HOJO_SPEAKER_DIR": str(hf_dir / _CUDA / "speaker_encoder"),
        "TTS_LM_INIT": "hojo",
        "TTS_LM_NUM_LAYERS": "7",
        "TTS_LM_INTERMEDIATE_SIZE": "1536",
        "TTS_LM_NUM_KV_HEADS": "4",
    }
    stats = hf_dir / _CUDA / "audio_vae" / "latent_stats.json"
    if stats.is_file():
        updates["TTS_SPEECH_LATENT_STATS"] = str(stats)
    os.environ.update(updates)
    return updates


def load_model_from_hf(hf_dir: str | Path, args, device: torch.device):
    """Construct OnlineWavTts from split HF export and bind distilled guidance."""
    if args.diffusion_steps not in (1, 2, 4):
        raise ValueError("Model inference requires --diffusion_steps 1, 2, or 4")

    hf_dir = Path(hf_dir).expanduser().resolve()
    if not hf_dir.is_dir():
        raise FileNotFoundError(f"HF model directory not found: {hf_dir}")
    if not is_hf_model_dir(hf_dir):
        raise FileNotFoundError(
            f"Incomplete HF model package at {hf_dir} "
            "(need config.json, tokenizer/, cuda/llm, cuda/dit, "
            "cuda/llm/online_adapters.safetensors, cuda/audio_vae)."
        )

    config = json.loads((hf_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("variant") != "distill":
        raise ValueError(f"Expected distill model package at {hf_dir}")
    defaults = config.get("inference_defaults") or {}
    guidance = float(defaults.get("cfg_strength", 2.0))

    import utils.infer_qwtts_rvq as offline
    from model.modeling.sampling import set_sampler_compile_mode

    # modeling.py still reads one TTS_HOJO_TTS_CKPT; merge only into a process temp file.
    tmp = tempfile.NamedTemporaryFile(prefix="hojo_online_", suffix=".safetensors", delete=False)
    tmp_path = Path(tmp.name)
    tmp.close()
    try:
        merge_online_tts_weights(hf_dir, tmp_path)
        configure_hf_env(hf_dir, online_tts_ckpt=tmp_path)
        set_sampler_compile_mode("eager")
        _, _, model = offline._load_model_for_inference(None)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass

    head = model.audio_diffusion_head
    if not (
        head.step_size_embedding_enabled and head.cfg_strength_embedding_enabled
    ):
        raise ValueError(
            "HF dit weights did not enable step/cfg embeddings; check config.json"
        )
    if not math.isfinite(guidance) or not 0.0 <= guidance <= float(head.cfg_strength_max):
        raise ValueError(f"Invalid distilled guidance in config: {guidance}")
    head.sample = partial(head.sample, distilled_cfg_strength=guidance)
    head.eval().requires_grad_(False)

    args.cfg_strength = 0.0
    args.sway_coefficient = 0.0
    offline._status(
        f"Loaded Hojo Guidance-Step model (split llm/dit): dir={hf_dir}, "
        f"guidance={guidance}, inference steps={args.diffusion_steps}"
    )
    return model.to(device)
