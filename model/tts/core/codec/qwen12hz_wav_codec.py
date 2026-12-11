"""Qwen3-TTS 12Hz tokenizer encoder/decoder with dual encode paths.

Supports:
1) bypass RVQ: encoder -> merged in/out projection -> decoder (continuous latent)
2) layered RVQ: encoder -> residual codebooks (num_quantizers) -> decoder
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
from safetensors.torch import load_file

# No machine-local / external repo defaults — require explicit env or path.
_DEFAULT_QWEN_TOKENIZER_REPO = ""
_DEFAULT_MODEL_ID = "Qwen/Qwen3-TTS-Tokenizer-12Hz"
_OFFICIAL_SNAPSHOT: Path | None = None

_OFFICIAL_BYPASS_KEYS = {
    "semantic_input": (
        "encoder.quantizer.semantic_residual_vector_quantizer.input_proj.weight"
    ),
    "semantic_output": (
        "encoder.quantizer.semantic_residual_vector_quantizer.output_proj.weight"
    ),
    "acoustic_input": (
        "encoder.quantizer.acoustic_residual_vector_quantizer.input_proj.weight"
    ),
    "acoustic_output": (
        "encoder.quantizer.acoustic_residual_vector_quantizer.output_proj.weight"
    ),
}
_MERGED_BYPASS_KEY = "bypass_projection.merged_projection.weight"

_VALID_MODES = ("bypass", "rvq")


def _ensure_qwen_tokenizer_repo_on_path() -> str:
    repo = (os.environ.get("TTS_QWEN_TOKENIZER_REPO") or _DEFAULT_QWEN_TOKENIZER_REPO).strip()
    if not repo:
        raise RuntimeError(
            "Qwen12Hz codec is not used by Hojo-TTS-Light-V2 inference. "
            "Set TTS_QWEN_TOKENIZER_REPO only if you intentionally vendor that stack."
        )
    if repo not in sys.path:
        sys.path.insert(0, repo)
    return repo


def _resolve_weight_file(model_name_or_path: str) -> Path:
    path = Path(model_name_or_path)
    if path.is_file():
        return path
    if path.is_dir():
        candidates = list(path.glob("*.safetensors")) + list(
            path.glob("pytorch_model*.bin")
        )
        if candidates:
            return candidates[0]
    if _OFFICIAL_SNAPSHOT is not None and _OFFICIAL_SNAPSHOT.exists():
        return _OFFICIAL_SNAPSHOT / "model.safetensors"
    raise FileNotFoundError(
        f"Cannot resolve Qwen3-TTS-Tokenizer-12Hz weights for {model_name_or_path}. "
        "Pass a local weight path; Hojo-TTS-Light-V2 does not ship this codec."
    )


class OfficialBypassProjection(nn.Module):
    """Single projection equivalent to summed semantic/acoustic RVQ projections."""

    def __init__(self, hidden_size: int = 512):
        super().__init__()
        self.merged_projection = nn.Conv1d(
            hidden_size, hidden_size, kernel_size=1, bias=False
        )

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.merged_projection(embeddings)


class Qwen12HzWavCodec(nn.Module):
    """Dual-mode Qwen 12Hz codec: continuous bypass and layered RVQ.

    - bypass: reconstructed encoder + merged RVQ projections + decoder
      (matches official continuous ablation).
    - rvq: official HF ``Qwen3TTSTokenizerV2Model.encode/decode`` so layered
      reconstruction matches ``Qwen3TTSTokenizer.encode(..., num_quantizers=K)``.
    """

    def __init__(
        self,
        model_name_or_path: str = _DEFAULT_MODEL_ID,
        sample_rate: int = 24000,
        frame_rate: float = 12.5,
        encoder_valid_num_quantizers: int = 16,
        default_mode: str = "bypass",
        default_num_quantizers: int | None = None,
        attn_implementation: str = "flash_attention_2",
        load_pretrained: bool = True,
    ):
        super().__init__()
        _ensure_qwen_tokenizer_repo_on_path()
        from qwen3_tokenizer.mimi_encoder import MimiModelEncoder
        from qwen3_tokenizer.mimi_decoder import Qwen3TTSTokenizerV2Decoder
        from qwen3_tokenizer.configuration_qwen3_tts_tokenizer_v2 import (
            Qwen3TTSTokenizerV2Config,
        )
        from qwen3_tokenizer.modeling_qwen3_tts_tokenizer_v2 import (
            Qwen3TTSTokenizerV2Model,
        )
        from transformers import AutoConfig, AutoModel

        mode = str(default_mode).lower()
        if mode not in _VALID_MODES:
            raise ValueError(
                f"default_mode must be one of {_VALID_MODES}, got {default_mode!r}"
            )

        self.sample_rate = int(sample_rate)
        self.frame_rate = float(frame_rate)
        self.hop_length = int(round(self.sample_rate / self.frame_rate))
        self.downsample_rate = self.hop_length
        self.vae_dim = 512
        self.encoder_valid_num_quantizers = int(encoder_valid_num_quantizers)
        self.default_mode = mode
        self.default_num_quantizers = (
            self.encoder_valid_num_quantizers
            if default_num_quantizers is None
            else int(default_num_quantizers)
        )
        self.model_name_or_path = model_name_or_path

        # Bypass path (reconstructed continuous encoder/decoder).
        self.encoder = MimiModelEncoder(
            sample_rate=self.sample_rate,
            frame_rate=self.frame_rate,
            upsampling_ratios=[8, 6, 5, 4],
        )
        self.decoder = Qwen3TTSTokenizerV2Decoder(
            codebook_dim=512,
            hidden_size=512,
            latent_dim=1024,
            intermediate_size=1024,
            upsample_rates=(8, 5, 4, 3),
            upsampling_ratios=(2, 2),
            decoder_dim=1536,
            attn_implementation=attn_implementation,
        )
        self.bypass_projection = OfficialBypassProjection(hidden_size=512)

        # Official HF model for layered RVQ. Load kwargs must match
        # ``Qwen3TTSTokenizer.from_pretrained(model, device_map=...)`` defaults
        # (fp32 + default attn). Forcing bf16/flash_attn changes codes vs bak script.
        AutoConfig.register("qwen3_tts_tokenizer_12hz", Qwen3TTSTokenizerV2Config)
        AutoModel.register(Qwen3TTSTokenizerV2Config, Qwen3TTSTokenizerV2Model)
        self.official_rvq = AutoModel.from_pretrained(model_name_or_path)
        self.official_rvq.eval()
        for parameter in self.official_rvq.parameters():
            parameter.requires_grad_(False)
        self.encoder_valid_num_quantizers = int(
            getattr(
                self.official_rvq,
                "encoder_valid_num_quantizers",
                self.encoder_valid_num_quantizers,
            )
        )
        self.default_num_quantizers = min(
            int(self.default_num_quantizers),
            int(self.encoder_valid_num_quantizers),
        )

        if load_pretrained:
            self.load_official_pretrained(model_name_or_path)

    @staticmethod
    def _merge_bypass_weights(state_dict, source_keys):
        missing = [key for key in source_keys.values() if key not in state_dict]
        if missing:
            raise KeyError(f"Missing bypass projection weights: {missing}")
        semantic = (
            state_dict[source_keys["semantic_output"]].squeeze(-1)
            @ state_dict[source_keys["semantic_input"]].squeeze(-1)
        )
        acoustic = (
            state_dict[source_keys["acoustic_output"]].squeeze(-1)
            @ state_dict[source_keys["acoustic_input"]].squeeze(-1)
        )
        return (semantic + acoustic).unsqueeze(-1)

    def load_official_pretrained(
        self, model_name_or_path: str = _DEFAULT_MODEL_ID, strict: bool = False
    ):
        """Load reconstructed bypass encoder/decoder (+ merged projection) weights."""
        weight_file = _resolve_weight_file(model_name_or_path)
        if weight_file.suffix == ".safetensors":
            state = load_file(str(weight_file), device="cpu")
        else:
            state = torch.load(weight_file, map_location="cpu")

        remapped = {}
        for key, value in state.items():
            # Bypass path only needs encoder/decoder backbone (no quantizer).
            if key.startswith("encoder.") and not key.startswith("encoder.quantizer."):
                remapped[key] = value
            elif key.startswith("decoder.") and not key.startswith("decoder.quantizer."):
                remapped[key] = value

        remapped[_MERGED_BYPASS_KEY] = self._merge_bypass_weights(
            state, _OFFICIAL_BYPASS_KEYS
        )
        missing, unexpected = self.load_state_dict(remapped, strict=strict)
        # official_rvq is loaded separately via from_pretrained; ignore its missing keys.
        missing = [k for k in missing if not k.startswith("official_rvq.")]
        logging.info(
            "Loaded Qwen12HzWavCodec bypass weights from [%s] "
            "(missing=%d, unexpected=%d).",
            weight_file,
            len(missing),
            len(unexpected),
        )
        return missing, unexpected

    def _code_lengths(
        self, wav: torch.Tensor, wav_lengths: torch.Tensor | None
    ) -> torch.Tensor:
        if wav_lengths is None:
            return torch.full(
                (wav.shape[0],),
                (wav.shape[-1] + self.downsample_rate - 1) // self.downsample_rate,
                dtype=torch.long,
                device=wav.device,
            )
        return torch.div(
            wav_lengths.to(wav.device) + self.downsample_rate - 1,
            self.downsample_rate,
            rounding_mode="floor",
        ).long()

    def _normalize_wav(
        self, wav: torch.Tensor, wav_lengths: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        elif wav.dim() != 3:
            raise ValueError(f"Expected wav [B, T] or [B, 1, T], got {tuple(wav.shape)}")
        if wav_lengths is not None:
            wav_lengths = wav_lengths.to(wav.device)
        return wav, wav_lengths

    def _padding_mask(
        self, wav: torch.Tensor, wav_lengths: torch.Tensor | None
    ) -> torch.Tensor:
        """Official tokenizer padding_mask: 1 = valid, 0 = pad. Shape [B, T]."""
        batch, _, samples = wav.shape
        if wav_lengths is None:
            return torch.ones(
                (batch, samples), device=wav.device, dtype=torch.long
            )
        positions = torch.arange(samples, device=wav.device)
        return (positions.unsqueeze(0) < wav_lengths.unsqueeze(1)).to(torch.long)

    def _resolve_mode(self, mode: str | None) -> str:
        resolved = self.default_mode if mode is None else str(mode).lower()
        if resolved not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        return resolved

    def _resolve_num_quantizers(self, num_quantizers: int | None) -> int:
        max_q = int(self.encoder_valid_num_quantizers)
        n_q = self.default_num_quantizers if num_quantizers is None else int(num_quantizers)
        if n_q < 1 or n_q > max_q:
            raise ValueError(f"num_quantizers must be in [1, {max_q}], got {n_q}")
        return n_q

    def encode_bypass(
        self, wav: torch.Tensor, wav_lengths: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """Continuous path: encoder + merged RVQ projections (no codebook)."""
        wav, wav_lengths = self._normalize_wav(wav, wav_lengths)
        encoded = self.encoder(wav, wav_lengths)
        code_lengths = self._code_lengths(wav, wav_lengths)
        latent = self.bypass_projection(encoded)
        return {
            "mu": latent,  # [B, 512, T], Hojo-compatible key
            "latent": latent,
            "encoded": encoded,
            "code_lengths": code_lengths,
        }

    def encode_rvq(
        self,
        wav: torch.Tensor,
        wav_lengths: torch.Tensor | None = None,
        num_quantizers: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Layered RVQ via official HF encode (matches Qwen3TTSTokenizer)."""
        from torch.nn.utils.rnn import pad_sequence

        wav, wav_lengths = self._normalize_wav(wav, wav_lengths)
        n_q = self._resolve_num_quantizers(num_quantizers)
        padding_mask = self._padding_mask(wav, wav_lengths)
        input_values = wav.squeeze(1)

        model = self.official_rvq
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        # Keep waveform in float32 like AutoFeatureExtractor; cast inside encode.
        input_values = input_values.to(device=device, dtype=torch.float32)
        padding_mask = padding_mask.to(device=device)
        input_values = input_values.to(dtype=dtype)

        enc = model.encode(
            input_values,
            padding_mask,
            return_dict=True,
            num_quantizers=n_q,
        )
        # List[[T_i, K]] -> padded [B, T, K] / [B, K, T]
        audio_codes_list = [
            code.to(device=device, dtype=torch.long) for code in enc.audio_codes
        ]
        audio_codes = pad_sequence(
            audio_codes_list, batch_first=True, padding_value=-1
        )
        codes = audio_codes.transpose(1, 2).contiguous()
        code_lengths = (audio_codes[..., 0] > -1).sum(dim=1).long()
        return {
            "codes": codes,
            "audio_codes": audio_codes,
            "encoded": None,
            "code_lengths": code_lengths,
            "num_quantizers": torch.tensor(n_q, device=device),
        }

    def encode(
        self,
        wav: torch.Tensor,
        wav_lengths: torch.Tensor | None = None,
        mode: str | None = None,
        num_quantizers: int | None = None,
    ) -> dict[str, torch.Tensor]:
        resolved = self._resolve_mode(mode)
        if resolved == "bypass":
            return self.encode_bypass(wav, wav_lengths=wav_lengths)
        return self.encode_rvq(
            wav, wav_lengths=wav_lengths, num_quantizers=num_quantizers
        )

    def decode_bypass(
        self,
        latent: torch.Tensor,
        code_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Decode continuous latent [B, 512, T] -> waveform [B, 1, T_wav]."""
        return self.decoder(latent, code_lengths)

    def decode_rvq(
        self,
        codes: torch.Tensor,
        code_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Layered RVQ decode via official HF ``chunked_decode``."""
        if codes.dim() != 3:
            raise ValueError(
                f"Expected codes [B, K, T] or [B, T, K], got {tuple(codes.shape)}"
            )
        max_q = int(self.encoder_valid_num_quantizers)
        # Prefer [B, T, K] for official decode; accept [B, K, T] too.
        if codes.shape[2] <= max_q and (
            codes.shape[1] > codes.shape[2] or codes.shape[1] > max_q
        ):
            audio_codes = codes  # [B, T, K]
        elif codes.shape[1] <= max_q:
            audio_codes = codes.transpose(1, 2).contiguous()  # [B, K, T] -> [B, T, K]
        else:
            audio_codes = codes

        model = self.official_rvq
        device = next(model.parameters()).device
        audio_codes = audio_codes.to(device=device, dtype=torch.long)

        if code_lengths is not None:
            # Re-apply -1 padding past code_lengths so official length trim matches.
            code_lengths = code_lengths.to(device=device)
            t_max = audio_codes.shape[1]
            positions = torch.arange(t_max, device=device)
            valid = positions.unsqueeze(0) < code_lengths.unsqueeze(1)
            audio_codes = audio_codes.clone()
            audio_codes[~valid] = -1

        dec = model.decode(audio_codes, return_dict=True)
        wav_list = dec.audio_values  # List[[T_i]]
        max_len = max(int(w.numel()) for w in wav_list)
        batch = len(wav_list)
        out = wav_list[0].new_zeros((batch, 1, max_len))
        for i, wave in enumerate(wav_list):
            out[i, 0, : wave.numel()] = wave
        return out

    def decode(
        self,
        x: torch.Tensor,
        code_lengths: torch.Tensor | None = None,
        mode: str | None = None,
    ) -> torch.Tensor:
        resolved = self._resolve_mode(mode)
        if resolved == "bypass":
            return self.decode_bypass(x, code_lengths=code_lengths)
        return self.decode_rvq(x, code_lengths=code_lengths)

    def forward(
        self,
        wav: torch.Tensor,
        wav_lengths: torch.Tensor | None = None,
        mode: str | None = None,
        num_quantizers: int | None = None,
    ) -> dict[str, torch.Tensor]:
        resolved = self._resolve_mode(mode)
        if resolved == "bypass":
            encoded = self.encode_bypass(wav, wav_lengths=wav_lengths)
            recon = self.decode_bypass(
                encoded["latent"], code_lengths=encoded["code_lengths"]
            )
            return {
                "gen_wav": recon,
                "latent": encoded["latent"],
                "mu": encoded["mu"],
                "codes": None,
                "code_lengths": encoded["code_lengths"],
            }

        encoded = self.encode_rvq(
            wav, wav_lengths=wav_lengths, num_quantizers=num_quantizers
        )
        recon = self.decode_rvq(
            encoded["codes"], code_lengths=encoded["code_lengths"]
        )
        return {
            "gen_wav": recon,
            "latent": None,
            "mu": None,
            "codes": encoded["codes"],
            "audio_codes": encoded["audio_codes"],
            "code_lengths": encoded["code_lengths"],
            "num_quantizers": encoded["num_quantizers"],
        }


class QwenWavEncoderModule(nn.Module):
    """Encoder-facing adapter: ``encoder(wav) -> {mu|codes, ...}``.

    Holds a non-registered reference to the shared codec to avoid duplicate params.
    """

    def __init__(self, codec: Qwen12HzWavCodec):
        super().__init__()
        object.__setattr__(self, "_codec", codec)

    def forward(
        self,
        wav: torch.Tensor,
        wav_lengths: torch.Tensor | None = None,
        mode: str | None = None,
        num_quantizers: int | None = None,
    ) -> dict[str, torch.Tensor]:
        return self._codec.encode(
            wav,
            wav_lengths=wav_lengths,
            mode=mode,
            num_quantizers=num_quantizers,
        )


class QwenWavDecoderModule(nn.Module):
    """Decoder-facing adapter: ``decoder(mu|codes) -> wav``."""

    def __init__(self, codec: Qwen12HzWavCodec):
        super().__init__()
        object.__setattr__(self, "_codec", codec)

    def forward(
        self,
        x: torch.Tensor,
        code_lengths: torch.Tensor | None = None,
        mode: str | None = None,
    ) -> torch.Tensor:
        return self._codec.decode(x, code_lengths=code_lengths, mode=mode)


def build_qwen12hz_wav_encoder_dict(
    model_name_or_path: str | None = None,
    default_mode: str | None = None,
    default_num_quantizers: int | None = None,
) -> nn.ModuleDict:
    """Build ModuleDict compatible with ``model.wav_encoder['encoder'|'decoder']``."""
    ckpt = model_name_or_path or os.environ.get(
        "TTS_WAV_ENCODER_CKPT", _DEFAULT_MODEL_ID
    )
    mode = default_mode or os.environ.get("TTS_WAV_ENCODER_MODE", "bypass")
    n_q_env = os.environ.get("TTS_WAV_NUM_QUANTIZERS")
    if default_num_quantizers is None and n_q_env:
        default_num_quantizers = int(n_q_env)

    codec = Qwen12HzWavCodec(
        model_name_or_path=ckpt,
        default_mode=mode,
        default_num_quantizers=default_num_quantizers,
        load_pretrained=True,
    )
    # Register codec once; encoder/decoder adapters share it without re-registering.
    wav_encoder = nn.ModuleDict({"codec": codec})
    wav_encoder["encoder"] = QwenWavEncoderModule(codec)
    wav_encoder["decoder"] = QwenWavDecoderModule(codec)
    wav_encoder.sample_rate = int(codec.sample_rate)
    wav_encoder.hop_length = int(codec.hop_length)
    wav_encoder.vae_dim = int(codec.vae_dim)
    wav_encoder.frame_rate = float(codec.frame_rate)
    wav_encoder.default_mode = codec.default_mode
    wav_encoder.default_num_quantizers = int(codec.default_num_quantizers)
    wav_encoder.encoder_valid_num_quantizers = int(
        codec.encoder_valid_num_quantizers
    )
    return wav_encoder
