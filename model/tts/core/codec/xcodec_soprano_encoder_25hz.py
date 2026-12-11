"""Codec stack matching X-Codec soprano (CodecEncoder + fc_prior + pool + FSQ).

Expects a PyTorch Lightning checkpoint with keys ``CodecEnc.*``, ``fc_prior.*``,
``generator.quantizer.*``.

The only structural difference between the default soprano checkpoint and
``X-Codec-2.0-dev-soprano_sm_25hz_24k_sm_codebook`` is the ``ResidualFSQ`` levels
(see ``fsq_levels`` / :func:`resolve_xcodec_fsq_levels`).
"""

from __future__ import annotations

import collections
import os
import sys
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import vector_quantize_pytorch as vq
from absl import logging

from model.tts.core import constants

# ResidualFSQ ``levels`` in ``vq/codec_decoder_vocos.py`` (default soprano).
FSQ_LEVELS_LEGACY: tuple[int, ...] = (4, 4, 4, 4, 4, 4, 4, 4)
# ``X-Codec-2.0-dev-soprano_sm_25hz_24k_sm_codebook`` variant (smaller codebook).
FSQ_LEVELS_SM_CODEBOOK: tuple[int, ...] = (8, 8, 5, 5, 5)


@dataclass(frozen=True)
class XCodecSopranoEncoderConfig:
    """Defaults aligned with ``config/model/default.yaml`` in soprano_sm_25hz_24k."""

    ngf: int = 32
    up_ratios: tuple[int, ...] = (2, 2, 4, 4, 5)
    dilations: tuple[int, ...] = (1, 3, 9)
    hidden_dim: int = 1024
    depth: int = 1
    heads: int = 16
    pos_meb_dim: int = 64
    vq_dim: int = 2048
    fsq_levels: tuple[int, ...] = FSQ_LEVELS_SM_CODEBOOK #FSQ_LEVELS_LEGACY


def resolve_xcodec_fsq_levels(
    *,
    preset: str = "legacy",
    levels: tuple[int, ...] | None = None,
) -> tuple[int, ...]:
    """Resolve FSQ ``levels`` from an explicit tuple or a named preset."""

    if levels is not None:
        return levels
    if preset == "sm_codebook":
        return FSQ_LEVELS_SM_CODEBOOK
    if preset == "legacy":
        return FSQ_LEVELS_LEGACY
    raise ValueError(
        f"Unknown xcodec FSQ preset {preset!r} (expected 'legacy' or 'sm_codebook')"
    )


def _ensure_xcodec_imports(xcodec_repo_path: str) -> None:
    raise RuntimeError(
        "X-Codec soprano is not vendored in Hojo-TTS-Light-V2 "
        f"(refused external repo path: {xcodec_repo_path!r})."
    )


class XCodecSopranoEncoder(nn.Module):
    """Encoder + projection + FSQ, as in ``lightning_module.py`` inference path."""

    def __init__(
        self,
        model_path: str,
        xcodec_repo_path: str,
        config: XCodecSopranoEncoderConfig | None = None,
    ):
        super().__init__()
        self.sample_rate = constants.CODEC_SAMPLE_RATE
        # ~25 discrete codes per second of 16 kHz audio (see module docstring).
        self.token_rate = 25
        self._xcodec_repo_path = os.path.abspath(xcodec_repo_path)
        self._config = config or XCodecSopranoEncoderConfig()

        _ensure_xcodec_imports(self._xcodec_repo_path)
        from vq.codec_encoder import CodecEncoder  # noqa: WPS433 — runtime import after sys.path

        c = self._config
        self.codec_enc = CodecEncoder(
            ngf=c.ngf,
            up_ratios=list(c.up_ratios),
            dilations=c.dilations,
            hidden_dim=c.hidden_dim,
            depth=c.depth,
            heads=c.heads,
            pos_meb_dim=c.pos_meb_dim,
        )
        self.fc_prior = nn.Linear(c.hidden_dim, c.vq_dim)
        self.avg_pooler = nn.AvgPool1d(2, stride=2)
        self.quantizer = vq.ResidualFSQ(
            dim=c.vq_dim,
            levels=list(c.fsq_levels),
            num_quantizers=1,
        )
        self.load_from_checkpoint(model_path)

    def load_from_checkpoint(self, checkpoint_path: str) -> None:
        logging.info("Loading X-Codec soprano encoder checkpoint from %s", checkpoint_path)
        ckpt: dict[str, Any] = torch.load(
            checkpoint_path, map_location="cpu", weights_only=False
        )
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]

        enc_sd: dict[str, torch.Tensor] = collections.OrderedDict()
        fc_sd: dict[str, torch.Tensor] = collections.OrderedDict()
        quant_sd: dict[str, torch.Tensor] = collections.OrderedDict()

        for key, value in ckpt.items():
            if key.startswith("CodecEnc."):
                enc_sd[key[len("CodecEnc.") :]] = value
            elif key.startswith("fc_prior."):
                fc_sd[key[len("fc_prior.") :]] = value
            elif key.startswith("generator.quantizer."):
                quant_sd[key[len("generator.quantizer.") :]] = value

        if not enc_sd:
            raise ValueError(
                "Checkpoint has no CodecEnc.* keys; use a Lightning ckpt from "
                "X-Codec-2.0-dev-soprano_sm_25hz_24k or adjust key prefixes."
            )
        self.codec_enc.load_state_dict(enc_sd, strict=True)
        self.fc_prior.load_state_dict(fc_sd, strict=True)
        self.quantizer.load_state_dict(quant_sd, strict=True)

    def forward(self, wavs: torch.Tensor, feats: torch.Tensor | None = None) -> torch.Tensor:
        del feats  # Same as reference ``inference.py``: semantic branch not used for indices.
        # `data_vectorizer.py` loads wav as shape [B, 1, T] (see `load_wav(..., keepdim=True)`),
        # while other call sites may pass [B, T]. Normalize to [B, 1, T].
        if wavs.dim() == 2:
            wav_in = wavs.unsqueeze(1)
        elif wavs.dim() == 3:
            wav_in = wavs
        else:
            raise ValueError(f"Unexpected wavs shape for XCodec: {tuple(wavs.shape)}")

        vq_emb = self.codec_enc(wav_in)
        vq_emb = vq_emb.transpose(1, 2)
        vq_emb = self.fc_prior(vq_emb.transpose(1, 2)).transpose(1, 2)
        vq_emb = self.avg_pooler(vq_emb)
        # Match ``CodecDecoderVocos.forward(..., vq=True)`` permutes.
        x = vq_emb.permute(0, 2, 1)
        _, q = self.quantizer(x)
        q = q.permute(0, 2, 1)
        return q

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """Encode a single waveform [T] or [1, T] to discrete codes (1D indices)."""
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        device = next(self.parameters()).device
        audio = wav.to(device)
        pad_unit = 320
        audio = torch.nn.functional.pad(
            audio, (0, pad_unit - (audio.shape[1] % pad_unit))
        )
        min_len = 640
        if audio.shape[1] < min_len:
            audio = torch.nn.functional.pad(audio, (0, min_len - audio.shape[1]))
        return self.forward(audio, None).squeeze()
