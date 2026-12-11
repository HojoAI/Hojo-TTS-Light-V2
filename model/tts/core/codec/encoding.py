import abc
import os 
import sys
import torch
import torch.nn as nn
from collections import OrderedDict
from model.tts.core.codec import encoder, encoder_soprano

def load_checkpoint(path: str):
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location="cpu")
    return ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

def split_state_dict(state_dict):
    codec_sd = OrderedDict()
    gen_sd = OrderedDict()
    fc_post_sd = OrderedDict()
    fc_prior_sd = OrderedDict()

    for key, value in state_dict.items():
        if key.startswith("CodecEnc."):
            codec_sd[key[len("CodecEnc.") :]] = value
        elif key.startswith("generator."):
            gen_sd[key[len("generator.") :]] = value
        elif key.startswith("fc_post_a."):
            fc_post_sd[key[len("fc_post_a.") :]] = value
        elif key.startswith("fc_prior."):
            fc_prior_sd[key[len("fc_prior.") :]] = value

    return codec_sd, gen_sd, fc_post_sd, fc_prior_sd

def _ensure_xcodec_imports(xcodec_repo_path: str) -> None:
    raise RuntimeError(
        "X-Codec soprano is not vendored in Hojo-TTS-Light-V2 "
        f"(refused external repo path: {xcodec_repo_path!r}). "
        "This release only supports the raw AudioVAE inference path."
    )


class AudioEncoderInterface(metaclass=abc.ABCMeta):
    """Abstract interface class for audio encoders."""

    @abc.abstractmethod
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """Encodes a waveform into a sequence of tokens."""
        raise NotImplementedError("Subclasses must implement this encode method.")

    @property
    @abc.abstractmethod
    def sample_rate(self) -> int:
        """Returns the input sample rate of the audio decoder."""
        raise NotImplementedError("Subclasses must implement this property.")

    @property
    @abc.abstractmethod
    def token_rate(self) -> int:
        """Returns the output token rate of the audio encoder."""
        raise NotImplementedError("Subclasses must implement this property.")


class AudioEncoder(AudioEncoderInterface):
    """Audio encoder class."""

    def __init__(
        self,
        model_path: str,
        device: torch.device,
        encoder_backend: str = "legacy",
        xcodec_repo_path: str | None = None,
        xcodec_fsq_preset: str = "legacy",
        xcodec_fsq_levels: tuple[int, ...] | None = None,
    ):
        super().__init__()

        self._device = device
        if encoder_backend == "xcodec_soprano":
            _ensure_xcodec_imports(xcodec_repo_path or "")
        elif encoder_backend == "legacy":
            self._encoder = encoder.Encoder(model_path=model_path)
        else:
            raise ValueError(
                f"Unknown encoder_backend: {encoder_backend!r} "
                "(expected 'legacy'; 'xcodec_soprano' is not vendored)"
            )
        self._encoder.to(self._device)
        self._encoder.eval()



    @torch.no_grad()
    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        """Encodes a waveform into a sequence of tokens."""
        
        wav = wav.to(self._device)
        # print(f"wav shape: {wav.shape}")

        # if wav.dim() == 2:
        #     wav = wav.unsqueeze(1)
        # elif wav.dim() == 3:
        #     wav = wav
        # else:
        #     raise ValueError(f"Unexpected wavs shape for XCodec: {tuple(wavs.shape)}")

        wav_emb = self._encoder(wav) # [B, T, 1024]
        wav_emb = wav_emb.transpose(1, 2)  # [B, 1024, T]
        wav_emb = self.fc_prior(wav_emb.transpose(1, 2)).transpose(1, 2)  # [B, 2048, T]

        _, wav_code, _ = self._decoder(wav_emb, vq=True)
        # print(f"wav_code shape: {wav_code.shape}")
        # exit()
        return wav_code.cpu()

    @property
    def sample_rate(self) -> int:
        """Returns the input sample rate of the audio encoder."""
        return self.sr

    @property
    def token_rate(self) -> int:
        """Returns the output token rate of the audio encoder."""
        return self.tr


class CachingAudioEncoder:
    """Encodes audios and caches the results."""

    def __init__(self, model_path: str, device: torch.device):
        super().__init__()

        self._encoder = create(model_path=model_path, device=device)
        self._prompt_encoding_cache = {}

    @torch.no_grad()
    def encode(self, prompt_id: str, prompt_wav: torch.Tensor) -> list[int]:
        if prompt_id in self._prompt_encoding_cache:
            return self._prompt_encoding_cache[prompt_id]

        codes = self._encoder.encode(prompt_wav).cpu().tolist()
        self._prompt_encoding_cache[prompt_id] = codes
        return codes


def create(
    model_path: str,
    device: torch.device | str | None = "cpu",
    *,
    encoder_backend: str = "legacy",
    xcodec_repo_path: str | None = None,
    xcodec_fsq_preset: str = "legacy",
    xcodec_fsq_levels: tuple[int, ...] | None = None,
) -> AudioEncoderInterface:
    """Create audio encoder from checkpoint."""

    if isinstance(device, str):
        device = torch.device(device)
    return AudioEncoder(
        model_path,
        device=device,
        encoder_backend=encoder_backend,
        xcodec_repo_path=xcodec_repo_path,
        xcodec_fsq_preset=xcodec_fsq_preset,
        xcodec_fsq_levels=xcodec_fsq_levels,
    )
