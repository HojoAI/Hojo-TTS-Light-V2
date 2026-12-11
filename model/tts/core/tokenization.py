import os
import sys

import transformers
from absl import logging

# Allow running this file directly from tts/tts/core.
if __name__ == "__main__" and __package__ is None:
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    if project_root not in sys.path:
        sys.path.insert(0, project_root)

_HOJO_SRC_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DEFAULT_HOJO_TOKENIZER = ""  # set TTS_HOJO_TOKENIZER (HF package provides this)


def _ensure_hojo_src_on_path() -> None:
    if _HOJO_SRC_PATH not in sys.path:
        sys.path.insert(0, _HOJO_SRC_PATH)


def _resolve_tokenizer_path(model_name: str) -> str:
    env_path = os.environ.get("TTS_HOJO_TOKENIZER")
    if env_path:
        return env_path
    if model_name:
        candidate = os.path.expanduser(model_name)
        if os.path.isdir(candidate) or os.path.isfile(
            os.path.join(candidate, "tokenizer.model")
        ):
            return candidate
    return DEFAULT_HOJO_TOKENIZER


def _load_hojo_tokenizer(tokenizer_path: str, max_seq_len: int | None):
    """Load tokenizer the same way HojoProcessor does."""
    _ensure_hojo_src_on_path()
    from pathlib import Path

    from transformers import AutoTokenizer

    from model.modeling.tokenizer import HojoSentencePieceTokenizer

    root = Path(tokenizer_path).expanduser()
    if (root / "tokenizer.model").is_file():
        tokenizer = HojoSentencePieceTokenizer.from_pretrained(root)
    else:
        tokenizer = AutoTokenizer.from_pretrained(root, trust_remote_code=True)
    if max_seq_len is not None:
        tokenizer.model_max_length = int(max_seq_len)
    return tokenizer


def build_tokenizer(
    model_name: str,
    max_seq_len: int,
    codebook_size: int | None = None,
    is_lora: bool = False,
) -> transformers.PreTrainedTokenizer:
    """Load the unmodified Hojo tokenizer (no extra training tokens)."""
    del is_lora, codebook_size
    tokenizer_path = _resolve_tokenizer_path(model_name)
    logging.info("Loading Hojo tokenizer from [%s]...", tokenizer_path)
    tokenizer = _load_hojo_tokenizer(tokenizer_path, max_seq_len)
    logging.info(
        "Loaded Hojo tokenizer from [%s] with [%d] tokens "
        "(pad=%s id=%s, eos=%s id=%s, extra_special=%s).",
        tokenizer_path,
        len(tokenizer),
        tokenizer.pad_token,
        tokenizer.pad_token_id,
        tokenizer.eos_token,
        tokenizer.eos_token_id,
        list(tokenizer.additional_special_tokens),
    )
    return tokenizer


if __name__ == "__main__":
    tokenizer = build_tokenizer(DEFAULT_HOJO_TOKENIZER, 2048)
    print(len(tokenizer))
    sample_text = "大家好，welcome to our TTS demo！今天我们一起test tokenizer的编码和解码。"
    encoded_with_special = tokenizer.encode(sample_text, add_special_tokens=True)
    encoded_without_special = tokenizer.encode(sample_text, add_special_tokens=False)

    print("tokenizer.pad_token_id:", tokenizer.pad_token_id)
    print("tokenizer.eos_token_id:", tokenizer.eos_token_id)
    decoded_with_special_kept = tokenizer.decode(
        encoded_with_special, skip_special_tokens=False
    )
    decoded_with_special_skipped = tokenizer.decode(
        encoded_with_special, skip_special_tokens=True
    )

    print("原始文本:", sample_text)
    print("\n=== 编码对比 ===")
    print("add_special_tokens=True :", encoded_with_special)
    print("add_special_tokens=False:", encoded_without_special)

    print("\n=== 解码对比(基于 add_special_tokens=True 的结果) ===")
    print("skip_special_tokens=False:", decoded_with_special_kept)
    print("skip_special_tokens=True :", decoded_with_special_skipped)
