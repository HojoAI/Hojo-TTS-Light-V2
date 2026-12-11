"""ONNX Runtime sessions for model DiT and streaming VAE."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

def _env_flag(name: str, *, default: str = "1") -> bool:
    """CPU onnx path enables all ORT backends by default; set NAME=0 to disable."""
    return os.environ.get(name, default) not in ("0", "false", "False", "")


def onnx_dit_enabled() -> bool:
    return _env_flag("ONNX_DIT")


def onnx_vae_enabled() -> bool:
    return _env_flag("ONNX_VAE")


def onnx_qwen_enabled() -> bool:
    return _env_flag("ONNX_QWEN")


def onnx_prefill_enabled() -> bool:
    return _env_flag("ONNX_PREFILL")


def onnx_dir() -> Path:
    """Resolve ORT graphs under the published HF package: `$HF_MODEL/onnx`."""
    hf_model = (os.environ.get("HF_MODEL") or "").strip()
    if not hf_model:
        raise FileNotFoundError(
            "HF_MODEL is unset; cannot locate ORT graphs at $HF_MODEL/onnx."
        )
    path = Path(hf_model).expanduser().resolve() / "onnx"
    if not path.is_dir():
        raise FileNotFoundError(f"ORT graph directory not found: {path}")
    return path


# Published CPU package: no 2048 graph (max KV capacity is 1024).
QWEN_CAPACITIES = (256, 512, 1024)
# Published CPU DiT ORT graph is 1-step only.
DIT_STEPS = (1,)


def available_qwen_capacities(directory: Path | None = None) -> tuple[int, ...]:
    directory = directory or onnx_dir()
    found = tuple(
        capacity for capacity in QWEN_CAPACITIES
        if (directory / f"hojo_qwen_decode_{capacity}.onnx").is_file()
    )
    if not found:
        raise FileNotFoundError(
            f"No hojo_qwen_decode_{{256,512,1024}}.onnx under {directory}"
        )
    return found


def choose_qwen_capacity(needed: int, directory: Path | None = None) -> int:
    capacities = available_qwen_capacities(directory)
    for capacity in capacities:
        if capacity >= needed:
            return capacity
    raise ValueError(
        f"Needed Qwen KV length {needed} exceeds max published capacity "
        f"{capacities[-1]} (available={list(capacities)})"
    )


# Fixed CPU ORT threading for the published path.
_ORT_INTRA_OP_THREADS = 4
_ORT_INTER_OP_THREADS = 1


def _session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = _ORT_INTRA_OP_THREADS
    opts.inter_op_num_threads = _ORT_INTER_OP_THREADS
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().contiguous().cpu().numpy()


class OnnxDitSession:
    def __init__(self, steps: int, directory: Path | None = None):
        directory = directory or onnx_dir()
        if int(steps) not in DIT_STEPS:
            raise ValueError(
                f"CPU ONNX DiT only supports steps={list(DIT_STEPS)}; got {steps}"
            )
        path = directory / f"hojo_dit_frame_cached_{steps}.onnx"
        if not path.is_file():
            raise FileNotFoundError(f"Missing DiT ONNX model: {path}")
        self.steps = steps
        self.session = _session(path)
        self.input_names = [item.name for item in self.session.get_inputs()]
        self._times = None
        self._delta = None
        self._strength = None
        self._step_condition = None
        self._modulation = None

    def load_conditions(self, times, delta, strength, step_condition, modulation):
        self._times = _numpy(times.float())
        self._delta = _numpy(delta.float())
        self._strength = _numpy(strength.float())
        self._step_condition = _numpy(step_condition.float())
        self._modulation = _numpy(modulation.float())

    def run(self, noise, hidden, previous) -> torch.Tensor:
        if self._times is None:
            raise RuntimeError("Call load_conditions() before OnnxDitSession.run()")
        feeds = {
            "noise": _numpy(noise.float()),
            "hidden": _numpy(hidden.float()),
            "previous": _numpy(previous.float()),
            "times": self._times,
            "delta": self._delta,
            "strength": self._strength,
            "step_condition": self._step_condition,
            "modulation": self._modulation,
        }
        out = self.session.run(None, feeds)[0]
        return torch.from_numpy(np.asarray(out))


class OnnxVaeSession:
    def __init__(self, directory: Path | None = None):
        directory = directory or onnx_dir()
        path = directory / "audio_vae_decode_chunk.onnx"
        meta_path = path.with_suffix(".json")
        if not path.is_file():
            raise FileNotFoundError(f"Missing VAE ONNX model: {path}")
        self.session = _session(path)
        self.meta = json.loads(meta_path.read_text()) if meta_path.is_file() else None
        self.num_states = int(self.meta["num_states"]) if self.meta else (
            len(self.session.get_inputs()) - 1)
        self.states = None

    def reset(self):
        shapes = self.meta["state_shapes"] if self.meta else None
        if shapes is None:
            raise RuntimeError("VAE ONNX metadata missing; re-export with export_vae.py")
        self.states = [np.zeros(shape, dtype=np.float32) for shape in shapes]

    def run(self, latent: torch.Tensor) -> torch.Tensor:
        if self.states is None:
            self.reset()
        feeds = {"latent": _numpy(latent.float())}
        for i, state in enumerate(self.states):
            feeds[f"state_in_{i}"] = state
        outputs = self.session.run(None, feeds)
        pcm = torch.from_numpy(np.asarray(outputs[0]))
        self.states = [np.asarray(outputs[i + 1]) for i in range(self.num_states)]
        return pcm


class OnnxQwenSession:
    """ORT Qwen decode_step with explicit KV buffers and prefix load."""

    def __init__(self, capacity: int, directory: Path | None = None):
        directory = directory or onnx_dir()
        path = directory / f"hojo_qwen_decode_{capacity}.onnx"
        meta_path = path.with_suffix(".json")
        if not path.is_file():
            raise FileNotFoundError(f"Missing Qwen ONNX model: {path}")
        self.capacity = int(capacity)
        self.session = _session(path)
        self.meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        self.num_layers = int(self.meta.get("num_layers", 7))
        self.kv_shape = list(self.meta.get(
            "kv_shape", [1, 4, self.capacity, 128]))
        self.past = None

    def reset(self):
        self.past = [
            np.zeros(self.kv_shape, dtype=np.float32)
            for _ in range(2 * self.num_layers)
        ]

    def load_prefix(self, prefix_cache):
        if self.past is None:
            self.reset()
        for i in range(self.num_layers):
            src = prefix_cache.layers[i]
            length = int(src.keys.shape[-2])
            if length > self.capacity:
                raise ValueError(
                    f"Prefix length {length} exceeds ONNX Qwen capacity {self.capacity}")
            k = np.zeros(self.kv_shape, dtype=np.float32)
            v = np.zeros(self.kv_shape, dtype=np.float32)
            k[:, :, :length] = _numpy(src.keys.float())
            v[:, :, :length] = _numpy(src.values.float())
            self.past[2 * i] = k
            self.past[2 * i + 1] = v

    def step(self, latent: torch.Tensor, position: int) -> torch.Tensor:
        if self.past is None:
            raise RuntimeError("Call load_prefix() before OnnxQwenSession.step()")
        feeds = {
            "latent": _numpy(latent.reshape(1, -1).float()),
            "position": np.asarray([int(position)], dtype=np.int64),
        }
        for i in range(self.num_layers):
            feeds[f"past_k_{i}"] = self.past[2 * i]
            feeds[f"past_v_{i}"] = self.past[2 * i + 1]
        outputs = self.session.run(None, feeds)
        hidden = torch.from_numpy(np.asarray(outputs[0]))
        self.past = [np.asarray(outputs[i + 1]) for i in range(2 * self.num_layers)]
        return hidden

    def load_past_arrays(self, past_arrays):
        """Load KV from prefill; pads dynamic-length caches into fixed capacity."""
        if len(past_arrays) != 2 * self.num_layers:
            raise ValueError(
                f"Expected {2 * self.num_layers} KV arrays, got {len(past_arrays)}")
        if self.past is None:
            self.reset()
        for i, item in enumerate(past_arrays):
            arr = np.asarray(item, dtype=np.float32)
            length = int(arr.shape[-2])
            if length > self.capacity:
                raise ValueError(
                    f"Prefix length {length} exceeds ONNX Qwen capacity {self.capacity}")
            buf = np.zeros(self.kv_shape, dtype=np.float32)
            buf[:, :, :length] = arr
            self.past[i] = buf


class OnnxQwenPrefillSession:
    """ORT Qwen prefill with dynamic sequence length (no capacity padding)."""

    def __init__(self, directory: Path | None = None):
        directory = directory or onnx_dir()
        path = directory / "hojo_qwen_prefill.onnx"
        meta_path = path.with_suffix(".json")
        if not path.is_file():
            raise FileNotFoundError(f"Missing Qwen prefill ONNX model: {path}")
        self.session = _session(path)
        self.meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        self.num_layers = int(self.meta.get("num_layers", 7))
        self.hidden_size = int(self.meta.get("hidden_size", 1024))

    def run(self, inputs_embeds: torch.Tensor):
        feeds = {"inputs_embeds": _numpy(inputs_embeds.float())}
        outputs = self.session.run(None, feeds)
        hidden = torch.from_numpy(np.asarray(outputs[0]))
        past = [np.asarray(outputs[i + 1]) for i in range(2 * self.num_layers)]
        return hidden, past

