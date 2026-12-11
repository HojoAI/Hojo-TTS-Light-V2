"""Per-chunk timings on the CUDA stream, resolved after synthesis."""

from contextlib import contextmanager

import torch

from utils.metrics import distribution


# Each AR chunk yields 80 ms of audio at 12.5 Hz latent rate.
CHUNK_AUDIO_MS = 80.0

# Registration is timed separately (not part of first-PCM / synthesis wall).
REGISTRATION_CHUNK = 0

STAGES = {
    "ref_vae": "Ref VAE",
    "ecapa": "ECAPA",
    "qwen_prefill": "Qwen prefill",
    "qwen_decode": "Qwen decode",
    "stop_head": "Stop head",
    "dit": "DiT",
    "vae_decode": "VAE decode",
    "pcm_d2h": "PCM D2H",
}

# Stages timed once per utterance (registration / prefix); others are per chunk.
ONCE_PER_UTTERANCE = frozenset({"ref_vae", "ecapa", "qwen_prefill"})
REGISTRATION_STAGES = frozenset({"ref_vae", "ecapa"})


class ChunkTimer:
    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device)
        self.events = []

    @contextmanager
    def stage(self, chunk, name):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(self.stream)
        yield
        end.record(self.stream)
        self.events.append((chunk, name, start, end))

    def resolve(self, wall_ms):
        """Map CUDA events onto rows.

        ``wall_ms[i]`` is wall time for synthesis chunk ``i+1``.
        Registration stages (chunk 0) go on a separate leading row and are not
        mixed into first-PCM wall.
        """
        rows = [{"chunk": i, "wall": ms} for i, ms in enumerate(wall_ms, 1)]
        registration = {"chunk": REGISTRATION_CHUNK, "wall": None}
        if self.events:
            self.events[-1][3].synchronize()
        for chunk, name, start, end in self.events:
            elapsed = start.elapsed_time(end)
            if chunk == REGISTRATION_CHUNK or name in REGISTRATION_STAGES:
                registration[name] = elapsed
            else:
                rows[chunk - 1][name] = elapsed
        if any(key in registration for key in REGISTRATION_STAGES):
            registration["wall"] = sum(
                registration[key] for key in REGISTRATION_STAGES if key in registration
            )
            return [registration, *rows]
        return rows


class TimedReferenceEncoders:
    """Time the original prefix builder's two encoder calls without changing the model."""

    def __init__(self, model, timer):
        self.model = model
        self.timer = timer

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _encode_wav_batch(self, wav, lengths):
        with self.timer.stage(REGISTRATION_CHUNK, "ref_vae"):
            return self.model._encode_wav_batch(wav, lengths)

    def _encode_speaker_embeddings(self, wav, lengths):
        with self.timer.stage(REGISTRATION_CHUNK, "ecapa"):
            return self.model._encode_speaker_embeddings(wav, lengths)


def print_chunks(path, rows):
    columns = {"wall": "Wall", **STAGES}
    lines = [f"Chunk timings (ms)  {path}",
             f"{'Chunk':>5} " + " ".join(f"{label:>12}" for label in columns.values())]
    for row in rows:
        label = "reg" if row.get("chunk") == REGISTRATION_CHUNK else str(row["chunk"])
        cells = []
        for key in columns:
            if key not in row or row[key] is None:
                cells.append("-")
            else:
                cells.append(f"{row[key]:.3f}")
        lines.append(f"{label:>5} " + " ".join(f"{cell:>12}" for cell in cells))
    print("\n".join(lines), flush=True)


def summarize_stages(requests, audio_seconds=None):
    """Aggregate CUDA stage timings; RTF = total_stage_seconds / audio_seconds."""
    if audio_seconds is None:
        audio_seconds = sum(float(r.get("audio_seconds", 0.0)) for r in requests)
    summary = {"audio_seconds": float(audio_seconds or 0.0)}
    for stage in STAGES:
        values = [row[stage] for request in requests for row in request.get("chunk_timings_ms", ())
                  if stage in row]
        stats = {"samples": len(values), **distribution(values, "time", "_ms")}
        total_ms = float(sum(values)) if values else 0.0
        stats["time_total_ms"] = total_ms
        if values and audio_seconds and audio_seconds > 0:
            # Contribution of this module to overall RTF (wall GPU time / audio).
            stats["rtf"] = (total_ms / 1000.0) / float(audio_seconds)
            if stage not in ONCE_PER_UTTERANCE and stats["time_mean_ms"] is not None:
                # Per-chunk RTF: mean stage ms / 80 ms audio per chunk.
                stats["chunk_rtf"] = float(stats["time_mean_ms"]) / CHUNK_AUDIO_MS
            else:
                stats["chunk_rtf"] = None
        else:
            stats["rtf"] = None
            stats["chunk_rtf"] = None
        summary[stage] = stats
    return summary


def print_stage_summary(summary):
    lines = [
        f"{'Module':<25} {'Samples':>8} {'Mean(ms)':>12} {'P50(ms)':>12} "
        f"{'P95(ms)':>12} {'RTF':>10} {'chunkRTF':>10}"
    ]
    for name, label in STAGES.items():
        stats = summary[name]
        cells = []
        for key, fmt in (
            ("time_mean_ms", "{:.3f}"),
            ("time_p50_ms", "{:.3f}"),
            ("time_p95_ms", "{:.3f}"),
            ("rtf", "{:.4f}"),
            ("chunk_rtf", "{:.4f}"),
        ):
            value = stats.get(key)
            cells.append("-" if value is None else fmt.format(value))
        lines.append(
            f"{label:<25} {stats['samples']:>8} " + " ".join(f"{cell:>12}" for cell in cells[:3])
            + " " + " ".join(f"{cell:>10}" for cell in cells[3:])
        )
    audio = summary.get("audio_seconds")
    if audio:
        lines.append(f"(RTF = module_gpu_seconds / {audio:.2f}s audio; "
                     f"chunkRTF = mean_ms / {CHUNK_AUDIO_MS:.0f}ms per chunk)")
    print("\n".join(lines), flush=True)
