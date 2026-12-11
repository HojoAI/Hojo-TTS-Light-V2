"""Per-chunk wall-clock timings for the CPU streaming model."""

from contextlib import contextmanager
import time

from utils.metrics import distribution


STAGES = {
    "ref_vae": "Ref VAE",
    "ecapa": "ECAPA",
    "qwen_prefill": "Qwen prefill",
    "qwen_decode": "Qwen decode",
    "stop_head": "Stop head",
    "dit": "DiT",
    "vae_decode": "VAE decode",
}


class ChunkTimer:
    def __init__(self, device=None):
        del device  # Kept for API parity with GPU ChunkTimer.
        self.events = []

    @contextmanager
    def stage(self, chunk, name):
        start = time.perf_counter()
        yield
        self.events.append((chunk, name, (time.perf_counter() - start) * 1000))

    def resolve(self, wall_ms):
        rows = [{"chunk": i, "wall": ms} for i, ms in enumerate(wall_ms, 1)]
        for chunk, name, elapsed_ms in self.events:
            rows[chunk - 1][name] = elapsed_ms
        return rows


class TimedReferenceEncoders:
    """Time the original prefix builder's two encoder calls without changing the model."""

    def __init__(self, model, timer):
        self.model = model
        self.timer = timer

    def __getattr__(self, name):
        return getattr(self.model, name)

    def _encode_wav_batch(self, wav, lengths):
        with self.timer.stage(1, "ref_vae"):
            return self.model._encode_wav_batch(wav, lengths)

    def _encode_speaker_embeddings(self, wav, lengths):
        with self.timer.stage(1, "ecapa"):
            return self.model._encode_speaker_embeddings(wav, lengths)


def print_chunks(path, rows):
    columns = {"wall": "Wall", **STAGES}
    lines = [f"Chunk timings (ms)  {path}",
             f"{'Chunk':>5} " + " ".join(f"{label:>12}" for label in columns.values())]
    for row in rows:
        cells = [f"{row[key]:.3f}" if key in row else "-" for key in columns]
        lines.append(f"{row['chunk']:5} " + " ".join(f"{cell:>12}" for cell in cells))
    print("\n".join(lines), flush=True)


def summarize_stages(requests):
    summary = {}
    for stage in STAGES:
        values = [row[stage] for request in requests for row in request["chunk_timings_ms"]
                  if stage in row]
        summary[stage] = {"samples": len(values), **distribution(values, "time", "_ms")}
    return summary


def print_stage_summary(summary):
    lines = [f"{'Chunk stage (ms)':<25} {'Samples':>8} {'Mean':>12} {'P50':>12} {'P95':>12}"]
    for name, label in STAGES.items():
        stats = summary[name]
        cells = [f"{stats[key]:.3f}" if stats[key] is not None else "-"
                 for key in ("time_mean_ms", "time_p50_ms", "time_p95_ms")]
        lines.append(f"{label:<25} {stats['samples']:>8} " + " ".join(f"{cell:>12}" for cell in cells))
    print("\n".join(lines), flush=True)
