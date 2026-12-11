"""Utterance-level streaming latency and real-time factor summaries."""

import numpy as np


def distribution(values, name, unit=""):
    if len(values):
        mean = float(np.mean(values))
        p50, p95 = map(float, np.percentile(values, [50, 95]))
    else:
        mean = p50 = p95 = None
    return {f"{name}_mean{unit}": mean, f"{name}_p50{unit}": p50, f"{name}_p95{unit}": p95}


def summarize_requests(rows):
    seconds = np.array([r["synthesis_seconds"] for r in rows], dtype=float)
    audio = np.array([r["audio_seconds"] for r in rows], dtype=float)
    first_ms = [r["first_pcm_seconds"] * 1000 for r in rows]
    return {
        "requests": len(rows),
        **distribution(seconds * 1000, "latency", "_ms"),
        **distribution(seconds / audio, "rtf"),
        **distribution(first_ms, "first", "_ms"),
        "weighted_rtf": float(seconds.sum() / audio.sum()) if len(rows) else None,
        "audio_seconds": float(audio.sum()),
    }


def print_stream_table(summary):
    rows = [
        ("Utterance latency (ms)", "latency", "_ms", summary["requests"], 2),
        ("Utterance RTF", "rtf", "", summary["requests"], 4),
        ("First PCM latency (ms)", "first", "_ms", summary["requests"], 2),
        ("Inter-chunk latency (ms)", "gap", "_ms", summary["chunk_intervals"], 2),
        ("Inter-chunk RTF", "chunk_rtf", "", summary["chunk_intervals"], 4),
    ]
    lines = [f"{'Metric':<25} {'Samples':>8} {'Mean':>12} {'P50':>12} {'P95':>12}"]
    for label, field, unit, count, precision in rows:
        values = [summary[f"{field}_{stat}{unit}"] for stat in ("mean", "p50", "p95")]
        cells = ["-" if value is None else f"{value:.{precision}f}" for value in values]
        lines.append(f"{label:<25} {count:>8} " + " ".join(f"{cell:>12}" for cell in cells))
    print("\n".join(lines), flush=True)
