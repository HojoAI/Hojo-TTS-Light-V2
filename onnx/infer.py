"""CPU streaming CLI (ONNX Runtime hot path). Single utterance.

Loads the published Hugging Face package for weights, then accelerates
DiT / VAE / Qwen with ORT graphs from ``$HF_MODEL/onnx``.
"""

import os
import sys
from pathlib import Path

# Allow `cd onnx && python infer.py` without exporting PYTHONPATH.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
_ONNX = Path(__file__).resolve().parent
if str(_ONNX) not in sys.path:
    sys.path.insert(0, str(_ONNX))

# CPU thread defaults (must be set before numpy / torch / ORT init).
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("ORT_INTRA_OP_THREADS", os.environ["OMP_NUM_THREADS"])
os.environ.setdefault("ORT_INTER_OP_THREADS", "1")

import argparse
import json
import time
from contextlib import closing

import soundfile as sf
import torch
from absl import logging

import utils.infer_qwtts_rvq as offline
import utils.infer_qwtts_stream as baseline
from cpu.chunk_timing import ChunkTimer, print_chunks, print_stage_summary, summarize_stages
from cpu.engine import StreamingEngine
from cpu.sessions.runtime import (
    onnx_dir,
    onnx_dit_enabled,
    onnx_prefill_enabled,
    onnx_qwen_enabled,
    onnx_vae_enabled,
)
from model.hf_load import load_model_from_hf
from utils.metrics import distribution, print_stream_table, summarize_requests


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hf_model",
        required=True,
        help="Published HF package root (cuda/llm + cuda/dit + tokenizer + audio_vae).",
    )
    parser.add_argument("--text", required=True)
    parser.add_argument("--reference_audio", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument(
        "--diffusion_steps",
        type=int,
        default=1,
        choices=(1,),
        help="CPU ONNX package ships 1-step DiT only.",
    )
    parser.add_argument("--stop_threshold", type=float, default=0.3)
    parser.add_argument("--max_audio_seconds", type=float, default=300)
    parser.add_argument("--max_decode_length", type=int, default=750)
    parser.add_argument("--min_decode_length", type=int, default=1)
    parser.add_argument("--n_samples", type=int, default=1)
    parser.add_argument("--feedback", choices=["first", "mean"], default="first")
    parser.add_argument("--feedback_ema", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify_offline_decode", action="store_true")
    parser.add_argument(
        "--perf_log",
        action="store_true",
        help="Print latency / RTF / chunk timing tables (default: off).",
    )
    args = parser.parse_args(argv)
    args.model_checkpoint = args.hf_model
    args.checkpoint_path = args.hf_model
    args.cfg_strength = 0.0
    args.sway_coefficient = 0.0
    return args


def warm_up(engine, record, options, *, perf_log=False):
    started = time.perf_counter()
    with torch.random.fork_rng():
        for _ in engine.generate_stream(record["text"], record["reference_audio"], **options):
            pass
    if perf_log:
        offline._status(
            f"Warm-up complete in {time.perf_counter() - started:.3f}s. Starting measured requests."
        )


def verify(model, record, options, chunks, metrics, cpu_rng):
    with torch.inference_mode(), torch.random.fork_rng():
        torch.set_rng_state(cpu_rng)
        latents, reason = offline.generate_voice_clone(
            model, record["text"], record["reference_audio"], **options)
        if len(latents) != metrics["frames"] or reason != metrics["stop_reason"]:
            raise AssertionError((len(latents), reason, metrics))
        with baseline._vae_fp32():
            full = offline._decode_latents(model, latents).reshape(1, -1).cpu()
        stream = torch.cat(chunks, dim=-1)
        onnx_active = any(
            (
                onnx_dit_enabled(),
                onnx_vae_enabled(),
                onnx_qwen_enabled(),
                onnx_prefill_enabled(),
            )
        )
        atol, rtol = (2e-2, 1e-2) if onnx_active else (2e-5, 1e-4)
        torch.testing.assert_close(stream, full, rtol=rtol, atol=atol)
        metrics["offline_decoder_max_abs_error"] = (stream - full).abs().max().item()


def main():
    args = parse_args()
    record = {
        "text": args.text,
        "reference_audio": args.reference_audio,
        "output_path": args.output_path,
    }
    logging.set_verbosity(logging.INFO)
    hf_model = Path(args.hf_model).expanduser().resolve()
    if not hf_model.is_dir():
        raise FileNotFoundError(f"HF model directory not found: {hf_model}")
    os.environ["HF_MODEL"] = str(hf_model)
    ort_dir = onnx_dir()
    model = load_model_from_hf(hf_model, args, torch.device("cpu"))
    model.to(device=torch.device("cpu"), dtype=torch.float32).eval()
    sampling = dict(
        diffusion_steps=args.diffusion_steps,
        cfg_strength=0.0,
        sway_coefficient=0.0,
    )
    start = time.perf_counter()
    dit_mode = "cached"
    qwen_decode = "static"
    engine = StreamingEngine(model, dit_mode=dit_mode, **sampling)
    setup_seconds = time.perf_counter() - start
    if args.perf_log:
        offline._status(f"CPU sampler ready in {setup_seconds:.3f}s ({args.diffusion_steps} steps)")
        offline._status(f"Qwen decode mode: {qwen_decode}")
        offline._status(f"DiT mode: {dit_mode}")
        offline._status(
            "ONNX backends: "
            f"dit={int(onnx_dit_enabled())} "
            f"vae={int(onnx_vae_enabled())} "
            f"qwen={int(onnx_qwen_enabled())} "
            f"prefill={int(onnx_prefill_enabled())} "
            f"dir={ort_dir}"
        )
    options = dict(
        stop_threshold=args.stop_threshold,
        max_audio_seconds=args.max_audio_seconds,
        max_decode_length=args.max_decode_length,
        min_decode_length=args.min_decode_length,
        n_samples=args.n_samples,
        feedback=args.feedback,
        feedback_ema=args.feedback_ema,
    )
    warm_up(engine, record, {**options, "qwen_decode": qwen_decode}, perf_log=args.perf_log)
    output = Path(record["output_path"])
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "output_path": str(output),
        "seed": args.seed,
        "sampler_setup_seconds": setup_seconds,
        "qwen_decode": qwen_decode,
        "dit_mode": dit_mode,
        "hf_model": str(args.hf_model),
        "diffusion_steps": args.diffusion_steps,
        "distilled_guidance": float(
            model.audio_diffusion_head.sample.keywords.get("distilled_cfg_strength", 0.0)
        ),
        "qwen_dtype": str(next(model.lm.parameters()).dtype),
        "onnx_dir": str(ort_dir),
    }
    timer = ChunkTimer() if args.perf_log else None
    options = {**options, "qwen_decode": qwen_decode}
    cpu_rng = torch.get_rng_state()
    chunks = []
    chunk_wall_ms = []
    with closing(sf.SoundFile(
        output, mode="w", samplerate=24000, channels=1, subtype="PCM_16",
    )) as wav, torch.inference_mode(), torch.random.fork_rng():
        torch.set_rng_state(cpu_rng)
        started = None
        for chunk in engine.generate_stream(
            record["text"], record["reference_audio"],
            seed=args.seed, metrics=metrics, chunk_timer=timer, **options,
        ):
            if args.perf_log:
                now = time.perf_counter()
                if started is None:
                    started = now
                    chunk_wall_ms.append(metrics["first_pcm_seconds"] * 1000)
                else:
                    chunk_wall_ms.append((now - started) * 1000)
                    started = now
            waveform = chunk.waveform.detach()
            wav.write(waveform.reshape(-1).cpu().numpy())
            if args.verify_offline_decode:
                chunks.append(waveform)
    metrics["audio_seconds"] = metrics["frames"] * 0.08
    metrics["latency_ms"] = metrics["synthesis_seconds"] * 1000
    metrics["rtf"] = metrics["synthesis_seconds"] / metrics["audio_seconds"]
    if args.verify_offline_decode:
        verify(model, record, options, chunks, metrics, cpu_rng)
    if not args.perf_log:
        return
    offline._status("STREAM_COMPLETE " + json.dumps(metrics, ensure_ascii=False))
    metrics["chunk_timings_ms"] = timer.resolve(chunk_wall_ms)
    print_chunks(output, metrics["chunk_timings_ms"])
    gaps = chunk_wall_ms[1:]
    summary = {
        **summarize_requests([metrics]),
        **distribution(gaps, "gap", "_ms"),
        **distribution([g / 80.0 for g in gaps], "chunk_rtf"),
        "chunk_intervals": len(gaps),
        **distribution([metrics["registration_seconds"] * 1000], "registration", "_ms"),
    }
    offline._status("STREAM_SUMMARY " + json.dumps(summary, ensure_ascii=False))
    print_stream_table(summary)
    if summary.get("registration_mean_ms") is not None:
        print(
            f"{'Registration (ms)':<25} {summary['requests']:>8} "
            f"{summary['registration_mean_ms']:12.2f} "
            f"{summary['registration_p50_ms']:12.2f} "
            f"{summary['registration_p95_ms']:12.2f}",
            flush=True,
        )
    print_stage_summary(summarize_stages([metrics]))


if __name__ == "__main__":
    main()
