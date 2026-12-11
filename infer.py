"""Streaming CLI for the optimized HF Guidance-Step model (single utterance)."""

import argparse
import json
import os
import time
from contextlib import closing
from pathlib import Path

import soundfile as sf
import torch
from absl import logging

import utils.infer_qwtts_rvq as offline
import utils.infer_qwtts_stream as baseline
from model.chunk_timing import ChunkTimer, print_chunks, print_stage_summary, summarize_stages
from utils.metrics import distribution, print_stream_table, summarize_requests
from model.engine import StreamingEngine


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hf_model",
        required=True,
        help="Exported HF model package dir (cuda/llm + cuda/dit).",
    )
    parser.add_argument("--text", required=True)
    parser.add_argument("--reference_audio", required=True)
    parser.add_argument("--output_path", required=True)
    parser.add_argument("--diffusion_steps", type=int, default=1, choices=(1, 2, 4))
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
    # load_model / metrics still read these names (HF dir doubles as both).
    args.model_checkpoint = args.hf_model
    args.checkpoint_path = args.hf_model
    # Guidance-Step model always samples with outer CFG/sway off (distilled guidance is baked in).
    args.cfg_strength = 0.0
    args.sway_coefficient = 0.0
    return args


def prepare_model(model):
    model.cuda().eval()
    # Qwen path bf16; acoustic modules fp32.
    model.to(dtype=torch.bfloat16)
    for module in (model.wav_encoder, model.speaker_encoder, model.audio_diffusion_head):
        module.float()
    return model


def load_model(args):
    from model.hf_load import load_model_from_hf

    hf_dir = Path(args.hf_model).expanduser().resolve()
    if not hf_dir.is_dir():
        raise FileNotFoundError(f"HF model directory not found: {hf_dir}")
    model = load_model_from_hf(hf_dir, args, torch.device("cuda"))
    return prepare_model(model)


def warm_up(engine, record, options, *, perf_log=False):
    started = time.perf_counter()
    with torch.random.fork_rng(devices=[engine.device]):
        for _ in engine.generate_stream(record["text"], record["reference_audio"], **options):
            pass
        torch.cuda.synchronize(engine.device)
    if perf_log:
        offline._status(
            f"Warm-up complete in {time.perf_counter() - started:.3f}s. Starting measured requests."
        )


def verify(model, record, options, chunks, metrics, cpu_rng, cuda_rng):
    # Replay the original offline path for the loaded model with the same RNG, then restore
    # the production sequence so verification does not perturb later records.
    with torch.inference_mode(), torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.set_rng_state(cpu_rng)
        torch.cuda.set_rng_state(cuda_rng)
        latents, reason = offline.generate_voice_clone(
            model, record["text"], record["reference_audio"], **options)
        if len(latents) != metrics["frames"] or reason != metrics["stop_reason"]:
            raise AssertionError((len(latents), reason, metrics))
        with baseline._vae_fp32():
            full = offline._decode_latents(model, latents).reshape(1, -1).cpu()
        stream = torch.cat(chunks, dim=-1)
        torch.testing.assert_close(stream, full, rtol=1e-4, atol=2e-5)
        metrics["offline_decoder_max_abs_error"] = (stream - full).abs().max().item()


def main():
    args = parse_args()
    record = {
        "text": args.text,
        "reference_audio": args.reference_audio,
        "output_path": args.output_path,
    }
    logging.set_verbosity(logging.INFO)
    model = load_model(args)
    sampling = dict(
        diffusion_steps=args.diffusion_steps,
        cfg_strength=args.cfg_strength,
        sway_coefficient=args.sway_coefficient,
    )
    start = time.perf_counter()
    dit_mode = "cached"
    qwen_decode = "graph"
    engine = StreamingEngine(model, dit_mode=dit_mode, **sampling)
    setup_seconds = time.perf_counter() - start
    if args.perf_log:
        offline._status(
            f"sampler graph ready in {setup_seconds:.3f}s ({args.diffusion_steps} steps)"
        )
        offline._status(f"Qwen decode mode: {qwen_decode}")
        offline._status(f"DiT mode: {dit_mode}")
    torch.manual_seed(args.seed)
    options = {key: getattr(args, key) for key in (
        "stop_threshold", "max_audio_seconds", "max_decode_length", "min_decode_length",
        "feedback_ema", "feedback", "n_samples")}
    gaps_ms, chunk_rtfs = [], []
    output = Path(record["output_path"])
    warm_up(engine, record, {**options, "qwen_decode": qwen_decode}, perf_log=args.perf_log)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.stem + ".partial.wav")
    metrics = {
        "output_path": str(output),
        "seed": args.seed,
        "sampler_setup_seconds": setup_seconds,
        "qwen_decode": qwen_decode,
        "dit_mode": dit_mode,
        "model_checkpoint": args.model_checkpoint,
        "diffusion_steps": args.diffusion_steps,
        "distilled_guidance": engine.sampler.guidance,
        "qwen_dtype": str(next(model.lm.parameters()).dtype),
    }
    chunks = []
    if args.verify_offline_decode:
        cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    timer = ChunkTimer(engine.device) if args.perf_log else None
    chunk_wall_ms = []
    stream = engine.generate_stream(
        record["text"], record["reference_audio"],
        metrics=metrics, chunk_timer=timer, qwen_decode=qwen_decode, **options)
    with closing(stream), sf.SoundFile(str(partial), mode="w", samplerate=24000,
                                       channels=1, subtype="PCM_16") as f:
        previous_arrival = None
        for chunk in stream:
            if args.perf_log:
                arrival = time.perf_counter()
                if previous_arrival is not None:
                    gap = arrival - previous_arrival
                    gaps_ms.append(gap * 1000)
                    chunk_rtfs.append(gap / (chunk.waveform.shape[-1] / chunk.sample_rate))
                    chunk_wall_ms.append(gap * 1000)
                else:
                    # First-PCM wall excludes registration (amortized separately).
                    chunk_wall_ms.append(metrics["first_pcm_seconds"] * 1000)
                previous_arrival = arrival
            f.write(chunk.waveform.squeeze(0).numpy())
            f.flush()
            if args.verify_offline_decode:
                chunks.append(chunk.waveform)
    if args.verify_offline_decode:
        verify(model, record, {**options, **sampling}, chunks, metrics, cpu_rng, cuda_rng)
    os.replace(partial, output)
    metrics["audio_seconds"] = metrics["frames"] * 0.08
    # First PCM / utterance RTF keep synthesis-only clocks (registration is amortized).
    metrics["latency_ms"] = metrics["synthesis_seconds"] * 1000
    metrics["rtf"] = metrics["synthesis_seconds"] / metrics["audio_seconds"]
    if not args.perf_log:
        return
    offline._status("STREAM_COMPLETE " + json.dumps(metrics, ensure_ascii=False))
    metrics["chunk_timings_ms"] = timer.resolve(chunk_wall_ms)
    print_chunks(output, metrics["chunk_timings_ms"])
    completed = [metrics]
    summary = {
        **summarize_requests(completed),
        "chunk_intervals": len(gaps_ms),
        **distribution(gaps_ms, "gap", "_ms"),
        **distribution(chunk_rtfs, "chunk_rtf"),
    }
    regs_ms = [metrics["registration_seconds"] * 1000]
    summary.update(distribution(regs_ms, "registration", "_ms"))
    offline._status("STREAM_SUMMARY " + json.dumps(summary))
    print_stream_table(summary)
    print(
        f"{'Registration (ms)':<25} {len(regs_ms):>8} "
        f"{summary['registration_mean_ms']:12.2f} "
        f"{summary['registration_p50_ms']:12.2f} "
        f"{summary['registration_p95_ms']:12.2f}",
        flush=True,
    )
    print_stage_summary(summarize_stages(completed))


if __name__ == "__main__":
    main()
