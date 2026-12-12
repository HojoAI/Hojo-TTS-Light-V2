<div align="center">

# Hojo-TTS-Light V2

**Lightweight streaming text-to-speech with zero-shot voice cloning in English and Mandarin.**

[Hugging Face](https://huggingface.co/HojoAI/Hojo-TTS-Light) · [Try it](#try-it) · [Benchmarks](#benchmarks) · [GitHub Issues](https://github.com/HojoAI/Hojo-TTS-Light/issues)

</div>

| Mean first-audio latency¹ | Real-time factor¹ | Seed-EN WER | Seed-ZH CER |
| :---: | :---: | :---: | :---: |
| **11.9 ms** | **0.032** | **1.85%** | **1.19%** |

¹ Results from the technical report's streaming benchmark. Latency and throughput depend on hardware, runtime, and input.

Hojo-TTS-Light V2 generates **24 kHz streaming audio** from text, a reference recording, and its transcript. It can synthesize new speech in the reference speaker's voice without per-speaker fine-tuning. The compact model is designed for applications where the time to first audio matters, such as voice agents and interactive speech interfaces.

- **Fast first audio.** V2 had the lowest mean and P95 first-audio latency among the systems compared in the report's efficiency benchmark.
- **Clear speech with strong voice similarity.** V2 had the lowest WER or CER on all four test sets among the reported voice-cloning systems. Its speaker similarity ranked second on all four.
- **Compact, streaming architecture.** An **86.5M-parameter language model** generates speech frame by frame at **12.5 Hz** with a **70.5M-parameter diffusion head**. Together, they account for **157M parameters**. The acoustic codec and speaker encoder are separate components.

## Try it

<!-- Release edit: Add the tested V2 setup and inference commands here. Link directly to the 12.5 Hz checkpoint and, if available, the official demo or approved audio samples near the top. -->

1. Select the **12.5 Hz Hojo-TTS-Light V2** checkpoint on [Hugging Face](https://huggingface.co/HojoAI/Hojo-TTS-Light).
2. Prepare a reference recording you have permission to use and its matching transcript.
3. Pass the recording, transcript, and new text to the V2 inference code. Enable streaming to evaluate how quickly the first audio chunk arrives.

Try a short sentence containing a time or a number, which makes the output easy to check by ear.

| Language | Example target text |
| --- | --- |
| English | The next train leaves at 7:45 from platform two. |
| Mandarin | 下一班列车将在七点四十五分从二号站台出发。 |

Testing V2 in a voice pipeline? Share your hardware, runtime, first-audio latency, and real-time factor in [GitHub Issues](https://github.com/HojoAI/Hojo-TTS-Light/issues).

## Benchmarks

### Zero-shot voice cloning

| Test set | Error rate ↓ | Speaker similarity ↑ |
| --- | ---: | ---: |
| LibriSpeech-PC | 1.96% WER | 0.724 |
| Seed-EN | 1.85% WER | 0.711 |
| Seed-ZH | 1.19% CER | 0.754 |
| Seed-Hard | 14.67% CER | 0.722 |

WER is word error rate and CER is character error rate. Speaker similarity is the cosine similarity between embeddings of ground-truth and synthesized speech. See Table 3 of the *Hojo-TTS-Light V2 Technical Report* for the comparison and evaluation setup.

### Streaming efficiency

| Mean first audio ↓ | Median ↓ | P95 ↓ | Real-time factor ↓ |
| ---: | ---: | ---: | ---: |
| 11.9 ms | 11.8 ms | 12.3 ms | 0.032 |

Real-time factor is synthesis time divided by generated audio duration. Results are from Table 5 of the technical report.

## Architecture and training

A causal language model conditions a flow-matching Diffusion Transformer on the text, reference audio, and speaker embedding. A frozen acoustic codec decodes the resulting continuous VAE latents into 24 kHz audio. The continuous representation gives the generative head room to model fine acoustic detail.

**Stop-Aware RL** trains the model to stop at the right point. It targets extra words or characters at the end of an utterance, missing final text, and excess audio duration. After supervised fine-tuning, this stage reduced Seed-EN WER from **2.25% to 1.85%** and Seed-ZH CER from **1.65% to 1.19%**.

**Few-step distillation** gives developers a way to trade off sampling cost and voice similarity. In the report, a one-step student achieved **1.86% WER** on Seed-EN and **1.13% CER** on Seed-ZH, with lower speaker similarity than the 10-step teacher. See the [Hugging Face model card](https://huggingface.co/HojoAI/Hojo-TTS-Light) for the full breakdown.

## Limitations

V2 focuses on English and Mandarin. Very long sentences and utterances with large shifts in prosody can be challenging. Use reference recordings with the speaker's permission and disclose synthesized speech where listeners could mistake it for a real recording.

## Technical report

*Hojo-TTS-Light V2 Technical Report.*

<!-- Release edit: Add the public report URL and citation after public author details are confirmed. Confirm license coverage for this V2 code and its model weights and add the applicable license link(s). -->
