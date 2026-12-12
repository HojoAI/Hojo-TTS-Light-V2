<div align="center">

# Hojo-TTS-Light V2

**Lightweight streaming text-to-speech model with zero-shot voice cloning.**

[Hugging Face](https://huggingface.co/HojoAI/Hojo-TTS-Light) · [Try it](#try-it) · [Benchmarks](#benchmarks) · [GitHub Issues](https://github.com/HojoAI/Hojo-TTS-Light/issues)

</div>

Hojo-TTS-Light V2 streams synthesized speech in the voice of a reference speaker. It takes target text, a reference recording, and its transcript, with no per-speaker fine-tuning required. The compact model is designed for applications where the time to first audio matters, such as voice agents and interactive speech interfaces.

- **Fast first audio.** V2 reached **11.9 ms** mean first-audio latency and **0.032** real-time factor in the report's efficiency benchmark, with the lowest mean and P95 first-audio latency among the systems compared.
- **Clear speech with strong voice similarity.** V2 achieved **1.85% WER** on Seed-EN and **1.19% CER** on Seed-ZH. It had the lowest error rate and ranked second in speaker similarity across all four test sets among the reported voice-cloning systems.
- **Compact, streaming architecture.** An **86.5M-parameter language model** generates speech frame by frame at **12.5 Hz** with a **70.5M-parameter diffusion head**. Together, they account for **157M parameters**. The acoustic codec and speaker encoder are separate components.

## Try it

<!-- Release edit: Add the tested V2 setup and inference commands here. Link directly to the 12.5 Hz checkpoint and, if available, the official demo or approved audio samples near the top. -->

1. Select the **12.5 Hz Hojo-TTS-Light V2** checkpoint on [Hugging Face](https://huggingface.co/HojoAI/Hojo-TTS-Light).
2. Prepare a reference recording you have permission to use and its matching transcript.
3. Pass the recording, transcript, and new text to the V2 inference code. Enable streaming to evaluate how quickly the first audio chunk arrives.

Try a short sentence containing a time or a number, which makes the output easy to check by ear.

<table align="center">
  <thead>
    <tr>
      <th scope="col">Language</th>
      <th scope="col">Example target text</th>
    </tr>
  </thead>
  <tbody>
    <tr><th scope="row">English</th><td>The next train leaves at 7:45 from platform two.</td></tr>
    <tr><th scope="row">Mandarin</th><td>下一班列车将在七点四十五分从二号站台出发。</td></tr>
  </tbody>
</table>

Testing V2 in a voice pipeline? Share your hardware, runtime, first-audio latency, and real-time factor in [GitHub Issues](https://github.com/HojoAI/Hojo-TTS-Light/issues).

## Benchmarks

### Intelligibility and speaker similarity

<table align="center">
  <thead>
    <tr>
      <th scope="col">Test set</th>
      <th scope="col" align="center">WER ↓</th>
      <th scope="col" align="center">CER ↓</th>
      <th scope="col" align="center">SIM ↑</th>
    </tr>
  </thead>
  <tbody>
    <tr><th scope="row">LibriSpeech-PC</th><td align="center">1.96%</td><td align="center">–</td><td align="center">0.724</td></tr>
    <tr><th scope="row">Seed-EN</th><td align="center">1.85%</td><td align="center">–</td><td align="center">0.711</td></tr>
    <tr><th scope="row">Seed-ZH</th><td align="center">–</td><td align="center">1.19%</td><td align="center">0.754</td></tr>
    <tr><th scope="row">Seed-Hard</th><td align="center">–</td><td align="center">14.67%</td><td align="center">0.722</td></tr>
  </tbody>
</table>

WER is word error rate and CER is character error rate. Speaker similarity (SIM) is the cosine similarity between embeddings of ground-truth and synthesized speech. See Table 3 of the *Hojo-TTS-Light V2 Technical Report* for the comparison and evaluation setup.

### Deployment efficiency

<table align="center">
  <thead>
    <tr>
      <th scope="col" align="center">Mean first-audio latency ↓</th>
      <th scope="col" align="center">P50 ↓</th>
      <th scope="col" align="center">P95 ↓</th>
      <th scope="col" align="center">RTF ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center"><strong>11.9 ms</strong></td><td align="center"><strong>11.8 ms</strong></td><td align="center"><strong>12.3 ms</strong></td><td align="center"><strong>0.032</strong></td></tr>
  </tbody>
</table>

Real-time factor (RTF) is synthesis time divided by generated audio duration. Results are from Table 5 of the technical report. Latency and throughput depend on hardware, runtime, and input.

## Architecture and training

A causal language model conditions a flow-matching Diffusion Transformer on the text, reference audio, and speaker embedding. A frozen acoustic codec decodes the resulting continuous VAE latents into a waveform. The continuous representation gives the generative head room to model fine acoustic detail.

**Stop-Aware RL** trains the model to stop at the right point. It targets extra words or characters at the end of an utterance, missing final text, and excess audio duration. After supervised fine-tuning, this stage reduced Seed-EN WER from **2.25% to 1.85%** and Seed-ZH CER from **1.65% to 1.19%**.

**Few-step distillation** gives developers a way to trade off sampling cost and voice similarity. In the report, a one-step student achieved **1.86% WER** on Seed-EN and **1.13% CER** on Seed-ZH, with lower speaker similarity than the 10-step teacher. See the [Hugging Face model card](https://huggingface.co/HojoAI/Hojo-TTS-Light) for the full breakdown.

## Limitations

V2 focuses on English and Mandarin. Very long sentences and utterances with large shifts in prosody can be challenging. Use reference recordings with the speaker's permission and disclose synthesized speech where listeners could mistake it for a real recording.

## Technical report

*Hojo-TTS-Light V2 Technical Report.*

<!-- Release edit: Add the public report URL and citation after public author details are confirmed. Confirm license coverage for this V2 code and its model weights and add the applicable license link(s). -->
    <tr><th scope="row">Seed-EN</th><td align="center">1.85%</td><td align="center">–</td><td align="center">0.711</td></tr>
    <tr><th scope="row">Seed-ZH</th><td align="center">–</td><td align="center">1.19%</td><td align="center">0.754</td></tr>
    <tr><th scope="row">Seed-Hard</th><td align="center">–</td><td align="center">14.67%</td><td align="center">0.722</td></tr>
  </tbody>
</table>

WER is word error rate and CER is character error rate. Speaker similarity (SIM) is the cosine similarity between embeddings of ground-truth and synthesized speech. See Table 3 of the *Hojo-TTS-Light V2 Technical Report* for the comparison and evaluation setup.

### Deployment efficiency

<table align="center">
  <thead>
    <tr>
      <th scope="col" align="center">Mean first-audio latency ↓</th>
      <th scope="col" align="center">P50 ↓</th>
      <th scope="col" align="center">P95 ↓</th>
      <th scope="col" align="center">RTF ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center"><strong>11.9 ms</strong></td><td align="center"><strong>11.8 ms</strong></td><td align="center"><strong>12.3 ms</strong></td><td align="center"><strong>0.032</strong></td></tr>
  </tbody>
</table>

Real-time factor (RTF) is synthesis time divided by generated audio duration. Results are from Table 5 of the technical report. Latency and throughput depend on hardware, runtime, and input.

## Architecture and training

A causal language model conditions a flow-matching Diffusion Transformer on the text, reference audio, and speaker embedding. A frozen acoustic codec decodes the resulting continuous VAE latents into 24 kHz audio. The continuous representation gives the generative head room to model fine acoustic detail.

**Stop-Aware RL** trains the model to stop at the right point. It targets extra words or characters at the end of an utterance, missing final text, and excess audio duration. After supervised fine-tuning, this stage reduced Seed-EN WER from **2.25% to 1.85%** and Seed-ZH CER from **1.65% to 1.19%**.

**Few-step distillation** gives developers a way to trade off sampling cost and voice similarity. In the report, a one-step student achieved **1.86% WER** on Seed-EN and **1.13% CER** on Seed-ZH, with lower speaker similarity than the 10-step teacher. See the [Hugging Face model card](https://huggingface.co/HojoAI/Hojo-TTS-Light) for the full breakdown.

## Limitations

V2 focuses on English and Mandarin. Very long sentences and utterances with large shifts in prosody can be challenging. Use reference recordings with the speaker's permission and disclose synthesized speech where listeners could mistake it for a real recording.

## Technical report

*Hojo-TTS-Light V2 Technical Report.*

<!-- Release edit: Add the public report URL and citation after public author details are confirmed. Confirm license coverage for this V2 code and its model weights and add the applicable license link(s). -->


## Environment Setup

Refer to [`requirements.txt`](./requirements.txt) to build the environment.

## Download Model

```bash
bash download_model_from_hf.sh
```

## Inference

### Using CUDA

```bash
python infer.py \
  --hf_model "${MODEL_PATH:-./exported}" \
  --diffusion_steps "${DIFFUSION_STEPS:-1}" \
  --text "Lions hunt their prey with sprints, whereas wolves take advantage of their stamina." \
  --reference_audio "${REFERENCE_AUDIO:-ref.wav}" \
  --output_path "${OUTPUT_AUDIO:-output.wav}"
```

### Using CPU

```bash
cd onnx

python infer.py \
  --hf_model "${MODEL_PATH:-./exported}" \
  --diffusion_steps "${DIFFUSION_STEPS:-1}" \
  --text "Lions hunt their prey with sprints, whereas wolves take advantage of their stamina." \
  --reference_audio "${REFERENCE_AUDIO:-ref.wav}" \
  --output_path "${OUTPUT_AUDIO:-output.wav}"
```
