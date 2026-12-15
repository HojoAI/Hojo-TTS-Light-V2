<div align="center">

# Hojo-TTS-Light V2

**Lightweight streaming TTS model with zero-shot voice cloning.**

[Paper](https://arxiv.org/pdf/2612.20795) · [Hugging Face](https://huggingface.co/HojoAI/Hojo-TTS-Light) · [Try it](#try-it) · [Benchmarks](#benchmarks) · [GitHub Issues](https://github.com/HojoAI/Hojo-TTS-Light/issues)

</div>

Hojo-TTS-Light V2 supports real-time, streaming speech synthesis in a reference speaker’s voice. It takes target text and a reference recording as inputs. The compact model is designed for applications where the time to first audio matters, such as voice agents and interactive speech interfaces.

- **Fast first audio** V2 reaches **11.9 ms** mean first-audio latency and **0.032** real-time factor in the report's efficiency benchmark, with the lowest mean and P95 first-audio latency among the systems compared.
- **Clear speech with strong speaker similarity** V2 achieves **1.85% WER** on Seed-EN and **1.19% CER** on Seed-ZH. It performs the best intelligibility and ranks second in speaker similarity across all four testing-sets among the lightweight voice-cloning systems.
- **Compact, streaming architecture** An **86.5M-parameter language model** causally generates speech frames at **12.5 Hz** with a **70.5M-parameter diffusion head**. Together, they account for **157M parameters**. The acoustic codec and speaker encoder are separate components.

## Try it

<!-- Release edit: Add the tested V2 setup and inference commands here. Link directly to the 12.5 Hz checkpoint and, if available, the official demo or approved audio samples near the top. -->

1. Select the **12.5 Hz Hojo-TTS-Light V2** checkpoint on [Hugging Face](https://huggingface.co/HojoAI/Hojo-TTS-Light).
2. Prepare a reference recording.
3. Pass the recording and the target text to the V2 inference code. Enable streaming to evaluate how quickly the first audio chunk arrives.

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

### Deployment efficiency

<table align="center">
  <thead>
    <tr>
      <th scope="col" align="center">Device</th>
      <th scope="col" align="center">Mean first-audio latency ↓</th>
      <th scope="col" align="center">P50 ↓</th>
      <th scope="col" align="center">P95 ↓</th>
      <th scope="col" align="center">RTF ↓</th>
    </tr>
  </thead>
  <tbody>
    <tr><td align="center"><strong>RTX 4090</strong></td><td align="center"><strong>11.9 ms</strong></td><td align="center"><strong>11.8 ms</strong></td><td align="center"><strong>12.3 ms</strong></td><td align="center"><strong>0.032</strong></td></tr>
    <tr><td align="center"><strong>Intel Xeon</strong></td><td align="center"><strong>105.1 ms</strong></td><td align="center"><strong>102.6ms</strong></td><td align="center"><strong>126.5ms</strong></td><td align="center"><strong>0.71</strong></td></tr>
  </tbody>
</table>

## Architecture and training

A causal language model conditions a DiT on the text, reference audio, and speaker embedding. A frozen acoustic codec decodes the continuous VAE latents into a waveform. The continuous representation gives the generative head room to model fine acoustic detail.

**Stop-Aware RL** trains the model to stop at the right point. It targets extra words or characters at the end of an utterance, missing final text, and extra audio duration. After Stop-aware RL, Seed-EN WER reduces from **2.25% to 1.85%** and Seed-ZH CER from **1.65% to 1.19%**.

**Few-step distillation** gives developers a way to trade off sampling cost and speech quality. A one-step student model achieves **1.86% WER** on Seed-EN and **1.13% CER** on Seed-ZH, with lower speaker similarity than the 10-step teacher model. See the [Hugging Face model card](https://huggingface.co/HojoAI/Hojo-TTS-Light) for the full breakdown.

## Limitations

V2 focuses on English and Mandarin. Very long sentences and utterances with large shifts in prosody can be challenging. Use reference recordings with the speaker's permission and disclose synthesized speech where listeners could mistake it for a real recording.

## Technical report

[Hojo-TTS-Light V2 Technical Report (arXiv PDF)](https://arxiv.org/pdf/2612.20795)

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

## Demo

> Prompt samples are drawn from the seed-tts test set, and the synthesized results are shown below.

https://github.com/user-attachments/assets/d6bdd8f6-3112-4ceb-85c7-eaa875f43ab9


## Citation
TODO

## Acknowledgements
1. Our codec base is mainly borrowed from [X-Codec-2.0](https://github.com/zhenye234/X-Codec-2.0).
2. Our TTS implementation is mainly borrowed from [CuteTTS](https://github.com/OPPO-Mente-Lab/CuteTTS).
Special thanks to all authors of the works mentioned above.

## License
TODO

## Prohibited use
Use of our model must comply with all applicable laws and regulations and must not result in, involve, or facilitate any illegal, harmful, deceptive, fraudulent, or unauthorized activity. Prohibited uses include, without limitation, voice impersonation or cloning without explicit and lawful consent; misinformation, disinformation, or deception (including fake news, fraudulent calls, or presenting generated content as genuine recordings of real people or events); and the generation of unlawful, harmful, libelous, abusive, harassing, discriminatory, hateful, or privacy-invasive content. We disclaim all liability for any non-compliant use.
