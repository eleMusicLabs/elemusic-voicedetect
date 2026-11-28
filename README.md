# elemusic-voicedetect-v1: Compact Vocal & Speech Bleed Detector for Music Mixes (Apache-2.0)

[![CI](https://github.com/eleMusicLabs/elemusic-voicedetect/actions/workflows/ci.yml/badge.svg)](https://github.com/eleMusicLabs/elemusic-voicedetect/actions/workflows/ci.yml)
[![GitHub Repo](https://img.shields.io/badge/GitHub-eleMusicLabs%2Felemusic--voicedetect-181717?style=flat-square)](https://github.com/eleMusicLabs/elemusic-voicedetect)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging_Face-elemusic--voicedetect--v1_(6.38_MiB)-f59e0b?style=flat-square)](https://huggingface.co/elemusic/elemusic-voicedetect-v1)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-16a34a?style=flat-square)](LICENSE)
[![Browser MIDI Studio](https://img.shields.io/badge/Free_MIDI_Studio-elemusic.studio-2563eb?style=flat-square)](https://elemusic.studio)

**`elemusic-voicedetect-v1`** (`ElemusicVoiceDetectV1`) is a compact (`1.66M` parameters, `6.38 MiB` FP32 `safetensors`), **AudioSet-free** 2D Residual Squeeze-and-Excitation + Attentive Multi-Scale Temporal Pooling neural detector that scores `3.0 s` audio windows for **any human voice (`voice`)**, **spoken speech (`speech`)**, and **singing (`sing`)** without false-triggering on expressive solo lead instruments (alto/tenor/baritone saxophone, flute, violin, cello, harmon trumpet, or formant-swept synth leads).

## Why We Built This

Generative instrumental music models frequently leak wordless singing, choir formants, or spoken syllables into instrumental renders, while general audio-event classifiers pretrained on YouTube AudioSet carry non-commercial or ambiguous training-data provenance and often misclassify solo sax, flute, or synth leads as vocals.

`elemusic-voicedetect-v1` was trained from random initialization strictly on **auditable `CC BY 4.0`, `CC0 1.0`, and first-party synthetic audio** (zero YouTube, zero AudioSet, zero ImageNet, zero MUSDB18, and zero teacher distillation).

## Architecture

- **Input (`(B, 3, 64, 300)` per `3.0 s` window at `16 kHz`):**
  1. `Channel 0`: Separated vocal-stem Slaney 64-bin log-mel dB (calibrated for Deezer's MIT `Spleeter` `4stems` vocal stem, jointly RMS-normalized with the mix)
  2. `Channel 1`: Full stereo-to-mono mix log-mel dB
  3. `Channel 2`: Per-bin stem-to-mix relative energy (`vocals_mel_db - mix_mel_db`)
- **Backbone:** 2D Residual Squeeze-and-Excitation blocks (`40 -> 64 -> 112 -> 160` channels) preserving `38` temporal frames (`~80 ms` resolution), learned 8-band frequency collapse (`224` channels), grouped temporal context convolution (`~240 ms` syllable/vibrato window), dual clip + frame heads, and attentive statistics + top-4 peak burst pooling (`[voice, speech, sing]` logits).
- **Zero `librosa` / `scipy` / `torchaudio` runtime dependency:** `voicedetect.py` includes a pure-PyTorch polyphase Hann-sinc resampler (`sinc_resample_np`) and Slaney mel filterbank (`max abs diff vs librosa = 1.86e-9`).

## Installation & Quickstart

```bash
pip install git+https://github.com/eleMusicLabs/elemusic-voicedetect.git
```

```python
import torch
from voicedetect import from_pretrained

# Automatically downloads & SHA-256 verifies the 6.38 MiB weights from Hugging Face Hub
model, extractor, cfg = from_pretrained("elemusic/elemusic-voicedetect-v1", device="cpu")

# `vocal_stem_16k` and `mix_16k`: float32 arrays or tensors of shape (B, 48000) (3.0s at 16 kHz)
with torch.no_grad():
    features = extractor(vocal_stem_16k, mix_16k)      # (B, 3, 64, 300)
    probs = torch.sigmoid(model(features))             # (B, 3): [voice, speech, sing]
```

## Speaker- & Singer-Disjoint Evaluation

| Benchmark | Result |
|---|---|
| **Held-Out Test Split (`n = 500` 3.0s clips across `[-22 dB, +8 dB]` SNR)** | **`0.9467` ROC-AUC** / **`0.9600` PR-AUC** / **`97.09%` Precision** |
| **Recall on `>= -8 dB` & Solo Vocals** | **`93.21%`** (`80.0%` across all SNRs down to `-22 dB`) |
| **False Positive Rate on Solo Hard Leads (Sax, Flute, Violin, Synth)** | **`0.0000` (`0 / 46` test, `0 / 52` val, `0 / 4` OOS masters)** |
| **Speech-Under-Music Detection (`-10 dB` and `-20 dB` under Piano & Synthwave)** | **`100%` (`voice_max = 0.966 - 0.994`)** |
| **`model.safetensors` SHA-256** | `0abc38a9defe69b2bf9d4aa16f012ef70a4b06171b4a3fd70229c8972e24ec9c` |

## Training Data Attributions & License

Code and weights (`6.38 MiB` `model.safetensors` hosted at [elemusic/elemusic-voicedetect-v1](https://huggingface.co/elemusic/elemusic-voicedetect-v1)) are released by **eleMusic Inc.** under **Apache License 2.0**.
We gratefully acknowledge the creators of the open datasets and tools used during training and calibration:

- **VocalSet v1.1 (`CC BY 4.0`):** Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo, *VocalSet: A Singing Voice Dataset* (ISMIR 2018, Zenodo `1203819` - non-excerpt `scales/`, `arpeggios/`, and `long_tones/` vocal exercises across 20 singers, partitioned strictly by singer ID).
- **LibriSpeech ASR Corpus (`CC BY 4.0`):** Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, *LibriSpeech: An ASR corpus based on public domain audio books* (ICASSP 2015, OpenSLR `SLR31` `dev-clean-2`, partitioned strictly by speaker ID).
- **Deezer Spleeter (`MIT License`):** Romain Hennequin, Anis Khlif, Felix Voituret, and Manuel Moussallam, *Spleeter: a fast and efficient music source separation tool with pre-trained models* (JOSS 2020) - used as the 4-stem vocal stem separator front-end.
- **CC0 1.0 Instrumental Sample Libraries:** Versilian Studios Chamber Orchestra 2 Community Edition (`VSCO 2 CE`), Versilian Community Sample Library (`VCSL`), and Karoryfer Samples CC0 instruments.

Maintained by [eleMusic Labs](https://studio.elemusiclabs.com) ([elemusic.studio](https://elemusic.studio) | [GitHub](https://github.com/eleMusicLabs) | [Hugging Face Collection](https://huggingface.co/collections/elemusic/elemusic-open-music-mir-and-yue2-tools-6b0a53fa62edc30a0fe65ec8)).
