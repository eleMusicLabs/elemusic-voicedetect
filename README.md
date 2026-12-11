# elemusic-voicedetect-v1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25079222.svg)](https://doi.org/10.5281/zenodo.25079222)

[![CI](https://github.com/eleMusicLabs/elemusic-voicedetect/actions/workflows/ci.yml/badge.svg)](https://github.com/eleMusicLabs/elemusic-voicedetect/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/elemusic-voicedetect?style=flat-square)](https://pypi.org/project/elemusic-voicedetect/)
[![Hugging Face Weights](https://img.shields.io/badge/Hugging_Face-elemusic--voicedetect--v1-f59e0b?style=flat-square)](https://huggingface.co/elemusic/elemusic-voicedetect-v1)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-16a34a?style=flat-square)](LICENSE)

`elemusic-voicedetect-v1` (`ElemusicVoiceDetectV1`) is a compact (`1.66M` parameters, `6.38 MiB` FP32 `safetensors`), AudioSet-free 2D Residual Squeeze-and-Excitation + Attentive Multi-Scale Temporal Pooling neural detector that scores `3.0 s` audio windows for human voice (`voice`), spoken speech (`speech`), and singing (`sing`), while avoiding false positives on expressive solo instruments (saxophone, flute, violin, cello, muted brass, and formant-modulated synth leads).

## Motivation & Training Scope

Generative instrumental music models often leak wordless vocals, choir formants, or spoken syllables into instrumental outputs. General audio-event classifiers pretrained on YouTube AudioSet carry non-commercial or ambiguous training-data provenance and frequently misclassify solo reed, flute, or string leads as singing voice.

`elemusic-voicedetect-v1` was trained from random initialization strictly on auditable `CC BY 4.0`, `CC0 1.0`, and synthetic audio (zero YouTube, zero AudioSet, zero ImageNet, zero MUSDB18, and zero teacher distillation).

## Architecture

- **Input (`(B, 3, 64, 300)` per `3.0 s` window at `16 kHz`):**
  1. `Channel 0`: Separated vocal-stem Slaney 64-bin log-mel dB (calibrated for 4-stem source separation such as MIT `Spleeter`, jointly RMS-normalized with the mix)
  2. `Channel 1`: Full stereo-to-mono mix log-mel dB
  3. `Channel 2`: Per-bin stem-to-mix relative energy (`vocals_mel_db - mix_mel_db`)
- **Backbone:** 2D Residual Squeeze-and-Excitation blocks (`40 -> 64 -> 112 -> 160` channels) preserving `38` temporal frames (`~80 ms` resolution), learned 8-band frequency collapse (`224` channels), grouped temporal context convolution (`~240 ms` syllable/vibrato window), dual clip + frame heads, and attentive statistics + top-4 peak burst pooling (`[voice, speech, sing]` logits).
- **Minimal runtime dependencies:** `voicedetect.py` includes a pure-PyTorch polyphase Hann-sinc resampler (`sinc_resample_np`) and Slaney mel filterbank (`max abs diff vs librosa = 1.86e-9`), requiring no `librosa`, `scipy`, or `torchaudio` at inference time.

## Installation & Usage

```bash
pip install elemusic-voicedetect
```

```python
import torch
from voicedetect import from_pretrained

# Downloads and SHA-256 verifies the 6.38 MiB weights from Hugging Face Hub
model, extractor, cfg = from_pretrained("elemusic/elemusic-voicedetect-v1", device="cpu")

# `vocal_stem_16k` and `mix_16k`: float32 arrays or tensors of shape (B, 48000) (3.0s at 16 kHz)
with torch.no_grad():
    features = extractor(vocal_stem_16k, mix_16k)      # (B, 3, 64, 300)
    probs = torch.sigmoid(model(features))             # (B, 3): [voice, speech, sing]
```

## Speaker- & Singer-Disjoint Evaluation

| Split / Condition | Metric |
|---|---|
| Held-out test split (`n = 500` `3.0 s` clips across `[-22 dB, +8 dB]` SNR) | `0.9467` ROC-AUC / `0.9600` PR-AUC / `97.09%` Precision |
| Recall on `>= -8 dB` & solo vocals | `93.21%` (`80.0%` across all SNRs down to `-22 dB`) |
| False positive rate on solo hard leads (sax, flute, violin, synth) | `0.0000` (`0 / 46` test, `0 / 52` val, `0 / 4` out-of-sample masters) |
| Speech-under-music detection (`-10 dB` and `-20 dB` under piano & synthwave) | `100%` (`voice_max = 0.966 - 0.994`) |
| `model.safetensors` SHA-256 | `3eec60ae739c4ab8efc53d91644b0fb6d0bbc964f23733c30e39e2f72b197661` |

## Limitations & Input Assumptions

- **Two-input design (`vocal_stem_16k`, `mix_16k`):** The detector expects both a separated vocal stem and the full mix at `16 kHz` (calibrated with 4-stem separation such as `Spleeter`). Passing raw unseparated audio into both channels will degrade precision because `Channel 2` measures stem-to-mix relative energy.
- **Very low SNR (`< -18 dB`):** Very faint background vocal pads buried below `-18 dB` SNR have lower recall than foreground or mid-mix vocals (`80.0%` overall vs. `93.21%` at `>= -8 dB`).

## Training Data Attributions & License

Code and weights (`6.38 MiB` `model.safetensors`) are released under **Apache License 2.0**.
We gratefully acknowledge the creators of the open datasets and tools used during training and calibration:

- **VocalSet v1.1 (`CC BY 4.0`):** Julia Wilkins, Prem Seetharaman, Alison Wahl, and Bryan Pardo, *VocalSet: A Singing Voice Dataset* (ISMIR 2018, Zenodo `1203819` - non-excerpt `scales/`, `arpeggios/`, and `long_tones/` vocal exercises across 20 singers, partitioned strictly by singer ID).
- **LibriSpeech ASR Corpus (`CC BY 4.0`):** Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur, *LibriSpeech: An ASR corpus based on public domain audio books* (ICASSP 2015, OpenSLR `SLR31` `dev-clean-2`, partitioned strictly by speaker ID).
- **Deezer Spleeter (`MIT License`):** Romain Hennequin, Anis Khlif, Felix Voituret, and Manuel Moussallam, *Spleeter: a fast and efficient music source separation tool with pre-trained models* (JOSS 2020).
- **CC0 1.0 Instrumental Sample Libraries:** Versilian Studios Chamber Orchestra 2 Community Edition (`VSCO 2 CE`), Versilian Community Sample Library (`VCSL`), and Karoryfer Samples CC0 instruments.

Released by [eleMusic Labs](https://github.com/eleMusicLabs).
## Ecosystem & Official Profiles (eleMusic Inc.)

Built by **eleMusic Labs** (**eleMusic Inc.**):

- **eleMusic Labs (R&D & Overview):** [https://elemusiclabs.com](https://elemusiclabs.com)
- **eleMusic Create (33-Tool Remote MCP Server, `com.elemusiclabs/mcp`):** [https://create.elemusiclabs.com/mcp-setup](https://create.elemusiclabs.com/mcp-setup) | [GitHub (`elemusic-studio-mcp`)](https://github.com/eleMusicLabs/elemusic-studio-mcp)
- **eleMusic Free MIDI Studio (Browser notation, PDF OMR & MusicXML):** [https://elemusic.studio](https://elemusic.studio)
- **elemusic.fm (100% Original Streaming Library & 24/7 Genre Radio):** [https://elemusic.fm](https://elemusic.fm)
- **Official Profiles:** [GitHub (`@eleMusicLabs`)](https://github.com/eleMusicLabs) | [Hugging Face (`@elemusic`)](https://huggingface.co/elemusic) | [LinkedIn (`eleMusic`)](https://www.linkedin.com/company/elemusic)
