from __future__ import annotations

import numpy as np
import torch
import voicedetect as vd


def test_architecture_parameter_count_and_forward() -> None:
    model = vd.build_voicedetect_model(dropout=0.0).eval()
    n_params = sum(p.numel() for p in model.parameters())
    assert 1_600_000 < n_params < 1_750_000

    extractor = vd.MelFeatureExtractor(device="cpu")
    stem = np.zeros((2, vd.DETECT_SAMPLES), dtype=np.float32)
    mix = (np.random.RandomState(7).randn(2, vd.DETECT_SAMPLES) * 0.05).astype(np.float32)
    feats = extractor(stem, mix)
    assert feats.shape == (2, 3, 64, 300)
    with torch.no_grad():
        probs = torch.sigmoid(model(feats)).numpy()
    assert probs.shape == (2, 3)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_polyphase_resampler_44k_to_16k() -> None:
    wav_44k = np.sin(2 * np.pi * 440.0 * np.arange(44100 * 3) / 44100.0).astype(np.float32)
    wav_16k = vd.sinc_resample_np(wav_44k, 44100, 16000)
    assert abs(wav_16k.shape[-1] - 48000) <= 2
