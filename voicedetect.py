"""Standalone PyTorch inference module for elemusic-voicedetect-v1 (Apache-2.0).

Compact 1.66M-parameter (6.38 MiB FP32 safetensors) 2D ResSE + Attentive Multi-Scale
Temporal Pooling vocal and speech bleed detector over 3.0s 16 kHz audio windows.
Zero librosa/scipy/torchaudio runtime dependency (pure PyTorch + NumPy).
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
from pathlib import Path
from typing import Any

SR = 44100
DETECT_SR = 16000
DETECT_WIN_S = 3.0
DETECT_HOP_S = 1.0
DETECT_SAMPLES = 48000
DETECT_N_FFT = 512
DETECT_WIN_LEN = 400
DETECT_HOP_LEN = 160
DETECT_N_MELS = 64
DETECT_FRAMES = 300
DETECT_FMIN = 60.0
DETECT_FMAX = 7600.0


class CleanVoiceError(RuntimeError):
    """Raised when model weights or shapes are invalid."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def load_safetensors_state_dict(path: Path, device: str = "cpu") -> dict[str, Any]:
    """Load an FP32/FP16 `.safetensors` file without pickle (uses `safetensors.torch` if installed, else binary reader)."""
    import numpy as np
    import torch

    path = Path(path)
    try:
        from safetensors.torch import load_file  # type: ignore

        return load_file(str(path), device=device)
    except ImportError:
        pass

    blob = path.read_bytes()
    if len(blob) < 8:
        raise CleanVoiceError(f"Truncated safetensors file: {path}")
    (hdr_len,) = struct.unpack_from("<Q", blob, 0)
    data_start = 8 + hdr_len
    if data_start > len(blob):
        raise CleanVoiceError(f"Corrupt safetensors header length in {path}")
    header = json.loads(blob[8:data_start].decode("utf-8"))
    dtype_map = {"F32": "<f4", "F16": "<f2", "I64": "<i8", "I32": "<i4"}
    out: dict[str, Any] = {}
    mv = memoryview(blob)[data_start:]
    for name, info in header.items():
        if name == "__metadata__":
            continue
        dt = dtype_map.get(info["dtype"])
        if dt is None:
            raise CleanVoiceError(f"Unsupported safetensors dtype {info['dtype']} for {name}")
        start, end = info["data_offsets"]
        arr = np.frombuffer(mv[start:end], dtype=dt).copy().reshape(info["shape"])
        out[name] = torch.from_numpy(arr).to(device=device)
    return out


def sinc_resample_np(wave_1d_or_2d: Any, orig_sr: int, target_sr: int, *, zero_crossings: int = 6, rolloff: float = 0.99) -> Any:
    """Deterministic Hann-windowed sinc polyphase resampler in pure PyTorch (zero scipy/librosa dependency).
    Accepts `(N,)` or `(C, N)` float32 numpy array, returns matching shape at `target_sr`."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    arr = np.asarray(wave_1d_or_2d, dtype=np.float32)
    if orig_sr == target_sr:
        return arr.copy()
    squeeze = arr.ndim == 1
    if squeeze:
        arr = arr[None, :]
    ch, n_in = arr.shape
    if n_in == 0:
        out_empty = np.zeros((ch, 0), dtype=np.float32)
        return out_empty[0] if squeeze else out_empty

    g = math.gcd(int(orig_sr), int(target_sr))
    orig = int(orig_sr) // g
    new = int(target_sr) // g
    if new > 512:
        mid = sinc_resample_np(arr, orig_sr, 48000, zero_crossings=zero_crossings, rolloff=rolloff)
        res = sinc_resample_np(mid, 48000, target_sr, zero_crossings=zero_crossings, rolloff=rolloff)
        return res[0] if squeeze else res

    base = min(orig, new) * rolloff
    width = math.ceil(zero_crossings * orig / base)
    idx = torch.arange(-width, width + orig, dtype=torch.float64)[None, :] / orig
    t = (-torch.arange(new, dtype=torch.float64)[:, None] / new + idx) * base
    t = t.clamp(-zero_crossings, zero_crossings)
    window = torch.cos(t * math.pi / zero_crossings / 2.0) ** 2
    t_pi = t * math.pi
    kernel = (torch.where(t_pi == 0, torch.ones_like(t_pi), torch.sin(t_pi) / t_pi) * window * (base / orig)).to(torch.float32)
    with torch.no_grad():
        xp = F.pad(torch.from_numpy(np.ascontiguousarray(arr))[:, None, :], (width, width + orig))
        y = F.conv1d(xp, kernel[:, None, :], stride=orig)  # (ch, new, frames)
        y_out = y.transpose(1, 2).reshape(ch, -1)[:, : math.ceil(new * n_in / orig)].numpy().astype(np.float32)
    return y_out[0] if squeeze else y_out


def build_slaney_mel_basis(
    sr: int = DETECT_SR,
    n_fft: int = DETECT_N_FFT,
    n_mels: int = DETECT_N_MELS,
    fmin: float = DETECT_FMIN,
    fmax: float = DETECT_FMAX,
) -> Any:
    """Exact Slaney-scale area-normalized `(n_mels, n_fft // 2 + 1)` float32 mel filterbank (librosa-compatible)."""
    import numpy as np

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz: float) -> float:
        if hz < min_log_hz:
            return hz / f_sp
        return min_log_mel + math.log(hz / min_log_hz) / logstep

    def mel_to_hz(mel: Any) -> Any:
        mel_arr = np.asarray(mel, dtype=np.float64)
        hz = mel_arr * f_sp
        mask = mel_arr >= min_log_mel
        hz[mask] = min_log_hz * np.exp(logstep * (mel_arr[mask] - min_log_mel))
        return hz

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    mel_f = mel_to_hz(mels)
    fftfreqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
    fdiff = np.diff(mel_f)
    ramps = np.subtract.outer(mel_f, fftfreqs)

    weights = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))
    enorm = 2.0 / (mel_f[2:n_mels + 2] - mel_f[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


class MelFeatureExtractor:
    """Pure-PyTorch 3-channel `(stem_mel_db, mix_mel_db, rel_mel_db)` feature extractor for 3.0s 16 kHz windows."""

    def __init__(self, device: str = "cpu"):
        import torch

        self.device = device
        self.mel_basis = torch.from_numpy(build_slaney_mel_basis()).to(device)  # (64, 257)
        self.win = torch.hann_window(DETECT_WIN_LEN, periodic=True, dtype=torch.float32, device=device)

    def _mel_power(self, wav_batch: Any) -> Any:
        """`wav_batch`: `(B, 48000)` float32 tensor on `self.device` -> `(B, 64, 300)` power mel spectrogram."""
        import torch
        import torch.nn.functional as F

        x_pad = F.pad(wav_batch, (DETECT_N_FFT // 2, DETECT_N_FFT // 2))
        stft = torch.stft(
            x_pad,
            n_fft=DETECT_N_FFT,
            hop_length=DETECT_HOP_LEN,
            win_length=DETECT_WIN_LEN,
            window=self.win,
            center=False,
            return_complex=True,
        )  # (B, 257, ~301)
        power = stft.real * stft.real + stft.imag * stft.imag
        mel = torch.matmul(self.mel_basis, power[:, :, :DETECT_FRAMES])  # (B, 64, 300)
        return mel

    def __call__(self, stem_16k: Any, mix_16k: Any) -> Any:
        """Compute `(B, 3, 64, 300)` features from `(B, 48000)` `stem_16k` and `mix_16k` tensors/arrays."""
        import numpy as np
        import torch

        with torch.no_grad():
            if isinstance(stem_16k, np.ndarray):
                s = torch.from_numpy(stem_16k.astype(np.float32, copy=False)).to(self.device)
            else:
                s = stem_16k.to(self.device, dtype=torch.float32)
            if isinstance(mix_16k, np.ndarray):
                m = torch.from_numpy(mix_16k.astype(np.float32, copy=False)).to(self.device)
            else:
                m = mix_16k.to(self.device, dtype=torch.float32)

            if s.ndim == 1:
                s = s.unsqueeze(0)
                m = m.unsqueeze(0)

            # Scale-invariant joint RMS normalization preserving exact stem-to-mix ratio
            rms_m = torch.sqrt(torch.mean(m * m, dim=-1, keepdim=True) + 1e-12)
            rms_s = torch.sqrt(torch.mean(s * s, dim=-1, keepdim=True) + 1e-12)
            ref = torch.clamp(torch.maximum(rms_m, rms_s), min=1e-4)
            s_n = s / ref
            m_n = m / ref

            mel_s = self._mel_power(s_n)
            mel_m = self._mel_power(m_n)

            db_s = torch.clamp(10.0 * torch.log10(mel_s + 1e-10), -60.0, 24.0) / 40.0
            db_m = torch.clamp(10.0 * torch.log10(mel_m + 1e-10), -60.0, 24.0) / 40.0
            db_rel = torch.clamp(10.0 * torch.log10((mel_s + 1e-7) / (mel_m + 1e-7)), -40.0, 12.0) / 20.0
            return torch.stack([db_s, db_m, db_rel], dim=1)  # (B, 3, 64, 300)


# --------------------------------------------------------------------------- ElemusicVoiceDetectV1 Architecture


def build_voicedetect_model(dropout: float = 0.2):
    """Construct `ElemusicVoiceDetectV1` (`~1.28M` params, `~5.1 MB` FP32 `.safetensors`)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResSEBlock2D(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, stride: tuple[int, int] = (1, 1), se_ratio: int = 8):
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            se_mid = max(8, out_ch // se_ratio)
            self.se1 = nn.Conv2d(out_ch, se_mid, kernel_size=1)
            self.se2 = nn.Conv2d(se_mid, out_ch, kernel_size=1)
            if stride != (1, 1) or in_ch != out_ch:
                self.down = nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_ch),
                )
            else:
                self.down = nn.Identity()

        def forward(self, x):
            identity = self.down(x)
            h = F.gelu(self.bn1(self.conv1(x)))
            h = self.bn2(self.conv2(h))
            w = h.mean(dim=(2, 3), keepdim=True)
            w = torch.sigmoid(self.se2(F.gelu(self.se1(w))))
            return F.gelu(h * w + identity)

    class ElemusicVoiceDetectV1(nn.Module):
        """Compact 2D ResSE + Attentive Multi-Scale Temporal Pooling detector over `(B, 3, 64, 300)`.

        Outputs `(clip_logits, frame_logits)` when `return_frames=True`, else `clip_logits` of shape `(B, 3)`:
          col 0: `voice_logit`  (any human voice: singing or spoken)
          col 1: `speech_logit` (spoken voice / talking)
          col 2: `sing_logit`   (singing voice)
        """

        def __init__(self, drop: float = 0.2):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv2d(3, 40, kernel_size=3, stride=(1, 2), padding=1, bias=False),
                nn.BatchNorm2d(40),
                nn.GELU(),
            )  # -> (B, 40, 64, 150)
            self.stage1 = nn.Sequential(
                ResSEBlock2D(40, 64, stride=(2, 2)),
                ResSEBlock2D(64, 64, stride=(1, 1)),
            )  # -> (B, 64, 32, 75)
            self.stage2 = nn.Sequential(
                ResSEBlock2D(64, 112, stride=(2, 2)),
                ResSEBlock2D(112, 112, stride=(1, 1)),
            )  # -> (B, 112, 16, 38)
            self.stage3 = nn.Sequential(
                ResSEBlock2D(112, 160, stride=(2, 1)),
                ResSEBlock2D(160, 160, stride=(1, 1)),
            )  # -> (B, 160, 8, 38) preserving ~80 ms frame resolution
            # Learned frequency-band collapse over the 8 mel-subbands -> (B, 224, 38)
            self.freq_collapse = nn.Sequential(
                nn.Conv2d(160, 160, kernel_size=(8, 1), groups=160, bias=False),
                nn.Conv2d(160, 224, kernel_size=1, bias=False),
                nn.BatchNorm2d(224),
                nn.GELU(),
            )
            # Temporal context conv (3x ~80ms = ~240ms syllable/vibrato window)
            self.temp_conv = nn.Sequential(
                nn.Conv1d(224, 224, kernel_size=3, padding=1, groups=4, bias=False),
                nn.BatchNorm1d(224),
                nn.GELU(),
            )
            self.attn = nn.Sequential(
                nn.Conv1d(224, 64, kernel_size=1),
                nn.Tanh(),
                nn.Conv1d(64, 1, kernel_size=1),
            )
            self.frame_head = nn.Conv1d(224, 3, kernel_size=1)
            self.head = nn.Sequential(
                nn.Linear(224 * 3, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Dropout(drop),
                nn.Linear(192, 3),
            )

        def forward(self, x, *, return_frames: bool = False):
            h = self.stem(x)
            h = self.stage1(h)
            h = self.stage2(h)
            h = self.stage3(h)
            h = self.freq_collapse(h).squeeze(2)  # (B, 224, 38)
            h = h + self.temp_conv(h)
            frame_logits = self.frame_head(h)  # (B, 3, 38)

            alpha = torch.softmax(self.attn(h), dim=-1)  # (B, 1, 38)
            mean = torch.sum(h * alpha, dim=-1)  # (B, 224)
            var = torch.sum(((h - mean.unsqueeze(-1)) ** 2) * alpha, dim=-1)
            std = torch.sqrt(var + 1e-6)
            # Top-4 frame mean (~320 ms peak burst) captures short interjections without single-frame glitch sensitivity
            topk_vals, _ = torch.topk(h, k=min(4, h.shape[-1]), dim=-1)
            peak = topk_vals.mean(dim=-1)
            pooled = torch.cat([mean, std, peak], dim=-1)  # (B, 672)
            clip_logits = self.head(pooled)  # (B, 3)

            # Blend clip head with top-4 frame logits so short (<1s) bursts inside a 3s window register cleanly
            top_f, _ = torch.topk(frame_logits, k=min(4, frame_logits.shape[-1]), dim=-1)
            blended = 0.70 * clip_logits + 0.30 * top_f.mean(dim=-1)
            if return_frames:
                return blended, frame_logits
            return blended

    return ElemusicVoiceDetectV1(drop=dropout)




def load_voicedetect_v1(model_dir: str | Path, device: str = "cpu", *, verify_sha: bool = True):
    """Load `(model, feature_extractor, config)` from a local folder containing `model.safetensors` and `config.json`."""
    mdir = Path(model_dir)
    st_path = mdir / "model.safetensors"
    cfg_path = mdir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if verify_sha and cfg.get("model_sha256"):
        actual = sha256_file(st_path)
        if actual != cfg["model_sha256"]:
            raise CleanVoiceError(f"SHA-256 mismatch: {actual} != {cfg['model_sha256']}")
    model = build_voicedetect_model(dropout=0.0)
    state = load_safetensors_state_dict(st_path, device="cpu")
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    extractor = MelFeatureExtractor(device=device)
    return model, extractor, cfg


def from_pretrained(
    repo_id: str = "elemusic/elemusic-voicedetect-v1",
    device: str = "cpu",
    *,
    verify_sha: bool = True,
):
    """Download (if needed) and load `(model, feature_extractor, config)` directly from Hugging Face Hub."""
    from huggingface_hub import snapshot_download

    model_dir = Path(snapshot_download(repo_id=repo_id, allow_patterns=["model.safetensors", "config.json"]))
    return load_voicedetect_v1(model_dir, device=device, verify_sha=verify_sha)
