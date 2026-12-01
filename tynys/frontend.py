"""
Log-mel spectrogram front end written with plain PyTorch layers.

Why not use torchaudio or librosa? Because this module is exported INSIDE the
ONNX model file. The phone then feeds raw audio samples to the model and the
model computes the spectrogram itself, with the very same weights that were
used in training. There is no second implementation that could disagree
("training/serving skew" is impossible by construction).

How it works:
  * loudness normalisation: scale the clip to RMS = 0.1 (gain invariance,
    a quiet phone and a loud phone give the same picture);
  * short-time Fourier transform written as a 1-D convolution: each output
    channel is one cosine or sine wave (times a Hann window), the stride is
    the 10 ms hop. Convolution is supported by every ONNX runtime;
  * power spectrum = real^2 + imaginary^2;
  * mel filterbank: 64 triangular filters that copy the human ear's
    frequency resolution (fine at low, coarse at high frequencies);
  * natural logarithm (loudness perception is logarithmic).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(sr=C.SAMPLE_RATE, n_fft=C.N_FFT, n_mels=C.N_MELS,
                   f_min=C.F_MIN, f_max=C.F_MAX) -> np.ndarray:
    """Matrix of shape (n_fft//2+1, n_mels): column m is triangular filter m."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_points = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fb = np.zeros((n_freqs, n_mels), dtype=np.float64)
    for m in range(n_mels):
        lower, center, upper = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        rising = (fft_freqs - lower) / (center - lower)
        falling = (upper - fft_freqs) / (upper - center)
        fb[:, m] = np.maximum(0.0, np.minimum(rising, falling))
    return fb.astype(np.float32)


def dft_kernels(n_fft=C.N_FFT) -> np.ndarray:
    """Conv1d weights (2*(n_fft//2+1), 1, n_fft): windowed cosines then sines."""
    n = np.arange(n_fft)
    k = np.arange(n_fft // 2 + 1)
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)        # periodic Hann
    angle = 2.0 * np.pi * k[:, None] * n[None, :] / n_fft
    real = np.cos(angle) * window[None, :]
    imag = -np.sin(angle) * window[None, :]
    return np.concatenate([real, imag], axis=0)[:, None, :].astype(np.float32)


class LogMelFrontend(nn.Module):
    """waveform (batch, 8000) at 16 kHz  ->  log-mel image (batch, 1, 64, 51)."""

    def __init__(self):
        super().__init__()
        self.n_freqs = C.N_FFT // 2 + 1
        # Buffers are saved with the model but are NOT trained.
        self.register_buffer("dft", torch.from_numpy(dft_kernels()))
        self.register_buffer("mel_fb", torch.from_numpy(mel_filterbank()))

    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(torch.mean(wave * wave, dim=-1, keepdim=True) + 1e-10)
        x = wave * (C.RMS_TARGET / rms)
        pad = C.N_FFT // 2
        x = F.pad(x.unsqueeze(1), (pad, pad))                  # (B, 1, N + n_fft)
        spec = F.conv1d(x, self.dft, stride=C.HOP_SAMPLES)    # (B, 2F, T)
        real = spec[:, : self.n_freqs, :]
        imag = spec[:, self.n_freqs:, :]
        power = real * real + imag * imag                      # (B, F, T)
        mel = torch.matmul(power.transpose(1, 2), self.mel_fb)  # (B, T, M)
        logmel = torch.log(mel + C.LOG_EPS).transpose(1, 2)    # (B, M, T)
        return logmel.unsqueeze(1)                             # (B, 1, M, T)


def logmel_numpy(wave: np.ndarray) -> np.ndarray:
    """Reference implementation with numpy.fft, used only by the unit tests
    to prove that the convolution trick above computes a real STFT."""
    wave = np.asarray(wave, dtype=np.float64)
    rms = np.sqrt(np.mean(wave ** 2) + 1e-10)
    x = wave * (C.RMS_TARGET / rms)
    pad = C.N_FFT // 2
    x = np.concatenate([np.zeros(pad), x, np.zeros(pad)])
    n_frames = 1 + (len(x) - C.N_FFT) // C.HOP_SAMPLES
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(C.N_FFT) / C.N_FFT)
    frames = np.stack([x[i * C.HOP_SAMPLES: i * C.HOP_SAMPLES + C.N_FFT] * window
                       for i in range(n_frames)])
    power = np.abs(np.fft.rfft(frames, n=C.N_FFT, axis=1)) ** 2      # (T, F)
    mel = power @ mel_filterbank().astype(np.float64)                 # (T, M)
    return np.log(mel + C.LOG_EPS).T                                  # (M, T)
